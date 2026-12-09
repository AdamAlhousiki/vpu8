#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "pong_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

_Static_assert((PONG_LOOP_FRAMES & (PONG_LOOP_FRAMES - 1u)) == 0u,
               "PONG_LOOP_FRAMES must be a power of 2");

/* Input pin bitmask indices matching pong_in_map[6][2] */
#define PIN_P1_UP (1u << 0)
#define PIN_P1_DN (1u << 1)
#define PIN_P2_UP (1u << 2)
#define PIN_P2_DN (1u << 3)
#define PIN_AI_EN (1u << 4)
#define PIN_RST   (1u << 5)

/* Frame 1 RBSP / Annex-B EBSP buffer bounds */
#define F1_RBSP_MAX (PONG_F1_PREFIX_LEN + PONG_NUM_IN_MBS * 384u + PONG_NUM_IN_MBS * 2u + 16u)
#define F1_NAL_MAX  (5u + F1_RBSP_MAX + (F1_RBSP_MAX >> 1) + 16u)

/* Minimum tick period (~22 ticks/sec ceiling) */
#define PONG_MIN_TICK_US 45000u

/* Arcade + Silicon Dashboard palette (0x00RRGGBB) */
#define COL_BG          0x070B14u
#define COL_HEADER_BG   0x0F172Au
#define COL_CARD_BG     0x111827u
#define COL_CARD_INNER  0x0B1120u
#define COL_COURT_BG    0x050914u
#define COL_COURT_NET   0x1E293Bu
#define COL_BORDER      0x334155u
#define COL_ACCENT      0x38BDF8u
#define COL_ACCENT_HI   0xBAE6FDu
#define COL_AMBER       0xF59E0Bu
#define COL_AMBER_HI    0xFDE68Au
#define COL_EMERALD     0x10B981u
#define COL_EMERALD_HI  0x34D399u
#define COL_EMERALD_BG  0x065F46u
#define COL_HALO_OUTER  0x0284C7u
#define COL_HALO_MID    0x38BDF8u
#define COL_WHITE       0xFFFFFFu
#define COL_TEXT        0xF1F5F9u
#define COL_TEXT_MID    0xCBD5E1u
#define COL_TEXT_DIM    0x94A3B8u
#define COL_TEXT_MUTED  0x64748Bu
#define COL_SEG1_OFF    0x0F1D32u
#define COL_SEG2_OFF    0x1E1A12u

/* Court geometry: 32x16 cells at 13x13 px each = 416x208 */
#define COURT_X     14u
#define COURT_Y     38u
#define COURT_CELL  13u
#define COURT_W     (32u * COURT_CELL)
#define COURT_H     (16u * COURT_CELL)

typedef struct {
    uint8_t bx;
    uint8_t by;
    uint8_t vx;
    uint8_t vy;
    uint8_t p1_y;
    uint8_t p2_y;
    uint8_t s1;
    uint8_t s2;
    uint8_t seg1;
    uint8_t seg2;
} pong_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_buf;
static uint8_t *f1_prefix_buf;
static uint8_t *tail_buf;
static uint8_t *last_y_copy;

static uint8_t f1_rbsp_scratch[F1_RBSP_MAX];
static uint8_t f1_nal_buf[F1_NAL_MAX];

static pong_state_t cur_state = {
    .bx = 16u, .by = 7u, .vx = 0u, .vy = 0u,
    .p1_y = 6u, .p2_y = 6u, .s1 = 0u, .s2 = 0u,
    .seg1 = 0x3Fu, .seg2 = 0x3Fu,
};

static uint32_t ticks_done = 0u;
static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;
static int has_last_frame = 0;

/* Interactive control state (mutated only in main loop) */
static int p2_ai = 1;
static int demo_p1_auto = 1;
static int paused = 0;
static int rst_pulse = 0;
static uint8_t p1_up_steps = 0u;
static uint8_t p1_dn_steps = 0u;
static uint8_t p2_up_steps = 0u;
static uint8_t p2_dn_steps = 0u;
static uint8_t last_inputs_mask = PIN_AI_EN;

/* Build Annex-B Frame 1 NAL unit with live 6-bit controller state injected into
 * the trailing I_PCM macroblocks (RBSP -> EBSP emulation prevention). */
static uint32_t build_frame1_nal(const uint8_t *f1_prefix, uint32_t prefix_len,
                                 uint8_t inputs_mask, uint8_t *out_nal) {
    memcpy(f1_rbsp_scratch, f1_prefix, prefix_len);
    uint32_t pos = prefix_len;

    for (uint32_t m = 0u; m < PONG_NUM_IN_MBS; m++) {
        if (m > 0u) {
            f1_rbsp_scratch[pos++] = PONG_INTER_MB_0;
            f1_rbsp_scratch[pos++] = PONG_INTER_MB_1;
        }

        uint8_t qval[4] = { 0x00u, 0x00u, 0x00u, 0x00u };
        for (uint32_t p = 0u; p < 6u; p++) {
            if (pong_in_map[p][0] == m && ((inputs_mask >> p) & 1u)) {
                uint8_t q = pong_in_map[p][1];
                if (q < 4u) qval[q] = 0x7Fu;
            }
        }

        /* 16x16 luma block: Q0 top-left, Q1 top-right, Q2 bot-left, Q3 bot-right */
        for (uint32_t r = 0u; r < 16u; r++) {
            uint8_t left  = (r < 8u) ? qval[0] : qval[2];
            uint8_t right = (r < 8u) ? qval[1] : qval[3];
            memset(&f1_rbsp_scratch[pos], left, 8u);
            pos += 8u;
            memset(&f1_rbsp_scratch[pos], right, 8u);
            pos += 8u;
        }

        /* 128 bytes of neutral chroma (64 Cb + 64 Cr = 0x80) */
        memset(&f1_rbsp_scratch[pos], 0x80u, 128u);
        pos += 128u;
    }

    /* RBSP trailing stop bit */
    f1_rbsp_scratch[pos++] = 0x80u;

    /* Pack RBSP into Annex-B EBSP NAL */
    uint32_t out_len = 0u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x01u;
    out_nal[out_len++] = PONG_F1_NAL_HDR;

    uint32_t zeros = 0u;
    for (uint32_t i = 0u; i < pos; i++) {
        uint8_t b = f1_rbsp_scratch[i];
        if (zeros == 2u && b <= 3u) {
            out_nal[out_len++] = 0x03u;
            zeros = 0u;
        }
        out_nal[out_len++] = b;
        zeros = (b == 0u) ? (zeros + 1u) : 0u;
    }

    return out_len;
}

static uint32_t sample_nbits(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             const uint16_t coords[][2], uint32_t nbits) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < nbits; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < w && py < h && y[(size_t)py * stride + px] >= 64u) {
            val |= (1u << b);
        }
    }
    return val;
}

static void decode_pong_state(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                              pong_state_t *st) {
    st->bx   = (uint8_t)sample_nbits(y, stride, w, h, pong_bx_xy, 5u);
    st->by   = (uint8_t)sample_nbits(y, stride, w, h, pong_by_xy, 4u);
    st->vx   = (uint8_t)sample_nbits(y, stride, w, h, pong_vx_xy, 1u);
    st->vy   = (uint8_t)sample_nbits(y, stride, w, h, pong_vy_xy, 1u);
    st->p1_y = (uint8_t)sample_nbits(y, stride, w, h, pong_p1y_xy, 4u);
    st->p2_y = (uint8_t)sample_nbits(y, stride, w, h, pong_p2y_xy, 4u);
    st->s1   = (uint8_t)sample_nbits(y, stride, w, h, pong_s1_xy, 4u);
    st->s2   = (uint8_t)sample_nbits(y, stride, w, h, pong_s2_xy, 4u);
    st->seg1 = (uint8_t)sample_nbits(y, stride, w, h, pong_seg1_xy, 7u);
    st->seg2 = (uint8_t)sample_nbits(y, stride, w, h, pong_seg2_xy, 7u);
}

/* Render a 24x40 hardware 7-segment digit directly from Verilog seg[6:0] bits:
 * bit 0=a top, 1=b top-right, 2=c bot-right, 3=d bottom, 4=e bot-left,
 * 5=f top-left, 6=g middle. */
static void draw_7seg(uint32_t x, uint32_t y, uint8_t mask,
                      uint32_t on_col, uint32_t off_col) {
    hdmi_fill_rect(&fb, x + 4u,  y + 0u,  16u, 4u,  (mask & (1u << 0)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 20u, y + 4u,  4u,  14u, (mask & (1u << 1)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 20u, y + 22u, 4u,  14u, (mask & (1u << 2)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 4u,  y + 36u, 16u, 4u,  (mask & (1u << 3)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 0u,  y + 22u, 4u,  14u, (mask & (1u << 4)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 0u,  y + 4u,  4u,  14u, (mask & (1u << 5)) ? on_col : off_col);
    hdmi_fill_rect(&fb, x + 4u,  y + 18u, 16u, 4u,  (mask & (1u << 6)) ? on_col : off_col);
}

static void draw_pin_pill(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                          const char *label, int active) {
    uint32_t bg  = active ? COL_EMERALD_BG : COL_CARD_INNER;
    uint32_t brd = active ? COL_EMERALD_HI : COL_BORDER;
    uint32_t fg  = active ? COL_WHITE      : COL_TEXT_MUTED;
    hdmi_fill_rect(&fb, x, y, w, h, bg);
    hdmi_draw_rect(&fb, x, y, w, h, brd);

    uint32_t len = 0u;
    while (label[len] != '\0') len++;
    uint32_t tw = len * HDMI_FONT_W;
    uint32_t tx = (w > tw) ? (x + ((w - tw) >> 1)) : x;
    uint32_t ty = (h > HDMI_FONT_H) ? (y + ((h - HDMI_FONT_H) >> 1)) : y;
    hdmi_draw_text(&fb, tx, ty, label, fg, HDMI_BG_TRANSPARENT, 1u);
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             uint32_t tick) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Bar (y=0..30) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 30u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 30u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 10u, 11u, "H.264 SILICON PONG (VERILOG -> 911 NOR GATES)",
                   COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_draw_text(&fb, 384u, 11u, "PAUSED", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_draw_text(&fb, 446u, 11u, "TICK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 488u, 11u, tick, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 554u, 11u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 588u, 11u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Main Arcade Court (x=14, y=38, w=416, h=208) ---- */
    hdmi_draw_rect(&fb, COURT_X - 1u, COURT_Y - 1u, COURT_W + 2u, COURT_H + 2u, COL_BORDER);
    hdmi_fill_rect(&fb, COURT_X, COURT_Y, COURT_W, COURT_H, COL_COURT_BG);

    /* Dashed center line at x = 14 + 16 * 13 = 222 */
    for (uint32_t ny = COURT_Y + 4u; ny + 6u <= COURT_Y + COURT_H - 2u; ny += 12u) {
        hdmi_fill_rect(&fb, COURT_X + 16u * COURT_CELL - 1u, ny, 2u, 6u, COL_COURT_NET);
    }

    /* Hardware 7-segment score digits decoded directly from H.264 Verilog gates */
    draw_7seg(166u, COURT_Y + 10u, cur_state.seg1, COL_ACCENT, COL_SEG1_OFF);
    draw_7seg(254u, COURT_Y + 10u, cur_state.seg2, COL_AMBER,  COL_SEG2_OFF);

    /* Left Paddle (P1, electric cyan): column 1, rows p1_y .. p1_y + 3 */
    uint32_t p1y = (cur_state.p1_y <= 12u) ? (uint32_t)cur_state.p1_y : 12u;
    uint32_t p1_px = COURT_X + 1u * COURT_CELL + 2u;
    uint32_t p1_py = COURT_Y + p1y * COURT_CELL;
    hdmi_fill_rect(&fb, p1_px, p1_py, 9u, 4u * COURT_CELL, COL_ACCENT);
    hdmi_fill_rect(&fb, p1_px + 1u, p1_py + 2u, 2u, 4u * COURT_CELL - 4u, COL_ACCENT_HI);

    /* Right Paddle (P2, amber gold): column 30, rows p2_y .. p2_y + 3 */
    uint32_t p2y = (cur_state.p2_y <= 12u) ? (uint32_t)cur_state.p2_y : 12u;
    uint32_t p2_px = COURT_X + 30u * COURT_CELL + 2u;
    uint32_t p2_py = COURT_Y + p2y * COURT_CELL;
    hdmi_fill_rect(&fb, p2_px, p2_py, 9u, 4u * COURT_CELL, COL_AMBER);
    hdmi_fill_rect(&fb, p2_px + 6u, p2_py + 2u, 2u, 4u * COURT_CELL - 4u, COL_AMBER_HI);

    /* Ball: glowing white core with cyan halo at cell (bx, by) */
    uint32_t bx = (cur_state.bx <= 31u) ? (uint32_t)cur_state.bx : 31u;
    uint32_t by = (cur_state.by <= 15u) ? (uint32_t)cur_state.by : 15u;
    uint32_t ball_x = COURT_X + bx * COURT_CELL;
    uint32_t ball_y = COURT_Y + by * COURT_CELL;
    hdmi_fill_rect(&fb, ball_x,      ball_y,      13u, 13u, COL_HALO_OUTER);
    hdmi_fill_rect(&fb, ball_x + 1u, ball_y + 1u, 11u, 11u, COL_HALO_MID);
    hdmi_fill_rect(&fb, ball_x + 2u, ball_y + 2u, 9u,  9u,  COL_WHITE);

    /* ---- 3. Right Telemetry Card (x=442, y=38, w=188, h=208) ---- */
    hdmi_fill_rect(&fb, 442u, 38u, 188u, 208u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 442u, 38u, 188u, 208u, COL_BORDER);
    hdmi_draw_text(&fb, 450u, 46u, "VERILOG PINS (LIVE):", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 450u, 58u, 172u, COL_BORDER);

    /* BALL: (bx, by) */
    hdmi_draw_text(&fb, 450u, 66u, "BALL: (", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t cx = 506u;
    cx += hdmi_draw_uint(&fb, cx, 66u, bx, COL_WHITE, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_text(&fb, cx, 66u, ", ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx += 16u;
    cx += hdmi_draw_uint(&fb, cx, 66u, by, COL_WHITE, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_char(&fb, cx, 66u, ')', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* VEL: R/L, D/U */
    hdmi_draw_text(&fb, 450u, 82u, "VEL:  ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 498u, 82u, cur_state.vx ? 'L' : 'R', COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 506u, 82u, ", ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 522u, 82u, cur_state.vy ? 'U' : 'D', COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* P1_Y and P2_Y */
    hdmi_draw_text(&fb, 450u, 98u, "P1_Y:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 494u, 98u, p1y, COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 534u, 98u, "P2_Y:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 578u, 98u, p2y, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    /* SCORE: s1 - s2 */
    hdmi_draw_text(&fb, 450u, 114u, "SCORE: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx = 506u;
    cx += hdmi_draw_uint(&fb, cx, 114u, (uint32_t)cur_state.s1, COL_ACCENT, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_text(&fb, cx, 114u, " - ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx += 24u;
    hdmi_draw_uint(&fb, cx, 114u, (uint32_t)cur_state.s2, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    /* P1 / P2 mode indicators */
    hdmi_draw_text(&fb, 450u, 132u, "P1: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 482u, 132u, demo_p1_auto ? "AUTO" : "HUMAN",
                   demo_p1_auto ? COL_EMERALD_HI : COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 450u, 148u, "P2: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 482u, 148u, p2_ai ? "H264 AI" : "HUMAN",
                   p2_ai ? COL_AMBER : COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    /* 6 live input pin indicator pills */
    hdmi_draw_hline(&fb, 450u, 164u, 172u, COL_BORDER);
    hdmi_draw_text(&fb, 450u, 171u, "I_PCM INPUT PINS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 450u, 191u, "P1", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    draw_pin_pill(472u, 185u, 32u, 20u, "UP",  (last_inputs_mask & PIN_P1_UP) != 0u);
    draw_pin_pill(508u, 185u, 32u, 20u, "DN",  (last_inputs_mask & PIN_P1_DN) != 0u);
    draw_pin_pill(548u, 185u, 34u, 20u, "AI",  (last_inputs_mask & PIN_AI_EN) != 0u);
    draw_pin_pill(586u, 185u, 36u, 20u, "RST", (last_inputs_mask & PIN_RST)   != 0u);

    hdmi_draw_text(&fb, 450u, 218u, "P2", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    draw_pin_pill(472u, 212u, 32u, 20u, "UP",  (last_inputs_mask & PIN_P2_UP) != 0u);
    draw_pin_pill(508u, 212u, 32u, 20u, "DN",  (last_inputs_mask & PIN_P2_DN) != 0u);
    hdmi_draw_text(&fb, 548u, 218u, "MASK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 592u, 218u, last_inputs_mask, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 4. Bottom Silicon Panel (y=254..442) ---- */
    hdmi_draw_text(&fb, 14u, 256u, "RAW H.264 FRAME (320x240)", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, 13u, 267u, 242u, 170u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 14u, 268u, 240u, 168u,
                         y, stride, w, h,
                         PONG_STATE_ROWS_PX, PONG_STATE_ROWS_PX);
    } else {
        hdmi_fill_rect(&fb, 14u, 268u, 240u, 168u, COL_CARD_INNER);
    }

    hdmi_draw_text(&fb, 268u, 256u, "H.264 VERILOG SILICON", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_fill_rect(&fb, 268u, 268u, 362u, 168u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 268u, 268u, 362u, 168u, COL_BORDER);

    hdmi_draw_text(&fb, 280u, 280u, "SOURCE: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 344u, 280u, "examples/verilog/pong.v", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 280u, 300u, "FABRIC: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 344u, 300u, "32 H.264 B-FRAMES / TICK", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 280u, 320u, "INPUTS: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 344u, 320u, "2x I_PCM MB IN FRAME 1", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 280u, 340u, "GATES:  ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 344u, 340u, "302 NOT + 609 NOR (911)", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 278u, 366u, 342u, 56u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 278u, 366u, 342u, 56u, COL_ACCENT);
    hdmi_draw_text(&fb, 288u, 378u, "NOTE: PRESS W/S TO TAKE OVER P1!",
                   COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 288u, 398u, "      ALL PHYSICS RUN IN H.264 CHIP",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 5. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 112u, 460u,
                   "P1:[W/S] P2:[I/K] [A]P2-AI [D]DEMO [R]RST [SPC]PAUSE",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < PONG_WIDTH) ? w : PONG_WIDTH;
    uint32_t ch = (h < PONG_HEIGHT) ? h : PONG_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y_copy + (size_t)row * PONG_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_frame = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    /* Update rolling 0.5s decoder FPS using pure 32-bit software division. */
    uint32_t now = timer_get_usec();
    uint32_t dt_us = now - fps_last_us;
    if (dt_us >= 500000u) {
        uint32_t dt_ms = hdmi_udiv32(dt_us, 1000u);
        uint32_t df = frame_idx - fps_last_frame;
        if (dt_ms > 0u) {
            if (df > 4000000u) df = 4000000u;
            current_fps = hdmi_udiv32(df * 1000u, dt_ms);
        }
        fps_last_us = now;
        fps_last_frame = frame_idx;
    }

    uint32_t tick = frame_idx / PONG_LOOP_FRAMES;
    uint32_t sub  = frame_idx % PONG_LOOP_FRAMES;
    if (sub != 0u) return;

    ticks_done = tick;
    decode_pong_state(y, stride, w, h, &cur_state);

    if (fb.initialized) {
        if (SMOKE_TICKS == 0u) save_y_snapshot(y, stride, w, h);
        render_dashboard(y, stride, w, h, tick);
    }

    if (tick == 0u || tick == 1u || (tick & 31u) == 0u ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = hdmi_udiv32(timer_get_usec() - t_boot, 1000u);
        printk("PONG_TICK: tick=%u ball=(%u,%u) p1=%u p2=%u score=%u-%u seg=(%x,%x) fps=%u elapsed_ms=%u\n",
               tick, (uint32_t)cur_state.bx, (uint32_t)cur_state.by,
               (uint32_t)cur_state.p1_y, (uint32_t)cur_state.p2_y,
               (uint32_t)cur_state.s1, (uint32_t)cur_state.s2,
               (uint32_t)cur_state.seg1, (uint32_t)cur_state.seg2,
               current_fps, ms);
    }
}

/* Poll UART strictly from main loop (never inside MMAL callbacks). */
static int poll_uart_keys(void) {
    int ui_dirty = 0;
    while (uart_has_data()) {
        uint8_t k = uart_get8();
        if (k == 'w' || k == 'W') {
            if (demo_p1_auto) {
                demo_p1_auto = 0;
                printk("PONG: P1 HUMAN takeover\n");
            }
            p1_dn_steps = 0u;
            if (p1_up_steps < 3u) p1_up_steps++;
            ui_dirty = 1;
        } else if (k == 's' || k == 'S') {
            if (demo_p1_auto) {
                demo_p1_auto = 0;
                printk("PONG: P1 HUMAN takeover\n");
            }
            p1_up_steps = 0u;
            if (p1_dn_steps < 3u) p1_dn_steps++;
            ui_dirty = 1;
        } else if (k == 'i' || k == 'I') {
            if (p2_ai) {
                p2_ai = 0;
                printk("PONG: P2 HUMAN takeover\n");
            }
            p2_dn_steps = 0u;
            if (p2_up_steps < 3u) p2_up_steps++;
            ui_dirty = 1;
        } else if (k == 'k' || k == 'K') {
            if (p2_ai) {
                p2_ai = 0;
                printk("PONG: P2 HUMAN takeover\n");
            }
            p2_up_steps = 0u;
            if (p2_dn_steps < 3u) p2_dn_steps++;
            ui_dirty = 1;
        } else if (k == 'a' || k == 'A') {
            p2_ai = !p2_ai;
            p2_up_steps = 0u;
            p2_dn_steps = 0u;
            ui_dirty = 1;
            printk("PONG: p2_ai=%d\n", p2_ai);
        } else if (k == 'd' || k == 'D') {
            demo_p1_auto = !demo_p1_auto;
            p1_up_steps = 0u;
            p1_dn_steps = 0u;
            ui_dirty = 1;
            printk("PONG: demo_p1_auto=%d\n", demo_p1_auto);
        } else if (k == 'r' || k == 'R') {
            rst_pulse = 1;
            p1_up_steps = 0u;
            p1_dn_steps = 0u;
            p2_up_steps = 0u;
            p2_dn_steps = 0u;
            ui_dirty = 1;
            printk("PONG: reset pulsed\n");
        } else if (k == ' ') {
            paused = !paused;
            ui_dirty = 1;
            printk("PONG: paused=%d\n", paused);
        }
    }
    return ui_dirty;
}

static uint8_t compute_tick_inputs(void) {
    uint8_t mask = 0u;

    if (rst_pulse) {
        mask |= PIN_RST;
        rst_pulse = 0;
    } else {
        if (demo_p1_auto) {
            if (cur_state.by < (uint8_t)(cur_state.p1_y + 1u)) {
                mask |= PIN_P1_UP;
            } else if (cur_state.by > (uint8_t)(cur_state.p1_y + 2u)) {
                mask |= PIN_P1_DN;
            }
        } else {
            if (p1_up_steps > 0u) {
                mask |= PIN_P1_UP;
                p1_up_steps--;
            } else if (p1_dn_steps > 0u) {
                mask |= PIN_P1_DN;
                p1_dn_steps--;
            }
        }

        if (!p2_ai) {
            if (p2_up_steps > 0u) {
                mask |= PIN_P2_UP;
                p2_up_steps--;
            } else if (p2_dn_steps > 0u) {
                mask |= PIN_P2_DN;
                p2_dn_steps--;
            }
        }
    }

    if (p2_ai) {
        mask |= PIN_AI_EN;
    }

    return mask;
}

static void feed_pong_tick(uint8_t inputs_mask) {
    last_inputs_mask = inputs_mask;
    uint32_t f1_len = build_frame1_nal(f1_prefix_buf, PONG_F1_PREFIX_LEN,
                                       inputs_mask, f1_nal_buf);
    int rc = h264_engine_feed(&eng, f1_nal_buf, f1_len, 0u);
    if (rc < 0) panic("pong f1 feed failed: %d\n", rc);
    rc = h264_engine_feed(&eng, tail_buf, PONG_TAIL_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("pong tail feed failed: %d\n", rc);
}

static void run_smoke(uint32_t n_ticks) {
    p2_ai = 1;
    demo_p1_auto = 0;
    for (uint32_t t = 0u; t < n_ticks; t++) {
        feed_pong_tick(PIN_AI_EN);
    }
    int rc = h264_engine_finish(&eng);
    if (rc < 0) panic("pong finish failed: %d\n", rc);
    if (eng.frames_out != 1u + n_ticks * PONG_LOOP_FRAMES)
        panic("unexpected pong frame count: %u\n", eng.frames_out);
    printk("DEMO_SMOKE_PASS: pong ticks=%u frames=%u\n", ticks_done, eng.frames_out);
    clean_reboot();
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("PONG_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("PONG_HDMI: 640x480 double-buffered arcade active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_buf      = kmalloc_notzero(PONG_INIT_LEN);
    f1_prefix_buf = kmalloc_notzero(PONG_F1_PREFIX_LEN);
    tail_buf      = kmalloc_notzero(PONG_TAIL_LEN);
    last_y_copy   = kmalloc_notzero(PONG_WIDTH * PONG_HEIGHT);

    if (vpu8_lz_decode(pong_init_lz, sizeof(pong_init_lz),
                       init_buf, PONG_INIT_LEN) != PONG_INIT_LEN ||
        vpu8_lz_decode(pong_f1_prefix_lz, sizeof(pong_f1_prefix_lz),
                       f1_prefix_buf, PONG_F1_PREFIX_LEN) != PONG_F1_PREFIX_LEN ||
        vpu8_lz_decode(pong_tail_lz, sizeof(pong_tail_lz),
                       tail_buf, PONG_TAIL_LEN) != PONG_TAIL_LEN) {
        panic("pong lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, PONG_WIDTH, PONG_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    /* Feed SPS + PPS + Frame 0 IDR */
    rc = h264_engine_feed(&eng, init_buf, PONG_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("pong init feed failed: %d\n", rc);

    if (SMOKE_TICKS > 0u) {
        run_smoke(SMOKE_TICKS);
    }

    printk("PONG_KEYS: P1:[W/S] P2:[I/K] [A]P2-AI [D]DEMO [R]RST [SPC]PAUSE\n");

    for (;;) {
        int ui_dirty = poll_uart_keys();

        if (paused) {
            if (ui_dirty && has_last_frame && fb.initialized) {
                render_dashboard(last_y_copy, PONG_WIDTH, PONG_WIDTH, PONG_HEIGHT, ticks_done);
            }
            delay_ms(10u);
            continue;
        }

        uint32_t t_tick = timer_get_usec();
        uint8_t inputs_mask = compute_tick_inputs();
        feed_pong_tick(inputs_mask);

        /* Pace to at least 45ms/tick (~22 ticks/sec max) while draining UART. */
        while ((uint32_t)(timer_get_usec() - t_tick) < PONG_MIN_TICK_US) {
            poll_uart_keys();
        }
    }
}
