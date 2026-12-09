#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "verilog_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

_Static_assert(VLOG_CNT_LOOP_FRAMES == 32u, "counter_7seg loop frames must be 32 (power of 2)");
_Static_assert(VLOG_SIM_LOOP_FRAMES == 16u, "simon_cipher loop frames must be 16 (power of 2)");

/* Dashboard palette (0x00RRGGBB) */
#define COL_BG          0x070B14u
#define COL_HEADER_BG   0x0F172Au
#define COL_CARD_BG     0x111827u
#define COL_CARD_INNER  0x0B1120u
#define COL_BORDER      0x334155u
#define COL_ACCENT      0x38BDF8u
#define COL_CYAN        0x22D3EEu
#define COL_AMBER       0xF59E0Bu
#define COL_AMBER_BG    0x78350Fu
#define COL_EMERALD     0x10B981u
#define COL_EMERALD_HI  0x34D399u
#define COL_EMERALD_LIT 0xA7F3D0u
#define COL_EMERALD_BG  0x064E3Bu
#define COL_PILL_BG     0x0E4A6Bu
#define COL_SEG_OFF     0x1E293Bu
#define COL_SEG_OFF_IN  0x131C2Eu
#define COL_TEXT        0xF1F5F9u
#define COL_TEXT_MID    0xCBD5E1u
#define COL_TEXT_DIM    0x94A3B8u

#define NUM_CIRCUITS    2u
#define SIM_LOG_CAP     8u

enum {
    CIRC_COUNTER = 0u,
    CIRC_SIMON   = 1u,
};

typedef struct {
    uint8_t round;
    uint8_t left;
    uint8_t right;
    uint8_t key;
} simon_entry_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_bufs[NUM_CIRCUITS];
static uint32_t init_lens[NUM_CIRCUITS];
static uint8_t *loop_bufs[NUM_CIRCUITS];
static uint32_t loop_lens[NUM_CIRCUITS];
static uint8_t *last_y_copy;

static uint32_t active_circ = CIRC_COUNTER;
static uint32_t circ_frame_base = 0u;
static uint32_t frames_fed = 0u;
static uint32_t ticks_done = 0u;

static int paused = 0;
static int has_last_frame = 0;

static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

/* Decoded Circuit 0 (counter_7seg.v) state */
static uint8_t cnt_val = 0u;
static uint8_t cnt_seg = 0u;

/* Decoded Circuit 1 (simon_cipher.v) state + rolling 8-entry log */
static uint8_t sim_left = 0u;
static uint8_t sim_right = 0u;
static uint8_t sim_key = 0u;
static uint8_t sim_round = 0u;
static simon_entry_t sim_log[SIM_LOG_CAP];
static uint32_t sim_log_count = 0u;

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

static void push_simon_log(uint8_t round, uint8_t left, uint8_t right, uint8_t key) {
    if (sim_log_count < SIM_LOG_CAP) {
        sim_log[sim_log_count++] = (simon_entry_t){round, left, right, key};
    } else {
        for (uint32_t i = 1u; i < SIM_LOG_CAP; i++) {
            sim_log[i - 1u] = sim_log[i];
        }
        sim_log[SIM_LOG_CAP - 1u] = (simon_entry_t){round, left, right, key};
    }
}

static void draw_hseg(uint32_t x, uint32_t y, uint32_t w, uint32_t h, int on) {
    if (on) {
        hdmi_fill_rect(&fb, x + 2u, y, w - 4u, h, COL_EMERALD_HI);
        hdmi_fill_rect(&fb, x, y + 2u, w, h - 4u, COL_EMERALD_HI);
        hdmi_fill_rect(&fb, x + 4u, y + 4u, w - 8u, h - 8u, COL_EMERALD_LIT);
    } else {
        hdmi_fill_rect(&fb, x + 2u, y, w - 4u, h, COL_SEG_OFF);
        hdmi_fill_rect(&fb, x, y + 2u, w, h - 4u, COL_SEG_OFF);
        hdmi_fill_rect(&fb, x + 4u, y + 4u, w - 8u, h - 8u, COL_SEG_OFF_IN);
    }
}

static void draw_vseg(uint32_t x, uint32_t y, uint32_t w, uint32_t h, int on) {
    if (on) {
        hdmi_fill_rect(&fb, x, y + 2u, w, h - 4u, COL_EMERALD_HI);
        hdmi_fill_rect(&fb, x + 2u, y, w - 4u, h, COL_EMERALD_HI);
        hdmi_fill_rect(&fb, x + 4u, y + 4u, w - 8u, h - 8u, COL_EMERALD_LIT);
    } else {
        hdmi_fill_rect(&fb, x, y + 2u, w, h - 4u, COL_SEG_OFF);
        hdmi_fill_rect(&fb, x + 2u, y, w - 4u, h, COL_SEG_OFF);
        hdmi_fill_rect(&fb, x + 4u, y + 4u, w - 8u, h - 8u, COL_SEG_OFF_IN);
    }
}

static void draw_bit_bar8(uint32_t x, uint32_t y, uint8_t val, uint32_t lit_col, uint32_t lit_bg) {
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t bit = 7u - i;
        int on = ((val >> bit) & 1u) != 0u;
        uint32_t bx = x + i * 34u;
        hdmi_fill_rect(&fb, bx, y, 30u, 18u, on ? lit_bg : COL_CARD_INNER);
        hdmi_draw_rect(&fb, bx, y, 30u, 18u, on ? lit_col : COL_SEG_OFF);
        hdmi_draw_char(&fb, bx + 11u, y + 5u, on ? '1' : '0',
                       on ? lit_col : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    }
}

static void draw_uint2(uint32_t x, uint32_t y, uint32_t val, uint32_t fg) {
    uint32_t tens = (val / 10u) % 10u;
    uint32_t ones = val % 10u;
    hdmi_draw_char(&fb, x, y, (char)('0' + tens), fg, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + 8u, y, (char)('0' + ones), fg, HDMI_BG_TRANSPARENT, 1u);
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Bar (y=0..30) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 30u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 30u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 8u, 11u, "VERILOG -> H.264 SILICON", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    const char *pill = (active_circ == CIRC_COUNTER) ? "[1] COUNTER_7SEG" : "[2] SIMON_CIPHER";
    hdmi_fill_rect(&fb, 210u, 7u, 142u, 16u, COL_PILL_BG);
    hdmi_draw_rect(&fb, 210u, 7u, 142u, 16u, COL_ACCENT);
    hdmi_draw_text(&fb, 217u, 11u, pill, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_fill_rect(&fb, 360u, 7u, 60u, 16u, COL_AMBER_BG);
        hdmi_draw_rect(&fb, 360u, 7u, 60u, 16u, COL_AMBER);
        hdmi_draw_text(&fb, 366u, 11u, "PAUSED", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_draw_text(&fb, 434u, 11u, "TICK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 476u, 11u, ticks_done, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 550u, 11u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 584u, 11u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Left Panel: Raw H.264 Frame + Circuit Info (x=6..330, y=36..442) ---- */
    hdmi_fill_rect(&fb, 6u, 36u, 324u, 406u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 6u, 36u, 324u, 406u, COL_BORDER);
    hdmi_draw_text(&fb, 12u, 42u, "RAW H.264 SILICON FRAME (320x240)",
                   COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_rect(&fb, 7u, 55u, 322u, 242u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 8u, 56u, 320u, 240u,
                         y, stride, w, h,
                         16u, 16u);
    }

    /* Circuit info card underneath raw frame (x=12..324, y=306..434) */
    hdmi_fill_rect(&fb, 12u, 306u, 312u, 128u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 12u, 306u, 312u, 128u, COL_BORDER);

    hdmi_draw_text(&fb, 20u, 314u, "SOURCE:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 84u, 314u,
                   (active_circ == CIRC_COUNTER) ? "counter_7seg.v" : "simon_cipher.v",
                   COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 20u, 332u, "GATES: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t gates = (active_circ == CIRC_COUNTER) ? VLOG_CNT_GATES : VLOG_SIM_GATES;
    uint32_t ng = hdmi_draw_uint(&fb, 84u, 332u, gates, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 84u + ng * 8u, 332u, " NOR/NOT GATES", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 20u, 350u, "CLOCK: ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t fpt = (active_circ == CIRC_COUNTER) ? VLOG_CNT_LOOP_FRAMES : VLOG_SIM_LOOP_FRAMES;
    uint32_t nf = hdmi_draw_uint(&fb, 84u, 350u, fpt, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 84u + nf * 8u, 350u, " H.264 B-FRAMES/TICK", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_hline(&fb, 20u, 368u, 296u, COL_BORDER);

    hdmi_fill_rect(&fb, 20u, 378u, 8u, 8u, COL_ACCENT);
    hdmi_draw_text(&fb, 34u, 378u, "STATE / OUTPUT REGISTERS (ROW 0)",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 20u, 396u, 8u, 8u, COL_EMERALD);
    hdmi_draw_text(&fb, 34u, 396u,
                   (active_circ == CIRC_COUNTER)
                       ? "SELF-RENDERED 7-SEG + LOGIC"
                       : "FEISTEL + KEY SCHEDULE LOGIC",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 20u, 416u, "YOSYS -> NOR/NOT -> H.264 B-SLICE",
                   COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 3. Right Panel (x=338..634, y=36..442) ---- */
    if (active_circ == CIRC_COUNTER) {
        /* Card 1: Big vector-drawn 7-segment display driven by decoded seg[6:0] */
        hdmi_fill_rect(&fb, 338u, 36u, 296u, 222u, COL_CARD_BG);
        hdmi_draw_rect(&fb, 338u, 36u, 296u, 222u, COL_ACCENT);
        hdmi_draw_text(&fb, 348u, 44u, "HARDWARE 7-SEGMENT (SEG[6:0])",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

        hdmi_fill_rect(&fb, 384u, 62u, 204u, 184u, COL_BG);
        hdmi_draw_rect(&fb, 384u, 62u, 204u, 184u, COL_BORDER);

        /* seg[0]=a(top), [1]=b(TR), [2]=c(BR), [3]=d(bot), [4]=e(BL), [5]=f(TL), [6]=g(mid) */
        draw_hseg(450u, 78u,  72u, 16u, (cnt_seg & (1u << 0)) != 0u); /* a */
        draw_vseg(522u, 94u,  16u, 52u, (cnt_seg & (1u << 1)) != 0u); /* b */
        draw_vseg(522u, 162u, 16u, 52u, (cnt_seg & (1u << 2)) != 0u); /* c */
        draw_hseg(450u, 214u, 72u, 16u, (cnt_seg & (1u << 3)) != 0u); /* d */
        draw_vseg(434u, 162u, 16u, 52u, (cnt_seg & (1u << 4)) != 0u); /* e */
        draw_vseg(434u, 94u,  16u, 52u, (cnt_seg & (1u << 5)) != 0u); /* f */
        draw_hseg(450u, 146u, 72u, 16u, (cnt_seg & (1u << 6)) != 0u); /* g */

        /* Card 2: BCD Count + count[3:0] LEDs + seg[6:0] bit indicators */
        hdmi_fill_rect(&fb, 338u, 266u, 296u, 176u, COL_CARD_BG);
        hdmi_draw_rect(&fb, 338u, 266u, 296u, 176u, COL_BORDER);

        hdmi_draw_text(&fb, 350u, 282u, "BCD COUNT:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_uint(&fb, 444u, 274u, (uint32_t)cnt_val, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 3u);
        hdmi_draw_text(&fb, 488u, 282u, "(0..9)", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        hdmi_draw_hline(&fb, 348u, 308u, 276u, COL_BORDER);

        /* Binary bit LEDs count[3:0] */
        hdmi_draw_text(&fb, 350u, 317u, "COUNT[3:0] BINARY LEDS:",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t bit = 3u - i;
            int on = ((cnt_val >> bit) & 1u) != 0u;
            uint32_t bx = 354u + i * 68u;
            hdmi_fill_rect(&fb, bx, 333u, 56u, 24u, on ? COL_PILL_BG : COL_CARD_INNER);
            hdmi_draw_rect(&fb, bx, 333u, 56u, 24u, on ? COL_CYAN : COL_SEG_OFF);
            hdmi_draw_char(&fb, bx + 8u, 341u, 'b', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, bx + 16u, 341u, (char)('0' + bit),
                           COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, bx + 24u, 341u, ':', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, bx + 36u, 341u, on ? '1' : '0',
                           on ? COL_CYAN : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        }

        /* seg[6:0] bit indicators (a b c d e f g) */
        hdmi_draw_text(&fb, 350u, 373u, "SEG[6:0] LINES (A..G):",
                       COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        for (uint32_t i = 0u; i < 7u; i++) {
            int on = ((cnt_seg >> i) & 1u) != 0u;
            uint32_t sx = 350u + i * 40u;
            hdmi_fill_rect(&fb, sx, 391u, 34u, 38u, on ? COL_EMERALD_BG : COL_CARD_INNER);
            hdmi_draw_rect(&fb, sx, 391u, 34u, 38u, on ? COL_EMERALD_HI : COL_SEG_OFF);
            hdmi_draw_char(&fb, sx + 13u, 397u, (char)('a' + i),
                           on ? COL_TEXT : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, sx + 13u, 414u, on ? '1' : '0',
                           on ? COL_EMERALD_HI : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        }
    } else {
        /* Circuit 1: simon_cipher.v — Live Feistel Cipher Panel */
        hdmi_fill_rect(&fb, 338u, 36u, 296u, 196u, COL_CARD_BG);
        hdmi_draw_rect(&fb, 338u, 36u, 296u, 196u, COL_ACCENT);
        hdmi_draw_text(&fb, 348u, 44u, "SIMON 16-BIT FEISTEL CIPHER",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

        hdmi_draw_text(&fb, 350u, 70u, "ROUND:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        uint32_t nr = hdmi_draw_uint(&fb, 404u, 62u, (uint32_t)sim_round,
                                     COL_AMBER, HDMI_BG_TRANSPARENT, 2u);
        hdmi_draw_text(&fb, 404u + nr * 16u + 4u, 70u, "/15",
                       COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        hdmi_draw_text(&fb, 488u, 70u, "KEY:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_text(&fb, 524u, 62u, "0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 2u);
        hdmi_draw_hex8(&fb, 556u, 62u, sim_key, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 2u);

        /* LEFT register + 8-bit LED bar */
        hdmi_draw_text(&fb, 350u, 96u, "LEFT:  0x", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 2u);
        hdmi_draw_hex8(&fb, 494u, 96u, sim_left, COL_CYAN, HDMI_BG_TRANSPARENT, 2u);
        draw_bit_bar8(350u, 118u, sim_left, COL_CYAN, COL_PILL_BG);

        /* RIGHT register + 8-bit LED bar */
        hdmi_draw_text(&fb, 350u, 150u, "RIGHT: 0x", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 2u);
        hdmi_draw_hex8(&fb, 494u, 150u, sim_right, COL_AMBER, HDMI_BG_TRANSPARENT, 2u);
        draw_bit_bar8(350u, 172u, sim_right, COL_AMBER, COL_AMBER_BG);

        hdmi_draw_text(&fb, 350u, 206u, "f(L)=(ROL1&ROL2)^ROL3 L'=R^f^K",
                       COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        /* Rolling 8-entry log of recent (round, L, R, KEY) hex states */
        hdmi_fill_rect(&fb, 338u, 240u, 296u, 202u, COL_CARD_BG);
        hdmi_draw_rect(&fb, 338u, 240u, 296u, 202u, COL_BORDER);
        hdmi_draw_text(&fb, 348u, 248u, "FEISTEL STATE LOG (LAST 8)",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

        hdmi_draw_text(&fb, 350u, 266u, "RND   LEFT   RIGHT  KEY    BLK",
                       COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_hline(&fb, 346u, 278u, 280u, COL_BORDER);

        for (uint32_t i = 0u; i < sim_log_count; i++) {
            uint32_t ry = 285u + i * 19u;
            int newest = (i + 1u == sim_log_count);
            if (newest) {
                hdmi_fill_rect(&fb, 346u, ry - 2u, 280u, 14u, COL_PILL_BG);
            }
            const simon_entry_t *e = &sim_log[i];
            uint32_t col_r = newest ? COL_AMBER : COL_TEXT_DIM;
            uint32_t col_l = newest ? COL_CYAN : COL_TEXT_MID;
            uint32_t col_k = newest ? COL_EMERALD_HI : COL_TEXT_DIM;

            hdmi_draw_char(&fb, 350u, ry, 'R', col_r, HDMI_BG_TRANSPARENT, 1u);
            draw_uint2(358u, ry, (uint32_t)e->round, col_r);

            hdmi_draw_text(&fb, 396u, ry, "0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_hex8(&fb, 412u, ry, e->left, col_l, HDMI_BG_TRANSPARENT, 1u);

            hdmi_draw_text(&fb, 452u, ry, "0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_hex8(&fb, 468u, ry, e->right, newest ? COL_AMBER : COL_TEXT_MID,
                           HDMI_BG_TRANSPARENT, 1u);

            hdmi_draw_text(&fb, 508u, ry, "0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_hex8(&fb, 524u, ry, e->key, col_k, HDMI_BG_TRANSPARENT, 1u);

            hdmi_draw_hex8(&fb, 566u, ry, e->left, col_l, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_hex8(&fb, 582u, ry, e->right, newest ? COL_AMBER : COL_TEXT_MID,
                           HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* ---- 4. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 14u, 460u,
                   "[1]COUNTER_7SEG  [2]SIMON_CIPHER  [SPC]PAUSE  [S]STEP  [R]RESET",
                   COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < VLOG_WIDTH) ? w : VLOG_WIDTH;
    uint32_t ch = (h < VLOG_HEIGHT) ? h : VLOG_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y_copy + (size_t)row * VLOG_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_frame = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    if (frame_idx < circ_frame_base) return;
    uint32_t rel = frame_idx - circ_frame_base;
    uint32_t shift = (active_circ == CIRC_COUNTER) ? 5u : 4u;
    uint32_t mask = (1u << shift) - 1u;
    uint32_t tick = rel >> shift;
    uint32_t sub  = rel & mask;

    /* Update FPS over 0.5s rolling window using hdmi_udiv32. */
    uint32_t now = timer_get_usec();
    uint32_t dt_us = now - fps_last_us;
    if (dt_us >= 500000u) {
        uint32_t dt_ms = dt_us / 1000u;
        uint32_t df = frame_idx - fps_last_frame;
        if (dt_ms > 0u) {
            if (df > 4000000u) df = 4000000u;
            current_fps = hdmi_udiv32(df * 1000u, dt_ms);
        }
        fps_last_us = now;
        fps_last_frame = frame_idx;
    }

    if (sub != 0u) return;
    ticks_done = tick;

    if (active_circ == CIRC_COUNTER) {
        cnt_val = (uint8_t)sample_nbits(y, stride, w, h, vlog_cnt_count_xy, 4u);
        cnt_seg = (uint8_t)sample_nbits(y, stride, w, h, vlog_cnt_seg_xy, 7u);
    } else {
        sim_left  = (uint8_t)sample_nbits(y, stride, w, h, vlog_sim_left_xy, 8u);
        sim_right = (uint8_t)sample_nbits(y, stride, w, h, vlog_sim_right_xy, 8u);
        sim_key   = (uint8_t)sample_nbits(y, stride, w, h, vlog_sim_key_xy, 8u);
        sim_round = (uint8_t)sample_nbits(y, stride, w, h, vlog_sim_round_xy, 4u);
        push_simon_log(sim_round, sim_left, sim_right, sim_key);
    }

    if (SMOKE_TICKS == 0u) {
        save_y_snapshot(y, stride, w, h);
    }
    if (fb.initialized) {
        render_dashboard(y, stride, w, h);
    }

    if (tick == 0u || tick == 1u || (tick % 10u) == 0u || SMOKE_TICKS > 0u) {
        uint32_t ms = (now - t_boot) / 1000u;
        if (active_circ == CIRC_COUNTER) {
            printk("VLOG_CNT: tick=%u count=%u seg=0x%x fps=%u elapsed_ms=%u\n",
                   tick, (uint32_t)cnt_val, (uint32_t)cnt_seg, current_fps, ms);
        } else {
            printk("VLOG_SIM: tick=%u round=%u L=0x%x R=0x%x K=0x%x fps=%u elapsed_ms=%u\n",
                   tick, (uint32_t)sim_round, (uint32_t)sim_left,
                   (uint32_t)sim_right, (uint32_t)sim_key, current_fps, ms);
        }
    }
}

static void pump_until_frames(uint32_t target_frames, uint32_t timeout_us) {
    uint32_t t0 = timer_get_usec();
    while (eng.frames_out < target_frames &&
           (uint32_t)(timer_get_usec() - t0) < timeout_us) {
        if (mmal_poll(&eng.mmal) < 0) break;
        if (eng.format_dirty) {
            if (h264_engine_feed(&eng, NULL, 0u, 0u) < 0) break;
            continue;
        }
        if (eng.draining || !eng.out_port.port.is_enabled) break;
        for (unsigned i = 0u; i < H264_OUT_BUFS; i++) {
            if (!eng.out_busy[i] && eng.out_bufs[i].callback) {
                eng.out_bufs[i].length = 0u;
                eng.out_bufs[i].offset = 0u;
                eng.out_bufs[i].flags = 0u;
                eng.out_busy[i] = 1;
                int rc = mmal_port_send_buffer(&eng.mmal, &eng.out_port, &eng.out_bufs[i]);
                if (rc != 0) {
                    eng.out_busy[i] = 0;
                    break;
                }
            }
        }
    }
}

static void start_circuit(uint32_t circ) {
    if (circ >= NUM_CIRCUITS) circ = CIRC_COUNTER;
    pump_until_frames(frames_fed, 300000u);

    active_circ = circ;
    circ_frame_base = frames_fed;
    ticks_done = 0u;
    sim_log_count = 0u;
    paused = 0;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    int rc = h264_engine_feed(&eng, init_bufs[circ], init_lens[circ],
                              MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("verilog init feed failed: %d\n", rc);
    frames_fed += 1u;
    pump_until_frames(frames_fed, 500000u);
    printk("VERILOG: started circuit %u (%s, base_frame=%u)\n",
           circ, (circ == CIRC_COUNTER) ? "counter_7seg.v" : "simon_cipher.v",
           circ_frame_base);
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("VERILOG_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("VERILOG_HDMI: 640x480 Verilog->H.264 dashboard active (pitch=%u)\n",
               fb.pitch_bytes);
    }

    init_lens[CIRC_COUNTER] = VLOG_CNT_INIT_LEN;
    loop_lens[CIRC_COUNTER] = VLOG_CNT_LOOP_LEN;
    init_lens[CIRC_SIMON]   = VLOG_SIM_INIT_LEN;
    loop_lens[CIRC_SIMON]   = VLOG_SIM_LOOP_LEN;

    init_bufs[CIRC_COUNTER] = kmalloc_notzero(VLOG_CNT_INIT_LEN);
    loop_bufs[CIRC_COUNTER] = kmalloc_notzero(VLOG_CNT_LOOP_LEN);
    init_bufs[CIRC_SIMON]   = kmalloc_notzero(VLOG_SIM_INIT_LEN);
    loop_bufs[CIRC_SIMON]   = kmalloc_notzero(VLOG_SIM_LOOP_LEN);
    last_y_copy             = kmalloc_notzero(VLOG_WIDTH * VLOG_HEIGHT);

    if (vpu8_lz_decode(vlog_cnt_init_lz, sizeof(vlog_cnt_init_lz),
                       init_bufs[CIRC_COUNTER], VLOG_CNT_INIT_LEN) != VLOG_CNT_INIT_LEN ||
        vpu8_lz_decode(vlog_cnt_loop_lz, sizeof(vlog_cnt_loop_lz),
                       loop_bufs[CIRC_COUNTER], VLOG_CNT_LOOP_LEN) != VLOG_CNT_LOOP_LEN ||
        vpu8_lz_decode(vlog_sim_init_lz, sizeof(vlog_sim_init_lz),
                       init_bufs[CIRC_SIMON], VLOG_SIM_INIT_LEN) != VLOG_SIM_INIT_LEN ||
        vpu8_lz_decode(vlog_sim_loop_lz, sizeof(vlog_sim_loop_lz),
                       loop_bufs[CIRC_SIMON], VLOG_SIM_LOOP_LEN) != VLOG_SIM_LOOP_LEN) {
        panic("verilog lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, VLOG_WIDTH, VLOG_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    if (SMOKE_TICKS > 0u) {
        active_circ = CIRC_COUNTER;
        circ_frame_base = 0u;
        rc = h264_engine_run_loop(&eng,
                                  init_bufs[CIRC_COUNTER], VLOG_CNT_INIT_LEN,
                                  loop_bufs[CIRC_COUNTER], VLOG_CNT_LOOP_LEN,
                                  SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * VLOG_CNT_LOOP_FRAMES)
            panic("unexpected verilog frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: verilog ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    printk("VERILOG_KEYS: [1]COUNTER_7SEG [2]SIMON_CIPHER [SPC]PAUSE [S]STEP [R]RESET\n");
    start_circuit(CIRC_COUNTER);

    uint32_t next_tick_us = timer_get_usec() + 250000u;
    int step_once = 0;

    for (;;) {
        int ui_dirty = 0;
        while (uart_has_data()) {
            uint8_t k = uart_get8();
            if (k == '1') {
                start_circuit(CIRC_COUNTER);
                step_once = 0;
                next_tick_us = timer_get_usec() + 250000u;
            } else if (k == '2') {
                start_circuit(CIRC_SIMON);
                step_once = 0;
                next_tick_us = timer_get_usec() + 150000u;
            } else if (k == 'r' || k == 'R') {
                start_circuit(active_circ);
                step_once = 0;
                uint32_t pace_us = (active_circ == CIRC_COUNTER) ? 250000u : 150000u;
                next_tick_us = timer_get_usec() + pace_us;
            } else if (k == ' ') {
                paused = !paused;
                step_once = 0;
                ui_dirty = 1;
                if (!paused) {
                    fps_last_us = timer_get_usec();
                    fps_last_frame = eng.frames_out;
                    next_tick_us = fps_last_us;
                }
                printk("VERILOG: paused=%d\n", paused);
            } else if (k == 's' || k == 'S') {
                if (paused) {
                    step_once = 1;
                }
            }
        }

        if (ui_dirty && has_last_frame && fb.initialized) {
            render_dashboard(last_y_copy, VLOG_WIDTH, VLOG_WIDTH, VLOG_HEIGHT);
        }

        if (paused && !step_once) {
            if (eng.frames_out < frames_fed) {
                pump_until_frames(frames_fed, 10000u);
            } else {
                delay_ms(10u);
            }
            continue;
        }

        if (!paused) {
            uint32_t now = timer_get_usec();
            if ((int32_t)(now - next_tick_us) < 0) {
                if (eng.frames_out < frames_fed) {
                    pump_until_frames(frames_fed, 10000u);
                } else {
                    delay_ms(10u);
                }
                continue;
            }
        }

        step_once = 0;
        uint32_t t_start = timer_get_usec();
        uint32_t loop_frames = (active_circ == CIRC_COUNTER)
                                   ? VLOG_CNT_LOOP_FRAMES
                                   : VLOG_SIM_LOOP_FRAMES;
        rc = h264_engine_feed(&eng, loop_bufs[active_circ], loop_lens[active_circ],
                              MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("verilog loop feed failed: %d\n", rc);
        frames_fed += loop_frames;
        pump_until_frames(frames_fed, 500000u);

        uint32_t pace_us = (active_circ == CIRC_COUNTER) ? 250000u : 150000u;
        next_tick_us = t_start + pace_us;
    }
}
