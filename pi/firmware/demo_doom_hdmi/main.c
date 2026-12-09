#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "doom_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

_Static_assert(DOOM_LOOP_FRAMES == 32u, "DOOM_LOOP_FRAMES must be 32");
_Static_assert(DOOM_RAY_STEPS == 16u, "DOOM_RAY_STEPS must be 16");
_Static_assert(DOOM_NUM_COLS == 24u, "DOOM_NUM_COLS must be 24");

/* Input pin bitmask indices matching doom_in_map[6][2] */
#define PIN_FWD   (1u << 0)
#define PIN_BACK  (1u << 1)
#define PIN_LEFT  (1u << 2)
#define PIN_RIGHT (1u << 3)
#define PIN_FIRE  (1u << 4)
#define PIN_RST   (1u << 5)

/* Frame 1 RBSP / Annex-B EBSP buffer bounds */
#define F1_RBSP_MAX (DOOM_F1_PREFIX_LEN + DOOM_NUM_IN_MBS * 386u + 16u)
#define F1_NAL_MAX  (2u * F1_RBSP_MAX + 16u)

/* Retro DOOM + Silicon Dashboard palette (0x00RRGGBB) */
#define COL_BG          0x070B14u
#define COL_HEADER_BG   0x0F172Au
#define COL_CARD_BG     0x111827u
#define COL_CARD_INNER  0x0B1120u
#define COL_BORDER      0x334155u
#define COL_CRIMSON     0xEF4444u
#define COL_CRIMSON_DK  0x7F1D1Du
#define COL_CRIMSON_HI  0xF87171u
#define COL_AMBER       0xF59E0Bu
#define COL_AMBER_BG    0x78350Fu
#define COL_AMBER_HI    0xFDE68Au
#define COL_CYAN        0x38BDF8u
#define COL_CYAN_HI     0xBAE6FDu
#define COL_CYAN_DK     0x0E7490u
#define COL_EMERALD     0x10B981u
#define COL_EMERALD_HI  0x34D399u
#define COL_EMERALD_BG  0x065F46u
#define COL_XRAY_BG     0x1E1B4Bu
#define COL_YELLOW      0xFACC15u
#define COL_WHITE       0xFFFFFFu
#define COL_TEXT        0xF1F5F9u
#define COL_TEXT_MID    0xCBD5E1u
#define COL_TEXT_DIM    0x94A3B8u
#define COL_TEXT_MUTED  0x64748Bu

/* 3D Viewport geometry: exact 24 columns x 18 px = 432 x 288 */
#define VIEW_X      8u
#define VIEW_Y      32u
#define VIEW_W      432u
#define VIEW_H      288u
#define VIEW_MID_Y  176u
#define COL_W       18u

/* 2D Minimap geometry: 8x8 tiles x 22 px = 176 x 176 */
#define MAP_X       452u
#define MAP_Y       46u
#define MAP_TILE    22u
#define MAP_W       (8u * MAP_TILE)
#define MAP_H       (8u * MAP_TILE)

/* Inverse-distance perspective wall heights (index = out_dist 0..15) */
static const uint16_t wall_h_lut[16] = {
    280u, 272u, 244u, 212u, 184u, 158u, 136u, 118u,
    102u,  88u,  76u,  66u,  56u,  48u,  40u,   0u
};

/* Ceiling & floor atmospheric bands (6 bands x 24 px = 144 px each) */
static const uint32_t ceil_grad[6] = {
    0x070B14u, 0x0A0F1Au, 0x0D1320u, 0x101726u, 0x131A2Bu, 0x161E31u
};
static const uint32_t floor_grad[6] = {
    0x161210u, 0x1B1613u, 0x201A16u, 0x251E19u, 0x2A221Cu, 0x302620u
};

/* Auto-tour ring waypoints in Q3.4: (6.5,1.5) -> (6.5,5.5) -> (1.5,5.5) -> (1.5,1.5) */
static const uint8_t tour_waypoints[4][2] = {
    { 104u, 24u },
    { 104u, 88u },
    {  24u, 88u },
    {  24u, 24u },
};

typedef struct {
    uint8_t px;
    uint8_t py;
    uint8_t ang;
    uint8_t step;
    uint8_t fire_anim;
    uint8_t out_px;
    uint8_t out_py;
    uint8_t out_ang;
    uint8_t out_dist[DOOM_NUM_COLS];
    uint8_t out_mat[DOOM_NUM_COLS];
    uint8_t out_shade[DOOM_NUM_COLS];
    uint8_t rx[DOOM_NUM_COLS];
    uint8_t ry[DOOM_NUM_COLS];
} doom_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_buf;
static uint8_t *f1_prefix_buf;
static uint8_t *tail_buf;
static uint8_t *f1_nal_buf;

static uint8_t f1_rbsp_scratch[F1_RBSP_MAX];

static doom_state_t cur_state;
static uint8_t hit_rx[DOOM_NUM_COLS];
static uint8_t hit_ry[DOOM_NUM_COLS];
static uint8_t hit_seen[DOOM_NUM_COLS];

static uint32_t ticks_done = 0u;
static uint32_t ticks_fed = 0u;
static uint32_t frames_3d = 0u;
static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static uint8_t prev_out_px = 24u;
static uint8_t prev_out_py = 24u;
static uint8_t walk_bob_phase = 0u;

/* Interactive / auto-tour control state (mutated only in main loop) */
static int auto_tour = 1;
static int xray_mode = 0;
static uint8_t pend_fwd = 0u;
static uint8_t pend_back = 0u;
static uint8_t pend_left = 0u;
static uint8_t pend_right = 0u;
static uint8_t pend_fire = 0u;
static uint8_t pend_rst = 0u;
static uint8_t last_step0_mask = 0u;

/* Auto-tour state */
static uint8_t tour_wp = 0u;
static uint8_t tour_fire_cd = 0u;
static uint8_t tour_prev_px = 24u;
static uint8_t tour_prev_py = 24u;
static uint8_t tour_stall_cnt = 0u;

/* Build Annex-B Frame 1 NAL unit with live 6-bit controller state injected into
 * the trailing I_PCM macroblocks (RBSP -> EBSP emulation prevention). */
static uint32_t build_frame1_nal(const uint8_t *f1_prefix, uint32_t prefix_len,
                                 uint8_t inputs_mask, uint8_t *out_nal) {
    memcpy(f1_rbsp_scratch, f1_prefix, prefix_len);
    uint32_t pos = prefix_len;

    for (uint32_t m = 0u; m < DOOM_NUM_IN_MBS; m++) {
        if (m > 0u) {
            f1_rbsp_scratch[pos++] = DOOM_INTER_MB_0;
            f1_rbsp_scratch[pos++] = DOOM_INTER_MB_1;
        }

        uint8_t qval[4] = { 0x00u, 0x00u, 0x00u, 0x00u };
        for (uint32_t p = 0u; p < 6u; p++) {
            if (doom_in_map[p][0] == m && ((inputs_mask >> p) & 1u)) {
                uint8_t q = doom_in_map[p][1];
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
    out_nal[out_len++] = DOOM_F1_NAL_HDR;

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

static void decode_doom_state(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                              doom_state_t *st) {
    st->px        = (uint8_t)sample_nbits(y, stride, w, h, doom_px_xy, 7u);
    st->py        = (uint8_t)sample_nbits(y, stride, w, h, doom_py_xy, 7u);
    st->ang       = (uint8_t)sample_nbits(y, stride, w, h, doom_ang_xy, 6u);
    st->step      = (uint8_t)sample_nbits(y, stride, w, h, doom_step_xy, 4u);
    st->fire_anim = (uint8_t)sample_nbits(y, stride, w, h, doom_fire_xy, 2u);
    st->out_px    = (uint8_t)sample_nbits(y, stride, w, h, doom_out_px_xy, 7u);
    st->out_py    = (uint8_t)sample_nbits(y, stride, w, h, doom_out_py_xy, 7u);
    st->out_ang   = (uint8_t)sample_nbits(y, stride, w, h, doom_out_ang_xy, 6u);

    for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
        st->out_dist[c] = (uint8_t)sample_nbits(y, stride, w, h, doom_out_dist_xy[c], 4u);
        st->out_mat[c]  = (uint8_t)sample_nbits(y, stride, w, h, doom_out_mat_xy[c], 2u);
        uint32_t sx = doom_out_shade_xy[c][0];
        uint32_t sy = doom_out_shade_xy[c][1];
        st->out_shade[c] = (sx < w && sy < h && y[(size_t)sy * stride + sx] >= 64u) ? 1u : 0u;
        st->rx[c] = (uint8_t)sample_nbits(y, stride, w, h, doom_rx_xy[c], 7u);
        st->ry[c] = (uint8_t)sample_nbits(y, stride, w, h, doom_ry_xy[c], 7u);
    }
}

/* Pure-integer directional lighting + distance fog (zero division) */
static uint32_t shade_rgb(uint32_t base_rgb, uint32_t dist, uint32_t dark_side) {
    uint32_t d = (dist > 14u) ? 14u : dist;
    uint32_t gain = 256u - d * 12u;
    if (dark_side) {
        gain = (gain * 176u) >> 8;
    }
    uint32_t r = (((base_rgb >> 16) & 0xFFu) * gain) >> 8;
    uint32_t g = (((base_rgb >> 8)  & 0xFFu) * gain) >> 8;
    uint32_t b = ((base_rgb & 0xFFu) * gain) >> 8;
    return (r << 16) | (g << 8) | b;
}

static volatile uint32_t *fb_back_ptr(void) {
    uint32_t back = 1u - (fb.front & 1u);
    return (volatile uint32_t *)((uintptr_t)fb.cpu_base +
                                 (uintptr_t)back * fb.height * fb.pitch_bytes);
}

/* Integer Bresenham line clipped to [min_x..max_x, min_y..max_y] */
static void draw_line_clipped(int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                              int32_t min_x, int32_t min_y, int32_t max_x, int32_t max_y,
                              uint32_t color) {
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;

    int32_t dx = (x1 >= x0) ? (x1 - x0) : (x0 - x1);
    int32_t sx = (x0 < x1) ? 1 : -1;
    int32_t dy = (y1 >= y0) ? (y0 - y1) : (y1 - y0); /* negative |dy| */
    int32_t sy = (y0 < y1) ? 1 : -1;
    int32_t err = dx + dy;

    for (;;) {
        if (x0 >= min_x && x0 <= max_x && y0 >= min_y && y0 <= max_y) {
            base[(size_t)(uint32_t)y0 * pw + (uint32_t)x0] = color;
        }
        if (x0 == x1 && y0 == y1) break;
        int32_t e2 = err << 1;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

static void draw_pill(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                      const char *label, uint32_t bg, uint32_t brd, uint32_t fg) {
    hdmi_fill_rect(&fb, x, y, w, h, bg);
    hdmi_draw_rect(&fb, x, y, w, h, brd);

    uint32_t len = 0u;
    while (label[len] != '\0') len++;
    uint32_t tw = len * HDMI_FONT_W;
    uint32_t tx = (w > tw) ? (x + ((w - tw) >> 1)) : x;
    uint32_t ty = (h > HDMI_FONT_H) ? (y + ((h - HDMI_FONT_H) >> 1)) : y;
    hdmi_draw_text(&fb, tx, ty, label, fg, HDMI_BG_TRANSPARENT, 1u);
}

static void draw_q34_coord(uint32_t x, uint32_t y, uint8_t q34, uint32_t col) {
    uint32_t whole = (uint32_t)(q34 >> 4);
    uint32_t tenth = (((uint32_t)(q34 & 0x0Fu)) * 10u) >> 4;
    if (tenth > 9u) tenth = 9u;
    hdmi_draw_char(&fb, x,       y, (char)('0' + whole), col, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + 8u,  y, '.',                 COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + 16u, y, (char)('0' + tenth), col, HDMI_BG_TRANSPARENT, 1u);
}

/* Clip a filled rectangle cleanly inside the 3D viewport (VIEW_X..VIEW_X+VIEW_W-1, VIEW_Y..VIEW_Y+VIEW_H-1) */
static void fill_view_rect(int32_t x, int32_t y, int32_t w, int32_t h, uint32_t color) {
    int32_t x0 = x;
    int32_t y0 = y;
    int32_t x1 = x + w;
    int32_t y1 = y + h;
    if (x0 < (int32_t)VIEW_X) x0 = (int32_t)VIEW_X;
    if (y0 < (int32_t)VIEW_Y) y0 = (int32_t)VIEW_Y;
    if (x1 > (int32_t)(VIEW_X + VIEW_W)) x1 = (int32_t)(VIEW_X + VIEW_W);
    if (y1 > (int32_t)(VIEW_Y + VIEW_H)) y1 = (int32_t)(VIEW_Y + VIEW_H);
    if (x1 <= x0 || y1 <= y0) return;
    hdmi_fill_rect(&fb, (uint32_t)x0, (uint32_t)y0,
                   (uint32_t)(x1 - x0), (uint32_t)(y1 - y0), color);
}

static void draw_plasma_blaster(uint8_t fire_anim) {
    static const int8_t bob_lut[4] = { 0, 3, 0, -3 };
    int32_t bob = (int32_t)bob_lut[walk_bob_phase & 3u];
    int32_t recoil = (fire_anim > 0u) ? (int32_t)(fire_anim * 2u) : 0;
    int32_t by = 268 + bob + recoil;

    /* Dramatic muzzle flash starburst driven directly by H.264 fire_anim register */
    if (fire_anim > 0u) {
        int32_t fx = 224;
        int32_t fy = by - 6;
        int32_t rad = (fire_anim == 3u) ? 26 : ((fire_anim == 2u) ? 18 : 11);

        /* Outer amber burst rays */
        fill_view_rect(fx - rad,      fy - 3,      rad * 2, 6,       COL_AMBER);
        fill_view_rect(fx - 4,        fy - rad,    8,       rad * 2, COL_AMBER);
        fill_view_rect(fx - (rad>>1), fy - (rad>>1), rad,   rad,     COL_AMBER);

        /* Diagonal amber spikes */
        int32_t d = (rad * 3) >> 2;
        fill_view_rect(fx - d, fy - d, 7, 7, COL_AMBER_HI);
        fill_view_rect(fx + d - 7, fy - d, 7, 7, COL_AMBER_HI);
        fill_view_rect(fx - d, fy + d - 7, 7, 7, COL_AMBER_HI);
        fill_view_rect(fx + d - 7, fy + d - 7, 7, 7, COL_AMBER_HI);

        /* Mid cyan plasma halo */
        int32_t cr = (rad * 171) >> 8;
        fill_view_rect(fx - cr,     fy - 4,     cr * 2, 8,      COL_CYAN);
        fill_view_rect(fx - 5,      fy - cr,    10,     cr * 2, COL_CYAN);
        fill_view_rect(fx - (cr>>1), fy - (cr>>1), cr,  cr,     COL_CYAN_HI);

        /* Blazing white hot core */
        int32_t wr = (rad >> 2) + 3;
        fill_view_rect(fx - wr, fy - wr, wr * 2, wr * 2, COL_WHITE);
    }

    uint32_t coil_col = (fire_anim > 0u) ? COL_WHITE : COL_CYAN;
    uint32_t coil_glow = (fire_anim > 0u) ? COL_CYAN_HI : COL_CYAN_DK;

    /* Barrel muzzle & dark bore */
    fill_view_rect(215, by,      18, 12, 0x334155u);
    fill_view_rect(217, by + 1,  14, 10, 0x475569u);
    fill_view_rect(220, by + 2,   8,  6, 0x090D16u);
    fill_view_rect(222, by + 3,   4,  3, coil_col);

    /* Main twin-rail plasma body */
    fill_view_rect(206, by + 11, 36, 26, 0x334155u);
    fill_view_rect(208, by + 13, 32, 22, 0x475569u);
    fill_view_rect(218, by + 13, 12, 20, 0x64748Bu); /* center top ridge */
    fill_view_rect(221, by + 15,  6, 14, 0x1E293Bu); /* center channel */

    /* Glowing cyan plasma coils (left & right rails) */
    fill_view_rect(209, by + 15,  7, 16, coil_glow);
    fill_view_rect(210, by + 16,  5,  3, coil_col);
    fill_view_rect(210, by + 21,  5,  3, coil_col);
    fill_view_rect(210, by + 26,  5,  3, coil_col);

    fill_view_rect(232, by + 15,  7, 16, coil_glow);
    fill_view_rect(233, by + 16,  5,  3, coil_col);
    fill_view_rect(233, by + 21,  5,  3, coil_col);
    fill_view_rect(233, by + 26,  5,  3, coil_col);

    /* Lower heavy housing & grip */
    fill_view_rect(196, by + 33, 56, 24, 0x1E293Bu);
    fill_view_rect(200, by + 35, 48,  4, 0x334155u);
    fill_view_rect(214, by + 40, 20, 14, 0x0F172Au);
    fill_view_rect(218, by + 43, 12,  4, (fire_anim > 0u) ? COL_AMBER : COL_EMERALD);
}

static void render_3d_viewport(void) {
    /* Outer viewport border */
    hdmi_draw_rect(&fb, VIEW_X - 1u, VIEW_Y - 1u, VIEW_W + 2u, VIEW_H + 2u, COL_BORDER);

    /* Ceiling gradient (y=32..175, 6 bands x 24px) */
    for (uint32_t b = 0u; b < 6u; b++) {
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y + b * 24u, VIEW_W, 24u, ceil_grad[b]);
    }
    /* Floor gradient (y=176..319, 6 bands x 24px) */
    for (uint32_t b = 0u; b < 6u; b++) {
        hdmi_fill_rect(&fb, VIEW_X, VIEW_MID_Y + b * 24u, VIEW_W, 24u, floor_grad[b]);
    }

    /* 24 perspective 3D wall columns */
    for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
        uint32_t mat   = cur_state.out_mat[c];
        uint32_t dist  = cur_state.out_dist[c];
        uint32_t shade = cur_state.out_shade[c];
        if (mat == 0u || dist >= 15u) continue;

        uint32_t h = wall_h_lut[dist];
        if (h == 0u) continue;

        uint32_t half_h = h >> 1;
        uint32_t top_y = (VIEW_MID_Y > VIEW_Y + half_h) ? (VIEW_MID_Y - half_h) : VIEW_Y;
        uint32_t bot_y = top_y + h;
        if (bot_y > VIEW_Y + VIEW_H) bot_y = VIEW_Y + VIEW_H;
        uint32_t draw_h = bot_y - top_y;
        uint32_t cx = VIEW_X + c * COL_W;

        if (mat == 1u) {
            /* Material 1: Crimson DOOM Brick */
            uint32_t wall_col   = shade_rgb(0xDC2626u, dist, shade);
            uint32_t mortar_col = shade_rgb(0x6B1212u, dist, shade);
            uint32_t trim_col   = shade_rgb(0x450A0Au, dist, shade);

            hdmi_fill_rect(&fb, cx, top_y, COL_W, draw_h, wall_col);
            hdmi_draw_vline(&fb, cx, top_y, draw_h, mortar_col);
            if (draw_h >= 6u) {
                hdmi_fill_rect(&fb, cx, top_y, COL_W, 2u, trim_col);
                hdmi_fill_rect(&fb, cx, bot_y - 2u, COL_W, 2u, trim_col);
            }
            for (uint32_t my = top_y + 16u; my + 2u < bot_y; my += 16u) {
                hdmi_draw_hline(&fb, cx, my, COL_W, mortar_col);
            }
        } else if (mat == 2u) {
            /* Material 2: Tech Cyber-Steel Pillar */
            uint32_t wall_col = shade_rgb(0x06B6D4u, dist, shade);
            uint32_t edge_col = shade_rgb(0x0E7490u, dist, shade);
            uint32_t trim_col = shade_rgb(0xA5F3FCu, dist, shade);
            uint32_t seam_col = shade_rgb(0x083344u, dist, shade);

            hdmi_fill_rect(&fb, cx, top_y, COL_W, draw_h, wall_col);
            hdmi_draw_vline(&fb, cx, top_y, draw_h, edge_col);
            if (draw_h >= 12u) {
                hdmi_fill_rect(&fb, cx, top_y, COL_W, 4u, trim_col);
                hdmi_fill_rect(&fb, cx, bot_y - 4u, COL_W, 4u, trim_col);
            }
            if (draw_h >= 24u) {
                hdmi_fill_rect(&fb, cx, VIEW_MID_Y - 1u, COL_W, 2u, seam_col);
                hdmi_draw_hline(&fb, cx + 1u, VIEW_MID_Y + 1u, COL_W - 1u, trim_col);
            }
        } else {
            /* Material 3: Glowing Emerald Exit Portal */
            uint32_t frame_col = shade_rgb(0x10B981u, dist, shade);
            uint32_t edge_col  = shade_rgb(0x047857u, dist, shade);
            uint32_t core_dist = (dist > 4u) ? (dist >> 1) : 0u;
            uint32_t core_col  = shade_rgb(0x6EE7B7u, core_dist, 0u);
            uint32_t hot_col   = shade_rgb(0xD1FAE5u, core_dist, 0u);

            hdmi_fill_rect(&fb, cx, top_y, COL_W, draw_h, frame_col);
            hdmi_draw_vline(&fb, cx, top_y, draw_h, edge_col);
            if (draw_h >= 16u) {
                uint32_t pad = draw_h >> 3;
                if (pad < 4u) pad = 4u;
                if (top_y + pad + 4u < bot_y - pad) {
                    uint32_t ih = (bot_y - pad) - (top_y + pad);
                    hdmi_fill_rect(&fb, cx + 3u, top_y + pad, COL_W - 6u, ih, core_col);
                    if (ih >= 12u) {
                        hdmi_fill_rect(&fb, cx + 6u, top_y + pad + 4u, COL_W - 12u, ih - 8u, hot_col);
                    }
                }
            }
        }
    }

    /* Subtle white center crosshair at (224, 176) with 9px arms */
    hdmi_draw_hline(&fb, 224u - 9u, VIEW_MID_Y, 7u, COL_TEXT);
    hdmi_draw_hline(&fb, 224u + 3u, VIEW_MID_Y, 7u, COL_TEXT);
    hdmi_draw_vline(&fb, 224u, VIEW_MID_Y - 9u, 7u, COL_TEXT);
    hdmi_draw_vline(&fb, 224u, VIEW_MID_Y + 3u, 7u, COL_TEXT);
    hdmi_fill_rect(&fb, 224u, VIEW_MID_Y, 1u, 1u, COL_WHITE);

    /* First-person plasma blaster with walk bob and H.264-driven muzzle flash */
    draw_plasma_blaster(cur_state.fire_anim);
}

static void render_minimap(void) {
    hdmi_draw_text(&fb, MAP_X, 34u, "2D MAP + 24 LIVE RAYS", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, MAP_X - 1u, MAP_Y - 1u, MAP_W + 2u, MAP_H + 2u, COL_BORDER);

    /* 8x8 dungeon grid (22x22 px per tile) */
    for (uint32_t ty = 0u; ty < 8u; ty++) {
        for (uint32_t tx = 0u; tx < 8u; tx++) {
            uint8_t cell = doom_map[ty][tx];
            uint32_t col = COL_BG;
            uint32_t hi  = COL_BG;
            if (cell == 1u) {
                col = 0x7F1D1Du;
                hi  = 0x991B1Bu;
            } else if (cell == 2u) {
                col = 0x0E7490u;
                hi  = 0x06B6D4u;
            } else if (cell == 3u) {
                col = 0x047857u;
                hi  = 0x10B981u;
            }
            uint32_t rx = MAP_X + tx * MAP_TILE;
            uint32_t ry = MAP_Y + ty * MAP_TILE;
            hdmi_fill_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, col);
            if (cell != 0u) {
                hdmi_draw_rect(&fb, rx + 1u, ry + 1u, MAP_TILE - 2u, MAP_TILE - 2u, hi);
            } else {
                hdmi_draw_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, 0x0F172Au);
            }
        }
    }

    /* Live player position in minimap pixel coords: (coord * 22) >> 4 */
    int32_t pmx = (int32_t)MAP_X + (int32_t)(((uint32_t)cur_state.px * MAP_TILE) >> 4);
    int32_t pmy = (int32_t)MAP_Y + (int32_t)(((uint32_t)cur_state.py * MAP_TILE) >> 4);

    /* Draw all 24 live H.264 rays and hit dots */
    for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
        int32_t rmx = (int32_t)MAP_X + (int32_t)(((uint32_t)hit_rx[c] * MAP_TILE) >> 4);
        int32_t rmy = (int32_t)MAP_Y + (int32_t)(((uint32_t)hit_ry[c] * MAP_TILE) >> 4);
        uint32_t ray_col = (c == 12u) ? COL_CYAN : 0x0369A1u;
        draw_line_clipped(pmx, pmy, rmx, rmy,
                          (int32_t)MAP_X, (int32_t)MAP_Y,
                          (int32_t)(MAP_X + MAP_W - 1u), (int32_t)(MAP_Y + MAP_H - 1u),
                          ray_col);

        uint32_t dot_col = hit_seen[c] ? COL_YELLOW : COL_CYAN;
        int32_t dx = rmx - 1;
        int32_t dy = rmy - 1;
        if (dx < (int32_t)MAP_X) dx = (int32_t)MAP_X;
        if (dy < (int32_t)MAP_Y) dy = (int32_t)MAP_Y;
        if (dx > (int32_t)(MAP_X + MAP_W - 3u)) dx = (int32_t)(MAP_X + MAP_W - 3u);
        if (dy > (int32_t)(MAP_Y + MAP_H - 3u)) dy = (int32_t)(MAP_Y + MAP_H - 3u);
        hdmi_fill_rect(&fb, (uint32_t)dx, (uint32_t)dy, 3u, 3u, dot_col);
    }

    /* Live player 5x5 bright white marker */
    int32_t px0 = pmx - 2;
    int32_t py0 = pmy - 2;
    if (px0 < (int32_t)MAP_X) px0 = (int32_t)MAP_X;
    if (py0 < (int32_t)MAP_Y) py0 = (int32_t)MAP_Y;
    if (px0 > (int32_t)(MAP_X + MAP_W - 5u)) px0 = (int32_t)(MAP_X + MAP_W - 5u);
    if (py0 > (int32_t)(MAP_Y + MAP_H - 5u)) py0 = (int32_t)(MAP_Y + MAP_H - 5u);
    hdmi_fill_rect(&fb, (uint32_t)px0, (uint32_t)py0, 5u, 5u, COL_WHITE);
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Header Bar (y=0..26) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 26u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 26u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 8u, 9u, "H.264 ", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 56u, 9u, "DOOM", COL_CRIMSON, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 88u, 9u, " 3D RAYCASTER", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    if (xray_mode) {
        draw_pill(202u, 5u, 88u, 16u, "RAY-XRAY", COL_XRAY_BG, COL_CYAN, COL_CYAN);
    } else if (auto_tour) {
        draw_pill(202u, 5u, 88u, 16u, "AUTO-TOUR", COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    } else {
        draw_pill(202u, 5u, 88u, 16u, "HUMAN", COL_CRIMSON_DK, COL_CRIMSON_HI, COL_WHITE);
    }

    hdmi_draw_text(&fb, 448u, 9u, "3D:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 476u, 9u, frames_3d, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 548u, 9u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 584u, 9u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Main 3D First-Person Viewport (x=8, y=32, w=432, h=288) ---- */
    render_3d_viewport();

    /* ---- 3. Retro DOOM Status Bar (x=8, y=326, w=432, h=116) ---- */
    hdmi_fill_rect(&fb, 8u, 326u, 432u, 116u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 326u, 432u, 116u, COL_BORDER);

    /* Line 1 (y=334): POS: X.X,Y.Y | ANG: deg | STEP: step/16 */
    hdmi_draw_text(&fb, 16u, 334u, "POS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_q34_coord(52u, 334u, cur_state.out_px, COL_CYAN);
    hdmi_draw_char(&fb, 76u, 334u, ',', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_q34_coord(86u, 334u, cur_state.out_py, COL_CYAN);

    uint32_t deg = ((uint32_t)cur_state.out_ang * 45u) >> 3;
    hdmi_draw_text(&fb, 124u, 334u, "| ANG:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t cx = 176u;
    cx += hdmi_draw_uint(&fb, cx, 334u, deg, COL_AMBER, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_text(&fb, 212u, 334u, "| STEP:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx = 272u;
    cx += hdmi_draw_uint(&fb, cx, 334u, (uint32_t)cur_state.step, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_text(&fb, cx, 334u, "/16", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* Line 2 (y=354): CENTER TARGET: DIST= uint MAT= BRICK/TECH/PORTAL/OPEN */
    uint32_t c_dist = cur_state.out_dist[12];
    uint32_t c_mat  = cur_state.out_mat[12];
    const char *mat_str = "OPEN";
    uint32_t mat_col = COL_TEXT_DIM;
    if (c_mat == 1u) {
        mat_str = "BRICK";
        mat_col = COL_CRIMSON_HI;
    } else if (c_mat == 2u) {
        mat_str = "TECH";
        mat_col = COL_CYAN;
    } else if (c_mat == 3u) {
        mat_str = "PORTAL";
        mat_col = COL_EMERALD_HI;
    }
    hdmi_draw_text(&fb, 16u, 354u, "CENTER TARGET: DIST=", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx = 176u;
    cx += hdmi_draw_uint(&fb, cx, 354u, c_dist, COL_WHITE, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_text(&fb, 212u, 354u, "MAT=", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 244u, 354u, mat_str, mat_col, HDMI_BG_TRANSPARENT, 1u);

    /* Line 3 (y=374): I_PCM INPUTS: 6 colored pills [W][A][S][D][FIRE][RST] */
    hdmi_draw_text(&fb, 16u, 374u, "I_PCM INPUTS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_pill(126u, 370u, 32u, 16u, "W",
              (last_step0_mask & PIN_FWD)   ? COL_EMERALD_BG : COL_CARD_INNER,
              (last_step0_mask & PIN_FWD)   ? COL_EMERALD_HI : COL_BORDER,
              (last_step0_mask & PIN_FWD)   ? COL_WHITE      : COL_TEXT_MUTED);
    draw_pill(162u, 370u, 32u, 16u, "A",
              (last_step0_mask & PIN_LEFT)  ? COL_EMERALD_BG : COL_CARD_INNER,
              (last_step0_mask & PIN_LEFT)  ? COL_EMERALD_HI : COL_BORDER,
              (last_step0_mask & PIN_LEFT)  ? COL_WHITE      : COL_TEXT_MUTED);
    draw_pill(198u, 370u, 32u, 16u, "S",
              (last_step0_mask & PIN_BACK)  ? COL_EMERALD_BG : COL_CARD_INNER,
              (last_step0_mask & PIN_BACK)  ? COL_EMERALD_HI : COL_BORDER,
              (last_step0_mask & PIN_BACK)  ? COL_WHITE      : COL_TEXT_MUTED);
    draw_pill(234u, 370u, 32u, 16u, "D",
              (last_step0_mask & PIN_RIGHT) ? COL_EMERALD_BG : COL_CARD_INNER,
              (last_step0_mask & PIN_RIGHT) ? COL_EMERALD_HI : COL_BORDER,
              (last_step0_mask & PIN_RIGHT) ? COL_WHITE      : COL_TEXT_MUTED);
    draw_pill(270u, 370u, 52u, 16u, "FIRE",
              (last_step0_mask & PIN_FIRE)  ? COL_AMBER_BG   : COL_CARD_INNER,
              (last_step0_mask & PIN_FIRE)  ? COL_AMBER      : COL_BORDER,
              (last_step0_mask & PIN_FIRE)  ? COL_AMBER_HI   : COL_TEXT_MUTED);
    draw_pill(326u, 370u, 44u, 16u, "RST",
              (last_step0_mask & PIN_RST)   ? COL_CRIMSON_DK : COL_CARD_INNER,
              (last_step0_mask & PIN_RST)   ? COL_CRIMSON_HI : COL_BORDER,
              (last_step0_mask & PIN_RST)   ? COL_WHITE      : COL_TEXT_MUTED);

    /* Line 4 & Line 5: Silicon stats */
    hdmi_draw_text(&fb, 16u, 396u, "SILICON: 8123 NOR/NOT GATES | 24 PARALLEL RAYS",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 16u, 416u, "FABRIC:  480x320 H.264 | 32 B-FRAMES/STEP | 100% GPU",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 4. Right Sidebar (x=448..634, y=32..442) ---- */
    render_minimap();

    /* Live Raw H.264 Silicon Frame (x=452, y=246, w=176, h=118) */
    hdmi_draw_text(&fb, 452u, 234u, "RAW H.264 SILICON", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, 451u, 245u, 178u, 120u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 452u, 246u, 176u, 118u,
                         y, stride, w, h,
                         DOOM_STATE_ROWS_PX, DOOM_STATE_ROWS_PX);
    } else {
        hdmi_fill_rect(&fb, 452u, 246u, 176u, 118u, COL_CARD_INNER);
    }

    /* Legend & Control Hint (y=372..440) */
    hdmi_fill_rect(&fb, 452u, 372u, 8u, 8u, COL_CYAN);
    hdmi_draw_text(&fb, 464u, 372u, "749 RAY/POS FFs", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 452u, 386u, 8u, 8u, COL_EMERALD);
    hdmi_draw_text(&fb, 464u, 386u, "8123 NOR GATES", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 451u, 402u, 178u, 40u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 451u, 402u, 178u, 40u, COL_BORDER);
    hdmi_draw_text(&fb, 458u, 410u, "TIP: PRESS W/A/S/D", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 458u, 424u, "TO TAKE CONTROL!", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 5. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 92u, 460u,
                   "MOVE:[W/S] TURN:[A/D] FIRE:[F/SPC] [T]TOUR [X]XRAY [R]RST",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    /* Rolling 0.5s decoder FPS using pure software 32-bit division */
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

    uint32_t tick = frame_idx >> 5;
    uint32_t sub  = frame_idx & (DOOM_LOOP_FRAMES - 1u);
    if (sub != 0u) return;

    ticks_done = tick;
    decode_doom_state(y, stride, w, h, &cur_state);

    /* Track live H.264 ray march endpoints without post-wall modulo wraparound */
    if (tick == 0u) {
        for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
            hit_rx[c] = cur_state.px;
            hit_ry[c] = cur_state.py;
            hit_seen[c] = 0u;
        }
        prev_out_px = cur_state.out_px;
        prev_out_py = cur_state.out_py;
    } else if (cur_state.step == 1u) {
        for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
            hit_rx[c] = cur_state.rx[c];
            hit_ry[c] = cur_state.ry[c];
            hit_seen[c] = 0u;
        }
    } else if (cur_state.step >= 2u) {
        for (uint32_t c = 0u; c < DOOM_NUM_COLS; c++) {
            if (!hit_seen[c]) {
                uint8_t rx = cur_state.rx[c];
                uint8_t ry = cur_state.ry[c];
                hit_rx[c] = rx;
                hit_ry[c] = ry;
                if (doom_map[(ry >> 4) & 7u][(rx >> 4) & 7u] != 0u) {
                    hit_seen[c] = 1u;
                }
            }
        }
    }

    if (tick > 0u && cur_state.step == 0u) {
        frames_3d++;
        if (cur_state.out_px != prev_out_px || cur_state.out_py != prev_out_py) {
            walk_bob_phase = (uint8_t)((walk_bob_phase + 1u) & 3u);
            prev_out_px = cur_state.out_px;
            prev_out_py = cur_state.out_py;
        }
    }

    int should_render = (tick == 0u) || (cur_state.step == 0u) || (xray_mode != 0);
    if (fb.initialized && should_render) {
        render_dashboard(y, stride, w, h);
    }

    if (tick == 0u ||
        (cur_state.step == 0u && (frames_3d <= 2u || (frames_3d & 7u) == 0u)) ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = hdmi_udiv32(timer_get_usec() - t_boot, 1000u);
        printk("DOOM_TICK: tick=%u 3d=%u pos=(%u,%u) ang=%u step=%u fire=%u c_dist=%u c_mat=%u fps=%u ms=%u\n",
               tick, frames_3d,
               (uint32_t)cur_state.out_px, (uint32_t)cur_state.out_py,
               (uint32_t)cur_state.out_ang, (uint32_t)cur_state.step,
               (uint32_t)cur_state.fire_anim,
               (uint32_t)cur_state.out_dist[12], (uint32_t)cur_state.out_mat[12],
               current_fps, ms);
    }
}

/* Poll UART strictly from main loop (never inside MMAL callbacks).
 * Latches pending inputs so zero keypresses are dropped between step==0 edges. */
static void poll_uart_keys(void) {
    while (uart_has_data()) {
        uint8_t k = uart_get8();
        if (k == 'w' || k == 'W') {
            if (auto_tour) {
                auto_tour = 0;
                printk("DOOM: HUMAN takeover\n");
            }
            pend_fwd = 1u;
            pend_back = 0u;
        } else if (k == 's' || k == 'S') {
            if (auto_tour) {
                auto_tour = 0;
                printk("DOOM: HUMAN takeover\n");
            }
            pend_back = 1u;
            pend_fwd = 0u;
        } else if (k == 'a' || k == 'A') {
            if (auto_tour) {
                auto_tour = 0;
                printk("DOOM: HUMAN takeover\n");
            }
            pend_left = 1u;
            pend_right = 0u;
        } else if (k == 'd' || k == 'D') {
            if (auto_tour) {
                auto_tour = 0;
                printk("DOOM: HUMAN takeover\n");
            }
            pend_right = 1u;
            pend_left = 0u;
        } else if (k == 'f' || k == 'F' || k == ' ') {
            if (auto_tour) {
                auto_tour = 0;
                printk("DOOM: HUMAN takeover\n");
            }
            pend_fire = 1u;
        } else if (k == 't' || k == 'T') {
            auto_tour = !auto_tour;
            pend_fwd = pend_back = pend_left = pend_right = pend_fire = 0u;
            tour_stall_cnt = 0u;
            printk("DOOM: auto_tour=%d\n", auto_tour);
        } else if (k == 'x' || k == 'X') {
            xray_mode = !xray_mode;
            printk("DOOM: xray_mode=%d\n", xray_mode);
        } else if (k == 'r' || k == 'R') {
            pend_rst = 1u;
            pend_fwd = pend_back = pend_left = pend_right = pend_fire = 0u;
            tour_wp = 0u;
            tour_stall_cnt = 0u;
            printk("DOOM: reset pulsed\n");
        }
    }
}

/* Pure-integer atan2 returning 6-bit angle 0..63 (0=+X East, 16=+Y South, 32=-X West, 48=-Y North) */
static uint8_t atan2_64(int32_t dy, int32_t dx) {
    /* tan((k + 0.5) * 5.625 deg) * 1024 for k = 0..7 */
    static const uint32_t tan_thresh[8] = {
        50u, 152u, 257u, 368u, 490u, 629u, 792u, 991u
    };
    uint32_t ax = (dx >= 0) ? (uint32_t)dx : (uint32_t)(-dx);
    uint32_t ay = (dy >= 0) ? (uint32_t)dy : (uint32_t)(-dy);
    if (ax == 0u && ay == 0u) return 0u;

    uint32_t num, den;
    int swap;
    if (ax >= ay) {
        num = ay << 10;
        den = ax;
        swap = 0;
    } else {
        num = ax << 10;
        den = ay;
        swap = 1;
    }

    uint32_t oct = 8u;
    for (uint32_t k = 0u; k < 8u; k++) {
        if (num < den * tan_thresh[k]) {
            oct = k;
            break;
        }
    }

    uint32_t q_ang = swap ? (16u - oct) : oct; /* 0..16 in first quadrant */
    uint32_t ang;
    if (dx >= 0 && dy >= 0) {
        ang = q_ang;
    } else if (dx < 0 && dy >= 0) {
        ang = 32u - q_ang;
    } else if (dx < 0 && dy < 0) {
        ang = 32u + q_ang;
    } else {
        ang = (64u - q_ang) & 63u;
    }
    return (uint8_t)(ang & 63u);
}

/* Smooth waypoint auto-tour around the continuous outer dungeon ring */
static uint8_t compute_tour_inputs(void) {
    int32_t px = (int32_t)cur_state.px;
    int32_t py = (int32_t)cur_state.py;
    int32_t tx = (int32_t)tour_waypoints[tour_wp][0];
    int32_t ty = (int32_t)tour_waypoints[tour_wp][1];
    int32_t dx = tx - px;
    int32_t dy = ty - py;
    int32_t adx = (dx >= 0) ? dx : -dx;
    int32_t ady = (dy >= 0) ? dy : -dy;

    if (adx <= 6 && ady <= 6) {
        tour_wp = (uint8_t)((tour_wp + 1u) & 3u);
        tx = (int32_t)tour_waypoints[tour_wp][0];
        ty = (int32_t)tour_waypoints[tour_wp][1];
        dx = tx - px;
        dy = ty - py;
        tour_stall_cnt = 0u;
    }

    uint8_t target_ang = atan2_64(dy, dx);
    int32_t diff = (int32_t)((target_ang - cur_state.ang) & 63u);
    if (diff >= 32) diff -= 64;

    uint8_t mask = 0u;
    if (diff > 2) {
        mask |= PIN_RIGHT;
    } else if (diff < -2) {
        mask |= PIN_LEFT;
    }

    if (diff >= -6 && diff <= 6) {
        mask |= PIN_FWD;
        if (cur_state.px == tour_prev_px && cur_state.py == tour_prev_py) {
            if (tour_stall_cnt < 16u) tour_stall_cnt++;
            if (tour_stall_cnt >= 4u) {
                /* Recover smoothly if re-enabled inside an interior alcove */
                mask = PIN_RIGHT;
                tour_wp = (uint8_t)((tour_wp + 1u) & 3u);
                tour_stall_cnt = 0u;
            }
        } else {
            tour_stall_cnt = 0u;
        }
    } else {
        tour_stall_cnt = 0u;
    }

    tour_prev_px = cur_state.px;
    tour_prev_py = cur_state.py;

    /* Occasional plasma burst every 12 3D frames so the demo looks alive immediately */
    tour_fire_cd++;
    if (tour_fire_cd >= 12u) {
        tour_fire_cd = 0u;
    }
    if (tour_fire_cd == 6u) {
        mask |= PIN_FIRE;
    }

    return mask;
}

static uint8_t consume_step0_inputs(void) {
    uint8_t mask = 0u;
    if (pend_rst) {
        mask = PIN_RST;
    } else if (auto_tour) {
        mask = (ticks_fed == 0u) ? 0u : compute_tour_inputs();
    } else {
        if (pend_fwd)   mask |= PIN_FWD;
        if (pend_back)  mask |= PIN_BACK;
        if (pend_left)  mask |= PIN_LEFT;
        if (pend_right) mask |= PIN_RIGHT;
        if (pend_fire)  mask |= PIN_FIRE;
    }

    pend_fwd = 0u;
    pend_back = 0u;
    pend_left = 0u;
    pend_right = 0u;
    pend_fire = 0u;
    pend_rst = 0u;

    last_step0_mask = mask;
    return mask;
}

static void feed_doom_tick(uint8_t inputs_mask) {
    uint32_t f1_len = build_frame1_nal(f1_prefix_buf, DOOM_F1_PREFIX_LEN,
                                       inputs_mask, f1_nal_buf);
    int rc = h264_engine_feed(&eng, f1_nal_buf, f1_len, 0u);
    if (rc < 0) panic("doom f1 feed failed: %d\n", rc);
    rc = h264_engine_feed(&eng, tail_buf, DOOM_TAIL_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("doom tail feed failed: %d\n", rc);
    ticks_fed++;
}

static void run_smoke(uint32_t n_ticks) {
    auto_tour = 0;
    xray_mode = 0;
    for (uint32_t t = 0u; t < n_ticks; t++) {
        uint8_t mask = ((t & (DOOM_RAY_STEPS - 1u)) == 0u) ? PIN_FWD : 0u;
        if ((t & (DOOM_RAY_STEPS - 1u)) == 0u) last_step0_mask = mask;
        feed_doom_tick(mask);
    }
    int rc = h264_engine_finish(&eng);
    if (rc < 0) panic("doom finish failed: %d\n", rc);
    if (eng.frames_out != 1u + n_ticks * DOOM_LOOP_FRAMES)
        panic("unexpected doom frame count: %u\n", eng.frames_out);
    printk("DEMO_SMOKE_PASS: doom ticks=%u frames=%u\n", ticks_done, eng.frames_out);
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
        printk("DOOM_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("DOOM_HDMI: 640x480 double-buffered 3D raycaster active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_buf      = kmalloc_notzero(DOOM_INIT_LEN);
    f1_prefix_buf = kmalloc_notzero(DOOM_F1_PREFIX_LEN);
    tail_buf      = kmalloc_notzero(DOOM_TAIL_LEN);
    f1_nal_buf    = kmalloc_notzero(F1_NAL_MAX);

    if (vpu8_lz_decode(doom_init_lz, sizeof(doom_init_lz),
                       init_buf, DOOM_INIT_LEN) != DOOM_INIT_LEN ||
        vpu8_lz_decode(doom_f1_prefix_lz, sizeof(doom_f1_prefix_lz),
                       f1_prefix_buf, DOOM_F1_PREFIX_LEN) != DOOM_F1_PREFIX_LEN ||
        vpu8_lz_decode(doom_tail_lz, sizeof(doom_tail_lz),
                       tail_buf, DOOM_TAIL_LEN) != DOOM_TAIL_LEN) {
        panic("doom lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, DOOM_WIDTH, DOOM_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    /* Feed SPS + PPS + Frame 0 IDR */
    rc = h264_engine_feed(&eng, init_buf, DOOM_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("doom init feed failed: %d\n", rc);

    if (SMOKE_TICKS > 0u) {
        run_smoke(SMOKE_TICKS);
    }

    printk("DOOM_KEYS: MOVE:[W/S] TURN:[A/D] FIRE:[F/SPC] [T]TOUR [X]XRAY [R]RST\n");

    for (;;) {
        poll_uart_keys();

        uint32_t next_step = ticks_fed & (DOOM_RAY_STEPS - 1u);
        uint8_t inputs_mask = (next_step == 0u) ? consume_step0_inputs() : 0u;
        feed_doom_tick(inputs_mask);
    }
}
