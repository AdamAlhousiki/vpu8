#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "ai_doom_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

_Static_assert(AIDOOM_LOOP_FRAMES == 32u, "AIDOOM_LOOP_FRAMES must be 32");
_Static_assert(AIDOOM_RAY_STEPS == 16u, "AIDOOM_RAY_STEPS must be 16");
_Static_assert(AIDOOM_NUM_COLS == 24u, "AIDOOM_NUM_COLS must be 24");

/* Neural network action bitmask indices matching ai_doom_act_xy[4][2] */
#define ACT_FWD   (1u << 0)
#define ACT_LEFT  (1u << 1)
#define ACT_RIGHT (1u << 2)
#define ACT_FIRE  (1u << 3)

/* Retro DOOM + On-Silicon Neural Net Dashboard palette (0x00RRGGBB) */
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

static const char h_labels[8][3] = {
    "H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7"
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
    uint8_t ai_h;
    uint8_t ai_act;
    uint8_t ai_mem;
    uint8_t out_dist[AIDOOM_NUM_COLS];
    uint8_t out_mat[AIDOOM_NUM_COLS];
    uint8_t out_shade[AIDOOM_NUM_COLS];
    uint8_t rx[AIDOOM_NUM_COLS];
    uint8_t ry[AIDOOM_NUM_COLS];
} ai_doom_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

/* 100% static H.264 bitstream buffers — ZERO I_PCM patching, ZERO ARM AI! */
static uint8_t *init_buf;
static uint8_t *loop_buf;
static uint8_t *last_y_copy;

static ai_doom_state_t cur_state;
static uint8_t hit_rx[AIDOOM_NUM_COLS];
static uint8_t hit_ry[AIDOOM_NUM_COLS];
static uint8_t hit_seen[AIDOOM_NUM_COLS];

static uint32_t session_frame_base = 0u;
static uint32_t frames_fed = 0u;
static uint32_t ticks_done = 0u;
static uint32_t frames_3d = 0u;
static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static uint8_t prev_out_px = 24u;
static uint8_t prev_out_py = 24u;
static uint8_t walk_bob_phase = 0u;

/* Playback controls (mutated only in main loop) */
static int paused = 0;
static int xray_mode = 0;
static int has_last_frame = 0;
static uint32_t step_ticks_rem = 0u;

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

static void decode_ai_doom_state(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                                 ai_doom_state_t *st) {
    st->px        = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_px_xy, 7u);
    st->py        = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_py_xy, 7u);
    st->ang       = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_ang_xy, 6u);
    st->step      = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_step_xy, 4u);
    st->fire_anim = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_fire_xy, 2u);
    st->out_px    = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_out_px_xy, 7u);
    st->out_py    = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_out_py_xy, 7u);
    st->out_ang   = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_out_ang_xy, 6u);
    st->ai_h      = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_h_xy, 8u);
    st->ai_act    = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_act_xy, 4u);
    st->ai_mem    = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_mem_xy, 1u);

    for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
        st->out_dist[c] = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_out_dist_xy[c], 4u);
        st->out_mat[c]  = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_out_mat_xy[c], 2u);
        uint32_t sx = ai_doom_out_shade_xy[c][0];
        uint32_t sy = ai_doom_out_shade_xy[c][1];
        st->out_shade[c] = (sx < w && sy < h && y[(size_t)sy * stride + sx] >= 64u) ? 1u : 0u;
        st->rx[c] = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_rx_xy[c], 7u);
        st->ry[c] = (uint8_t)sample_nbits(y, stride, w, h, ai_doom_ry_xy[c], 7u);
    }
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < AIDOOM_WIDTH) ? w : AIDOOM_WIDTH;
    uint32_t ch = (h < AIDOOM_HEIGHT) ? h : AIDOOM_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(&last_y_copy[(size_t)row * AIDOOM_WIDTH], &y[(size_t)row * stride], cw);
    }
    has_last_frame = 1;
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
    int32_t dy = (y1 >= y0) ? (y0 - y1) : (y1 - y0);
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

/* Clip a filled rectangle cleanly inside the 3D viewport */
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

        fill_view_rect(fx - rad,      fy - 3,        rad * 2, 6,       COL_AMBER);
        fill_view_rect(fx - 4,        fy - rad,      8,       rad * 2, COL_AMBER);
        fill_view_rect(fx - (rad>>1), fy - (rad>>1), rad,     rad,     COL_AMBER);

        int32_t d = (rad * 3) >> 2;
        fill_view_rect(fx - d,     fy - d,     7, 7, COL_AMBER_HI);
        fill_view_rect(fx + d - 7, fy - d,     7, 7, COL_AMBER_HI);
        fill_view_rect(fx - d,     fy + d - 7, 7, 7, COL_AMBER_HI);
        fill_view_rect(fx + d - 7, fy + d - 7, 7, 7, COL_AMBER_HI);

        int32_t cr = (rad * 171) >> 8;
        fill_view_rect(fx - cr,     fy - 4,        cr * 2, 8,      COL_CYAN);
        fill_view_rect(fx - 5,      fy - cr,       10,     cr * 2, COL_CYAN);
        fill_view_rect(fx - (cr>>1), fy - (cr>>1), cr,     cr,     COL_CYAN_HI);

        int32_t wr = (rad >> 2) + 3;
        fill_view_rect(fx - wr, fy - wr, wr * 2, wr * 2, COL_WHITE);
    }

    uint32_t coil_col = (fire_anim > 0u) ? COL_WHITE : COL_CYAN;
    uint32_t coil_glow = (fire_anim > 0u) ? COL_CYAN_HI : COL_CYAN_DK;

    fill_view_rect(215, by,      18, 12, 0x334155u);
    fill_view_rect(217, by + 1,  14, 10, 0x475569u);
    fill_view_rect(220, by + 2,   8,  6, 0x090D16u);
    fill_view_rect(222, by + 3,   4,  3, coil_col);

    fill_view_rect(206, by + 11, 36, 26, 0x334155u);
    fill_view_rect(208, by + 13, 32, 22, 0x475569u);
    fill_view_rect(218, by + 13, 12, 20, 0x64748Bu);
    fill_view_rect(221, by + 15,  6, 14, 0x1E293Bu);

    fill_view_rect(209, by + 15,  7, 16, coil_glow);
    fill_view_rect(210, by + 16,  5,  3, coil_col);
    fill_view_rect(210, by + 21,  5,  3, coil_col);
    fill_view_rect(210, by + 26,  5,  3, coil_col);

    fill_view_rect(232, by + 15,  7, 16, coil_glow);
    fill_view_rect(233, by + 16,  5,  3, coil_col);
    fill_view_rect(233, by + 21,  5,  3, coil_col);
    fill_view_rect(233, by + 26,  5,  3, coil_col);

    fill_view_rect(196, by + 33, 56, 24, 0x1E293Bu);
    fill_view_rect(200, by + 35, 48,  4, 0x334155u);
    fill_view_rect(214, by + 40, 20, 14, 0x0F172Au);
    fill_view_rect(218, by + 43, 12,  4, (fire_anim > 0u) ? COL_AMBER : COL_EMERALD);
}

static void render_3d_viewport(void) {
    hdmi_draw_rect(&fb, VIEW_X - 1u, VIEW_Y - 1u, VIEW_W + 2u, VIEW_H + 2u, COL_BORDER);

    for (uint32_t b = 0u; b < 6u; b++) {
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y + b * 24u, VIEW_W, 24u, ceil_grad[b]);
    }
    for (uint32_t b = 0u; b < 6u; b++) {
        hdmi_fill_rect(&fb, VIEW_X, VIEW_MID_Y + b * 24u, VIEW_W, 24u, floor_grad[b]);
    }

    for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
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

    /* Subtle white center crosshair at (224, 176) */
    hdmi_draw_hline(&fb, 224u - 9u, VIEW_MID_Y, 7u, COL_TEXT);
    hdmi_draw_hline(&fb, 224u + 3u, VIEW_MID_Y, 7u, COL_TEXT);
    hdmi_draw_vline(&fb, 224u, VIEW_MID_Y - 9u, 7u, COL_TEXT);
    hdmi_draw_vline(&fb, 224u, VIEW_MID_Y + 3u, 7u, COL_TEXT);
    hdmi_fill_rect(&fb, 224u, VIEW_MID_Y, 1u, 1u, COL_WHITE);

    draw_plasma_blaster(cur_state.fire_anim);
}

static void render_minimap(void) {
    hdmi_draw_text(&fb, MAP_X, 34u, "2D MAP + 24 LIVE RAYS", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, MAP_X - 1u, MAP_Y - 1u, MAP_W + 2u, MAP_H + 2u, COL_BORDER);

    for (uint32_t ty = 0u; ty < 8u; ty++) {
        for (uint32_t tx = 0u; tx < 8u; tx++) {
            uint8_t cell = ai_doom_map[ty][tx];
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

    int32_t pmx = (int32_t)MAP_X + (int32_t)(((uint32_t)cur_state.px * MAP_TILE) >> 4);
    int32_t pmy = (int32_t)MAP_Y + (int32_t)(((uint32_t)cur_state.py * MAP_TILE) >> 4);

    for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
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

    int32_t px0 = pmx - 2;
    int32_t py0 = pmy - 2;
    if (px0 < (int32_t)MAP_X) px0 = (int32_t)MAP_X;
    if (py0 < (int32_t)MAP_Y) py0 = (int32_t)MAP_Y;
    if (px0 > (int32_t)(MAP_X + MAP_W - 5u)) px0 = (int32_t)(MAP_X + MAP_W - 5u);
    if (py0 > (int32_t)(MAP_Y + MAP_H - 5u)) py0 = (int32_t)(MAP_Y + MAP_H - 5u);
    hdmi_fill_rect(&fb, (uint32_t)px0, (uint32_t)py0, 5u, 5u, COL_WHITE);
}

static void render_brain_card(void) {
    /* Live Neural Network Brain Card (x=8, y=326, w=432, h=116) */
    hdmi_fill_rect(&fb, 8u, 326u, 432u, 116u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 326u, 432u, 116u, COL_BORDER);

    /* Line 1 (y=333): Header */
    hdmi_draw_text(&fb, 16u, 333u, "ON-SILICON NEURAL NET BRAIN (17->8->4 IN H.264!):",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    /* Line 2 (y=347..367): 8 glowing hidden neurons H0..H7 + MEM recurrent neuron */
    for (uint32_t j = 0u; j < 8u; j++) {
        uint32_t bx = 16u + j * 42u;
        int on = ((cur_state.ai_h >> j) & 1u) != 0u;
        draw_pill(bx, 347u, 38u, 20u, h_labels[j],
                  on ? COL_CYAN    : COL_CARD_INNER,
                  on ? COL_CYAN_HI : COL_BORDER,
                  on ? COL_BG      : COL_TEXT_MUTED);
    }

    hdmi_draw_vline(&fb, 355u, 348u, 18u, COL_BORDER);

    int mem_on = (cur_state.ai_mem & 1u) != 0u;
    draw_pill(362u, 347u, 70u, 20u, mem_on ? "MEM:1" : "MEM:0",
              mem_on ? COL_AMBER    : COL_CARD_INNER,
              mem_on ? COL_AMBER_HI : COL_BORDER,
              mem_on ? COL_BG       : COL_TEXT_MUTED);

    /* Line 3 (y=373..391): 4 action decision pills [FWD] [LEFT] [RIGHT] [FIRE] */
    hdmi_draw_text(&fb, 16u, 378u, "ACTIONS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    int act_fwd   = (cur_state.ai_act & ACT_FWD)   != 0u;
    int act_left  = (cur_state.ai_act & ACT_LEFT)  != 0u;
    int act_right = (cur_state.ai_act & ACT_RIGHT) != 0u;
    int act_fire  = (cur_state.ai_act & ACT_FIRE)  != 0u;

    draw_pill(88u, 373u, 74u, 18u, "[FWD]",
              act_fwd   ? COL_EMERALD    : COL_CARD_INNER,
              act_fwd   ? COL_EMERALD_HI : COL_BORDER,
              act_fwd   ? COL_BG         : COL_TEXT_MUTED);
    draw_pill(170u, 373u, 78u, 18u, "[LEFT]",
              act_left  ? COL_EMERALD    : COL_CARD_INNER,
              act_left  ? COL_EMERALD_HI : COL_BORDER,
              act_left  ? COL_BG         : COL_TEXT_MUTED);
    draw_pill(256u, 373u, 84u, 18u, "[RIGHT]",
              act_right ? COL_EMERALD    : COL_CARD_INNER,
              act_right ? COL_EMERALD_HI : COL_BORDER,
              act_right ? COL_BG         : COL_TEXT_MUTED);
    draw_pill(348u, 373u, 84u, 18u, "[FIRE]",
              act_fire  ? COL_AMBER      : COL_CARD_INNER,
              act_fire  ? COL_AMBER_HI   : COL_BORDER,
              act_fire  ? COL_BG         : COL_TEXT_MUTED);

    /* Line 4 (y=399): POS: X.X,Y.Y  ANG: XXX  TARGET: DIST/MAT */
    hdmi_draw_text(&fb, 16u, 399u, "POS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_q34_coord(52u, 399u, cur_state.out_px, COL_CYAN);
    hdmi_draw_char(&fb, 76u, 399u, ',', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_q34_coord(84u, 399u, cur_state.out_py, COL_CYAN);

    uint32_t deg = ((uint32_t)cur_state.out_ang * 45u) >> 3;
    hdmi_draw_text(&fb, 120u, 399u, "ANG:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 156u, 399u, deg, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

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

    hdmi_draw_text(&fb, 196u, 399u, "TARGET:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t tx = 256u;
    tx += hdmi_draw_uint(&fb, tx, 399u, c_dist, COL_WHITE, HDMI_BG_TRANSPARENT, 1u) * 8u;
    hdmi_draw_char(&fb, tx, 399u, '/', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, tx + 8u, 399u, mat_str, mat_col, HDMI_BG_TRANSPARENT, 1u);

    /* Line 5 (y=420): Silicon stats */
    hdmi_draw_text(&fb, 16u, 420u, "8665 NOR/NOT GATES | 0 INPUTS | ZERO ARM MATH!",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Header Bar (y=0..26) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 26u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 26u, 640u, COL_BORDER);
    hdmi_draw_text(&fb,   8u, 9u, "H.264 ", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb,  56u, 9u, "AI PLAYS ", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 128u, 9u, "DOOM", COL_CRIMSON, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 160u, 9u, " (100% STATIC VIDEO LOOP!)", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        draw_pill(376u, 5u, 82u, 16u, "PAUSED", COL_AMBER_BG, COL_AMBER, COL_AMBER_HI);
    } else if (xray_mode) {
        draw_pill(376u, 5u, 82u, 16u, "XRAY", COL_XRAY_BG, COL_CYAN, COL_CYAN);
    } else {
        draw_pill(376u, 5u, 82u, 16u, "STATIC-AI", COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    }

    hdmi_draw_text(&fb, 468u, 9u, "3D:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 494u, 9u, frames_3d, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 548u, 9u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 584u, 9u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Main 3D First-Person Viewport (x=8, y=32, w=432, h=288) ---- */
    render_3d_viewport();

    /* ---- 3. Live Neural Network Brain Card (x=8, y=326, w=432, h=116) ---- */
    render_brain_card();

    /* ---- 4. Right Sidebar (x=448..634, y=32..442) ---- */
    render_minimap();

    /* Live Raw 480x320 H.264 Silicon Frame (x=452, y=246, w=176, h=118) */
    hdmi_draw_text(&fb, 452u, 234u, "RAW H.264 SILICON", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, 451u, 245u, 178u, 120u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 452u, 246u, 176u, 118u,
                         y, stride, w, h,
                         AIDOOM_STATE_ROWS_PX, AIDOOM_STATE_ROWS_PX);
    } else {
        hdmi_fill_rect(&fb, 452u, 246u, 176u, 118u, COL_CARD_INNER);
    }

    /* Legend & Static-Loop Callout (y=372..442) */
    hdmi_fill_rect(&fb, 452u, 373u, 8u, 8u, COL_CYAN);
    hdmi_draw_text(&fb, 464u, 373u, "CYAN=762 FFs", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 452u, 389u, 8u, 8u, COL_EMERALD);
    hdmi_draw_text(&fb, 464u, 389u, "GREEN=NN+DOOM+V3D", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 451u, 405u, 178u, 37u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 451u, 405u, 178u, 37u, COL_BORDER);
    hdmi_draw_text(&fb, 458u, 412u, "100% STATIC LOOP!", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 458u, 426u, "0 I_PCM | 0 ARM AI", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 5. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 92u, 460u,
                   "KEYS: [SPC]PAUSE [S]STEP [X]RAY-XRAY [R]RESET (0 ARM AI!)",
                   COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    if (frame_idx < session_frame_base) return;
    uint32_t rel = frame_idx - session_frame_base;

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

    uint32_t tick = rel >> 5;
    uint32_t sub  = rel & (AIDOOM_LOOP_FRAMES - 1u);
    if (sub != 0u) return;

    ticks_done = tick;
    decode_ai_doom_state(y, stride, w, h, &cur_state);

    /* Track live H.264 ray march endpoints without post-wall modulo wraparound */
    if (tick == 0u) {
        for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
            hit_rx[c] = cur_state.px;
            hit_ry[c] = cur_state.py;
            hit_seen[c] = 0u;
        }
        prev_out_px = cur_state.out_px;
        prev_out_py = cur_state.out_py;
    } else if (cur_state.step == 1u) {
        for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
            hit_rx[c] = cur_state.rx[c];
            hit_ry[c] = cur_state.ry[c];
            hit_seen[c] = 0u;
        }
    } else if (cur_state.step >= 2u) {
        for (uint32_t c = 0u; c < AIDOOM_NUM_COLS; c++) {
            if (!hit_seen[c]) {
                uint8_t rx = cur_state.rx[c];
                uint8_t ry = cur_state.ry[c];
                hit_rx[c] = rx;
                hit_ry[c] = ry;
                if (ai_doom_map[(ry >> 4) & 7u][(rx >> 4) & 7u] != 0u) {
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
    if (SMOKE_TICKS == 0u && should_render) {
        save_y_snapshot(y, stride, w, h);
    }
    if (fb.initialized && should_render) {
        render_dashboard(y, stride, w, h);
    }

    if (tick == 0u ||
        (cur_state.step == 0u && (frames_3d <= 2u || (frames_3d & 7u) == 0u)) ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = hdmi_udiv32(now - t_boot, 1000u);
        printk("AIDOOM_TICK: tick=%u 3d=%u pos=(%u,%u) ang=%u fire=%u h=0x%x act=0x%x mem=%u c_dist=%u c_mat=%u fps=%u ms=%u\n",
               tick, frames_3d,
               (uint32_t)cur_state.out_px, (uint32_t)cur_state.out_py,
               (uint32_t)cur_state.out_ang, (uint32_t)cur_state.fire_anim,
               (uint32_t)cur_state.ai_h, (uint32_t)cur_state.ai_act, (uint32_t)cur_state.ai_mem,
               (uint32_t)cur_state.out_dist[12], (uint32_t)cur_state.out_mat[12],
               current_fps, ms);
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

static void start_session(void) {
    if (frames_fed > eng.frames_out) {
        pump_until_frames(frames_fed, 300000u);
    }

    session_frame_base = frames_fed;
    ticks_done = 0u;
    frames_3d = 0u;
    walk_bob_phase = 0u;
    paused = 0;
    step_ticks_rem = 0u;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    int rc = h264_engine_feed(&eng, init_buf, AIDOOM_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("ai_doom init feed failed: %d\n", rc);
    frames_fed += 1u;
    pump_until_frames(frames_fed, 500000u);
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("AIDOOM_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("AIDOOM_HDMI: 640x480 autonomous H.264 AI-DOOM active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_buf    = kmalloc_notzero(AIDOOM_INIT_LEN);
    loop_buf    = kmalloc_notzero(AIDOOM_LOOP_LEN);
    last_y_copy = kmalloc_notzero(AIDOOM_WIDTH * AIDOOM_HEIGHT);

    if (vpu8_lz_decode(ai_doom_init_lz, sizeof(ai_doom_init_lz),
                       init_buf, AIDOOM_INIT_LEN) != AIDOOM_INIT_LEN ||
        vpu8_lz_decode(ai_doom_loop_lz, sizeof(ai_doom_loop_lz),
                       loop_buf, AIDOOM_LOOP_LEN) != AIDOOM_LOOP_LEN) {
        panic("ai_doom lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, AIDOOM_WIDTH, AIDOOM_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    if (SMOKE_TICKS > 0u) {
        session_frame_base = 0u;
        rc = h264_engine_run_loop(&eng,
                                  init_buf, AIDOOM_INIT_LEN,
                                  loop_buf, AIDOOM_LOOP_LEN,
                                  SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * AIDOOM_LOOP_FRAMES)
            panic("unexpected ai_doom frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: ai_doom ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    printk("AIDOOM_KEYS: [SPC]PAUSE [S]STEP [X]RAY-XRAY [R]RESET (0 ARM AI!)\n");
    start_session();

    for (;;) {
        int ui_dirty = 0;

        /* Non-blocking UART control polling (never inside MMAL callbacks) */
        while (uart_has_data()) {
            uint8_t k = uart_get8();
            if (k == ' ') {
                paused = !paused;
                step_ticks_rem = 0u;
                ui_dirty = 1;
                if (!paused) {
                    fps_last_us = timer_get_usec();
                    fps_last_frame = eng.frames_out;
                }
                printk("AIDOOM: paused=%d\n", paused);
            } else if (k == 's' || k == 'S') {
                if (paused) {
                    step_ticks_rem += AIDOOM_RAY_STEPS;
                    printk("AIDOOM: step +16 ticks (1 3D frame)\n");
                }
            } else if (k == 'x' || k == 'X') {
                xray_mode = !xray_mode;
                ui_dirty = 1;
                printk("AIDOOM: xray_mode=%d\n", xray_mode);
            } else if (k == 'r' || k == 'R') {
                start_session();
                ui_dirty = 0;
                printk("AIDOOM: reset (re-fed static init_buf)\n");
            }
        }

        if (ui_dirty && has_last_frame && fb.initialized) {
            render_dashboard(last_y_copy, AIDOOM_WIDTH, AIDOOM_WIDTH, AIDOOM_HEIGHT);
        }

        if (paused && step_ticks_rem == 0u) {
            if (eng.frames_out < frames_fed) {
                pump_until_frames(frames_fed, 10000u);
            } else {
                delay_ms(10u);
            }
            continue;
        }

        /* 100% static bitstream loop — ZERO I_PCM patching, ZERO ARM AI! */
        rc = h264_engine_feed(&eng, loop_buf, AIDOOM_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("ai_doom loop feed failed: %d\n", rc);
        frames_fed += AIDOOM_LOOP_FRAMES;

        if (step_ticks_rem > 0u) {
            step_ticks_rem--;
            if (step_ticks_rem == 0u) {
                pump_until_frames(frames_fed, 500000u);
            }
        }
    }
}
