#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "e1m1_stream.h"
#include "e1m1_assets.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

_Static_assert(E1M1_LOOP_FRAMES == 32u, "E1M1_LOOP_FRAMES must be 32");
_Static_assert(E1M1_RAY_STEPS == 16u, "E1M1_RAY_STEPS must be 16");
_Static_assert(E1M1_NUM_COLS == 24u, "E1M1_NUM_COLS must be 24");
_Static_assert(E1M1_NUM_INPUTS == 7u, "E1M1_NUM_INPUTS must be 7");

/* 7-bit live hardware input pin bitmask matching e1m1_in_map[7][2] */
#define PIN_FWD   (1u << 0)
#define PIN_BACK  (1u << 1)
#define PIN_LEFT  (1u << 2)
#define PIN_RIGHT (1u << 3)
#define PIN_FIRE  (1u << 4)
#define PIN_USE   (1u << 5)
#define PIN_RST   (1u << 6)

/* Frame 1 RBSP / Annex-B EBSP buffer bounds */
#define F1_RBSP_MAX (E1M1_F1_PREFIX_LEN + E1M1_NUM_IN_MBS * 386u + 16u)
#define F1_NAL_MAX  (2u * F1_RBSP_MAX + 16u)

/* Fixed E1M1 world landmark centers in Q4.4 (matching DOOM1.WAD netlist) */
#define DOOR0_X   104  /* tile (6, 3) BIGDOOR2 */
#define DOOR0_Y    56
#define DOOR1_X   200  /* tile (12, 10) BIGDOOR4 */
#define DOOR1_Y   168
#define EXIT_X    200  /* tile (12, 14) EXITDOOR */
#define EXIT_Y    232
#define MEDKIT_X  184  /* tile (11, 8) MEDIA0 */
#define MEDKIT_Y  136

/* Silicon Arcade Dashboard Palette (0x00RRGGBB) */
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
#define COL_EMERALD     0x10B981u
#define COL_EMERALD_HI  0x34D399u
#define COL_EMERALD_BG  0x065F46u
#define COL_XRAY_BG     0x1E1B4Bu
#define COL_YELLOW      0xFACC15u
#define COL_ORANGE      0xF97316u
#define COL_WHITE       0xFFFFFFu
#define COL_TEXT        0xF1F5F9u
#define COL_TEXT_MID    0xCBD5E1u
#define COL_TEXT_DIM    0x94A3B8u
#define COL_TEXT_MUTED  0x64748Bu

/* Left 3D Viewport: exact 24 columns x 18 px = 432 x 320 */
#define VIEW_X      8u
#define VIEW_Y      26u
#define VIEW_W      432u
#define VIEW_H      320u
#define VIEW_MID_Y  (VIEW_Y + (VIEW_H >> 1)) /* 186 */
#define COL_W       18u

/* Classic DOOM Status Bar (scaled 320x32 -> 432x64) */
#define STBAR_X     8u
#define STBAR_Y     348u
#define STBAR_DW    432u
#define STBAR_DH    64u

/* Right Sidebar 16x16 E1M1 Automap: 16 tiles x 11 px = 176 x 176 */
#define MAP_X       452u
#define MAP_Y       38u
#define MAP_TILE    11u
#define MAP_W       (16u * MAP_TILE)
#define MAP_H       (16u * MAP_TILE)

/* 64-entry Q8 cosine & sine tables (0=+X East, 16=+Y South, 32=-X West, 48=-Y North) */
static const int16_t cos_q8[64] = {
     256,  255,  251,  245,  237,  226,  213,  198,
     181,  162,  142,  121,   98,   74,   50,   25,
       0,  -25,  -50,  -74,  -98, -121, -142, -162,
    -181, -198, -213, -226, -237, -245, -251, -255,
    -256, -255, -251, -245, -237, -226, -213, -198,
    -181, -162, -142, -121,  -98,  -74,  -50,  -25,
       0,   25,   50,   74,   98,  121,  142,  162,
     181,  198,  213,  226,  237,  245,  251,  255,
};

static const int16_t sin_q8[64] = {
       0,   25,   50,   74,   98,  121,  142,  162,
     181,  198,  213,  226,  237,  245,  251,  255,
     256,  255,  251,  245,  237,  226,  213,  198,
     181,  162,  142,  121,   98,   74,   50,   25,
       0,  -25,  -50,  -74,  -98, -121, -142, -162,
    -181, -198, -213, -226, -237, -245, -251, -255,
    -256, -255, -251, -245, -237, -226, -213, -198,
    -181, -162, -142, -121,  -98,  -74,  -50,  -25,
};

/* Perspective unclipped wall height LUT (index = out_dist 0..15) */
static const uint16_t wall_h_lut[16] = {
    480u, 480u, 400u, 300u, 232u, 188u, 156u, 132u,
    114u, 100u,  88u,  78u,  70u,  62u,  56u,   0u,
};

/* Precomputed Q16 vertical texel step: (32 << 16) / wall_h_lut[d] (zero division!) */
static const uint32_t wall_vstep_lut[16] = {
     4369u,  4369u,  5243u,  6991u,  9039u, 11155u, 13443u, 15888u,
    18396u, 20972u, 23831u, 26887u, 29959u, 33825u, 37449u,     0u,
};

/* Hangar ceiling (0x1E2028 -> 0x111318) & blue-carpet floor (0x141A24 -> 0x22293A), 8 x 20px bands */
static const uint32_t ceil_grad[8] = {
    0x1E2028u, 0x1C1E26u, 0x1A1C23u, 0x181A21u,
    0x16181Eu, 0x14161Cu, 0x12141Au, 0x111318u,
};

static const uint32_t floor_grad[8] = {
    0x141A24u, 0x161C27u, 0x181E2Au, 0x1A202Du,
    0x1C2230u, 0x1E2533u, 0x202737u, 0x22293Au,
};

/* STTNUM 14x16 -> 19x32 horizontal sampling LUT matching STBAR 432/320 aspect */
static const uint8_t digit_sx_lut[19] = {
    0u, 0u, 1u, 2u, 2u, 3u, 4u, 5u, 5u, 6u,
    7u, 8u, 8u, 9u, 10u, 11u, 11u, 12u, 13u,
};

/* Authentic E1M1 Auto-Tour waypoints (Q4.4 centers): Hangar -> BIGDOOR2 -> Computer -> Zigzag -> BIGDOOR4 -> Exit */
#define TOUR_NUM_WPS 12u
static const uint8_t tour_wps[TOUR_NUM_WPS][2] = {
    {  56u,  88u }, /* 0: North between Hangar pillars */
    {  56u,  56u }, /* 1: North Hangar hallway (Zombieman #0) */
    {  88u,  56u }, /* 2: In front of BIGDOOR2 */
    { 120u,  40u }, /* 3: Blue Computer Room entrance */
    { 168u,  40u }, /* 4: Computer Room East (Zombieman #1) */
    { 168u,  72u }, /* 5: South toward Zigzag Room */
    { 200u,  72u }, /* 6: Zigzag corridor top */
    { 200u, 136u }, /* 7: Zigzag corridor south */
    { 184u, 136u }, /* 8: Medkit pickup */
    { 200u, 152u }, /* 9: In front of BIGDOOR4 */
    { 200u, 188u }, /* 10: Pre-Exit Room (Imp #2) */
    { 200u, 216u }, /* 11: In front of EXITDOOR */
};

typedef struct {
    uint8_t px;
    uint8_t py;
    uint8_t ang;
    uint8_t step;
    uint8_t fire_anim;
    uint8_t player_hp;
    uint8_t player_ammo;
    uint8_t hurt_flash;
    uint8_t kills;
    uint8_t door0_open;
    uint8_t door1_open;
    uint8_t medkit_taken;
    uint8_t level_win;
    uint8_t out_px;
    uint8_t out_py;
    uint8_t out_ang;
    uint8_t out_dist[E1M1_NUM_COLS];
    uint8_t out_tex[E1M1_NUM_COLS];
    uint8_t out_u[E1M1_NUM_COLS];
    uint8_t out_shade[E1M1_NUM_COLS];
    uint8_t rx[E1M1_NUM_COLS];
    uint8_t ry[E1M1_NUM_COLS];
    uint8_t ex[3];
    uint8_t ey[3];
    uint8_t ehp[3];
    uint8_t ehurt[3];
    uint8_t efire[3];
} e1m1_state_t;

typedef struct {
    int32_t  fwd_q12;
    int32_t  right_q12;
    uint32_t data_off;
    uint16_t src_w;
    uint16_t src_h;
    uint16_t height_scale_q8; /* sprite height relative to full wall height */
    uint8_t  bright;
    uint8_t  muzzle_flash;
} sprite_draw_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_buf;
static uint8_t *f1_prefix_buf;
static uint8_t *tail_buf;
static uint8_t *f1_nal_buf;

static uint8_t f1_rbsp_scratch[F1_RBSP_MAX];
static uint8_t e1m1_asset_buf[E1M1_ASSET_RAW_LEN];
static uint16_t stbar_sx_lut[STBAR_DW];

static e1m1_state_t cur_state;
static uint8_t hit_rx[E1M1_NUM_COLS];
static uint8_t hit_ry[E1M1_NUM_COLS];
static uint8_t hit_seen[E1M1_NUM_COLS];

static uint32_t ticks_done = 0u;
static uint32_t ticks_fed = 0u;
static uint32_t frames_3d = 0u;
static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static uint8_t prev_out_px = 56u;
static uint8_t prev_out_py = 136u;
static uint8_t walk_bob_phase = 0u;

/* Interactive / Auto-Tour control state (mutated only in main loop) */
static int tour_mode = 1;
static int xray_mode = 0;
static uint8_t pend_fwd = 0u;
static uint8_t pend_back = 0u;
static uint8_t pend_left = 0u;
static uint8_t pend_right = 0u;
static uint8_t pend_fire = 0u;
static uint8_t pend_use = 0u;
static uint8_t pend_rst = 0u;
static uint8_t last_step0_mask = 0u;

/* Auto-tour navigation state */
static uint8_t tour_wp = 0u;
static uint8_t tour_prev_px = 56u;
static uint8_t tour_prev_py = 136u;
static uint8_t tour_stall_cnt = 0u;
static uint8_t tour_end_wait = 0u;

static inline int32_t iabs32(int32_t v) {
    return (v >= 0) ? v : -v;
}

static uint32_t map_cell_live(uint32_t tx, uint32_t ty) {
    uint32_t cell = e1m1_map[ty & 15u][tx & 15u];
    if (cell == 5u && cur_state.door0_open) return 0u;
    if (cell == 6u && cur_state.door1_open) return 0u;
    return cell;
}

/* Precompute 320x32 -> 432x64 horizontal coordinate map once at boot (zero division) */
static void init_stbar_lut(void) {
    uint32_t sx = 0u;
    uint32_t acc = 0u;
    for (uint32_t dx = 0u; dx < STBAR_DW; dx++) {
        stbar_sx_lut[dx] = (uint16_t)sx;
        acc += E1M1_STBAR_W;
        while (acc >= STBAR_DW) {
            acc -= STBAR_DW;
            if (sx + 1u < E1M1_STBAR_W) sx++;
        }
    }
}

/* Build Annex-B Frame 1 NAL unit with live 7-bit controller state injected into
 * the 2 trailing I_PCM macroblocks (RBSP -> EBSP emulation prevention). */
static uint32_t build_frame1_nal(const uint8_t *f1_prefix, uint32_t prefix_len,
                                 uint8_t inputs_mask, uint8_t *out_nal) {
    memcpy(f1_rbsp_scratch, f1_prefix, prefix_len);
    uint32_t pos = prefix_len;

    for (uint32_t m = 0u; m < E1M1_NUM_IN_MBS; m++) {
        if (m > 0u) {
            f1_rbsp_scratch[pos++] = E1M1_INTER_MB_0;
            f1_rbsp_scratch[pos++] = E1M1_INTER_MB_1;
        }

        uint8_t qval[4] = { 0x00u, 0x00u, 0x00u, 0x00u };
        for (uint32_t p = 0u; p < E1M1_NUM_INPUTS; p++) {
            if (e1m1_in_map[p][0] == m && ((inputs_mask >> p) & 1u)) {
                uint8_t q = e1m1_in_map[p][1];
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
    f1_rbsp_scratch[pos++] = E1M1_RBSP_TRAILER;

    /* Pack RBSP into Annex-B EBSP NAL */
    uint32_t out_len = 0u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x00u;
    out_nal[out_len++] = 0x01u;
    out_nal[out_len++] = E1M1_F1_NAL_HDR;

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

static void decode_e1m1_state(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                              e1m1_state_t *st) {
    st->px           = (uint8_t)sample_nbits(y, stride, w, h, e1m1_px_xy, 8u);
    st->py           = (uint8_t)sample_nbits(y, stride, w, h, e1m1_py_xy, 8u);
    st->ang          = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ang_xy, 6u);
    st->step         = (uint8_t)sample_nbits(y, stride, w, h, e1m1_step_xy, 4u);
    st->fire_anim    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_fire_xy, 2u);
    st->player_hp    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_hp_xy, 7u);
    st->player_ammo  = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ammo_xy, 6u);
    st->hurt_flash   = (uint8_t)sample_nbits(y, stride, w, h, e1m1_hurt_xy, 2u);
    st->kills        = (uint8_t)sample_nbits(y, stride, w, h, e1m1_kills_xy, 2u);
    st->door0_open   = (uint8_t)sample_nbits(y, stride, w, h, e1m1_door0_xy, 1u);
    st->door1_open   = (uint8_t)sample_nbits(y, stride, w, h, e1m1_door1_xy, 1u);
    st->medkit_taken = (uint8_t)sample_nbits(y, stride, w, h, e1m1_medkit_xy, 1u);
    st->level_win    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_win_xy, 1u);
    st->out_px       = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_px_xy, 8u);
    st->out_py       = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_py_xy, 8u);
    st->out_ang      = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_ang_xy, 6u);

    for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
        st->out_dist[c] = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_dist_xy[c], 4u);
        st->out_tex[c]  = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_tex_xy[c], 3u);
        st->out_u[c]    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_out_u_xy[c], 4u);
        uint32_t sx = e1m1_out_shade_xy[c][0];
        uint32_t sy = e1m1_out_shade_xy[c][1];
        st->out_shade[c] = (sx < w && sy < h && y[(size_t)sy * stride + sx] >= 64u) ? 1u : 0u;
        st->rx[c] = (uint8_t)sample_nbits(y, stride, w, h, e1m1_rx_xy[c], 8u);
        st->ry[c] = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ry_xy[c], 8u);
    }

    for (uint32_t i = 0u; i < 3u; i++) {
        st->ex[i]    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ex_xy[i], 8u);
        st->ey[i]    = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ey_xy[i], 8u);
        st->ehp[i]   = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ehp_xy[i], 2u);
        st->ehurt[i] = (uint8_t)sample_nbits(y, stride, w, h, e1m1_ehurt_xy[i], 2u);
        st->efire[i] = (uint8_t)sample_nbits(y, stride, w, h, e1m1_efire_xy[i], 2u);
    }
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

/* Format Q4.4 coordinate (0.0 .. 15.9) without division; returns pixels drawn */
static uint32_t draw_q44_coord(uint32_t x, uint32_t y, uint8_t q44, uint32_t col) {
    uint32_t whole = (uint32_t)(q44 >> 4);
    uint32_t tenth = (((uint32_t)(q44 & 0x0Fu)) * 10u) >> 4;
    if (tenth > 9u) tenth = 9u;
    uint32_t dx = 0u;
    if (whole >= 10u) {
        hdmi_draw_char(&fb, x, y, '1', col, HDMI_BG_TRANSPARENT, 1u);
        dx += 8u;
        whole -= 10u;
    }
    hdmi_draw_char(&fb, x + dx,       y, (char)('0' + whole), col, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + dx + 8u,  y, '.',                 COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + dx + 16u, y, (char)('0' + tenth), col, HDMI_BG_TRANSPARENT, 1u);
    return dx + 24u;
}

/* Blit a row-major DOOM sprite scaled 2x inside the 3D viewport (clipped to VIEW bounds) */
static void blit_view_sprite_2x(int32_t dst_x, int32_t dst_y,
                                uint32_t data_off, uint32_t src_w, uint32_t src_h,
                                const uint32_t *pal) {
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;
    const uint8_t *src = &e1m1_asset_buf[data_off];

    int32_t dw = (int32_t)(src_w << 1);
    int32_t dh = (int32_t)(src_h << 1);
    int32_t x0 = (dst_x < (int32_t)VIEW_X) ? (int32_t)VIEW_X : dst_x;
    int32_t y0 = (dst_y < (int32_t)VIEW_Y) ? (int32_t)VIEW_Y : dst_y;
    int32_t x1 = dst_x + dw;
    int32_t y1 = dst_y + dh;
    if (x1 > (int32_t)(VIEW_X + VIEW_W)) x1 = (int32_t)(VIEW_X + VIEW_W);
    if (y1 > (int32_t)(VIEW_Y + VIEW_H)) y1 = (int32_t)(VIEW_Y + VIEW_H);
    if (x1 <= x0 || y1 <= y0) return;

    for (int32_t y = y0; y < y1; y++) {
        uint32_t sy = (uint32_t)(y - dst_y) >> 1;
        const uint8_t *srow = src + sy * src_w;
        volatile uint32_t *drow = base + (size_t)(uint32_t)y * pw;
        for (int32_t x = x0; x < x1; x++) {
            uint32_t sx = (uint32_t)(x - dst_x) >> 1;
            uint8_t idx = srow[sx];
            if (idx != E1M1_TRANSPARENT_IDX) {
                drow[(uint32_t)x] = pal[idx];
            }
        }
    }
}

/* Draw a depth-clipped perspective world sprite inside the 3D viewport */
static void draw_world_sprite(const sprite_draw_t *sp) {
    uint32_t fwd = (uint32_t)sp->fwd_q12;
    if (fwd < 512u) return;

    /* Horizontal projection: f_x = (VIEW_W / 2) / tan(34 deg) ~= 320 */
    int32_t neg_r = (sp->right_q12 < 0);
    uint32_t abs_r = neg_r ? (uint32_t)(-sp->right_q12) : (uint32_t)sp->right_q12;
    uint32_t dx_px = hdmi_udiv32(abs_r * 320u, fwd);
    int32_t scr_x = (int32_t)(VIEW_X + (VIEW_W >> 1)) + (neg_r ? -(int32_t)dx_px : (int32_t)dx_px);

    /* Full wall height at depth fwd (1 tile = 4096 -> 300px) */
    uint32_t wall_h = hdmi_udiv32(1228800u, fwd);
    if (wall_h > 480u) wall_h = 480u;
    if (wall_h < 12u) wall_h = 12u;

    uint32_t spr_h = (wall_h * (uint32_t)sp->height_scale_q8) >> 8;
    if (spr_h < 6u) spr_h = 6u;
    if (spr_h > 360u) spr_h = 360u;

    uint32_t spr_w = hdmi_udiv32(spr_h * (uint32_t)sp->src_w, (uint32_t)sp->src_h);
    if (spr_w < 4u) spr_w = 4u;
    if (spr_w > 360u) spr_w = 360u;

    int32_t bot_y = (int32_t)VIEW_MID_Y + (int32_t)(wall_h >> 1);
    int32_t top_y = bot_y - (int32_t)spr_h;
    int32_t left_x = scr_x - (int32_t)(spr_w >> 1);

    int32_t x0 = (left_x < (int32_t)VIEW_X) ? (int32_t)VIEW_X : left_x;
    int32_t x1 = left_x + (int32_t)spr_w;
    if (x1 > (int32_t)(VIEW_X + VIEW_W)) x1 = (int32_t)(VIEW_X + VIEW_W);
    int32_t y0 = (top_y < (int32_t)VIEW_Y) ? (int32_t)VIEW_Y : top_y;
    int32_t y1 = bot_y;
    if (y1 > (int32_t)(VIEW_Y + VIEW_H)) y1 = (int32_t)(VIEW_Y + VIEW_H);
    if (x1 <= x0 || y1 <= y0) return;

    uint32_t u_step = hdmi_udiv32((uint32_t)sp->src_w << 16, spr_w);
    uint32_t v_step = hdmi_udiv32((uint32_t)sp->src_h << 16, spr_h);
    uint32_t u_acc  = (uint32_t)(x0 - left_x) * u_step;
    uint32_t v_start = (uint32_t)(y0 - top_y) * v_step;

    const uint8_t *src = &e1m1_asset_buf[sp->data_off];
    const uint32_t *pal = sp->bright ? e1m1_pal : e1m1_pal_dark;
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;

    /* Track 24-column depth buffer index without inner-loop division */
    uint32_t rel_x = (uint32_t)(x0 - (int32_t)VIEW_X);
    uint32_t col = hdmi_udiv32(rel_x, COL_W);
    uint32_t col_rem = rel_x - col * COL_W;

    for (int32_t x = x0; x < x1; x++) {
        uint32_t sx = u_acc >> 16;
        if (sx >= sp->src_w) sx = (uint32_t)sp->src_w - 1u;
        u_acc += u_step;

        /* Occlude behind solid walls / closed doors using H.264 out_dist[col] */
        int occluded = 0;
        if (col < E1M1_NUM_COLS) {
            uint32_t d = cur_state.out_dist[col];
            if (cur_state.out_tex[col] != 0u && d < 15u) {
                uint32_t wall_depth_q12 = (d > 0u) ? ((d - 1u) * 2048u + 512u) : 0u;
                if (fwd > wall_depth_q12) occluded = 1;
            }
        }

        if (!occluded) {
            uint32_t v_acc = v_start;
            volatile uint32_t *dcol = base + (size_t)(uint32_t)y0 * pw + (uint32_t)x;
            for (int32_t y = y0; y < y1; y++) {
                uint32_t sy = v_acc >> 16;
                if (sy >= sp->src_h) sy = (uint32_t)sp->src_h - 1u;
                v_acc += v_step;
                uint8_t idx = src[sy * sp->src_w + sx];
                if (idx != E1M1_TRANSPARENT_IDX) {
                    *dcol = pal[idx];
                }
                dcol += pw;
            }
        }

        col_rem++;
        if (col_rem >= COL_W) {
            col_rem = 0u;
            col++;
        }
    }

    /* Enemy muzzle flash burst when efire > 0 (depth-clipped at sprite center column) */
    if (sp->muzzle_flash) {
        int32_t fx = scr_x;
        int32_t fy = top_y + (int32_t)((spr_h * 5u) >> 4);
        int32_t rad = (int32_t)(spr_h >> 3);
        if (rad < 4) rad = 4;
        if (rad > 22) rad = 22;

        if (fx >= (int32_t)VIEW_X && fx < (int32_t)(VIEW_X + VIEW_W)) {
            uint32_t fcol = hdmi_udiv32((uint32_t)(fx - (int32_t)VIEW_X), COL_W);
            int f_occ = 0;
            if (fcol < E1M1_NUM_COLS && cur_state.out_tex[fcol] != 0u && cur_state.out_dist[fcol] < 15u) {
                uint32_t wd = (cur_state.out_dist[fcol] > 0u)
                    ? ((uint32_t)(cur_state.out_dist[fcol] - 1u) * 2048u + 512u)
                    : 0u;
                if (fwd > wd) f_occ = 1;
            }
            if (!f_occ) {
                int32_t bx0 = fx - rad;
                int32_t by0 = fy - rad;
                int32_t bx1 = fx + rad;
                int32_t by1 = fy + rad;
                if (bx0 < (int32_t)VIEW_X) bx0 = (int32_t)VIEW_X;
                if (by0 < (int32_t)VIEW_Y) by0 = (int32_t)VIEW_Y;
                if (bx1 > (int32_t)(VIEW_X + VIEW_W)) bx1 = (int32_t)(VIEW_X + VIEW_W);
                if (by1 > (int32_t)(VIEW_Y + VIEW_H)) by1 = (int32_t)(VIEW_Y + VIEW_H);
                if (bx1 > bx0 && by1 > by0) {
                    hdmi_fill_rect(&fb, (uint32_t)bx0, (uint32_t)by0,
                                   (uint32_t)(bx1 - bx0), (uint32_t)(by1 - by0), COL_ORANGE);
                }
                int32_t ir = (rad * 5) >> 3;
                if (ir < 2) ir = 2;
                int32_t ix0 = fx - ir, iy0 = fy - ir, ix1 = fx + ir, iy1 = fy + ir;
                if (ix0 < (int32_t)VIEW_X) ix0 = (int32_t)VIEW_X;
                if (iy0 < (int32_t)VIEW_Y) iy0 = (int32_t)VIEW_Y;
                if (ix1 > (int32_t)(VIEW_X + VIEW_W)) ix1 = (int32_t)(VIEW_X + VIEW_W);
                if (iy1 > (int32_t)(VIEW_Y + VIEW_H)) iy1 = (int32_t)(VIEW_Y + VIEW_H);
                if (ix1 > ix0 && iy1 > iy0) {
                    hdmi_fill_rect(&fb, (uint32_t)ix0, (uint32_t)iy0,
                                   (uint32_t)(ix1 - ix0), (uint32_t)(iy1 - iy0), COL_YELLOW);
                }
                int32_t cr = rad >> 2;
                if (cr < 2) cr = 2;
                int32_t cx0 = fx - cr, cy0 = fy - cr, cx1 = fx + cr, cy1 = fy + cr;
                if (cx0 < (int32_t)VIEW_X) cx0 = (int32_t)VIEW_X;
                if (cy0 < (int32_t)VIEW_Y) cy0 = (int32_t)VIEW_Y;
                if (cx1 > (int32_t)(VIEW_X + VIEW_W)) cx1 = (int32_t)(VIEW_X + VIEW_W);
                if (cy1 > (int32_t)(VIEW_Y + VIEW_H)) cy1 = (int32_t)(VIEW_Y + VIEW_H);
                if (cx1 > cx0 && cy1 > cy0) {
                    hdmi_fill_rect(&fb, (uint32_t)cx0, (uint32_t)cy0,
                                   (uint32_t)(cx1 - cx0), (uint32_t)(cy1 - cy0), COL_WHITE);
                }
            }
        }
    }
}

static void render_world_sprites(void) {
    sprite_draw_t list[4];
    uint32_t count = 0u;

    uint32_t ang = cur_state.out_ang & 63u;
    int32_t fx = (int32_t)cos_q8[ang];
    int32_t fy = (int32_t)sin_q8[ang];
    int32_t px = (int32_t)cur_state.out_px;
    int32_t py = (int32_t)cur_state.out_py;

    /* 3 E1M1 Enemies: e0=Zombieman, e1=Zombieman, e2=Imp */
    for (uint32_t i = 0u; i < 3u; i++) {
        int32_t dx = (int32_t)cur_state.ex[i] - px;
        int32_t dy = (int32_t)cur_state.ey[i] - py;
        int32_t fwd = dx * fx + dy * fy;
        if (fwd < 512) continue;

        sprite_draw_t *sp = &list[count++];
        sp->fwd_q12   = fwd;
        sp->right_q12 = dx * (-fy) + dy * fx;
        sp->muzzle_flash = (cur_state.ehp[i] > 0u && cur_state.efire[i] > 0u) ? 1u : 0u;
        sp->bright = (fwd < 18432 || cur_state.ehurt[i] > 0u || sp->muzzle_flash) ? 1u : 0u;

        if (i < 2u) {
            /* Zombieman */
            if (cur_state.ehp[i] == 0u) {
                sp->data_off = E1M1_POSSL_OFF;
                sp->src_w    = E1M1_POSSL_W;
                sp->src_h    = E1M1_POSSL_H;
                sp->height_scale_q8 = 88u;
            } else if (cur_state.ehurt[i] > 0u) {
                sp->data_off = E1M1_POSSG_OFF;
                sp->src_w    = E1M1_POSSG_W;
                sp->src_h    = E1M1_POSSG_H;
                sp->height_scale_q8 = 224u;
            } else {
                sp->data_off = E1M1_POSSA_OFF;
                sp->src_w    = E1M1_POSSA_W;
                sp->src_h    = E1M1_POSSA_H;
                sp->height_scale_q8 = 224u;
            }
        } else {
            /* Imp */
            if (cur_state.ehp[i] == 0u) {
                sp->data_off = E1M1_TROOM_OFF;
                sp->src_w    = E1M1_TROOM_W;
                sp->src_h    = E1M1_TROOM_H;
                sp->height_scale_q8 = 96u;
            } else if (cur_state.ehurt[i] > 0u) {
                sp->data_off = E1M1_TROOG_OFF;
                sp->src_w    = E1M1_TROOG_W;
                sp->src_h    = E1M1_TROOG_H;
                sp->height_scale_q8 = 232u;
            } else {
                sp->data_off = E1M1_TROOA_OFF;
                sp->src_w    = E1M1_TROOA_W;
                sp->src_h    = E1M1_TROOA_H;
                sp->height_scale_q8 = 232u;
            }
        }
    }

    /* Medkit (MEDIA0) at (184, 136) when not yet taken */
    if (!cur_state.medkit_taken) {
        int32_t dx = MEDKIT_X - px;
        int32_t dy = MEDKIT_Y - py;
        int32_t fwd = dx * fx + dy * fy;
        if (fwd >= 512) {
            sprite_draw_t *sp = &list[count++];
            sp->fwd_q12   = fwd;
            sp->right_q12 = dx * (-fy) + dy * fx;
            sp->data_off  = E1M1_MEDIA_OFF;
            sp->src_w     = E1M1_MEDIA_W;
            sp->src_h     = E1M1_MEDIA_H;
            sp->height_scale_q8 = 84u;
            sp->bright = (fwd < 18432) ? 1u : 0u;
            sp->muzzle_flash = 0u;
        }
    }

    /* Insertion sort farthest-to-nearest (descending fwd_q12) */
    for (uint32_t i = 1u; i < count; i++) {
        sprite_draw_t key = list[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && list[j].fwd_q12 < key.fwd_q12) {
            list[j + 1] = list[j];
            j--;
        }
        list[j + 1] = key;
    }

    for (uint32_t i = 0u; i < count; i++) {
        draw_world_sprite(&list[i]);
    }
}

static void render_3d_viewport(void) {
    /* Outer viewport border */
    hdmi_draw_rect(&fb, VIEW_X - 1u, VIEW_Y - 1u, VIEW_W + 2u, VIEW_H + 2u, COL_BORDER);

    /* Hangar ceiling (8 x 20px = 160px) & blue-carpet floor (8 x 20px = 160px) */
    for (uint32_t b = 0u; b < 8u; b++) {
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y + b * 20u, VIEW_W, 20u, ceil_grad[b]);
        hdmi_fill_rect(&fb, VIEW_X, VIEW_MID_Y + b * 20u, VIEW_W, 20u, floor_grad[b]);
    }

    /* 24 genuine 1993 DOOM1.WAD textured wall columns (18px wide: 9px u_lo + 9px u_hi) */
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;

    for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
        uint32_t tex   = cur_state.out_tex[c];
        uint32_t dist  = cur_state.out_dist[c];
        uint32_t shade = cur_state.out_shade[c];
        if (tex == 0u || tex > E1M1_TEX_COUNT || dist >= 15u) continue;

        uint32_t h = wall_h_lut[dist];
        if (h == 0u) continue;

        int32_t raw_top = (int32_t)VIEW_MID_Y - (int32_t)(h >> 1);
        int32_t y0 = (raw_top < (int32_t)VIEW_Y) ? (int32_t)VIEW_Y : raw_top;
        int32_t y1 = raw_top + (int32_t)h;
        if (y1 > (int32_t)(VIEW_Y + VIEW_H)) y1 = (int32_t)(VIEW_Y + VIEW_H);
        if (y1 <= y0) continue;

        uint32_t vstep = wall_vstep_lut[dist];
        uint32_t v_acc = (uint32_t)(y0 - raw_top) * vstep;

        uint32_t u_lo = ((uint32_t)cur_state.out_u[c] & 15u) << 1;
        uint32_t u_hi = u_lo + 1u;
        const uint8_t *tex_base = &e1m1_asset_buf[E1M1_TEX_OFF + (tex - 1u) * E1M1_TEX_STRIDE];
        const uint8_t *col_lo_src = tex_base + u_lo * E1M1_TEX_H;
        const uint8_t *col_hi_src = tex_base + u_hi * E1M1_TEX_H;
        const uint32_t *pal = (shade == 0u && dist < 10u) ? e1m1_pal : e1m1_pal_dark;

        uint32_t cx = VIEW_X + c * COL_W;
        volatile uint32_t *drow = base + (size_t)(uint32_t)y0 * pw + cx;

        for (int32_t y = y0; y < y1; y++) {
            uint32_t v32 = v_acc >> 16;
            if (v32 >= E1M1_TEX_H) v32 = E1M1_TEX_H - 1u;
            v_acc += vstep;

            uint32_t rgb_lo = pal[col_lo_src[v32]];
            uint32_t rgb_hi = pal[col_hi_src[v32]];
            drow[0]  = rgb_lo; drow[1]  = rgb_lo; drow[2]  = rgb_lo;
            drow[3]  = rgb_lo; drow[4]  = rgb_lo; drow[5]  = rgb_lo;
            drow[6]  = rgb_lo; drow[7]  = rgb_lo; drow[8]  = rgb_lo;
            drow[9]  = rgb_hi; drow[10] = rgb_hi; drow[11] = rgb_hi;
            drow[12] = rgb_hi; drow[13] = rgb_hi; drow[14] = rgb_hi;
            drow[15] = rgb_hi; drow[16] = rgb_hi; drow[17] = rgb_hi;
            drow += pw;
        }
    }

    /* Depth-clipped real DOOM1.WAD sprites (Zombiemen, Imp, Medkit) */
    render_world_sprites();

    /* Center crosshair at (224, 186) */
    uint32_t mid_x = VIEW_X + (VIEW_W >> 1);
    hdmi_draw_hline(&fb, mid_x - 8u, VIEW_MID_Y, 6u, COL_TEXT);
    hdmi_draw_hline(&fb, mid_x + 3u, VIEW_MID_Y, 6u, COL_TEXT);
    hdmi_draw_vline(&fb, mid_x, VIEW_MID_Y - 8u, 6u, COL_TEXT);
    hdmi_draw_vline(&fb, mid_x, VIEW_MID_Y + 3u, 6u, COL_TEXT);
    hdmi_fill_rect(&fb, mid_x, VIEW_MID_Y, 1u, 1u, COL_WHITE);

    /* Genuine 1993 Doomguy Pistol (2x scaled, bottom-center, H.264 fire_anim driven) */
    static const int8_t bob_lut[4] = { 0, 3, 0, -3 };
    int32_t bob = (int32_t)bob_lut[walk_bob_phase & 3u];
    int32_t view_bot = (int32_t)(VIEW_Y + VIEW_H);

    if (cur_state.fire_anim > 0u) {
        int32_t recoil = (cur_state.fire_anim >= 2u) ? 5 : 2;
        int32_t gun_x = (int32_t)mid_x - (int32_t)E1M1_PISGB_W;
        int32_t gun_y = view_bot - (int32_t)(E1M1_PISGB_H << 1) + 4 + bob + recoil;
        int32_t fl_x  = (int32_t)mid_x - (int32_t)E1M1_PISFA_W;
        int32_t fl_y  = gun_y - (int32_t)(E1M1_PISFA_H << 1) + 18;
        blit_view_sprite_2x(fl_x, fl_y, E1M1_PISFA_OFF, E1M1_PISFA_W, E1M1_PISFA_H, e1m1_pal);
        blit_view_sprite_2x(gun_x, gun_y, E1M1_PISGB_OFF, E1M1_PISGB_W, E1M1_PISGB_H, e1m1_pal);
    } else {
        int32_t gun_x = (int32_t)mid_x - (int32_t)E1M1_PISGA_W;
        int32_t gun_y = view_bot - (int32_t)(E1M1_PISGA_H << 1) + 4 + bob;
        blit_view_sprite_2x(gun_x, gun_y, E1M1_PISGA_OFF, E1M1_PISGA_W, E1M1_PISGA_H, e1m1_pal);
    }

    /* Red damage border flash when hurt_flash > 0 */
    if (cur_state.hurt_flash > 0u) {
        uint32_t bw = (cur_state.hurt_flash >= 2u) ? 6u : 3u;
        uint32_t col = (cur_state.hurt_flash >= 2u) ? COL_CRIMSON : COL_CRIMSON_DK;
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y, VIEW_W, bw, col);
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y + VIEW_H - bw, VIEW_W, bw, col);
        hdmi_fill_rect(&fb, VIEW_X, VIEW_Y, bw, VIEW_H, col);
        hdmi_fill_rect(&fb, VIEW_X + VIEW_W - bw, VIEW_Y, bw, VIEW_H, col);
    }

    /* Interactive Context / Outcome Prompt Banner near top of 3D view */
    int32_t px = (int32_t)cur_state.out_px;
    int32_t py = (int32_t)cur_state.out_py;
    int near_d0   = (!cur_state.door0_open && iabs32(px - DOOR0_X) < 36 && iabs32(py - DOOR0_Y) < 36);
    int near_d1   = (!cur_state.door1_open && iabs32(px - DOOR1_X) < 36 && iabs32(py - DOOR1_Y) < 36);
    int near_exit = (iabs32(px - EXIT_X) < 36 && iabs32(py - EXIT_Y) < 36);

    if (cur_state.level_win) {
        draw_pill(VIEW_X + 76u, VIEW_Y + 8u, 280u, 20u,
                  "E1M1 HANGAR CLEARED! [R] RESTART",
                  COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    } else if (cur_state.player_hp == 0u) {
        draw_pill(VIEW_X + 120u, VIEW_Y + 8u, 192u, 20u,
                  "YOU DIED! [R] RESPAWN",
                  COL_CRIMSON_DK, COL_CRIMSON_HI, COL_WHITE);
    } else if (near_d0 || near_d1) {
        draw_pill(VIEW_X + 148u, VIEW_Y + 8u, 136u, 18u,
                  "[E] OPEN DOOR",
                  COL_AMBER_BG, COL_AMBER, COL_AMBER_HI);
    } else if (near_exit) {
        draw_pill(VIEW_X + 140u, VIEW_Y + 8u, 152u, 18u,
                  "[E] EXIT HANGAR",
                  COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    }
}

/* Blit one STTNUM red DOOM digit scaled to 19x32 (matching STBAR 432x64 aspect) */
static void blit_stbar_digit(uint32_t dst_x, uint32_t dst_y, uint32_t digit) {
    if (digit > 9u) digit = 9u;
    const uint8_t *src = &e1m1_asset_buf[E1M1_STTNUM_OFF(digit)];
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;

    for (uint32_t dy = 0u; dy < 32u; dy++) {
        const uint8_t *srow = src + (dy >> 1) * E1M1_DIGIT_W;
        volatile uint32_t *drow = base + (size_t)(dst_y + dy) * pw + dst_x;
        for (uint32_t dx = 0u; dx < 19u; dx++) {
            uint8_t idx = srow[digit_sx_lut[dx]];
            if (idx != E1M1_TRANSPARENT_IDX) {
                drow[dx] = e1m1_pal[idx];
            }
        }
    }
}

/* Right-aligned 1..3 digit red DOOM counter on STBAR (zero division!) */
static void draw_stbar_number(uint32_t right_x, uint32_t y, uint32_t val) {
    if (val > 999u) val = 999u;
    uint32_t hundreds = 0u;
    uint32_t tens = 0u;
    uint32_t rem = val;
    while (rem >= 100u) { rem -= 100u; hundreds++; }
    while (rem >= 10u)  { rem -= 10u;  tens++; }

    uint32_t x = right_x - 19u;
    blit_stbar_digit(x, y, rem);
    if (val >= 10u) {
        x -= 19u;
        blit_stbar_digit(x, y, tens);
    }
    if (val >= 100u) {
        x -= 19u;
        blit_stbar_digit(x, y, hundreds);
    }
}

static void render_doom_stbar(void) {
    hdmi_draw_rect(&fb, STBAR_X - 1u, STBAR_Y - 1u, STBAR_DW + 2u, STBAR_DH + 2u, COL_BORDER);

    /* 1. Blit genuine DOOM1.WAD STBAR scaled 320x32 -> 432x64 (zero division!) */
    volatile uint32_t *base = fb_back_ptr();
    uint32_t pw = fb.pitch_words;
    const uint8_t *st_src = &e1m1_asset_buf[E1M1_STBAR_OFF];

    for (uint32_t dy = 0u; dy < STBAR_DH; dy++) {
        const uint8_t *srow = st_src + (dy >> 1) * E1M1_STBAR_W;
        volatile uint32_t *drow = base + (size_t)(STBAR_Y + dy) * pw + STBAR_X;
        for (uint32_t dx = 0u; dx < STBAR_DW; dx++) {
            drow[dx] = e1m1_pal[srow[stbar_sx_lut[dx]]];
        }
    }

    /* 2. Blit genuine Doomguy Face (24x28 -> 48x56 at 2x) centered in STBAR face box */
    uint32_t face_off = E1M1_STFST01_OFF;
    if (cur_state.player_hp == 0u) {
        face_off = E1M1_STFDEAD0_OFF;
    } else if (cur_state.hurt_flash > 0u) {
        face_off = E1M1_STFOUCH0_OFF;
    } else if (cur_state.player_hp < 35u) {
        face_off = E1M1_STFST21_OFF;
    } else if (cur_state.player_hp < 70u) {
        face_off = E1M1_STFST11_OFF;
    }
    const uint8_t *f_src = &e1m1_asset_buf[face_off];
    uint32_t fx0 = STBAR_X + 192u; /* centered at 8 + 216 = 224 */
    uint32_t fy0 = STBAR_Y + 4u;
    for (uint32_t dy = 0u; dy < (E1M1_FACE_H << 1); dy++) {
        const uint8_t *srow = f_src + (dy >> 1) * E1M1_FACE_W;
        volatile uint32_t *drow = base + (size_t)(fy0 + dy) * pw + fx0;
        for (uint32_t dx = 0u; dx < (E1M1_FACE_W << 1); dx++) {
            uint8_t idx = srow[dx >> 1];
            if (idx != E1M1_TRANSPARENT_IDX) {
                drow[dx] = e1m1_pal[idx];
            }
        }
    }

    /* 3. Genuine STTNUM0..9 red DOOM digits for AMMO, HEALTH, and KILLS */
    draw_stbar_number(STBAR_X + 59u,  STBAR_Y + 6u, (uint32_t)cur_state.player_ammo);
    draw_stbar_number(STBAR_X + 121u, STBAR_Y + 6u, (uint32_t)cur_state.player_hp);

    /* Relabel 3rd numeric well ("ARMOR" -> "KILLS") and draw red DOOM kill count */
    hdmi_fill_rect(&fb, STBAR_X + 248u, STBAR_Y + 46u, 56u, 13u, 0x3B3B3Bu);
    hdmi_draw_text(&fb, STBAR_X + 256u, STBAR_Y + 49u, "KILLS", COL_AMBER_HI, HDMI_BG_TRANSPARENT, 1u);
    draw_stbar_number(STBAR_X + 286u, STBAR_Y + 6u, (uint32_t)cur_state.kills);
}

static void render_pin_strip(void) {
    /* Compact H.264 Input Pin / Status Strip (x=8..439, y=415..451) */
    hdmi_fill_rect(&fb, 8u, 415u, 432u, 37u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 415u, 432u, 37u, COL_BORDER);

    /* Row 1: 7 live I_PCM input pills + DOORS + EXIT */
    static const char *const pin_lbl[7] = { "W", "S", "A", "D", "F", "E", "R" };
    for (uint32_t p = 0u; p < 7u; p++) {
        int active = ((last_step0_mask >> p) & 1u) != 0u;
        uint32_t bg = COL_CARD_INNER, brd = COL_BORDER, fg = COL_TEXT_MUTED;
        if (active) {
            if (p == 4u) {
                bg = COL_AMBER_BG; brd = COL_AMBER; fg = COL_AMBER_HI;
            } else if (p == 5u) {
                bg = COL_XRAY_BG; brd = COL_CYAN; fg = COL_CYAN_HI;
            } else if (p == 6u) {
                bg = COL_CRIMSON_DK; brd = COL_CRIMSON_HI; fg = COL_WHITE;
            } else {
                bg = COL_EMERALD_BG; brd = COL_EMERALD_HI; fg = COL_WHITE;
            }
        }
        draw_pill(12u + p * 22u, 419u, 20u, 14u, pin_lbl[p], bg, brd, fg);
    }

    hdmi_draw_text(&fb, 169u, 422u, "DOORS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_pill(219u, 419u, 72u, 14u, "BIGDOOR2",
              cur_state.door0_open ? COL_EMERALD_BG : COL_AMBER_BG,
              cur_state.door0_open ? COL_EMERALD_HI : COL_AMBER,
              cur_state.door0_open ? COL_WHITE      : COL_AMBER_HI);
    draw_pill(294u, 419u, 72u, 14u, "BIGDOOR4",
              cur_state.door1_open ? COL_EMERALD_BG : COL_AMBER_BG,
              cur_state.door1_open ? COL_EMERALD_HI : COL_AMBER,
              cur_state.door1_open ? COL_WHITE      : COL_AMBER_HI);
    draw_pill(369u, 419u, 66u, 14u, "EXIT",
              cur_state.level_win ? COL_EMERALD_BG : COL_CARD_INNER,
              cur_state.level_win ? COL_EMERALD_HI : COL_BORDER,
              cur_state.level_win ? COL_WHITE      : COL_TEXT_MUTED);

    /* Row 2: Live POS / ANG / STEP / MEDKIT */
    uint32_t cx = 14u;
    hdmi_draw_text(&fb, cx, 438u, "POS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx += 32u;
    cx += draw_q44_coord(cx, 438u, cur_state.out_px, COL_CYAN);
    hdmi_draw_char(&fb, cx, 438u, ',', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    cx += 8u;
    cx += draw_q44_coord(cx, 438u, cur_state.out_py, COL_CYAN);

    uint32_t deg = ((uint32_t)cur_state.out_ang * 45u) >> 3;
    hdmi_draw_text(&fb, 134u, 438u, "ANG:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 166u, 438u, deg, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 206u, 438u, "STEP:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t sc = hdmi_draw_uint(&fb, 246u, 438u, (uint32_t)cur_state.step, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 246u + sc * 8u, 438u, "/16", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 304u, 438u, "MED:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 336u, 438u,
                   cur_state.medkit_taken ? "TAKEN" : "READY",
                   cur_state.medkit_taken ? COL_TEXT_MUTED : COL_EMERALD_HI,
                   HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 390u, 438u, "K:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 406u, 438u, (char)('0' + (cur_state.kills & 3u)), COL_CRIMSON_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 414u, 438u, "/3", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
}

static void render_automap(void) {
    hdmi_draw_text(&fb, MAP_X, 27u, "E1M1 AUTOMAP + 24 RAYS", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, MAP_X - 1u, MAP_Y - 1u, MAP_W + 2u, MAP_H + 2u, COL_BORDER);

    /* 16x16 E1M1 grid (11x11 px per tile) */
    for (uint32_t ty = 0u; ty < 16u; ty++) {
        for (uint32_t tx = 0u; tx < 16u; tx++) {
            uint8_t raw = e1m1_map[ty][tx];
            uint32_t rx = MAP_X + tx * MAP_TILE;
            uint32_t ry = MAP_Y + ty * MAP_TILE;

            if (raw == 0u) {
                hdmi_fill_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, COL_BG);
                hdmi_draw_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, 0x0D1526u);
            } else if (raw == 5u && cur_state.door0_open) {
                hdmi_fill_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, COL_BG);
                hdmi_draw_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, COL_EMERALD_HI);
            } else if (raw == 6u && cur_state.door1_open) {
                hdmi_fill_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, COL_BG);
                hdmi_draw_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, COL_EMERALD_HI);
            } else {
                uint32_t col = 0x5C4D36u, hi = 0x7A6648u;
                if (raw == 2u) {
                    col = 0x454B32u; hi = 0x626A48u; /* BROWNGRN */
                } else if (raw == 3u) {
                    col = 0x1E3A8Au; hi = 0x3B82F6u; /* COMPTILE */
                } else if (raw == 4u) {
                    col = 0x5C3420u; hi = 0x7E492Eu; /* BROWN1 */
                } else if (raw == 5u || raw == 6u) {
                    col = 0xB45309u; hi = 0xFBBF24u; /* Closed BIGDOOR */
                } else if (raw == 7u) {
                    col = 0x059669u; hi = 0x6EE7B7u; /* EXITDOOR */
                }
                hdmi_fill_rect(&fb, rx, ry, MAP_TILE, MAP_TILE, col);
                hdmi_draw_rect(&fb, rx + 1u, ry + 1u, MAP_TILE - 2u, MAP_TILE - 2u, hi);
            }
        }
    }

    /* Medkit '+' icon at (184, 136) when untaken */
    if (!cur_state.medkit_taken) {
        uint32_t mx = MAP_X + (((uint32_t)MEDKIT_X * MAP_TILE) >> 4);
        uint32_t my = MAP_Y + (((uint32_t)MEDKIT_Y * MAP_TILE) >> 4);
        hdmi_fill_rect(&fb, mx - 3u, my - 3u, 7u, 7u, COL_WHITE);
        hdmi_draw_hline(&fb, mx - 2u, my, 5u, COL_CRIMSON);
        hdmi_draw_vline(&fb, mx, my - 2u, 5u, COL_CRIMSON);
    }

    /* Live player position in minimap pixel coords: (coord * 11) >> 4 */
    int32_t pmx = (int32_t)MAP_X + (int32_t)(((uint32_t)cur_state.px * MAP_TILE) >> 4);
    int32_t pmy = (int32_t)MAP_Y + (int32_t)(((uint32_t)cur_state.py * MAP_TILE) >> 4);

    /* 24 live H.264 ray beams (step-by-step live in X-Ray mode!) */
    for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
        uint32_t rrx = xray_mode ? cur_state.rx[c] : hit_rx[c];
        uint32_t rry = xray_mode ? cur_state.ry[c] : hit_ry[c];
        int32_t rmx = (int32_t)MAP_X + (int32_t)((rrx * MAP_TILE) >> 4);
        int32_t rmy = (int32_t)MAP_Y + (int32_t)((rry * MAP_TILE) >> 4);
        uint32_t ray_col = (c == 12u) ? COL_CYAN : 0x0369A1u;
        draw_line_clipped(pmx, pmy, rmx, rmy,
                          (int32_t)MAP_X, (int32_t)MAP_Y,
                          (int32_t)(MAP_X + MAP_W - 1u), (int32_t)(MAP_Y + MAP_H - 1u),
                          ray_col);

        uint32_t dot_col = (xray_mode || !hit_seen[c]) ? COL_CYAN_HI : COL_YELLOW;
        int32_t dx = rmx - 1;
        int32_t dy = rmy - 1;
        if (dx < (int32_t)MAP_X) dx = (int32_t)MAP_X;
        if (dy < (int32_t)MAP_Y) dy = (int32_t)MAP_Y;
        if (dx > (int32_t)(MAP_X + MAP_W - 3u)) dx = (int32_t)(MAP_X + MAP_W - 3u);
        if (dy > (int32_t)(MAP_Y + MAP_H - 3u)) dy = (int32_t)(MAP_Y + MAP_H - 3u);
        hdmi_fill_rect(&fb, (uint32_t)dx, (uint32_t)dy, 2u, 2u, dot_col);
    }

    /* All 3 Enemies: alive Z/I in red/orange, dead X in dark gray */
    for (uint32_t i = 0u; i < 3u; i++) {
        int32_t emx = (int32_t)MAP_X + (int32_t)(((uint32_t)cur_state.ex[i] * MAP_TILE) >> 4);
        int32_t emy = (int32_t)MAP_Y + (int32_t)(((uint32_t)cur_state.ey[i] * MAP_TILE) >> 4);
        int32_t bx = emx - 4;
        int32_t by = emy - 4;
        if (bx < (int32_t)MAP_X) bx = (int32_t)MAP_X;
        if (by < (int32_t)MAP_Y) by = (int32_t)MAP_Y;
        if (bx > (int32_t)(MAP_X + MAP_W - 9u)) bx = (int32_t)(MAP_X + MAP_W - 9u);
        if (by > (int32_t)(MAP_Y + MAP_H - 9u)) by = (int32_t)(MAP_Y + MAP_H - 9u);

        if (cur_state.ehp[i] > 0u) {
            uint32_t bg = (i < 2u) ? COL_CRIMSON : COL_ORANGE;
            if (cur_state.efire[i] > 0u) bg = COL_YELLOW;
            hdmi_fill_rect(&fb, (uint32_t)bx, (uint32_t)by, 9u, 9u, bg);
            hdmi_draw_char(&fb, (uint32_t)bx + 1u, (uint32_t)by + 1u,
                           (i < 2u) ? 'Z' : 'I',
                           (cur_state.efire[i] > 0u) ? COL_BG : COL_WHITE,
                           HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_fill_rect(&fb, (uint32_t)bx + 1u, (uint32_t)by + 1u, 7u, 7u, 0x1E293Bu);
            hdmi_draw_char(&fb, (uint32_t)bx + 1u, (uint32_t)by + 1u,
                           'X', COL_TEXT_MUTED, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* Player facing arrow + bright white 5x5 marker */
    uint32_t pang = cur_state.ang & 63u;
    int32_t ax = pmx + (((int32_t)cos_q8[pang] * 10) >> 8);
    int32_t ay = pmy + (((int32_t)sin_q8[pang] * 10) >> 8);
    draw_line_clipped(pmx, pmy, ax, ay,
                      (int32_t)MAP_X, (int32_t)MAP_Y,
                      (int32_t)(MAP_X + MAP_W - 1u), (int32_t)(MAP_Y + MAP_H - 1u),
                      COL_EMERALD_HI);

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

    /* ---- 1. Top Header Bar (y=0..23) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 23u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 23u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 6u, 8u, "DOOM1.WAD ", COL_CRIMSON_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 86u, 8u, "E1M1: HANGAR", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 182u, 8u, " // H.264 SILICON (19K GATES)", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    if (cur_state.level_win) {
        draw_pill(420u, 4u, 80u, 16u, "VICTORY!", COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    } else if (cur_state.player_hp == 0u) {
        draw_pill(420u, 4u, 80u, 16u, "DEAD", COL_CRIMSON_DK, COL_CRIMSON_HI, COL_WHITE);
    } else if (xray_mode) {
        draw_pill(420u, 4u, 80u, 16u, "RAY X-RAY", COL_XRAY_BG, COL_CYAN, COL_CYAN_HI);
    } else if (tour_mode) {
        draw_pill(420u, 4u, 80u, 16u, "AUTO-TOUR", COL_EMERALD_BG, COL_EMERALD_HI, COL_WHITE);
    } else {
        draw_pill(420u, 4u, 80u, 16u, "LIVE PLAY", COL_CRIMSON_DK, COL_CRIMSON_HI, COL_WHITE);
    }

    hdmi_draw_text(&fb, 504u, 8u, "3D:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 528u, 8u, frames_3d, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 572u, 8u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 604u, 8u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Left Main 3D Viewport + DOOM STBAR + Input Pin Strip ---- */
    render_3d_viewport();
    render_doom_stbar();
    render_pin_strip();

    /* ---- 3. Right Sidebar (x=446..633) ---- */
    render_automap();

    /* Live Raw 640x432 H.264 Silicon Frame (176x119 px) */
    hdmi_draw_text(&fb, 452u, 221u, "RAW H.264 SILICON", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, 451u, 231u, 178u, 121u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 452u, 232u, 176u, 119u,
                         y, stride, w, h,
                         E1M1_STATE_ROWS_PX, E1M1_STATE_ROWS_PX);
    } else {
        hdmi_fill_rect(&fb, 452u, 232u, 176u, 119u, COL_CARD_INNER);
    }

    /* Compact Hardware Specs Card (x=446..633, y=358..451) */
    hdmi_fill_rect(&fb, 446u, 358u, 188u, 94u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 446u, 358u, 188u, 94u, COL_BORDER);
    hdmi_draw_text(&fb, 451u, 366u, "H.264 640x432 32f/step", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 451u, 383u, 6u, 8u, COL_EMERALD);
    hdmi_draw_text(&fb, 461u, 383u, "19,097 NOT/NOR GATES", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 451u, 400u, 6u, 8u, COL_CYAN);
    hdmi_draw_text(&fb, 461u, 400u, "1,249 FFs|7 I_PCM", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 451u, 418u, "0 ARM GAME LOGIC!", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 451u, 435u, "PRESS W/A/S/D TO PLAY", COL_AMBER_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 4. Bottom Footer (y=456..479) ---- */
    hdmi_draw_hline(&fb, 0u, 456u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 457u, 640u, 23u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 60u, 464u,
                   "MOVE:[W/S] TURN:[A/D] FIRE:[F/SPC] USE:[E] [T]TOUR [X]XRAY [R]RST",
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
    uint32_t sub  = frame_idx & (E1M1_LOOP_FRAMES - 1u);
    if (sub != 0u) return;

    ticks_done = tick;
    decode_e1m1_state(y, stride, w, h, &cur_state);

    /* Track live H.264 ray march endpoints respecting live open doors */
    if (tick == 0u) {
        for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
            hit_rx[c] = cur_state.px;
            hit_ry[c] = cur_state.py;
            hit_seen[c] = 0u;
        }
        prev_out_px = cur_state.out_px;
        prev_out_py = cur_state.out_py;
    } else if (cur_state.step == 1u) {
        for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
            hit_rx[c] = cur_state.rx[c];
            hit_ry[c] = cur_state.ry[c];
            hit_seen[c] = 0u;
        }
    } else if (cur_state.step >= 2u) {
        for (uint32_t c = 0u; c < E1M1_NUM_COLS; c++) {
            if (!hit_seen[c]) {
                uint8_t rx = cur_state.rx[c];
                uint8_t ry = cur_state.ry[c];
                hit_rx[c] = rx;
                hit_ry[c] = ry;
                if (map_cell_live((uint32_t)(rx >> 4), (uint32_t)(ry >> 4)) != 0u) {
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
        printk("E1M1_TICK: tick=%u 3d=%u pos=(%u,%u) ang=%u hp=%u ammo=%u kills=%u d0=%u d1=%u win=%u c_dist=%u c_tex=%u fps=%u ms=%u\n",
               tick, frames_3d,
               (uint32_t)cur_state.out_px, (uint32_t)cur_state.out_py,
               (uint32_t)cur_state.out_ang,
               (uint32_t)cur_state.player_hp, (uint32_t)cur_state.player_ammo,
               (uint32_t)cur_state.kills,
               (uint32_t)cur_state.door0_open, (uint32_t)cur_state.door1_open,
               (uint32_t)cur_state.level_win,
               (uint32_t)cur_state.out_dist[12], (uint32_t)cur_state.out_tex[12],
               current_fps, ms);
    }
}

/* Poll UART strictly from main loop (never inside MMAL callbacks). */
static void poll_uart_keys(void) {
    while (uart_has_data()) {
        uint8_t k = uart_get8();
        if (k == 'w' || k == 'W') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_fwd = 1u;
            pend_back = 0u;
        } else if (k == 's' || k == 'S') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_back = 1u;
            pend_fwd = 0u;
        } else if (k == 'a' || k == 'A') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_left = 1u;
            pend_right = 0u;
        } else if (k == 'd' || k == 'D') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_right = 1u;
            pend_left = 0u;
        } else if (k == 'f' || k == 'F' || k == ' ') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_fire = 1u;
        } else if (k == 'e' || k == 'E') {
            if (tour_mode) {
                tour_mode = 0;
                printk("E1M1: LIVE PLAY takeover\n");
            }
            pend_use = 1u;
        } else if (k == 't' || k == 'T') {
            tour_mode = !tour_mode;
            pend_fwd = pend_back = pend_left = pend_right = pend_fire = pend_use = 0u;
            tour_stall_cnt = 0u;
            tour_end_wait = 0u;
            printk("E1M1: tour_mode=%d\n", tour_mode);
        } else if (k == 'x' || k == 'X') {
            xray_mode = !xray_mode;
            printk("E1M1: xray_mode=%d\n", xray_mode);
        } else if (k == 'r' || k == 'R') {
            pend_rst = 1u;
            pend_fwd = pend_back = pend_left = pend_right = pend_fire = pend_use = 0u;
            tour_wp = 0u;
            tour_stall_cnt = 0u;
            tour_end_wait = 0u;
            printk("E1M1: hardware reset pulsed\n");
        }
    }
}

/* Pure-integer atan2 returning 6-bit angle 0..63 (0=+X East, 16=+Y South, 32=-X West, 48=-Y North) */
static uint8_t atan2_64(int32_t dy, int32_t dx) {
    static const uint32_t tan_thresh[8] = {
        50u, 152u, 257u, 368u, 490u, 629u, 792u, 991u,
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

    uint32_t q_ang = swap ? (16u - oct) : oct;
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

static int32_t angle_diff_64(uint8_t target, uint8_t current) {
    int32_t diff = (int32_t)((target - current) & 63u);
    if (diff >= 32) diff -= 64;
    return diff;
}

/* Autonomous E1M1 player driving ONLY the 7 hardware input pins */
static uint8_t compute_tour_inputs(void) {
    /* Reset gracefully after showcasing victory or death banner */
    if (cur_state.level_win || cur_state.player_hp == 0u) {
        tour_end_wait++;
        if (tour_end_wait >= 18u) {
            tour_end_wait = 0u;
            tour_wp = 0u;
            tour_stall_cnt = 0u;
            return PIN_RST;
        }
        return 0u;
    }
    tour_end_wait = 0u;

    int32_t px = (int32_t)cur_state.px;
    int32_t py = (int32_t)cur_state.py;

    /* Engage visible alive enemies in the current room first */
    int target_e = -1;
    if (cur_state.ehp[0] > 0u && py <= 108) {
        target_e = 0;
    } else if (cur_state.ehp[1] > 0u && cur_state.door0_open && px >= 104) {
        target_e = 1;
    } else if (cur_state.ehp[2] > 0u && cur_state.door1_open && py >= 164) {
        target_e = 2;
    }

    if (target_e >= 0) {
        int32_t edx = (int32_t)cur_state.ex[target_e] - px;
        int32_t edy = (int32_t)cur_state.ey[target_e] - py;
        uint8_t tang = atan2_64(edy, edx);
        int32_t diff = angle_diff_64(tang, cur_state.ang);
        uint8_t mask = 0u;
        if (diff > 2) {
            mask |= PIN_RIGHT;
        } else if (diff < -2) {
            mask |= PIN_LEFT;
        } else {
            if (cur_state.fire_anim == 0u && cur_state.player_ammo > 0u) {
                mask |= PIN_FIRE;
            }
            if (iabs32(edx) > 48 || iabs32(edy) > 48) {
                mask |= PIN_FWD;
            }
        }
        tour_prev_px = cur_state.px;
        tour_prev_py = cur_state.py;
        return mask;
    }

    /* Advance waypoint when within 8 Q4.4 units (0.5 tile) */
    int32_t tx = (int32_t)tour_wps[tour_wp][0];
    int32_t ty = (int32_t)tour_wps[tour_wp][1];
    int32_t dx = tx - px;
    int32_t dy = ty - py;

    if (iabs32(dx) <= 8 && iabs32(dy) <= 8) {
        /* Door & exit interaction waypoints */
        if (tour_wp == 2u && !cur_state.door0_open) {
            int32_t d = angle_diff_64(0u, cur_state.ang);
            if (d > 2) return PIN_RIGHT;
            if (d < -2) return PIN_LEFT;
            return PIN_USE;
        }
        if (tour_wp == 9u && !cur_state.door1_open) {
            int32_t d = angle_diff_64(16u, cur_state.ang);
            if (d > 2) return PIN_RIGHT;
            if (d < -2) return PIN_LEFT;
            return PIN_USE;
        }
        if (tour_wp == 11u) {
            int32_t d = angle_diff_64(16u, cur_state.ang);
            if (d > 2) return PIN_RIGHT;
            if (d < -2) return PIN_LEFT;
            return PIN_USE;
        }
        if (tour_wp + 1u < TOUR_NUM_WPS) {
            tour_wp++;
            tx = (int32_t)tour_wps[tour_wp][0];
            ty = (int32_t)tour_wps[tour_wp][1];
            dx = tx - px;
            dy = ty - py;
            tour_stall_cnt = 0u;
        }
    }

    uint8_t target_ang = atan2_64(dy, dx);
    int32_t diff = angle_diff_64(target_ang, cur_state.ang);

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
            if (tour_stall_cnt >= 5u) {
                /* Open door if adjacent, otherwise pivot cleanly */
                if (!cur_state.door0_open && iabs32(px - DOOR0_X) < 36 && iabs32(py - DOOR0_Y) < 36) {
                    mask = PIN_USE;
                } else if (!cur_state.door1_open && iabs32(px - DOOR1_X) < 36 && iabs32(py - DOOR1_Y) < 36) {
                    mask = PIN_USE;
                } else {
                    mask = PIN_BACK | PIN_RIGHT;
                }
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
    return mask;
}

static uint8_t consume_step0_inputs(void) {
    uint8_t mask = 0u;
    if (pend_rst) {
        mask = PIN_RST;
    } else if (tour_mode) {
        mask = (ticks_fed == 0u) ? 0u : compute_tour_inputs();
    } else {
        if (pend_fwd)   mask |= PIN_FWD;
        if (pend_back)  mask |= PIN_BACK;
        if (pend_left)  mask |= PIN_LEFT;
        if (pend_right) mask |= PIN_RIGHT;
        if (pend_fire)  mask |= PIN_FIRE;
        if (pend_use)   mask |= PIN_USE;
    }

    pend_fwd = 0u;
    pend_back = 0u;
    pend_left = 0u;
    pend_right = 0u;
    pend_fire = 0u;
    pend_use = 0u;
    pend_rst = 0u;

    last_step0_mask = mask;
    return mask;
}

static void feed_e1m1_tick(uint8_t inputs_mask) {
    uint32_t f1_len = build_frame1_nal(f1_prefix_buf, E1M1_F1_PREFIX_LEN,
                                       inputs_mask, f1_nal_buf);
    int rc = h264_engine_feed(&eng, f1_nal_buf, f1_len, 0u);
    if (rc < 0) panic("e1m1 f1 feed failed: %d\n", rc);
    rc = h264_engine_feed(&eng, tail_buf, E1M1_TAIL_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("e1m1 tail feed failed: %d\n", rc);
    ticks_fed++;
}

static void run_smoke(uint32_t n_ticks) {
    tour_mode = 0;
    xray_mode = 0;
    for (uint32_t t = 0u; t < n_ticks; t++) {
        uint8_t mask = ((t & (E1M1_RAY_STEPS - 1u)) == 0u) ? PIN_FWD : 0u;
        if ((t & (E1M1_RAY_STEPS - 1u)) == 0u) last_step0_mask = mask;
        feed_e1m1_tick(mask);
    }
    int rc = h264_engine_finish(&eng);
    if (rc < 0) panic("e1m1 finish failed: %d\n", rc);
    if (eng.frames_out != 1u + n_ticks * E1M1_LOOP_FRAMES)
        panic("unexpected e1m1 frame count: %u\n", eng.frames_out);
    printk("DEMO_SMOKE_PASS: e1m1 ticks=%u frames=%u\n", ticks_done, eng.frames_out);
    clean_reboot();
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    init_stbar_lut();

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("E1M1_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("E1M1_HDMI: 640x480 double-buffered DOOM1.WAD E1M1 active (pitch=%u)\n", fb.pitch_bytes);
    }

    if (vpu8_lz_decode(e1m1_asset_lz, E1M1_ASSET_LZ_LEN,
                       e1m1_asset_buf, E1M1_ASSET_RAW_LEN) != E1M1_ASSET_RAW_LEN) {
        panic("e1m1 asset lz decode failed\n");
    }

    init_buf      = kmalloc_notzero(E1M1_INIT_LEN);
    f1_prefix_buf = kmalloc_notzero(E1M1_F1_PREFIX_LEN);
    tail_buf      = kmalloc_notzero(E1M1_TAIL_LEN);
    f1_nal_buf    = kmalloc_notzero(F1_NAL_MAX);

    if (vpu8_lz_decode(e1m1_init_lz, sizeof(e1m1_init_lz),
                       init_buf, E1M1_INIT_LEN) != E1M1_INIT_LEN ||
        vpu8_lz_decode(e1m1_f1_prefix_lz, sizeof(e1m1_f1_prefix_lz),
                       f1_prefix_buf, E1M1_F1_PREFIX_LEN) != E1M1_F1_PREFIX_LEN ||
        vpu8_lz_decode(e1m1_tail_lz, sizeof(e1m1_tail_lz),
                       tail_buf, E1M1_TAIL_LEN) != E1M1_TAIL_LEN) {
        panic("e1m1 stream lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, E1M1_WIDTH, E1M1_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    /* Feed SPS + PPS + Frame 0 IDR */
    rc = h264_engine_feed(&eng, init_buf, E1M1_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("e1m1 init feed failed: %d\n", rc);

    if (SMOKE_TICKS > 0u) {
        run_smoke(SMOKE_TICKS);
    }

    printk("E1M1_KEYS: MOVE:[W/S] TURN:[A/D] FIRE:[F/SPC] USE:[E] [T]TOUR [X]XRAY [R]RST\n");

    for (;;) {
        poll_uart_keys();

        uint32_t next_step = ticks_fed & (E1M1_RAY_STEPS - 1u);
        uint8_t inputs_mask = (next_step == 0u) ? consume_step0_inputs() : 0u;
        feed_e1m1_tick(inputs_mask);
    }
}
