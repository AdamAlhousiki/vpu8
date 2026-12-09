#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "vpu8_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

/* Dashboard palette (0x00RRGGBB) */
#define COL_BG          0x070B14u
#define COL_HEADER_BG   0x0F172Au
#define COL_CARD_BG     0x111827u
#define COL_CARD_INNER  0x0B1120u
#define COL_BORDER      0x334155u
#define COL_ACCENT      0x38BDF8u
#define COL_AMBER       0xF59E0Bu
#define COL_AMBER_DIM   0xD97706u
#define COL_EMERALD     0x10B981u
#define COL_EMERALD_HI  0x34D399u
#define COL_TEXT        0xF1F5F9u
#define COL_TEXT_MID    0xCBD5E1u
#define COL_TEXT_DIM    0x94A3B8u
#define COL_PC_BG       0x0E4A6Bu
#define COL_WRITE_BG    0x5C3A08u
#define COL_OUT_BG      0x0D332Au
#define COL_BAR_BG      0x1E293Bu

#define NUM_PROGS 3u

enum {
    PROG_DECRYPT = 0u,
    PROG_FIB     = 1u,
    PROG_COUNTER = 2u,
};

typedef struct {
    uint8_t pc;
    uint8_t reg_a;
    uint8_t reg_b;
    uint8_t reg_c;
    uint8_t val_a;
    uint8_t t_rot;
    uint8_t s_phase;
    uint8_t mem[VPU8_MEM_SIZE];
} vpu8_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_bufs[NUM_PROGS];
static uint32_t init_lens[NUM_PROGS];
static uint8_t *loop_buf;
static uint8_t *last_y_copy;

static uint32_t active_prog = PROG_DECRYPT;
static uint32_t prog_frame_base = 0u;
static uint32_t frames_fed = 0u;
static uint32_t ticks_done = 0u;
static uint32_t last_rel_frame = 0u;
static uint32_t last_sub_frame = 0u;

static int xray_mode = 0;
static int paused = 0;
static int has_last_frame = 0;
static int force_present = 0;

static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static vpu8_state_t cur_state;
static uint8_t prev_mem[VPU8_MEM_SIZE];
static uint8_t changed_age[VPU8_MEM_SIZE];
static uint8_t init_cipher[VPU8_DECRYPT_LEN];
static uint8_t prev_pc = 0xFFu;
static int has_prev_mem = 0;

static uint32_t sample_u8(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                          const uint16_t coords[8][2]) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < 8u; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < w && py < h && y[(size_t)py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static uint32_t sample_nbits(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             const uint16_t coords[][2], uint32_t nbits) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < nbits; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < w && py < h && y[(size_t)py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static void decode_cpu_state(const uint8_t *y, uint32_t stride, uint32_t width, uint32_t height,
                             vpu8_state_t *st) {
    st->pc      = (uint8_t)sample_u8(y, stride, width, height, vpu8_pc_xy);
    st->reg_a   = (uint8_t)sample_u8(y, stride, width, height, vpu8_a_xy);
    st->reg_b   = (uint8_t)sample_u8(y, stride, width, height, vpu8_b_xy);
    st->reg_c   = (uint8_t)sample_u8(y, stride, width, height, vpu8_c_xy);
    st->val_a   = (uint8_t)sample_u8(y, stride, width, height, vpu8_vala_xy);
    st->t_rot   = (uint8_t)sample_nbits(y, stride, width, height, vpu8_t_xy, VPU8_T_BITS);
    st->s_phase = (uint8_t)sample_nbits(y, stride, width, height, vpu8_s_xy, 5u);

    uint32_t t_rot = (uint32_t)st->t_rot;
    for (uint32_t w = 0u; w < VPU8_MEM_SIZE; w++) {
        uint8_t val = 0u;
        for (uint32_t bit = 0u; bit < 8u; bit++) {
            uint32_t s_idx = w * 8u + bit;
            uint32_t px = (s_idx % VPU8_W8) * 8u + 4u;
            uint32_t py = (s_idx / VPU8_W8) * 8u + 4u;
            if (px < width && py < height && y[(size_t)py * stride + px] >= 64u)
                val |= (uint8_t)(1u << bit);
        }
        st->mem[(t_rot + w) & (VPU8_MEM_SIZE - 1u)] = val;
    }
}

static const char *phase_name(uint8_t s_phase) {
    if (s_phase & 0x01u) return "FETCH_A";
    if (s_phase & 0x02u) return "FETCH_B";
    if (s_phase & 0x04u) return "FETCH_C";
    if (s_phase & 0x08u) return "READ_A ";
    if (s_phase & 0x10u) return "EXEC_WR";
    return "GATE...";
}

static void prog_output_range(uint32_t prog, uint32_t *addr_out, uint32_t *len_out) {
    if (prog == PROG_DECRYPT) {
        *addr_out = VPU8_DECRYPT_ADDR;
        *len_out  = VPU8_DECRYPT_LEN;
    } else if (prog == PROG_FIB) {
        *addr_out = VPU8_FIB_ADDR;
        *len_out  = VPU8_FIB_COUNT;
    } else {
        *addr_out = VPU8_CNT_ADDR;
        *len_out  = 1u;
    }
}

static void draw_progress_bar(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                              uint32_t val, uint32_t max_val, uint32_t fill_col) {
    hdmi_fill_rect(&fb, x, y, w, h, COL_BAR_BG);
    hdmi_draw_rect(&fb, x, y, w, h, COL_BORDER);
    if (w <= 4u || h <= 4u || max_val == 0u) return;
    if (val > max_val) val = max_val;
    uint32_t inner_w = w - 4u;
    uint32_t fill_w = (val * inner_w) / max_val;
    if (fill_w > 0u) {
        hdmi_fill_rect(&fb, x + 2u, y + 2u, fill_w, h - 4u, fill_col);
    }
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             uint32_t tick, uint32_t rel_frame, uint32_t sub) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Header Bar (y=0..30) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 30u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 30u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 8u, 11u, "VPU-8 H.264 SILICON", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    const char *badge = "[1] DECRYPT";
    if (active_prog == PROG_FIB)     badge = "[2] FIBONACCI";
    if (active_prog == PROG_COUNTER) badge = "[3] COUNTER";
    hdmi_fill_rect(&fb, 170u, 7u, 118u, 16u, COL_PC_BG);
    hdmi_draw_rect(&fb, 170u, 7u, 118u, 16u, COL_ACCENT);
    hdmi_draw_text(&fb, 176u, 11u, badge, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_draw_text(&fb, 296u, 11u, "PAUSED", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    } else if (xray_mode) {
        hdmi_draw_text(&fb, 296u, 11u, "X-RAY", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_draw_text(&fb, 356u, 11u, "TICK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 396u, 11u, tick, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 454u, 11u, "FRM:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 486u, 11u, rel_frame, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 556u, 11u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 588u, 11u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Left Panel: RAW H.264 DECODER FRAME (x=6..330, y=36..442) ---- */
    hdmi_fill_rect(&fb, 6u, 36u, 324u, 406u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 6u, 36u, 324u, 406u, COL_BORDER);
    hdmi_draw_text(&fb, 12u, 42u, "RAW H.264 FRAME (320x240)", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_rect(&fb, 7u, 55u, 322u, 242u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 8u, 56u, 320u, 240u,
                         y, stride, w, h,
                         VPU8_TAPE_ROWS_PX, VPU8_STATE_ROWS_PX);
    }

    /* Legend swatches (y=306..350) */
    hdmi_fill_rect(&fb, 14u, 306u, 8u, 8u, COL_ACCENT);
    hdmi_draw_text(&fb, 28u, 306u, "ROTATING RAM TAPE (64B)", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 14u, 322u, 8u, 8u, COL_AMBER);
    hdmi_draw_text(&fb, 28u, 322u, "CPU REGISTERS (PC,A,B,C,T,S)", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 14u, 338u, 8u, 8u, COL_EMERALD);
    hdmi_draw_text(&fb, 28u, 338u, "NOR/NOT GATE SCRATCHPAD", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    /* Gate X-Ray Status Box (x=12..324, y=360..436) */
    hdmi_fill_rect(&fb, 12u, 360u, 312u, 76u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 12u, 360u, 312u, 76u, xray_mode ? COL_EMERALD : COL_BORDER);
    if (xray_mode) {
        hdmi_draw_text(&fb, 20u, 368u, "MODE: GATE X-RAY (SUB ", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        uint32_t sub_disp = (sub == 0u && rel_frame > 0u) ? VPU8_LOOP_FRAMES : sub;
        uint32_t nd = hdmi_draw_uint(&fb, 196u, 368u, sub_disp, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_text(&fb, 196u + nd * 8u, 368u, "/48)", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        draw_progress_bar(20u, 386u, 296u, 14u, sub_disp, VPU8_LOOP_FRAMES, COL_EMERALD_HI);
    } else {
        hdmi_draw_text(&fb, 20u, 368u, "MODE: NORMAL (48 FRM/TICK)", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
        uint32_t bar_val = (rel_frame > 0u) ? VPU8_LOOP_FRAMES : 0u;
        draw_progress_bar(20u, 386u, 296u, 14u, bar_val, VPU8_LOOP_FRAMES, COL_ACCENT);
    }
    hdmi_draw_text(&fb, 20u, 408u, "H.264 B-SLICES (w=-2,o=127)", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 20u, 421u, "100% VIDEO DECODER SILICON", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 3. Right Panel: Card A - LIVE OUTPUT BOX (x=338..634, y=36..134) ---- */
    hdmi_fill_rect(&fb, 338u, 36u, 296u, 98u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 338u, 36u, 296u, 98u, COL_ACCENT);

    if (active_prog == PROG_DECRYPT) {
        hdmi_draw_text(&fb, 348u, 44u, "LIVE H.264 DECRYPTION:", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_fill_rect(&fb, 346u, 59u, 280u, 36u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 346u, 59u, 280u, 36u, COL_BORDER);

        uint32_t ptr_val = (uint32_t)cur_state.mem[1];
        uint32_t dec_ptr_cnt = (ptr_val > VPU8_DECRYPT_ADDR) ? (ptr_val - VPU8_DECRYPT_ADDR) : 0u;
        if (dec_ptr_cnt > VPU8_DECRYPT_LEN) dec_ptr_cnt = VPU8_DECRYPT_LEN;
        uint32_t dec_shown = 0u;

        for (uint32_t i = 0u; i < VPU8_DECRYPT_LEN; i++) {
            uint8_t b = cur_state.mem[VPU8_DECRYPT_ADDR + i];
            int is_dec = (i < dec_ptr_cnt) || (tick > 0u && b != init_cipher[i]);
            char ch;
            uint32_t col;
            if (is_dec) {
                dec_shown++;
                ch = (b >= 0x20u && b <= 0x7Eu) ? (char)b : '.';
                col = COL_EMERALD_HI;
            } else {
                ch = (b >= 0x21u && b <= 0x7Eu) ? (char)b : '#';
                col = COL_AMBER_DIM;
            }
            hdmi_draw_char(&fb, 358u + i * 16u, 69u, ch, col, HDMI_BG_TRANSPARENT, 2u);
        }

        if (cur_state.pc == 15u) {
            hdmi_draw_text(&fb, 348u, 104u, "STATUS: COMPLETE (HALTED)", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 348u, 104u, "STATUS: DECRYPTING ", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
            uint32_t nd = hdmi_draw_uint(&fb, 500u, 104u, dec_shown, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_text(&fb, 500u + nd * 8u, 104u, "/16", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        }
        hdmi_draw_text(&fb, 348u, 118u, "IN-PLACE ROLLING KEY SUBLEQ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    } else if (active_prog == PROG_FIB) {
        hdmi_draw_text(&fb, 348u, 44u, "FIBONACCI OUTPUT (8 TERMS):", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_fill_rect(&fb, 346u, 58u, 280u, 46u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 346u, 58u, 280u, 46u, COL_BORDER);

        for (uint32_t i = 0u; i < VPU8_FIB_COUNT; i++) {
            uint32_t row = i / 4u;
            uint32_t col = i % 4u;
            uint32_t gx = 354u + col * 68u;
            uint32_t gy = 66u + row * 19u;
            uint8_t val = cur_state.mem[VPU8_FIB_ADDR + i];
            hdmi_draw_char(&fb, gx, gy, 'F', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, gx + 8u, gy, (char)('0' + i), COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, gx + 16u, gy, ':', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_uint(&fb, gx + 24u, gy, (uint32_t)val,
                           val > 0u ? COL_EMERALD_HI : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        }

        if (cur_state.pc == 42u) {
            hdmi_draw_text(&fb, 348u, 112u, "STATUS: COMPLETE (HALTED)", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 348u, 112u, "STATUS: COMPUTING IN H.264...", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
        }
    } else {
        uint32_t cnt = (uint32_t)cur_state.mem[VPU8_CNT_ADDR];
        hdmi_draw_text(&fb, 348u, 44u, "SUBLEQ COUNTER OUTPUT:", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_text(&fb, 356u, 62u, "COUNT: ", COL_TEXT, HDMI_BG_TRANSPARENT, 2u);
        uint32_t nd = hdmi_draw_uint(&fb, 468u, 62u, cnt, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 2u);
        hdmi_draw_text(&fb, 468u + nd * 16u, 62u, "/42", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 2u);

        draw_progress_bar(348u, 88u, 276u, 14u, cnt, VPU8_CNT_TARGET, COL_EMERALD_HI);
        if (cur_state.pc == 9u) {
            hdmi_draw_text(&fb, 348u, 112u, "STATUS: COMPLETE (HALTED)", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 348u, 112u, "STATUS: COUNTING IN H.264...", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* ---- 4. Right Panel: Card B - CPU REGISTERS (x=338..634, y=140..216) ---- */
    hdmi_fill_rect(&fb, 338u, 140u, 296u, 76u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 338u, 140u, 296u, 76u, COL_BORDER);
    hdmi_draw_text(&fb, 348u, 147u, "CPU REGISTERS", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    /* Line 1: PC, A, B, C */
    hdmi_draw_text(&fb, 348u, 163u, "PC:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 372u, 163u, cur_state.pc, COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 412u, 163u, "A:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 428u, 163u, cur_state.reg_a, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 472u, 163u, "B:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 488u, 163u, cur_state.reg_b, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 532u, 163u, "C:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 548u, 163u, cur_state.reg_c, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    /* Line 2: ValA, T, S */
    hdmi_draw_text(&fb, 348u, 179u, "ValA:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 388u, 179u, cur_state.val_a, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 424u, 179u, "T:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 440u, 179u, (uint32_t)cur_state.t_rot, COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 476u, 179u, "S:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 492u, 179u, phase_name(cur_state.s_phase), COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* Line 3: Disassembly of instruction at PC */
    uint32_t pc0 = (uint32_t)cur_state.pc & (VPU8_MEM_SIZE - 1u);
    uint32_t pc1 = (pc0 + 1u) & (VPU8_MEM_SIZE - 1u);
    uint32_t pc2 = (pc0 + 2u) & (VPU8_MEM_SIZE - 1u);
    hdmi_draw_text(&fb, 348u, 197u, "SUBLEQ ", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 404u, 197u, cur_state.mem[pc0], COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 420u, 197u, ',', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 428u, 197u, cur_state.mem[pc1], COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 444u, 197u, ',', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 452u, 197u, cur_state.mem[pc2], COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 5. Right Panel: Card C - 64-BYTE RAM HEX DUMP (x=338..634, y=222..442) ---- */
    hdmi_fill_rect(&fb, 338u, 222u, 296u, 220u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 338u, 222u, 296u, 220u, COL_BORDER);
    hdmi_draw_text(&fb, 348u, 230u, "RAM (UN-ROTATED 64 BYTES)", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    for (uint32_t c = 0u; c < 8u; c++) {
        uint32_t hx = 384u + c * 30u;
        hdmi_draw_char(&fb, hx, 247u, '+', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_char(&fb, hx + 8u, 247u, (char)('0' + c), COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    }
    hdmi_draw_hline(&fb, 346u, 259u, 280u, COL_BORDER);

    uint32_t out_addr = 0u, out_len = 0u;
    prog_output_range(active_prog, &out_addr, &out_len);

    for (uint32_t r = 0u; r < 8u; r++) {
        uint32_t ry = 266u + r * 20u;
        uint32_t base_addr = r * 8u;
        hdmi_draw_hex8(&fb, 348u, ry, (uint8_t)base_addr, COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_char(&fb, 364u, ry, ':', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t addr = base_addr + c;
            uint32_t bx = 384u + c * 30u;
            uint32_t fg = COL_TEXT_MID;
            uint32_t bg = HDMI_BG_TRANSPARENT;

            int is_write = (changed_age[addr] > 0u);
            int is_pc    = (addr == pc0 || addr == pc1 || addr == pc2);
            int is_out   = (addr >= out_addr && addr < out_addr + out_len);

            if (is_write) {
                fg = COL_AMBER;
                bg = COL_WRITE_BG;
            } else if (is_pc) {
                fg = COL_ACCENT;
                bg = COL_PC_BG;
            } else if (is_out) {
                fg = COL_EMERALD_HI;
                bg = COL_OUT_BG;
            }

            if (bg != HDMI_BG_TRANSPARENT) {
                hdmi_fill_rect(&fb, bx - 2u, ry - 2u, 20u, 12u, bg);
            }
            hdmi_draw_hex8(&fb, bx, ry, cur_state.mem[addr], fg, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* Mini legend inside RAM card (y=427) */
    hdmi_fill_rect(&fb, 348u, 427u, 8u, 8u, COL_ACCENT);
    hdmi_draw_text(&fb, 360u, 427u, "PC", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_fill_rect(&fb, 404u, 427u, 8u, 8u, COL_AMBER);
    hdmi_draw_text(&fb, 416u, 427u, "WRITE", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_fill_rect(&fb, 488u, 427u, 8u, 8u, COL_EMERALD_HI);
    hdmi_draw_text(&fb, 500u, 427u, "OUTPUT", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 6. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 12u, 460u,
                   "KEYS: [1]DECRYPT [2]FIB [3]CNT [X]XRAY [SPC]PAUSE [S]STEP [R]RST",
                   COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < VPU8_WIDTH) ? w : VPU8_WIDTH;
    uint32_t ch = (h < VPU8_HEIGHT) ? h : VPU8_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y_copy + (size_t)row * VPU8_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_frame = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    if (frame_idx < prog_frame_base) return;
    uint32_t rel = frame_idx - prog_frame_base;
    uint32_t tick = rel / VPU8_LOOP_FRAMES;
    uint32_t sub  = rel % VPU8_LOOP_FRAMES;

    /* Update FPS over 0.5s rolling window (pure 32-bit math). */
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

    if (sub != 0u) {
        if (xray_mode && SMOKE_TICKS == 0u && fb.initialized) {
            last_rel_frame = rel;
            last_sub_frame = sub;
            save_y_snapshot(y, stride, w, h);
            render_dashboard(y, stride, w, h, tick, rel, sub);
            delay_ms(30u);
        }
        return;
    }

    ticks_done = tick;
    last_rel_frame = rel;
    last_sub_frame = 0u;

    decode_cpu_state(y, stride, w, h, &cur_state);

    uint32_t out_addr = 0u, out_len = 0u;
    prog_output_range(active_prog, &out_addr, &out_len);

    int out_changed = 0;
    int pc_changed = (!has_prev_mem || cur_state.pc != prev_pc);

    if (rel == 0u || !has_prev_mem) {
        memset(changed_age, 0, sizeof(changed_age));
        memcpy(prev_mem, cur_state.mem, sizeof(prev_mem));
        if (active_prog == PROG_DECRYPT) {
            memcpy(init_cipher, &cur_state.mem[VPU8_DECRYPT_ADDR], VPU8_DECRYPT_LEN);
        }
        has_prev_mem = 1;
        out_changed = 1;
    } else {
        for (uint32_t i = 0u; i < VPU8_MEM_SIZE; i++) {
            if (cur_state.mem[i] != prev_mem[i]) {
                changed_age[i] = 6u;
                if (i >= out_addr && i < out_addr + out_len) out_changed = 1;
            } else if (changed_age[i] > 0u) {
                changed_age[i]--;
            }
            prev_mem[i] = cur_state.mem[i];
        }
    }
    prev_pc = cur_state.pc;

    int should_present = (xray_mode || tick == 0u || tick == 1u || (tick % 4u) == 0u ||
                          pc_changed || out_changed || force_present || SMOKE_TICKS > 0u);
    if (fb.initialized && should_present) {
        force_present = 0;
        if (SMOKE_TICKS == 0u) save_y_snapshot(y, stride, w, h);
        render_dashboard(y, stride, w, h, tick, rel, 0u);
        if (xray_mode && SMOKE_TICKS == 0u) delay_ms(30u);
    }

    if (tick == 0u || tick == 1u || (tick % 64u) == 0u ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = (timer_get_usec() - t_boot) / 1000u;
        printk("VPU8_TICK: prog=%u tick=%u PC=%u T=%u fps=%u elapsed_ms=%u\n",
               active_prog, tick, (uint32_t)cur_state.pc, (uint32_t)cur_state.t_rot,
               current_fps, ms);
    }
}

static void start_program(uint32_t prog) {
    if (prog >= NUM_PROGS) prog = PROG_DECRYPT;
    active_prog = prog;
    prog_frame_base = frames_fed;
    ticks_done = 0u;
    last_rel_frame = 0u;
    last_sub_frame = 0u;
    has_prev_mem = 0;
    prev_pc = 0xFFu;
    force_present = 1;
    paused = 0;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    int rc = h264_engine_feed(&eng, init_bufs[prog], init_lens[prog],
                              MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("init feed failed: %d\n", rc);
    frames_fed += 1u;
    printk("VPU8: started program %u (base_frame=%u)\n", prog, prog_frame_base);
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("VPU8_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("VPU8_HDMI: 640x480 double-buffered dashboard active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_lens[PROG_DECRYPT] = VPU8_INIT_DECRYPT_LEN;
    init_lens[PROG_FIB]     = VPU8_INIT_FIB_LEN;
    init_lens[PROG_COUNTER] = VPU8_INIT_COUNTER_LEN;

    init_bufs[PROG_DECRYPT] = kmalloc_notzero(VPU8_INIT_DECRYPT_LEN);
    init_bufs[PROG_FIB]     = kmalloc_notzero(VPU8_INIT_FIB_LEN);
    init_bufs[PROG_COUNTER] = kmalloc_notzero(VPU8_INIT_COUNTER_LEN);
    loop_buf                = kmalloc_notzero(VPU8_LOOP_LEN);
    last_y_copy             = kmalloc_notzero(VPU8_WIDTH * VPU8_HEIGHT);

    if (vpu8_lz_decode(vpu8_init_decrypt_lz, sizeof(vpu8_init_decrypt_lz),
                       init_bufs[PROG_DECRYPT], VPU8_INIT_DECRYPT_LEN) != VPU8_INIT_DECRYPT_LEN ||
        vpu8_lz_decode(vpu8_init_fib_lz, sizeof(vpu8_init_fib_lz),
                       init_bufs[PROG_FIB], VPU8_INIT_FIB_LEN) != VPU8_INIT_FIB_LEN ||
        vpu8_lz_decode(vpu8_init_counter_lz, sizeof(vpu8_init_counter_lz),
                       init_bufs[PROG_COUNTER], VPU8_INIT_COUNTER_LEN) != VPU8_INIT_COUNTER_LEN ||
        vpu8_lz_decode(vpu8_loop_lz, sizeof(vpu8_loop_lz),
                       loop_buf, VPU8_LOOP_LEN) != VPU8_LOOP_LEN) {
        panic("lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, VPU8_WIDTH, VPU8_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    if (SMOKE_TICKS > 0u) {
        active_prog = PROG_DECRYPT;
        prog_frame_base = 0u;
        rc = h264_engine_run_loop(&eng, init_bufs[PROG_DECRYPT], VPU8_INIT_DECRYPT_LEN,
                                  loop_buf, VPU8_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * VPU8_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: vpu8 ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    printk("VPU8_KEYS: [1]DECRYPT [2]FIB [3]CNT [X]XRAY [SPC]PAUSE [S]STEP [R]RST\n");
    start_program(PROG_DECRYPT);

    int step_once = 0;
    for (;;) {
        int ui_dirty = 0;
        while (uart_has_data()) {
            uint8_t k = uart_get8();
            if (k == '1') {
                start_program(PROG_DECRYPT);
                step_once = 0;
            } else if (k == '2') {
                start_program(PROG_FIB);
                step_once = 0;
            } else if (k == '3') {
                start_program(PROG_COUNTER);
                step_once = 0;
            } else if (k == 'r' || k == 'R') {
                start_program(active_prog);
                step_once = 0;
            } else if (k == 'x' || k == 'X') {
                xray_mode = !xray_mode;
                force_present = 1;
                ui_dirty = 1;
                printk("VPU8: xray_mode=%d\n", xray_mode);
            } else if (k == ' ') {
                paused = !paused;
                step_once = 0;
                force_present = 1;
                ui_dirty = 1;
                printk("VPU8: paused=%d\n", paused);
            } else if (k == 's' || k == 'S') {
                if (paused) {
                    step_once = 1;
                    force_present = 1;
                }
            }
        }

        if (paused && !step_once) {
            if (ui_dirty && has_last_frame && fb.initialized) {
                render_dashboard(last_y_copy, VPU8_WIDTH, VPU8_WIDTH, VPU8_HEIGHT,
                                 ticks_done, last_rel_frame, last_sub_frame);
            }
            delay_ms(10u);
            continue;
        }

        step_once = 0;
        rc = h264_engine_feed(&eng, loop_buf, VPU8_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("loop feed failed: %d\n", rc);
        frames_fed += VPU8_LOOP_FRAMES;
    }
}
