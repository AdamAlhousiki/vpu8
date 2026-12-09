#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "riscv_stream.h"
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
    PROG_PRIMES  = 2u,
};

typedef struct {
    uint8_t  pc_w;
    uint8_t  t_rot;
    uint8_t  fsm_state;
    uint8_t  halted;
    uint32_t ir;
    uint32_t regs[16];
    uint32_t ram[RV32_NUM_WORDS];
} rv32_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_buf;
static uint8_t *idr_rbsp_buf;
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

static uint8_t  last_ckpt_bytes[RV32_CKPT_BYTES];
static uint32_t last_ckpt_tick = 0u;
static int has_ckpt = 0;
static int preserve_cipher_words = 0;

static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static rv32_state_t cur_state;
static uint32_t prev_regs[16];
static uint8_t  reg_changed_age[16];
static uint32_t prev_ram[RV32_NUM_WORDS];
static uint8_t  ram_changed_age[RV32_NUM_WORDS];
static uint32_t init_cipher_words[RV32_DECRYPT_NWORDS];
static uint8_t  prev_pc_w = 0xFFu;
static uint32_t prev_ir = 0xFFFFFFFFu;
static uint8_t  prev_halted = 0xFFu;
static int has_prev_state = 0;

/* ---- State Extraction from 640x480 H.264 Decoded Y-Plane ---- */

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

static void decode_rv32_state(const uint8_t *y, uint32_t stride, uint32_t width, uint32_t height,
                              rv32_state_t *st) {
    st->pc_w      = (uint8_t)sample_nbits(y, stride, width, height, rv32_pcw_xy, 5u);
    st->ir        = sample_nbits(y, stride, width, height, rv32_ir_xy, 32u);
    st->t_rot     = (uint8_t)sample_nbits(y, stride, width, height, rv32_t_xy, 5u);
    st->fsm_state = (uint8_t)sample_nbits(y, stride, width, height, rv32_state_xy, 8u);
    st->halted    = (uint8_t)sample_nbits(y, stride, width, height, rv32_halted_xy, 1u);

    uint32_t t_rot = (uint32_t)st->t_rot;

    /* Un-rotate all 32 x 32-bit RAM words (RV32_RAM_BASE_IDX = 0) */
    for (uint32_t w = 0u; w < RV32_NUM_WORDS; w++) {
        uint32_t val = 0u;
        for (uint32_t bit = 0u; bit < 32u; bit++) {
            uint32_t s_idx = RV32_RAM_BASE_IDX + w * 32u + bit;
            uint32_t px = (s_idx % RV32_W8) * 8u + 4u;
            uint32_t py = (s_idx / RV32_W8) * 8u + 4u;
            if (px < width && py < height && y[(size_t)py * stride + px] >= 64u) {
                val |= (1u << bit);
            }
        }
        st->ram[(t_rot + w) & 31u] = val;
    }

    /* Un-rotate all 15 x 32-bit RV32E registers x1..x15 (x0 hardwired to 0) */
    st->regs[0] = 0u;
    for (uint32_t r = 1u; r < 16u; r++) {
        uint32_t val = 0u;
        for (uint32_t bit = 0u; bit < 32u; bit++) {
            uint32_t s_idx = RV32_REG_BASE_IDX + (r - 1u) * 32u + bit;
            uint32_t px = (s_idx % RV32_W8) * 8u + 4u;
            uint32_t py = (s_idx / RV32_W8) * 8u + 4u;
            if (px < width && py < height && y[(size_t)py * stride + px] >= 64u) {
                val |= (1u << ((t_rot + bit) & 31u));
            }
        }
        st->regs[r] = val;
    }
}

/* ---- Live CPU Checkpoint (1,595 bits -> 200B + IEEE CRC32) & Restore ---- */

static uint32_t rv32_crc32(const uint8_t *data, uint32_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static void sample_ckpt_bits(const uint8_t *y, uint32_t stride, uint32_t width, uint32_t height,
                             uint8_t out_bytes[RV32_CKPT_BYTES]) {
    memset(out_bytes, 0, RV32_CKPT_BYTES);
    uint32_t gx = 0u, gy = 0u;
    for (uint32_t s = 0u; s < RV32_NUM_STATE_BITS; s++) {
        uint32_t px = gx * 8u + 4u;
        uint32_t py = gy * 8u + 4u;
        if (px < width && py < height && y[(size_t)py * stride + px] >= 64u) {
            out_bytes[s >> 3] |= (uint8_t)(1u << (s & 7u));
        }
        if (++gx == RV32_W8) {
            gx = 0u;
            gy++;
        }
    }
}

static void emit_checkpoint(void) {
    static const char hex_digits[] = "0123456789ABCDEF";
    if (!has_ckpt) {
        printk("RV32_CKPT_ERR: no_frame\n");
        return;
    }
    uint32_t crc = rv32_crc32(last_ckpt_bytes, RV32_CKPT_BYTES);
    char hex_buf[RV32_CKPT_BYTES * 2u + 1u];
    for (uint32_t i = 0u; i < RV32_CKPT_BYTES; i++) {
        uint8_t v = last_ckpt_bytes[i];
        hex_buf[i * 2u]      = hex_digits[v >> 4];
        hex_buf[i * 2u + 1u] = hex_digits[v & 0xFu];
    }
    hex_buf[RV32_CKPT_BYTES * 2u] = '\0';

    char crc_hex[9];
    for (int i = 7; i >= 0; i--) {
        crc_hex[7 - i] = hex_digits[(crc >> (uint32_t)(i * 4)) & 0xFu];
    }
    crc_hex[8] = '\0';

    printk("RV32_CKPT_BEGIN %u %s %s RV32_CKPT_END\n", last_ckpt_tick, hex_buf, crc_hex);
}

static uint32_t build_restore_stream(const uint8_t ckpt_bytes[RV32_CKPT_BYTES]) {
    uint32_t gx = 0u, gy = 0u;
    for (uint32_t s = 0u; s < RV32_NUM_STATE_BITS; s++) {
        uint8_t px_val = ((ckpt_bytes[s >> 3] >> (s & 7u)) & 1u) ? 127u : 0u;
        uint32_t mx = gx >> 1;
        uint32_t my = gy >> 1;
        uint32_t qx = gx & 1u;
        uint32_t qy = gy & 1u;
        uint32_t mb_idx = my * RV32_MB_W + mx;
        uint8_t *luma = idr_rbsp_buf + RV32_IDR_MB0_OFF + mb_idx * RV32_IDR_MB_STRIDE;
        for (uint32_t r = 0u; r < 8u; r++) {
            uint8_t *dst = luma + (qy * 8u + r) * 16u + (qx * 8u);
            for (uint32_t c = 0u; c < 8u; c++) {
                dst[c] = px_val;
            }
        }
        if (++gx == RV32_W8) {
            gx = 0u;
            gy++;
        }
    }

    memcpy(init_buf, rv32_sps_pps, RV32_SPS_PPS_LEN);
    uint32_t pos = RV32_SPS_PPS_LEN;
    init_buf[pos++] = 0x00u;
    init_buf[pos++] = 0x00u;
    init_buf[pos++] = 0x00u;
    init_buf[pos++] = 0x01u;
    init_buf[pos++] = 0x65u;

    uint32_t zeros = 0u;
    for (uint32_t i = 0u; i < RV32_IDR_RBSP_LEN; i++) {
        uint8_t b = idr_rbsp_buf[i];
        if (zeros >= 2u && b <= 0x03u) {
            init_buf[pos++] = 0x03u;
            zeros = 0u;
        }
        init_buf[pos++] = b;
        if (b == 0x00u) {
            zeros++;
        } else {
            zeros = 0u;
        }
    }
    return pos;
}

static int hex_nibble(uint8_t ch) {
    if (ch >= (uint8_t)'0' && ch <= (uint8_t)'9') return (int)(ch - (uint8_t)'0');
    if (ch >= (uint8_t)'A' && ch <= (uint8_t)'F') return (int)(ch - (uint8_t)'A' + 10u);
    if (ch >= (uint8_t)'a' && ch <= (uint8_t)'f') return (int)(ch - (uint8_t)'a' + 10u);
    return -1;
}

static int uart_read_hex_nibble(uint32_t timeout_us) {
    uint32_t t0 = timer_get_usec();
    for (;;) {
        if (uart_has_data()) {
            uint8_t ch = uart_get8();
            if (ch == (uint8_t)' ' || ch == (uint8_t)'\t' ||
                ch == (uint8_t)'\r' || ch == (uint8_t)'\n') {
                t0 = timer_get_usec();
                continue;
            }
            return hex_nibble(ch);
        }
        if ((uint32_t)(timer_get_usec() - t0) >= timeout_us) {
            return -2;
        }
    }
}

static const char *fsm_name(uint8_t s) {
    if (s & 0x01u) return "FETCH";
    if (s & 0x02u) return "W0_EX";
    if (s & 0x04u) return "EXEC ";
    if (s & 0x08u) return "SHIFT";
    if (s & 0x10u) return "MEM_W";
    if (s & 0x20u) return "W0_WB";
    if (s & 0x40u) return "WB   ";
    if (s & 0x80u) return "HALT ";
    return "GATE ";
}

/* ---- Freestanding 32-Bit RISC-V (RV32E) Disassembler ---- */

typedef struct {
    char    *buf;
    uint32_t pos;
    uint32_t cap;
} strbuf_t;

static void sb_putc(strbuf_t *sb, char c) {
    if (sb->pos + 1u < sb->cap) {
        sb->buf[sb->pos++] = c;
        sb->buf[sb->pos] = '\0';
    }
}

static void sb_puts(strbuf_t *sb, const char *s) {
    while (*s) {
        sb_putc(sb, *s++);
    }
}

static void sb_put_u32(strbuf_t *sb, uint32_t v) {
    char tmp[12];
    uint32_t n = 0u;
    if (v == 0u) {
        sb_putc(sb, '0');
        return;
    }
    while (v > 0u && n < sizeof(tmp)) {
        uint32_t q = v / 10u;
        uint32_t rem = v - q * 10u;
        tmp[n++] = (char)('0' + rem);
        v = q;
    }
    while (n > 0u) {
        sb_putc(sb, tmp[--n]);
    }
}

static void sb_put_s32(strbuf_t *sb, int32_t v) {
    if (v < 0) {
        sb_putc(sb, '-');
        sb_put_u32(sb, (uint32_t)(0u - (uint32_t)v));
    } else {
        sb_put_u32(sb, (uint32_t)v);
    }
}

static void sb_put_hex(strbuf_t *sb, uint32_t v, uint32_t min_digits) {
    static const char hex_digits[] = "0123456789ABCDEF";
    uint32_t started = 0u;
    for (int i = 7; i >= 0; i--) {
        uint32_t d = (v >> (uint32_t)(i * 4)) & 0xFu;
        if (d != 0u || started || (uint32_t)(i + 1) <= min_digits) {
            sb_putc(sb, hex_digits[d]);
            started = 1u;
        }
    }
}

static void sb_put_reg(strbuf_t *sb, uint32_t r) {
    sb_putc(sb, 'x');
    sb_put_u32(sb, r);
}

static int32_t sign_extend(uint32_t val, uint32_t bits) {
    uint32_t sign = 1u << (bits - 1u);
    uint32_t mask = (sign << 1u) - 1u;
    val &= mask;
    return (int32_t)((val ^ sign) - sign);
}

static void rv32_disasm(uint32_t insn, char *out, uint32_t cap) {
    if (cap == 0u) return;
    out[0] = '\0';
    strbuf_t sb = { out, 0u, cap };

    if (insn == 0x00000013u) { sb_puts(&sb, "NOP");    return; }
    if (insn == 0x00100073u) { sb_puts(&sb, "EBREAK"); return; }
    if (insn == 0x00000073u) { sb_puts(&sb, "ECALL");  return; }

    uint32_t opcode = insn & 0x7Fu;
    uint32_t rd     = (insn >> 7) & 0x1Fu;
    uint32_t funct3 = (insn >> 12) & 0x7u;
    uint32_t rs1    = (insn >> 15) & 0x1Fu;
    uint32_t rs2    = (insn >> 20) & 0x1Fu;
    uint32_t funct7 = (insn >> 25) & 0x7Fu;

    int32_t imm_i = sign_extend((insn >> 20) & 0xFFFu, 12u);
    int32_t imm_s = sign_extend((((insn >> 25) & 0x7Fu) << 5) | ((insn >> 7) & 0x1Fu), 12u);
    int32_t imm_b = sign_extend((((insn >> 31) & 1u) << 12) |
                                (((insn >> 7) & 1u) << 11) |
                                (((insn >> 25) & 0x3Fu) << 5) |
                                (((insn >> 8) & 0xFu) << 1), 13u);
    int32_t imm_j = sign_extend((((insn >> 31) & 1u) << 20) |
                                (((insn >> 12) & 0xFFu) << 12) |
                                (((insn >> 20) & 1u) << 11) |
                                (((insn >> 21) & 0x3FFu) << 1), 21u);

    if (opcode == 0x37u || opcode == 0x17u) {
        sb_puts(&sb, (opcode == 0x37u) ? "LUI " : "AUIPC ");
        sb_put_reg(&sb, rd);
        sb_puts(&sb, ", 0x");
        sb_put_hex(&sb, (insn >> 12) & 0xFFFFFu, 1u);
        return;
    }

    if (opcode == 0x6Fu) {
        if (rd == 0u) {
            sb_puts(&sb, "J ");
        } else {
            sb_puts(&sb, "JAL ");
            sb_put_reg(&sb, rd);
            sb_puts(&sb, ", ");
        }
        sb_put_s32(&sb, imm_j);
        return;
    }

    if (opcode == 0x67u && funct3 == 0u) {
        sb_puts(&sb, "JALR ");
        sb_put_reg(&sb, rd);
        sb_puts(&sb, ", ");
        sb_put_s32(&sb, imm_i);
        sb_putc(&sb, '(');
        sb_put_reg(&sb, rs1);
        sb_putc(&sb, ')');
        return;
    }

    if (opcode == 0x63u) {
        const char *bn = NULL;
        if (funct3 == 0u)      bn = "BEQ ";
        else if (funct3 == 1u) bn = "BNE ";
        else if (funct3 == 4u) bn = "BLT ";
        else if (funct3 == 5u) bn = "BGE ";
        else if (funct3 == 6u) bn = "BLTU ";
        else if (funct3 == 7u) bn = "BGEU ";
        if (bn) {
            sb_puts(&sb, bn);
            sb_put_reg(&sb, rs1);
            sb_puts(&sb, ", ");
            sb_put_reg(&sb, rs2);
            sb_puts(&sb, ", ");
            sb_put_s32(&sb, imm_b);
            return;
        }
    }

    if (opcode == 0x03u && funct3 == 2u) {
        sb_puts(&sb, "LW ");
        sb_put_reg(&sb, rd);
        sb_puts(&sb, ", ");
        sb_put_s32(&sb, imm_i);
        sb_putc(&sb, '(');
        sb_put_reg(&sb, rs1);
        sb_putc(&sb, ')');
        return;
    }

    if (opcode == 0x23u && funct3 == 2u) {
        sb_puts(&sb, "SW ");
        sb_put_reg(&sb, rs2);
        sb_puts(&sb, ", ");
        sb_put_s32(&sb, imm_s);
        sb_putc(&sb, '(');
        sb_put_reg(&sb, rs1);
        sb_putc(&sb, ')');
        return;
    }

    if (opcode == 0x13u) {
        const char *op = NULL;
        int is_shift = 0;
        if (funct3 == 0u)                          op = "ADDI ";
        else if (funct3 == 2u)                     op = "SLTI ";
        else if (funct3 == 3u)                     op = "SLTIU ";
        else if (funct3 == 4u)                     op = "XORI ";
        else if (funct3 == 6u)                     op = "ORI ";
        else if (funct3 == 7u)                     op = "ANDI ";
        else if (funct3 == 1u && funct7 == 0x00u) { op = "SLLI "; is_shift = 1; }
        else if (funct3 == 5u && funct7 == 0x00u) { op = "SRLI "; is_shift = 1; }
        else if (funct3 == 5u && funct7 == 0x20u) { op = "SRAI "; is_shift = 1; }
        if (op) {
            sb_puts(&sb, op);
            sb_put_reg(&sb, rd);
            sb_puts(&sb, ", ");
            sb_put_reg(&sb, rs1);
            sb_puts(&sb, ", ");
            if (is_shift) sb_put_u32(&sb, rs2);
            else          sb_put_s32(&sb, imm_i);
            return;
        }
    }

    if (opcode == 0x33u) {
        const char *op = NULL;
        if (funct3 == 0u && funct7 == 0x00u)      op = "ADD ";
        else if (funct3 == 0u && funct7 == 0x20u) op = "SUB ";
        else if (funct3 == 1u && funct7 == 0x00u) op = "SLL ";
        else if (funct3 == 2u && funct7 == 0x00u) op = "SLT ";
        else if (funct3 == 3u && funct7 == 0x00u) op = "SLTU ";
        else if (funct3 == 4u && funct7 == 0x00u) op = "XOR ";
        else if (funct3 == 5u && funct7 == 0x00u) op = "SRL ";
        else if (funct3 == 5u && funct7 == 0x20u) op = "SRA ";
        else if (funct3 == 6u && funct7 == 0x00u) op = "OR ";
        else if (funct3 == 7u && funct7 == 0x00u) op = "AND ";
        if (op) {
            sb_puts(&sb, op);
            sb_put_reg(&sb, rd);
            sb_puts(&sb, ", ");
            sb_put_reg(&sb, rs1);
            sb_puts(&sb, ", ");
            sb_put_reg(&sb, rs2);
            return;
        }
    }

    sb_puts(&sb, ".WORD 0x");
    sb_put_hex(&sb, insn, 8u);
}

/* ---- Drawing Helpers ---- */

static void draw_hex32(uint32_t x, uint32_t y, uint32_t val,
                       uint32_t fg, uint32_t bg, uint32_t scale) {
    uint32_t step = 16u * scale;
    hdmi_draw_hex8(&fb, x,              y, (uint8_t)(val >> 24), fg, bg, scale);
    hdmi_draw_hex8(&fb, x + step,       y, (uint8_t)(val >> 16), fg, bg, scale);
    hdmi_draw_hex8(&fb, x + step * 2u,  y, (uint8_t)(val >> 8),  fg, bg, scale);
    hdmi_draw_hex8(&fb, x + step * 3u,  y, (uint8_t)(val),       fg, bg, scale);
}

static void draw_progress_bar(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                              uint32_t val, uint32_t max_val, uint32_t fill_col) {
    hdmi_fill_rect(&fb, x, y, w, h, COL_BAR_BG);
    hdmi_draw_rect(&fb, x, y, w, h, COL_BORDER);
    if (w <= 4u || h <= 4u || max_val == 0u) return;
    if (val > max_val) val = max_val;
    uint32_t inner_w = w - 4u;
    uint32_t fill_w = hdmi_udiv32(val * inner_w, max_val);
    if (fill_w > 0u) {
        hdmi_fill_rect(&fb, x + 2u, y + 2u, fill_w, h - 4u, fill_col);
    }
}

static void prog_output_range(uint32_t prog, uint32_t *word_out, uint32_t *nwords_out) {
    if (prog == PROG_DECRYPT) {
        *word_out   = RV32_DECRYPT_WORD;
        *nwords_out = RV32_DECRYPT_NWORDS;
    } else if (prog == PROG_FIB) {
        *word_out   = RV32_FIB_WORD;
        *nwords_out = RV32_FIB_COUNT;
    } else {
        *word_out   = RV32_PRIMES_WORD;
        *nwords_out = RV32_PRIMES_COUNT;
    }
}

/* ---- 640x480 RISC-V Silicon Debugger Dashboard ---- */

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             uint32_t tick, uint32_t rel_frame, uint32_t sub) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Header Bar (y=0..30) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 30u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 30u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 8u, 11u, "RISC-V RV32E H.264 SILICON", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    const char *badge = "[1] DECRYPT";
    if (active_prog == PROG_FIB)    badge = "[2] FIBONACCI";
    if (active_prog == PROG_PRIMES) badge = "[3] PRIMES";
    hdmi_fill_rect(&fb, 224u, 7u, 118u, 16u, COL_PC_BG);
    hdmi_draw_rect(&fb, 224u, 7u, 118u, 16u, COL_ACCENT);
    hdmi_draw_text(&fb, 230u, 11u, badge, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_draw_text(&fb, 350u, 11u, "PAUSED", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    } else if (xray_mode) {
        hdmi_draw_text(&fb, 350u, 11u, "XRAY", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_draw_text(&fb, 438u, 11u, "TK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 464u, 11u, tick, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 536u, 11u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 570u, 11u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 2. Live Output Banner (x=8, y=36, w=624, h=64) ---- */
    hdmi_fill_rect(&fb, 8u, 36u, 624u, 64u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 36u, 624u, 64u, COL_ACCENT);

    if (active_prog == PROG_DECRYPT) {
        hdmi_draw_text(&fb, 16u, 42u, "RV32E 32-BIT STREAM CIPHER DECRYPTION:",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        if (cur_state.halted) {
            hdmi_draw_text(&fb, 488u, 42u, "COMPLETE (EBREAK)",
                           COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 544u, 42u, "RUNNING...",
                           COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
        }

        hdmi_fill_rect(&fb, 16u, 55u, 608u, 38u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 16u, 55u, 608u, 38u, COL_BORDER);

        for (uint32_t wi = 0u; wi < RV32_DECRYPT_NWORDS; wi++) {
            uint32_t word = cur_state.ram[RV32_DECRYPT_WORD + wi];
            int word_dec = (tick > 0u && word != init_cipher_words[wi]);
            uint32_t col = word_dec ? COL_EMERALD_HI : COL_AMBER;
            for (uint32_t bi = 0u; bi < 4u; bi++) {
                uint8_t byte = (uint8_t)((word >> (bi * 8u)) & 0xFFu);
                char ch = (byte >= 0x20u && byte <= 0x7Eu) ? (char)byte : '.';
                uint32_t ci = wi * 4u + bi;
                hdmi_draw_char(&fb, 128u + ci * 16u, 66u, ch, col, HDMI_BG_TRANSPARENT, 2u);
            }
        }
    } else if (active_prog == PROG_FIB) {
        hdmi_draw_text(&fb, 16u, 42u, "RV32E 32-BIT FIBONACCI (1..987):",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        if (cur_state.halted) {
            hdmi_draw_text(&fb, 504u, 42u, "HALTED (EBREAK)",
                           COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 544u, 42u, "RUNNING...",
                           COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
        }

        hdmi_fill_rect(&fb, 16u, 54u, 608u, 40u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 16u, 54u, 608u, 40u, COL_BORDER);

        for (uint32_t i = 0u; i < RV32_FIB_COUNT; i++) {
            uint32_t row = i >> 3;
            uint32_t col = i & 7u;
            uint32_t gx = 24u + col * 75u;
            uint32_t gy = 60u + row * 18u;
            uint32_t val = cur_state.ram[RV32_FIB_WORD + i];

            hdmi_draw_char(&fb, gx, gy, 'F', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            uint32_t nd = hdmi_draw_uint(&fb, gx + 8u, gy, i, COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, gx + 8u + nd * 8u, gy, ':', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_uint(&fb, gx + 16u + nd * 8u, gy, val,
                           val > 0u ? COL_EMERALD_HI : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        }
    } else {
        hdmi_draw_text(&fb, 16u, 42u, "RV32E 32-BIT TRIAL-DIVISION PRIMES (2..29):",
                       COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        if (cur_state.halted) {
            hdmi_draw_text(&fb, 504u, 42u, "HALTED (EBREAK)",
                           COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_text(&fb, 544u, 42u, "RUNNING...",
                           COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
        }

        hdmi_fill_rect(&fb, 16u, 54u, 608u, 40u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 16u, 54u, 608u, 40u, COL_BORDER);

        for (uint32_t i = 0u; i < RV32_PRIMES_COUNT; i++) {
            uint32_t bx = 22u + i * 60u;
            uint32_t by = 58u;
            uint32_t val = cur_state.ram[RV32_PRIMES_WORD + i];
            int found = (val > 0u);

            hdmi_fill_rect(&fb, bx, by, 54u, 32u, found ? COL_OUT_BG : COL_BG);
            hdmi_draw_rect(&fb, bx, by, 54u, 32u, found ? COL_EMERALD : COL_BORDER);

            if (found) {
                if (val < 10u) {
                    hdmi_draw_uint(&fb, bx + 19u, by + 8u, val,
                                   COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 2u);
                } else if (val < 100u) {
                    hdmi_draw_uint(&fb, bx + 11u, by + 8u, val,
                                   COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 2u);
                } else {
                    hdmi_draw_uint(&fb, bx + 6u, by + 12u, val,
                                   COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
                }
            } else {
                hdmi_draw_text(&fb, bx + 11u, by + 8u, "--",
                               COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 2u);
            }
        }
    }

    /* ---- 3. Left Column: Live Pipeline & Disassembler (x=8, y=106, w=296, h=96) ---- */
    hdmi_fill_rect(&fb, 8u, 106u, 296u, 96u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 106u, 296u, 96u, COL_BORDER);

    /* Line 1: PC, T, ST */
    hdmi_draw_text(&fb, 16u, 114u, "PC:0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hex8(&fb, 56u, 114u, (uint8_t)(cur_state.pc_w << 2),
                   COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 84u, 114u, "T:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 100u, 114u, (uint32_t)cur_state.t_rot,
                   COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 132u, 114u, "ST:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 156u, 114u, fsm_name(cur_state.fsm_state),
                   cur_state.halted ? COL_AMBER : COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    if (cur_state.halted) {
        hdmi_fill_rect(&fb, 224u, 111u, 68u, 14u, COL_OUT_BG);
        hdmi_draw_rect(&fb, 224u, 111u, 68u, 14u, COL_EMERALD);
        hdmi_draw_text(&fb, 234u, 114u, "HALTED", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    }

    /* Line 2: IR */
    hdmi_draw_text(&fb, 16u, 131u, "IR:0x", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_hex32(56u, 131u, cur_state.ir, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    /* Line 3: Disassembled Instruction */
    hdmi_fill_rect(&fb, 14u, 147u, 284u, 22u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 14u, 147u, 284u, 22u, COL_BORDER);
    hdmi_draw_text(&fb, 20u, 154u, "ASM:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    char disasm_buf[36];
    rv32_disasm(cur_state.ir, disasm_buf, sizeof(disasm_buf));
    hdmi_draw_text(&fb, 56u, 154u, disasm_buf, COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    /* Line 4: Silicon stats or Gate X-Ray bar */
    if (xray_mode) {
        uint32_t sub_disp = (sub == 0u && rel_frame > 0u) ? RV32_LOOP_FRAMES : sub;
        hdmi_draw_text(&fb, 16u, 180u, "XRAY SUB ", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        uint32_t nd = hdmi_draw_uint(&fb, 88u, 180u, sub_disp, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_text(&fb, 88u + nd * 8u, 180u, "/48", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        draw_progress_bar(144u, 178u, 150u, 12u, sub_disp, RV32_LOOP_FRAMES, COL_EMERALD_HI);
    } else {
        hdmi_draw_text(&fb, 16u, 180u, "1595 FF | 1722 NOR/NOT | 48 FRM/TK",
                       COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    }

    /* ---- 4. Left Column: Raw 640x480 H.264 Silicon View (x=8, y=208, w=296, h=234) ---- */
    hdmi_fill_rect(&fb, 8u, 208u, 296u, 234u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 8u, 208u, 296u, 234u, COL_BORDER);
    hdmi_draw_text(&fb, 16u, 212u, "RAW H.264 FRAME (640x480)", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_rect(&fb, 13u, 221u, 286u, 215u, COL_BORDER);
    if (y) {
        hdmi_blit_y_vpu8(&fb, 14u, 222u, 284u, 213u,
                         y, stride, w, h,
                         RV32_RAM_ROWS_PX, RV32_STATE_ROWS_PX);
    }

    /* ---- 5. Right Column: All 16 x 32-Bit RV32E Registers (x=312, y=106, w=320, h=156) ---- */
    hdmi_fill_rect(&fb, 312u, 106u, 320u, 156u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 312u, 106u, 320u, 156u, COL_BORDER);
    hdmi_draw_text(&fb, 320u, 112u, "RV32E REGISTERS (16 x 32-BIT)",
                   COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 318u, 123u, 308u, COL_BORDER);

    for (uint32_t r = 0u; r < 16u; r++) {
        uint32_t is_right = r >> 3;
        uint32_t row = r & 7u;
        uint32_t rx = is_right ? 476u : 320u;
        uint32_t ry = 130u + row * 16u;
        uint32_t val = cur_state.regs[r];
        int changed = (reg_changed_age[r] > 0u);

        if (changed) {
            hdmi_fill_rect(&fb, rx - 2u, ry - 2u, 146u, 12u, COL_WRITE_BG);
        }

        uint32_t name_col = changed ? COL_AMBER : COL_TEXT_DIM;
        uint32_t val_col;
        if (changed) {
            val_col = COL_AMBER;
        } else if (r == 0u || val == 0u) {
            val_col = COL_TEXT_DIM;
        } else {
            val_col = COL_TEXT;
        }

        if (r < 10u) {
            hdmi_draw_char(&fb, rx,       ry, 'x', name_col, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, rx + 8u,  ry, (char)('0' + r), name_col, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, rx + 16u, ry, ':', name_col, HDMI_BG_TRANSPARENT, 1u);
            draw_hex32(rx + 32u, ry, val, val_col, HDMI_BG_TRANSPARENT, 1u);
        } else {
            hdmi_draw_char(&fb, rx,       ry, 'x', name_col, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, rx + 8u,  ry, '1', name_col, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, rx + 16u, ry, (char)('0' + (r - 10u)), name_col, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_char(&fb, rx + 24u, ry, ':', name_col, HDMI_BG_TRANSPARENT, 1u);
            draw_hex32(rx + 32u, ry, val, val_col, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* ---- 6. Right Column: 32-Word Un-Rotated RAM Dump (x=312, y=268, w=320, h=174) ---- */
    hdmi_fill_rect(&fb, 312u, 268u, 320u, 174u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 312u, 268u, 320u, 174u, COL_BORDER);
    hdmi_draw_text(&fb, 320u, 274u, "UN-ROTATED RAM (32 x 32-BIT WORDS)",
                   COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 318u, 285u, 308u, COL_BORDER);

    uint32_t out_word = 0u, out_nwords = 0u;
    prog_output_range(active_prog, &out_word, &out_nwords);
    uint32_t pc_word = (uint32_t)cur_state.pc_w & 31u;

    for (uint32_t row = 0u; row < 8u; row++) {
        uint32_t ry = 291u + row * 17u;
        uint32_t base_w = row * 4u;
        hdmi_draw_hex8(&fb, 317u, ry, (uint8_t)base_w, COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        for (uint32_t col = 0u; col < 4u; col++) {
            uint32_t wi = base_w + col;
            uint32_t wx = 338u + col * 73u;
            uint32_t fg = COL_TEXT_MID;
            uint32_t bg = HDMI_BG_TRANSPARENT;

            int is_pc    = (wi == pc_word);
            int is_write = (ram_changed_age[wi] > 0u);
            int is_out   = (wi >= out_word && wi < out_word + out_nwords);

            if (is_write) {
                fg = COL_AMBER;
                bg = COL_WRITE_BG;
            } else if (is_pc) {
                fg = COL_ACCENT;
                bg = COL_PC_BG;
            } else if (is_out) {
                fg = COL_EMERALD_HI;
                bg = COL_OUT_BG;
            } else if (cur_state.ram[wi] == 0u) {
                fg = COL_TEXT_DIM;
            }

            if (bg != HDMI_BG_TRANSPARENT) {
                hdmi_fill_rect(&fb, wx - 2u, ry - 2u, 68u, 12u, bg);
            }
            draw_hex32(wx, ry, cur_state.ram[wi], fg, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* Mini legend inside RAM card */
    hdmi_fill_rect(&fb, 320u, 427u, 8u, 8u, COL_ACCENT);
    hdmi_draw_text(&fb, 332u, 427u, "PC", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_fill_rect(&fb, 376u, 427u, 8u, 8u, COL_AMBER);
    hdmi_draw_text(&fb, 388u, 427u, "WRITE", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_fill_rect(&fb, 456u, 427u, 8u, 8u, COL_EMERALD_HI);
    hdmi_draw_text(&fb, 468u, 427u, "OUTPUT", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 7. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 40u, 460u,
                   "KEYS: [1]DEC [2]FIB [3]PRM [X]XRAY [SPC]PAU [S]STP [R]RST [C]CKP [L]LD",
                   COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < RV32_WIDTH) ? w : RV32_WIDTH;
    uint32_t ch = (h < RV32_HEIGHT) ? h : RV32_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y_copy + (size_t)row * RV32_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_frame = 1;
}

static void decay_highlight_ages(void) {
    for (uint32_t r = 0u; r < 16u; r++) {
        if (reg_changed_age[r] > 0u) reg_changed_age[r]--;
    }
    for (uint32_t w = 0u; w < RV32_NUM_WORDS; w++) {
        if (ram_changed_age[w] > 0u) ram_changed_age[w]--;
    }
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    if (frame_idx < prog_frame_base) return;
    uint32_t rel  = frame_idx - prog_frame_base;
    uint32_t tick = rel / RV32_LOOP_FRAMES;
    uint32_t sub  = rel % RV32_LOOP_FRAMES;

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
            delay_ms(20u);
        }
        return;
    }

    ticks_done = tick;
    last_rel_frame = rel;
    last_sub_frame = 0u;

    decode_rv32_state(y, stride, w, h, &cur_state);
    if (SMOKE_TICKS == 0u) {
        sample_ckpt_bits(y, stride, w, h, last_ckpt_bytes);
        last_ckpt_tick = tick;
        has_ckpt = 1;
    }

    uint32_t out_word = 0u, out_nwords = 0u;
    prog_output_range(active_prog, &out_word, &out_nwords);

    int out_changed = 0;
    int ctrl_changed = (!has_prev_state ||
                        cur_state.pc_w != prev_pc_w ||
                        cur_state.ir != prev_ir ||
                        cur_state.halted != prev_halted);

    if (rel == 0u || !has_prev_state) {
        memset(reg_changed_age, 0, sizeof(reg_changed_age));
        memset(ram_changed_age, 0, sizeof(ram_changed_age));
        memcpy(prev_regs, cur_state.regs, sizeof(prev_regs));
        memcpy(prev_ram, cur_state.ram, sizeof(prev_ram));
        if (active_prog == PROG_DECRYPT && !preserve_cipher_words) {
            memcpy(init_cipher_words, &cur_state.ram[RV32_DECRYPT_WORD],
                   sizeof(init_cipher_words));
        }
        preserve_cipher_words = 0;
        has_prev_state = 1;
        out_changed = 1;
    } else {
        for (uint32_t r = 1u; r < 16u; r++) {
            if (cur_state.regs[r] != prev_regs[r]) {
                reg_changed_age[r] = 3u;
                prev_regs[r] = cur_state.regs[r];
            }
        }
        for (uint32_t wi = 0u; wi < RV32_NUM_WORDS; wi++) {
            if (cur_state.ram[wi] != prev_ram[wi]) {
                ram_changed_age[wi] = 4u;
                if (wi >= out_word && wi < out_word + out_nwords) {
                    out_changed = 1;
                }
                prev_ram[wi] = cur_state.ram[wi];
            }
        }
    }
    prev_pc_w = cur_state.pc_w;
    prev_ir = cur_state.ir;
    prev_halted = cur_state.halted;

    int should_present = (xray_mode || tick == 0u || tick == 1u || (tick & 7u) == 0u ||
                          ctrl_changed || out_changed || force_present || SMOKE_TICKS > 0u);
    if (fb.initialized && should_present) {
        force_present = 0;
        if (SMOKE_TICKS == 0u) save_y_snapshot(y, stride, w, h);
        render_dashboard(y, stride, w, h, tick, rel, 0u);
        decay_highlight_ages();
        if (xray_mode && SMOKE_TICKS == 0u) delay_ms(20u);
    }

    if (tick == 0u || tick == 1u || (tick & 63u) == 0u ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = (timer_get_usec() - t_boot) / 1000u;
        printk("RV32_TICK: prog=%u tick=%u PC=0x%x IR=0x%x T=%u halted=%u fps=%u elapsed_ms=%u\n",
               active_prog, tick, (uint32_t)(cur_state.pc_w << 2), cur_state.ir,
               (uint32_t)cur_state.t_rot, (uint32_t)cur_state.halted, current_fps, ms);
    }
}

static const uint8_t *program_init_ckpt(uint32_t prog) {
    if (prog == PROG_FIB)    return rv32_prog_ckpt_fib;
    if (prog == PROG_PRIMES) return rv32_prog_ckpt_primes;
    return rv32_prog_ckpt_decrypt;
}

static uint32_t decode_program_init(uint32_t prog) {
    return build_restore_stream(program_init_ckpt(prog));
}

static void start_program(uint32_t prog) {
    if (prog >= NUM_PROGS) prog = PROG_DECRYPT;
    active_prog = prog;
    prog_frame_base = frames_fed;
    ticks_done = 0u;
    last_rel_frame = 0u;
    last_sub_frame = 0u;
    has_prev_state = 0;
    preserve_cipher_words = 0;
    prev_pc_w = 0xFFu;
    prev_ir = 0xFFFFFFFFu;
    prev_halted = 0xFFu;
    force_present = 1;
    paused = 0;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    const uint8_t *ckpt = program_init_ckpt(prog);
    memcpy(last_ckpt_bytes, ckpt, RV32_CKPT_BYTES);
    last_ckpt_tick = 0u;
    has_ckpt = 1;

    uint32_t init_len = build_restore_stream(ckpt);
    int rc = h264_engine_feed(&eng, init_buf, init_len, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("init feed failed: %d\n", rc);
    frames_fed += 1u;
    printk("RV32: started program %u (base_frame=%u)\n", prog, prog_frame_base);
}

static void restore_checkpoint(const uint8_t ckpt_bytes[RV32_CKPT_BYTES]) {
    prog_frame_base = frames_fed;
    ticks_done = 0u;
    last_rel_frame = 0u;
    last_sub_frame = 0u;
    has_prev_state = 0;
    preserve_cipher_words = 1;
    prev_pc_w = 0xFFu;
    prev_ir = 0xFFFFFFFFu;
    prev_halted = 0xFFu;
    force_present = 1;
    paused = 0;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    memcpy(last_ckpt_bytes, ckpt_bytes, RV32_CKPT_BYTES);
    last_ckpt_tick = 0u;
    has_ckpt = 1;

    uint32_t init_len = build_restore_stream(ckpt_bytes);
    int rc = h264_engine_feed(&eng, init_buf, init_len, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("restore feed failed: %d\n", rc);
    frames_fed += 1u;
    printk("RV32_RESTORE_OK\n");
}

static void handle_uart_restore(void) {
    /* Wait briefly to see if sender is streaming L<hex> immediately; otherwise signal ready. */
    uint32_t t_wait = timer_get_usec();
    while (!uart_has_data() && (uint32_t)(timer_get_usec() - t_wait) < 200u) {
    }
    if (!uart_has_data()) {
        printk("RV32_RESTORE_READY\n");
    }

    uint8_t rx_bytes[RV32_CKPT_BYTES];
    for (uint32_t i = 0u; i < RV32_CKPT_BYTES; i++) {
        int hi = uart_read_hex_nibble(5000000u);
        if (hi < 0) {
            printk("RV32_RESTORE_ERR: %s at byte %u\n", (hi == -2) ? "timeout" : "bad_hex", i);
            return;
        }
        int lo = uart_read_hex_nibble(5000000u);
        if (lo < 0) {
            printk("RV32_RESTORE_ERR: %s at byte %u\n", (lo == -2) ? "timeout" : "bad_hex", i);
            return;
        }
        rx_bytes[i] = (uint8_t)((hi << 4) | lo);
    }

    uint32_t exp_crc = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        int nib = uart_read_hex_nibble(5000000u);
        if (nib < 0) {
            printk("RV32_RESTORE_ERR: %s in crc\n", (nib == -2) ? "timeout" : "bad_hex");
            return;
        }
        exp_crc = (exp_crc << 4) | (uint32_t)nib;
    }

    uint32_t got_crc = rv32_crc32(rx_bytes, RV32_CKPT_BYTES);
    if (got_crc != exp_crc) {
        printk("RV32_RESTORE_ERR: crc_mismatch got=0x%x exp=0x%x\n", got_crc, exp_crc);
        return;
    }

    restore_checkpoint(rx_bytes);
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u) {
        panic("vc_mem invalid\n");
    }
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("RV32_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("RV32_HDMI: 640x480 double-buffered dashboard active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_buf     = kmalloc_notzero(RV32_MAX_INIT_LEN);
    idr_rbsp_buf = kmalloc_notzero(RV32_IDR_RBSP_LEN);
    loop_buf     = kmalloc_notzero(RV32_LOOP_LEN);
    last_y_copy  = kmalloc_notzero(RV32_WIDTH * RV32_HEIGHT);

    if (vpu8_lz_decode(rv32_idr_rbsp_lz, sizeof(rv32_idr_rbsp_lz),
                       idr_rbsp_buf, RV32_IDR_RBSP_LEN) != RV32_IDR_RBSP_LEN) {
        panic("rv32 idr rbsp lz decode failed\n");
    }
    if (vpu8_lz_decode(rv32_loop_lz, sizeof(rv32_loop_lz),
                       loop_buf, RV32_LOOP_LEN) != RV32_LOOP_LEN) {
        panic("rv32 loop lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, RV32_WIDTH, RV32_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    if (SMOKE_TICKS > 0u) {
        active_prog = PROG_DECRYPT;
        prog_frame_base = 0u;
        uint32_t init_len = decode_program_init(PROG_DECRYPT);
        rc = h264_engine_run_loop(&eng, init_buf, init_len,
                                  loop_buf, RV32_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * RV32_LOOP_FRAMES) {
            panic("unexpected frame count: %u\n", eng.frames_out);
        }
        printk("DEMO_SMOKE_PASS: riscv ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    printk("RV32_KEYS: [1]DECRYPT [2]FIB [3]PRIMES [X]XRAY [SPC]PAUSE [S]STEP [R]RST [C]CKPT [L]LOAD\n");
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
                start_program(PROG_PRIMES);
                step_once = 0;
            } else if (k == 'r' || k == 'R') {
                start_program(active_prog);
                step_once = 0;
            } else if (k == 'c' || k == 'C') {
                emit_checkpoint();
            } else if (k == 'l' || k == 'L') {
                handle_uart_restore();
                step_once = 0;
            } else if (k == 'x' || k == 'X') {
                xray_mode = !xray_mode;
                force_present = 1;
                ui_dirty = 1;
                printk("RV32: xray_mode=%d\n", xray_mode);
            } else if (k == ' ') {
                paused = !paused;
                step_once = 0;
                force_present = 1;
                ui_dirty = 1;
                printk("RV32: paused=%d\n", paused);
            } else if (k == 's' || k == 'S') {
                if (paused) {
                    step_once = 1;
                    force_present = 1;
                }
            }
        }

        if (paused && !step_once) {
            if (ui_dirty && has_last_frame && fb.initialized) {
                render_dashboard(last_y_copy, RV32_WIDTH, RV32_WIDTH, RV32_HEIGHT,
                                 ticks_done, last_rel_frame, last_sub_frame);
            }
            delay_ms(10u);
            continue;
        }

        step_once = 0;
        rc = h264_engine_feed(&eng, loop_buf, RV32_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("loop feed failed: %d\n", rc);
        frames_fed += RV32_LOOP_FRAMES;
    }
}
