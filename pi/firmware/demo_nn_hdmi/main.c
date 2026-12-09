#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "nn_stream.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

#define NN_FRAMES_PER_INFER (1u + NN_NUM_FRAMES)
#define NN_BOOT_BUF_MAX     (NN_SPS_PPS_LEN + 5u + ((NN_IDR_RBSP_LEN * 3u) / 2u) + 64u)
#define NN_PENDING_RING     64u

/* Dashboard palette (0x00RRGGBB) */
#define COL_BG              0x070B14u
#define COL_HEADER_BG       0x0F172Au
#define COL_CARD_BG         0x111827u
#define COL_CARD_INNER      0x0B1120u
#define COL_BORDER          0x334155u
#define COL_BAR_TRACK       0x1E293Bu
#define COL_CYAN            0x22D3EEu
#define COL_CYAN_HI         0xCFFAFEu
#define COL_BLUE            0x3B82F6u
#define COL_SLATE_BAR       0x475569u
#define COL_EMERALD         0x10B981u
#define COL_EMERALD_HI      0x34D399u
#define COL_EMERALD_BG      0x064E3Bu
#define COL_CRIMSON         0xEF4444u
#define COL_CRIMSON_BG      0x7F1D1Du
#define COL_AMBER           0xF59E0Bu
#define COL_AMBER_BG        0x78350Fu
#define COL_PILL_BG         0x0E4A6Bu
#define COL_TEXT            0xF1F5F9u
#define COL_TEXT_MID        0xCBD5E1u
#define COL_TEXT_DIM        0x94A3B8u

typedef struct {
    uint32_t sample_idx;
    uint32_t frame_base;
    uint32_t start_us;
} infer_req_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *idr_rbsp;
static uint8_t *net_buf;
static uint8_t *boot_nal_buf;
static uint8_t *last_y_copy;

static infer_req_t pending_ring[NN_PENDING_RING];
static uint32_t next_infer_id = 0u;
static uint32_t frames_fed = 0u;

static uint32_t cur_sample = 0u;
static uint32_t last_sample = 0u;
static uint32_t last_pred = 0u;
static uint32_t last_infer_ms = 0u;
static uint32_t total_inferred = 0u;
static uint32_t total_correct = 0u;
static uint8_t last_hidden[16];
static uint8_t last_logits[10];
static int auto_cycle = 1;
static int has_last_frame = 0;

/* Patch the 8x8 digit into idr_rbsp and pack SPS + PPS + IDR EBSP into boot_nal_buf. */
static uint32_t build_digit_stream(uint32_t sample) {
    if (sample >= NN_NUM_SAMPLES) sample = 0u;

    for (uint32_t mb_r = 0u; mb_r < 4u; mb_r++) {
        for (uint32_t mb_c = 0u; mb_c < 4u; mb_c++) {
            uint8_t *luma = idr_rbsp + nn_input_mb_off[mb_r * 4u + mb_c];
            for (uint32_t qr = 0u; qr < 2u; qr++) {
                uint32_t dr = mb_r * 2u + qr;
                uint8_t row_bits = nn_samples_bits[sample][dr];
                for (uint32_t qc = 0u; qc < 2u; qc++) {
                    uint32_t dc = mb_c * 2u + qc;
                    uint8_t px_val = ((row_bits >> (7u - dc)) & 1u)
                                         ? (uint8_t)NN_INPUT_SCALE
                                         : 0u;
                    for (uint32_t r = 0u; r < 8u; r++) {
                        uint8_t *dst_row = luma + (qr * 8u + r) * 16u + (qc * 8u);
                        for (uint32_t c = 0u; c < 8u; c++) {
                            dst_row[c] = px_val;
                        }
                    }
                }
            }
        }
    }

    memcpy(boot_nal_buf, nn_sps_pps, NN_SPS_PPS_LEN);
    uint32_t pos = NN_SPS_PPS_LEN;
    boot_nal_buf[pos++] = 0x00u;
    boot_nal_buf[pos++] = 0x00u;
    boot_nal_buf[pos++] = 0x00u;
    boot_nal_buf[pos++] = 0x01u;
    boot_nal_buf[pos++] = 0x65u;

    uint32_t zeros = 0u;
    for (uint32_t i = 0u; i < NN_IDR_RBSP_LEN; i++) {
        uint8_t b = idr_rbsp[i];
        if (zeros >= 2u && b <= 0x03u) {
            boot_nal_buf[pos++] = 0x03u;
            zeros = 0u;
        }
        boot_nal_buf[pos++] = b;
        if (b == 0x00u) {
            zeros++;
        } else {
            zeros = 0u;
        }
    }

    return pos;
}

static uint32_t nn_minimap_color(uint8_t v) {
    if (v == 0u) return COL_BG;
    if (v < 32u) {
        /* Input pixels (scale=8) & hidden ReLU activations (1..24): bright cyan glow */
        uint32_t r = (uint32_t)v * 3u;
        uint32_t g = 116u + (uint32_t)v * 4u;
        uint32_t b = 188u + (uint32_t)v * 2u;
        if (g > 255u) g = 255u;
        if (b > 255u) b = 255u;
        return (r << 16) | (g << 8) | b;
    }
    if (v < NN_LOGIT_OFFSET) {
        /* Sub-threshold / negative logits: cool indigo-blue */
        uint32_t d = (uint32_t)v - 32u;
        uint32_t r = 48u + (d >> 1);
        uint32_t g = 96u + d;
        uint32_t b = 224u;
        if (g > 255u) g = 255u;
        return (r << 16) | (g << 8) | b;
    }
    /* Positive logits (>= 120): bright emerald-white */
    uint32_t d = (uint32_t)v - NN_LOGIT_OFFSET;
    uint32_t r = 52u + d * 4u;
    uint32_t g = 211u + d;
    uint32_t b = 153u + d * 2u;
    if (r > 255u) r = 255u;
    if (g > 255u) g = 255u;
    if (b > 255u) b = 255u;
    return (r << 16) | (g << 8) | b;
}

/* Downscale Frame 16 Y-plane (320x240) into a brightened minimap box using max pooling
 * over 2x4 blocks so small 8x8 neuron cells stand out crisply. */
static void blit_nn_minimap(uint32_t dst_x, uint32_t dst_y,
                            const uint8_t *y, uint32_t stride,
                            uint32_t src_w, uint32_t src_h) {
    if (!fb.initialized || !y) return;
    /* 160x54 covers 320x216 (2x4 max-pool) with exact shifts and zero division. */
    const uint32_t mw = 160u;
    const uint32_t mh = 54u;
    uint32_t back = 1u - (fb.front & 1u);
    volatile uint32_t *base =
        (volatile uint32_t *)((uintptr_t)fb.cpu_base + (uintptr_t)back * fb.height * fb.pitch_bytes);

    for (uint32_t dy = 0u; dy < mh; dy++) {
        uint32_t sy0 = dy << 2;
        volatile uint32_t *out_row = base + (size_t)(dst_y + dy) * fb.pitch_words + dst_x;
        for (uint32_t dx = 0u; dx < mw; dx++) {
            uint32_t sx0 = dx << 1;
            uint8_t best = 0u;
            for (uint32_t oy = 0u; oy < 4u; oy++) {
                uint32_t sy = sy0 + oy;
                if (sy >= src_h) break;
                const uint8_t *srow = y + (size_t)sy * stride;
                if (sx0 < src_w && srow[sx0] > best) best = srow[sx0];
                if (sx0 + 1u < src_w && srow[sx0 + 1u] > best) best = srow[sx0 + 1u];
            }
            out_row[dx] = nn_minimap_color(best);
        }
    }
}

static void draw_uint2(uint32_t x, uint32_t y, uint32_t val, uint32_t fg) {
    uint32_t tens = (val / 10u) % 10u;
    uint32_t ones = val % 10u;
    hdmi_draw_char(&fb, x, y, (char)('0' + tens), fg, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, x + 8u, y, (char)('0' + ones), fg, HDMI_BG_TRANSPARENT, 1u);
}

static void render_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    static const char hex_dig[16] = "0123456789ABCDEF";
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* ---- 1. Top Bar (y=0..32) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 32u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 32u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 10u, 12u, "H.264 VIDEO-CODEC NPU: DIGIT CLASSIFIER",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 336u, 8u, 98u, 16u, COL_PILL_BG);
    hdmi_draw_rect(&fb, 336u, 8u, 98u, 16u, COL_CYAN);
    hdmi_draw_text(&fb, 341u, 12u, "16 B-FRAMES", COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 444u, 12u, "INFER:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t nd = hdmi_draw_uint(&fb, 494u, 12u, last_infer_ms, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 494u + nd * 8u, 12u, "MS", COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    if (auto_cycle) {
        hdmi_fill_rect(&fb, 578u, 8u, 52u, 16u, COL_EMERALD_BG);
        hdmi_draw_rect(&fb, 578u, 8u, 52u, 16u, COL_EMERALD_HI);
        hdmi_draw_text(&fb, 588u, 12u, "AUTO", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    } else {
        hdmi_fill_rect(&fb, 578u, 8u, 52u, 16u, COL_AMBER_BG);
        hdmi_draw_rect(&fb, 578u, 8u, 52u, 16u, COL_AMBER);
        hdmi_draw_text(&fb, 588u, 12u, "HOLD", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    }

    /* ---- 2. Left Column: 8x8 Input Digit Box (x=12..204, y=38..228) ---- */
    hdmi_fill_rect(&fb, 12u, 38u, 192u, 190u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 12u, 38u, 192u, 190u, COL_BORDER);

    hdmi_draw_text(&fb, 20u, 42u, "SAMPLE ", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    draw_uint2(76u, 42u, last_sample + 1u, COL_TEXT);
    hdmi_draw_text(&fb, 92u, 42u, "/20", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 170u, 42u, "8x8", COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    /* 8x8 digit grid at (x=22, y=54, 160x160 -> 20x20 px per cell) */
    hdmi_fill_rect(&fb, 22u, 54u, 160u, 160u, COL_BG);
    hdmi_draw_rect(&fb, 21u, 53u, 162u, 162u, COL_CYAN);
    for (uint32_t r = 0u; r < 8u; r++) {
        uint8_t bits = nn_samples_bits[last_sample][r];
        uint32_t cy = 54u + r * 20u;
        for (uint32_t c = 0u; c < 8u; c++) {
            uint32_t cx = 22u + c * 20u;
            if ((bits >> (7u - c)) & 1u) {
                hdmi_fill_rect(&fb, cx + 1u, cy + 1u, 18u, 18u, COL_CYAN);
                hdmi_fill_rect(&fb, cx + 3u, cy + 3u, 14u, 14u, COL_CYAN_HI);
            } else {
                hdmi_fill_rect(&fb, cx + 1u, cy + 1u, 18u, 18u, COL_CARD_INNER);
            }
        }
    }
    hdmi_draw_text(&fb, 22u, 217u, nn_samples_name[last_sample], COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 3. Left Column: Giant Prediction Card (x=12, y=232, w=192, h=124) ---- */
    uint32_t true_label = (uint32_t)nn_samples_label[last_sample];
    int correct = (last_pred == true_label);
    uint32_t pred_col = correct ? COL_EMERALD_HI : COL_CRIMSON;

    hdmi_fill_rect(&fb, 12u, 232u, 192u, 124u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 12u, 232u, 192u, 124u, pred_col);
    hdmi_draw_text(&fb, 20u, 240u, "PREDICTED:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* Giant scale=5 digit (40x40 px) */
    hdmi_fill_rect(&fb, 22u, 254u, 58u, 54u, COL_CARD_INNER);
    hdmi_draw_rect(&fb, 22u, 254u, 58u, 54u, COL_BORDER);
    hdmi_draw_char(&fb, 31u, 261u, (char)('0' + (last_pred % 10u)),
                   pred_col, HDMI_BG_TRANSPARENT, 5u);

    hdmi_draw_text(&fb, 92u, 260u, "TRUE:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 140u, 256u, (char)('0' + (true_label % 10u)),
                   COL_TEXT, HDMI_BG_TRANSPARENT, 2u);

    /* PASS / MISS badge */
    hdmi_fill_rect(&fb, 92u, 284u, 96u, 22u, correct ? COL_EMERALD_BG : COL_CRIMSON_BG);
    hdmi_draw_rect(&fb, 92u, 284u, 96u, 22u, pred_col);
    hdmi_draw_text(&fb, 124u, 291u, correct ? "PASS" : "MISS",
                   pred_col, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_hline(&fb, 20u, 316u, 176u, COL_BORDER);

    hdmi_draw_text(&fb, 20u, 325u, "ACC:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    uint32_t acc_x = 56u;
    uint32_t n1 = hdmi_draw_uint(&fb, acc_x, 325u, total_correct, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
    acc_x += n1 * 8u;
    hdmi_draw_char(&fb, acc_x, 325u, '/', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    acc_x += 8u;
    hdmi_draw_uint(&fb, acc_x, 325u, total_inferred, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    uint32_t pct = (total_inferred > 0u) ? hdmi_udiv32(total_correct * 100u, total_inferred) : 0u;
    uint32_t n2 = hdmi_draw_uint(&fb, 152u, 325u, pct, COL_CYAN, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_char(&fb, 152u + n2 * 8u, 325u, '%', COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 20u, 341u, "INT8 WEIGHTS IN B-SLICE", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 4. Left Column: Raw H.264 Silicon Minimap (x=12, y=366, w=192, h=72) ---- */
    hdmi_fill_rect(&fb, 12u, 366u, 192u, 72u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 12u, 366u, 192u, 72u, COL_BORDER);
    hdmi_draw_text(&fb, 20u, 370u, "H.264 FRAME 16 SILICON", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_rect(&fb, 27u, 380u, 162u, 56u, COL_BORDER);
    blit_nn_minimap(28u, 381u, y, stride, w, h);

    /* ---- 5. Right Column: Layer 1 Hidden ReLU Activations (x=220, y=42, w=408, h=104) ---- */
    hdmi_fill_rect(&fb, 220u, 42u, 408u, 104u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 220u, 42u, 408u, 104u, COL_BORDER);
    hdmi_draw_text(&fb, 228u, 49u, "LAYER 1: 16 HIDDEN RELU NEURONS (H.264 FRAME 6)",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_hline(&fb, 230u, 124u, 388u, COL_BORDER);
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t bx = 234u + i * 24u;
        hdmi_fill_rect(&fb, bx, 67u, 18u, 56u, COL_BAR_TRACK);
        uint32_t bar_h = (uint32_t)last_hidden[i] * 2u;
        if (bar_h > 56u) bar_h = 56u;
        if (bar_h > 0u) {
            uint32_t top_y = 123u - bar_h;
            uint32_t bcol = (bar_h >= 24u) ? COL_CYAN : COL_BLUE;
            hdmi_fill_rect(&fb, bx, top_y, 18u, bar_h, bcol);
            uint32_t cap_h = (bar_h >= 2u) ? 2u : 1u;
            hdmi_fill_rect(&fb, bx, top_y, 18u, cap_h, COL_CYAN_HI);
        }
        hdmi_draw_char(&fb, bx + 5u, 130u, hex_dig[i],
                       (bar_h > 0u) ? COL_TEXT_MID : COL_TEXT_DIM,
                       HDMI_BG_TRANSPARENT, 1u);
    }

    /* ---- 6. Right Column: Layer 2 Output Class Scores (x=220, y=156, w=408, h=282) ---- */
    hdmi_fill_rect(&fb, 220u, 156u, 408u, 282u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 220u, 156u, 408u, 282u, COL_BORDER);
    hdmi_draw_text(&fb, 228u, 163u, "LAYER 2: 10 OUTPUT LOGITS (H.264 FRAME 12)",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    /* Subtle zero-logit reference line at logits == NN_LOGIT_OFFSET (120 -> bar_w = 180) */
    hdmi_draw_vline(&fb, 256u + 180u, 178u, 252u, COL_BORDER);

    for (uint32_t c = 0u; c < 10u; c++) {
        uint32_t ry = 180u + c * 25u;
        int is_win = (c == last_pred);

        hdmi_draw_char(&fb, 230u, ry + 5u, (char)('0' + c),
                       is_win ? COL_CYAN : COL_TEXT_MID, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_char(&fb, 238u, ry + 5u, ':',
                       is_win ? COL_CYAN : COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

        hdmi_fill_rect(&fb, 254u, ry + 1u, 264u, 17u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, 254u, ry + 1u, 264u, 17u, is_win ? COL_CYAN : COL_BAR_TRACK);

        uint32_t lv = (uint32_t)last_logits[c];
        uint32_t bw = (lv > 60u) ? (lv - 60u) * 3u : 2u;
        if (bw < 2u) bw = 2u;
        if (bw > 260u) bw = 260u;

        uint32_t bar_col;
        if (is_win) {
            bar_col = COL_CYAN;
        } else if (lv >= NN_LOGIT_OFFSET) {
            bar_col = COL_BLUE;
        } else {
            bar_col = COL_SLATE_BAR;
        }
        hdmi_fill_rect(&fb, 256u, ry + 3u, bw, 13u, bar_col);

        /* Signed score relative to NN_LOGIT_OFFSET (120) */
        int32_t s_val = (int32_t)lv - (int32_t)NN_LOGIT_OFFSET;
        uint32_t mag = (s_val < 0) ? (uint32_t)(-s_val) : (uint32_t)s_val;
        uint32_t sc_col = is_win ? COL_CYAN : (s_val >= 0 ? COL_TEXT_MID : COL_TEXT_DIM);
        hdmi_draw_char(&fb, 526u, ry + 5u, (s_val < 0) ? '-' : '+', sc_col, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_uint(&fb, 534u, ry + 5u, mag, sc_col, HDMI_BG_TRANSPARENT, 1u);

        if (is_win) {
            hdmi_draw_text(&fb, 580u, ry + 5u, "<MAX", COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
        }
    }

    /* ---- 7. Bottom Control Bar (y=448..479) ---- */
    hdmi_draw_hline(&fb, 0u, 448u, 640u, COL_BORDER);
    hdmi_fill_rect(&fb, 0u, 449u, 640u, 31u, COL_HEADER_BG);
    hdmi_draw_text(&fb, 14u, 460u,
                   "KEYS: [0..9]DIGIT [N]NEXT [SPC]AUTO-CYCLE [R]RESET",
                   COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 526u, 460u, "320x240 H.264", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    hdmi_flip(&fb);
}

static void save_y_snapshot(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!last_y_copy || !y) return;
    uint32_t cw = (w < NN_WIDTH) ? w : NN_WIDTH;
    uint32_t ch = (h < NN_HEIGHT) ? h : NN_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y_copy + (size_t)row * NN_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_frame = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    uint32_t infer_id = frame_idx / NN_FRAMES_PER_INFER;
    uint32_t sub      = frame_idx % NN_FRAMES_PER_INFER;
    const infer_req_t *req = &pending_ring[infer_id & (NN_PENDING_RING - 1u)];
    if (frame_idx != req->frame_base + NN_NUM_FRAMES || sub != NN_NUM_FRAMES) return;

    uint32_t s = req->sample_idx;
    if (s >= NN_NUM_SAMPLES) s = 0u;

    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t px = nn_hidden_xy[i][0];
        uint32_t py = nn_hidden_xy[i][1];
        last_hidden[i] = (px < w && py < h) ? y[(size_t)py * stride + px] : 0u;
    }

    uint32_t pred = 0u;
    for (uint32_t c = 0u; c < 10u; c++) {
        uint32_t px = nn_logit_xy[c][0];
        uint32_t py = nn_logit_xy[c][1];
        uint8_t val = (px < w && py < h) ? y[(size_t)py * stride + px] : 0u;
        last_logits[c] = val;
        if (c > 0u && val > last_logits[pred]) pred = c;
    }

    uint32_t now_us = timer_get_usec();
    last_infer_ms = (now_us - req->start_us) / 1000u;
    last_sample = s;
    last_pred = pred;
    total_inferred++;
    uint32_t true_label = (uint32_t)nn_samples_label[s];
    if (pred == true_label) {
        total_correct++;
    }

    if (SMOKE_TICKS == 0u) {
        save_y_snapshot(y, stride, w, h);
    }
    if (fb.initialized) {
        render_dashboard(y, stride, w, h);
    }

    printk("NN_INFER: sample=%u (%s) true=%u pred=%u [%s] infer_ms=%u acc=%u/%u\n",
           s, nn_samples_name[s], true_label, pred,
           (pred == true_label) ? "PASS" : "MISS",
           last_infer_ms, total_correct, total_inferred);

    if (SMOKE_TICKS > 0u && pred != true_label) {
        panic("NN smoke mismatch: sample=%u (%s) pred=%u expected=%u\n",
              s, nn_samples_name[s], pred, true_label);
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

static void submit_digit_inference(uint32_t sample) {
    if (sample >= NN_NUM_SAMPLES) sample = 0u;
    uint32_t id = next_infer_id++;
    infer_req_t *req = &pending_ring[id & (NN_PENDING_RING - 1u)];
    req->sample_idx = sample;
    req->frame_base = frames_fed;
    req->start_us = timer_get_usec();

    uint32_t boot_len = build_digit_stream(sample);
    int rc = h264_engine_feed(&eng, boot_nal_buf, boot_len, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("nn boot feed failed: %d\n", rc);

    rc = h264_engine_feed(&eng, net_buf, NN_NET_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("nn net feed failed: %d\n", rc);

    frames_fed += NN_FRAMES_PER_INFER;
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("NN_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("NN_HDMI: 640x480 Video-Codec NPU dashboard active (pitch=%u)\n", fb.pitch_bytes);
    }

    idr_rbsp     = kmalloc_notzero(NN_IDR_RBSP_LEN);
    net_buf      = kmalloc_notzero(NN_NET_LEN);
    boot_nal_buf = kmalloc_notzero(NN_BOOT_BUF_MAX);
    last_y_copy  = kmalloc_notzero(NN_WIDTH * NN_HEIGHT);

    if (vpu8_lz_decode(nn_idr_rbsp_lz, sizeof(nn_idr_rbsp_lz),
                       idr_rbsp, NN_IDR_RBSP_LEN) != NN_IDR_RBSP_LEN ||
        vpu8_lz_decode(nn_net_lz, sizeof(nn_net_lz),
                       net_buf, NN_NET_LEN) != NN_NET_LEN) {
        panic("nn lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, NN_WIDTH, NN_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    uint32_t smoke_n = SMOKE_TICKS;
    if (smoke_n > 0u) {
        uint32_t s = 0u;
        for (uint32_t i = 0u; i < smoke_n; i++) {
            submit_digit_inference(s);
            if (++s >= NN_NUM_SAMPLES) s = 0u;
        }
        rc = h264_engine_finish(&eng);
        if (rc < 0) panic("h264_engine_finish failed: %d\n", rc);
        if (eng.frames_out != smoke_n * NN_FRAMES_PER_INFER)
            panic("unexpected nn frame count: %u\n", eng.frames_out);
        if (total_inferred != smoke_n || total_correct != smoke_n)
            panic("unexpected nn accuracy: %u/%u (expected %u)\n",
                  total_correct, total_inferred, smoke_n);
        printk("DEMO_SMOKE_PASS: nn digits=%u frames=%u\n", total_inferred, eng.frames_out);
        clean_reboot();
    }

    printk("NN_KEYS: [0..9]DIGIT [N]NEXT [SPC]AUTO-CYCLE [R]RESET\n");
    cur_sample = 0u;
    auto_cycle = 1;

    for (;;) {
        submit_digit_inference(cur_sample);
        pump_until_frames(frames_fed, 1000000u);

        uint32_t waited_ms = 0u;
        int jump_now = 0;

        while (!jump_now) {
            int ui_dirty = 0;
            while (uart_has_data()) {
                uint8_t k = uart_get8();
                if (k >= '0' && k <= '9') {
                    cur_sample = (uint32_t)(k - '0');
                    auto_cycle = 0;
                    jump_now = 1;
                    break;
                } else if (k == 'n' || k == 'N') {
                    cur_sample = (cur_sample + 1u >= NN_NUM_SAMPLES) ? 0u : cur_sample + 1u;
                    jump_now = 1;
                    break;
                } else if (k == ' ') {
                    auto_cycle = !auto_cycle;
                    waited_ms = 0u;
                    ui_dirty = 1;
                    printk("NN_CTRL: auto_cycle=%d\n", auto_cycle);
                } else if (k == 'r' || k == 'R') {
                    total_inferred = 0u;
                    total_correct = 0u;
                    cur_sample = 0u;
                    auto_cycle = 1;
                    jump_now = 1;
                    printk("NN_CTRL: reset\n");
                    break;
                }
            }

            if (jump_now) break;

            if (ui_dirty && has_last_frame && fb.initialized) {
                render_dashboard(last_y_copy, NN_WIDTH, NN_WIDTH, NN_HEIGHT);
            }

            if (eng.frames_out < frames_fed) {
                pump_until_frames(frames_fed, 10000u);
            } else {
                delay_ms(10u);
            }

            if (auto_cycle) {
                waited_ms += 10u;
                if (waited_ms >= 1200u) {
                    cur_sample = (cur_sample + 1u >= NN_NUM_SAMPLES) ? 0u : cur_sample + 1u;
                    break;
                }
            }
        }
    }
}
