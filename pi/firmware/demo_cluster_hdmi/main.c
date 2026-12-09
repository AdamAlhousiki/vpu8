#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "cluster_stream.h"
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
#define COL_TEXT_DIM    0x94A3B8u
#define COL_BAR_BG      0x1E293Bu

typedef struct {
    uint8_t pc;
    uint8_t t_rot;
    uint8_t s_phase;
    uint8_t mem[CLUSTER_MEM_SIZE];
} core_state_t;

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint8_t *init_buf;
static uint8_t *loop_buf;

static uint32_t prog_frame_base = 0u;
static uint32_t frames_fed = 0u;
static uint32_t ticks_done = 0u;

static int paused = 0;
static int force_present = 0;

static uint32_t t_boot = 0u;
static uint32_t fps_last_us = 0u;
static uint32_t fps_last_frame = 0u;
static uint32_t current_fps = 0u;

static core_state_t cores[CLUSTER_NUM_CORES];
static uint8_t prev_pc[CLUSTER_NUM_CORES];
static uint8_t c0_init_cipher[CLUSTER_C0_LEN];
static uint8_t c2_init_cipher[CLUSTER_C2_LEN];
static uint8_t prev_c0[CLUSTER_C0_LEN];
static uint8_t prev_c1[CLUSTER_C1_COUNT];
static uint8_t prev_c2[CLUSTER_C2_LEN];
static uint8_t prev_c3 = 0xFFu;
static int has_prev = 0;

static uint32_t sample_u8_local(const uint8_t *core_y, uint32_t stride,
                                uint32_t cw, uint32_t ch,
                                const uint16_t coords[8][2]) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < 8u; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < cw && py < ch && core_y[(size_t)py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static uint32_t sample_nbits_local(const uint8_t *core_y, uint32_t stride,
                                   uint32_t cw, uint32_t ch,
                                   const uint16_t coords[][2], uint32_t nbits) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < nbits; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < cw && py < ch && core_y[(size_t)py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static void decode_core_state(const uint8_t *core_y, uint32_t stride,
                              uint32_t cw, uint32_t ch, core_state_t *st) {
    st->pc      = (uint8_t)sample_u8_local(core_y, stride, cw, ch, cluster_pc_xy);
    st->t_rot   = (uint8_t)sample_nbits_local(core_y, stride, cw, ch, cluster_t_xy, CLUSTER_T_BITS);
    st->s_phase = (uint8_t)sample_nbits_local(core_y, stride, cw, ch, cluster_s_xy, 5u);

    uint32_t t_rot = (uint32_t)st->t_rot;
    for (uint32_t w = 0u; w < CLUSTER_MEM_SIZE; w++) {
        uint8_t val = 0u;
        for (uint32_t bit = 0u; bit < 8u; bit++) {
            uint32_t s_idx = w * 8u + bit;
            uint32_t px = (s_idx % CLUSTER_W8) * 8u + 4u;
            uint32_t py = (s_idx / CLUSTER_W8) * 8u + 4u;
            if (px < cw && py < ch && core_y[(size_t)py * stride + px] >= 64u)
                val |= (uint8_t)(1u << bit);
        }
        st->mem[(t_rot + w) & (CLUSTER_MEM_SIZE - 1u)] = val;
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

static void draw_decrypt_strip(uint32_t cx, uint32_t cy, const core_state_t *st,
                               uint32_t buf_addr, uint32_t buf_len,
                               const uint8_t *init_cipher, uint32_t tick) {
    hdmi_draw_text(&fb, cx + 14u, cy + 190u, "OUT:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);

    uint32_t ptr_val = (uint32_t)st->mem[1];
    uint32_t dec_ptr_cnt = (ptr_val > buf_addr) ? (ptr_val - buf_addr) : 0u;
    if (dec_ptr_cnt > buf_len) dec_ptr_cnt = buf_len;

    for (uint32_t i = 0u; i < buf_len; i++) {
        uint8_t b = st->mem[buf_addr + i];
        int is_dec = (i < dec_ptr_cnt) || (tick > 0u && b != init_cipher[i]);
        char ch;
        uint32_t col;
        if (is_dec) {
            ch = (b >= 0x20u && b <= 0x7Eu) ? (char)b : '.';
            col = COL_EMERALD_HI;
        } else {
            ch = (b >= 0x21u && b <= 0x7Eu) ? (char)b : '#';
            col = COL_AMBER_DIM;
        }
        hdmi_draw_char(&fb, cx + 56u + i * 16u, cy + 186u, ch, col, HDMI_BG_TRANSPARENT, 2u);
    }
}

static void render_cluster_dashboard(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                                     uint32_t tick, uint32_t rel_frame) {
    static const uint32_t card_xy[4][2] = {
        {6u,   34u},
        {324u, 34u},
        {6u,   256u},
        {324u, 256u},
    };
    static const char *const titles[4] = {
        "CORE 0: DECRYPT",
        "CORE 1: FIBONACCI",
        "CORE 2: DECRYPT",
        "CORE 3: COUNTER",
    };
    static const uint8_t halt_pc[4] = {15u, 42u, 15u, 9u};

    if (!fb.initialized) return;
    hdmi_clear_back(&fb, COL_BG);

    /* ---- Top Bar (y=0..28) ---- */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 28u, COL_HEADER_BG);
    hdmi_draw_hline(&fb, 0u, 28u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 8u, 10u, "VPU-8 4-CORE H.264 SIMD CLUSTER", COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_draw_text(&fb, 266u, 10u, "PAUSED", COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
    } else {
        hdmi_draw_text(&fb, 266u, 10u, "[SPC/R]", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_draw_text(&fb, 336u, 10u, "TICK:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 376u, 10u, tick, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 438u, 10u, "FRM:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 470u, 10u, rel_frame, COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 544u, 10u, "FPS:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 576u, 10u, current_fps, COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);

    /* ---- 4 Quadrants (2x2 grid, 310x218 each) ---- */
    for (uint32_t c = 0u; c < CLUSTER_NUM_CORES; c++) {
        uint32_t cx = card_xy[c][0];
        uint32_t cy = card_xy[c][1];
        int halted = (cores[c].pc == halt_pc[c]);

        /* Card container */
        hdmi_fill_rect(&fb, cx, cy, 310u, 218u, COL_CARD_BG);
        hdmi_draw_rect(&fb, cx, cy, 310u, 218u, halted ? COL_EMERALD : COL_BORDER);

        /* Card title bar */
        hdmi_fill_rect(&fb, cx + 1u, cy + 1u, 308u, 22u, COL_HEADER_BG);
        hdmi_draw_hline(&fb, cx + 1u, cy + 23u, 308u, COL_BORDER);
        hdmi_draw_text(&fb, cx + 8u, cy + 8u, titles[c], COL_TEXT, HDMI_BG_TRANSPARENT, 1u);

        hdmi_draw_text(&fb, cx + 220u, cy + 8u, "PC:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_hex8(&fb, cx + 244u, cy + 8u, cores[c].pc, COL_ACCENT, HDMI_BG_TRANSPARENT, 1u);
        hdmi_draw_text(&fb, cx + 272u, cy + 8u, halted ? "HLT" : "RUN",
                       halted ? COL_EMERALD_HI : COL_AMBER, HDMI_BG_TRANSPARENT, 1u);

        /* Live miniature silicon blit of this core's 320x240 slice */
        hdmi_draw_rect(&fb, cx + 7u, cy + 27u, 296u, 146u, COL_BORDER);
        uint32_t ox = cluster_core_origin[c][0];
        uint32_t oy = cluster_core_origin[c][1];
        if (y && ox + CLUSTER_CORE_W <= w && oy + CLUSTER_CORE_H <= h) {
            const uint8_t *core_y = y + (size_t)oy * stride + ox;
            hdmi_blit_y_vpu8(&fb, cx + 8u, cy + 28u, 294u, 144u,
                             core_y, stride, CLUSTER_CORE_W, CLUSTER_CORE_H,
                             CLUSTER_TAPE_ROWS_PX, CLUSTER_STATE_ROWS_PX);
        }

        /* Live decoded output strip (y = cy + 177..210) */
        hdmi_fill_rect(&fb, cx + 8u, cy + 177u, 294u, 34u, COL_CARD_INNER);
        hdmi_draw_rect(&fb, cx + 8u, cy + 177u, 294u, 34u, COL_BORDER);

        if (c == 0u) {
            draw_decrypt_strip(cx, cy, &cores[0], CLUSTER_C0_ADDR, CLUSTER_C0_LEN,
                               c0_init_cipher, tick);
        } else if (c == 1u) {
            hdmi_draw_text(&fb, cx + 14u, cy + 190u, "FIB:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            for (uint32_t i = 0u; i < CLUSTER_C1_COUNT; i++) {
                uint8_t v = cores[1].mem[CLUSTER_C1_ADDR + i];
                hdmi_draw_uint(&fb, cx + 54u + i * 30u, cy + 190u, (uint32_t)v,
                               v > 0u ? COL_EMERALD_HI : COL_TEXT_DIM,
                               HDMI_BG_TRANSPARENT, 1u);
            }
        } else if (c == 2u) {
            draw_decrypt_strip(cx, cy, &cores[2], CLUSTER_C2_ADDR, CLUSTER_C2_LEN,
                               c2_init_cipher, tick);
        } else {
            uint32_t cnt = (uint32_t)cores[3].mem[CLUSTER_C3_ADDR];
            hdmi_draw_text(&fb, cx + 14u, cy + 184u, "CNT:", COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            uint32_t nd = hdmi_draw_uint(&fb, cx + 48u, cy + 184u, cnt,
                                         COL_EMERALD_HI, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_text(&fb, cx + 48u + nd * 8u, cy + 184u, "/99",
                           COL_TEXT_DIM, HDMI_BG_TRANSPARENT, 1u);
            hdmi_draw_text(&fb, cx + 14u, cy + 198u,
                           halted ? "TARGET HIT" : "COUNTING..",
                           halted ? COL_EMERALD_HI : COL_AMBER, HDMI_BG_TRANSPARENT, 1u);
            draw_progress_bar(cx + 114u, cy + 185u, 180u, 18u, cnt, CLUSTER_C3_TARGET, COL_EMERALD_HI);
        }
    }

    hdmi_flip(&fb);
}

static int bytes_differ(const uint8_t *a, const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        if (a[i] != b[i]) return 1;
    }
    return 0;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;

    if (frame_idx < prog_frame_base) return;
    uint32_t rel = frame_idx - prog_frame_base;
    uint32_t tick = rel / CLUSTER_LOOP_FRAMES;
    uint32_t sub  = rel % CLUSTER_LOOP_FRAMES;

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

    if (sub != 0u) return;
    ticks_done = tick;

    for (uint32_t c = 0u; c < CLUSTER_NUM_CORES; c++) {
        uint32_t ox = cluster_core_origin[c][0];
        uint32_t oy = cluster_core_origin[c][1];
        if (ox + CLUSTER_CORE_W <= w && oy + CLUSTER_CORE_H <= h) {
            const uint8_t *core_y = y + (size_t)oy * stride + ox;
            decode_core_state(core_y, stride, CLUSTER_CORE_W, CLUSTER_CORE_H, &cores[c]);
        }
    }

    int changed = !has_prev;
    if (rel == 0u || !has_prev) {
        memcpy(c0_init_cipher, &cores[0].mem[CLUSTER_C0_ADDR], CLUSTER_C0_LEN);
        memcpy(c2_init_cipher, &cores[2].mem[CLUSTER_C2_ADDR], CLUSTER_C2_LEN);
        has_prev = 1;
        changed = 1;
    } else {
        for (uint32_t c = 0u; c < CLUSTER_NUM_CORES; c++) {
            if (cores[c].pc != prev_pc[c]) changed = 1;
        }
        if (bytes_differ(prev_c0, &cores[0].mem[CLUSTER_C0_ADDR], CLUSTER_C0_LEN)) changed = 1;
        if (bytes_differ(prev_c1, &cores[1].mem[CLUSTER_C1_ADDR], CLUSTER_C1_COUNT)) changed = 1;
        if (bytes_differ(prev_c2, &cores[2].mem[CLUSTER_C2_ADDR], CLUSTER_C2_LEN)) changed = 1;
        if (prev_c3 != cores[3].mem[CLUSTER_C3_ADDR]) changed = 1;
    }

    for (uint32_t c = 0u; c < CLUSTER_NUM_CORES; c++) prev_pc[c] = cores[c].pc;
    memcpy(prev_c0, &cores[0].mem[CLUSTER_C0_ADDR], CLUSTER_C0_LEN);
    memcpy(prev_c1, &cores[1].mem[CLUSTER_C1_ADDR], CLUSTER_C1_COUNT);
    memcpy(prev_c2, &cores[2].mem[CLUSTER_C2_ADDR], CLUSTER_C2_LEN);
    prev_c3 = cores[3].mem[CLUSTER_C3_ADDR];

    int should_present = (tick == 0u || tick == 1u || (tick % 4u) == 0u ||
                          changed || force_present || SMOKE_TICKS > 0u);
    if (fb.initialized && should_present) {
        force_present = 0;
        render_cluster_dashboard(y, stride, w, h, tick, rel);
    }

    if (tick == 0u || tick == 1u || (tick % 64u) == 0u ||
        (SMOKE_TICKS > 0u && tick == SMOKE_TICKS)) {
        uint32_t ms = (timer_get_usec() - t_boot) / 1000u;
        printk("CLUSTER_TICK: tick=%u PC=[%u,%u,%u,%u] cnt=%u fps=%u elapsed_ms=%u\n",
               tick,
               (uint32_t)cores[0].pc, (uint32_t)cores[1].pc,
               (uint32_t)cores[2].pc, (uint32_t)cores[3].pc,
               (uint32_t)cores[3].mem[CLUSTER_C3_ADDR], current_fps, ms);
    }
}

static void reset_cluster(void) {
    prog_frame_base = frames_fed;
    ticks_done = 0u;
    has_prev = 0;
    force_present = 1;
    paused = 0;
    fps_last_us = timer_get_usec();
    fps_last_frame = frames_fed;

    int rc = h264_engine_feed(&eng, init_buf, CLUSTER_INIT_LEN,
                              MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("cluster init feed failed: %d\n", rc);
    frames_fed += 1u;
    printk("CLUSTER: reset 4-core SIMD cluster (base_frame=%u)\n", prog_frame_base);
}

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("CLUSTER_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("CLUSTER_HDMI: 640x480 4-core SIMD dashboard active (pitch=%u)\n", fb.pitch_bytes);
    }

    init_buf = kmalloc_notzero(CLUSTER_INIT_LEN);
    loop_buf = kmalloc_notzero(CLUSTER_LOOP_LEN);
    if (vpu8_lz_decode(cluster_init_lz, sizeof(cluster_init_lz),
                       init_buf, CLUSTER_INIT_LEN) != CLUSTER_INIT_LEN ||
        vpu8_lz_decode(cluster_loop_lz, sizeof(cluster_loop_lz),
                       loop_buf, CLUSTER_LOOP_LEN) != CLUSTER_LOOP_LEN) {
        panic("cluster lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, CLUSTER_WIDTH, CLUSTER_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frame = 0u;

    if (SMOKE_TICKS > 0u) {
        prog_frame_base = 0u;
        rc = h264_engine_run_loop(&eng, init_buf, CLUSTER_INIT_LEN,
                                  loop_buf, CLUSTER_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * CLUSTER_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: cluster ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    printk("CLUSTER_KEYS: [SPC]PAUSE [S]STEP [R]RESET\n");
    reset_cluster();

    int step_once = 0;
    for (;;) {
        while (uart_has_data()) {
            uint8_t k = uart_get8();
            if (k == ' ') {
                paused = !paused;
                step_once = 0;
                force_present = 1;
                printk("CLUSTER: paused=%d\n", paused);
            } else if (k == 'r' || k == 'R') {
                reset_cluster();
                step_once = 0;
            } else if (k == 's' || k == 'S') {
                if (paused) {
                    step_once = 1;
                    force_present = 1;
                }
            }
        }

        if (paused && !step_once) {
            delay_ms(10u);
            continue;
        }

        step_once = 0;
        rc = h264_engine_feed(&eng, loop_buf, CLUSTER_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("cluster loop feed failed: %d\n", rc);
        frames_fed += CLUSTER_LOOP_FRAMES;
    }
}
