#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "life_stream.h"
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

/* Color palette (0x00RRGGBB). */
#define COL_BG          0x070B14u
#define COL_BAR_BG      0x0F172Au
#define COL_BORDER      0x334155u
#define COL_SEP         0x475569u
#define COL_MUTED       0x94A3B8u
#define COL_LIGHT       0xCBD5E1u
#define COL_WHITE       0xF8FAFCu
#define COL_CYAN        0x38BDF8u
#define COL_LIFE_ALIVE  0x22D3EEu
#define COL_EMERALD     0x10B981u
#define COL_AMBER       0xF59E0Bu
#define COL_PAUSE_BG    0x78350Fu
#define COL_PAUSE_TEXT  0xFEF08Au

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint32_t gens_done;
static uint32_t alive_cells;
static uint32_t last_frames_total;
static uint32_t gen_frame_base;
static uint32_t t_boot;
static uint32_t fps_last_us;
static uint32_t fps_last_frames;
static uint32_t fps_val;
static int paused;

static uint8_t last_y[LIFE_WIDTH * LIFE_HEIGHT];
static int has_last_y;

static uint32_t count_alive(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    uint32_t alive = 0u;
    for (uint32_t gy = 0u; gy < LIFE_GRID_H; gy++) {
        uint32_t py = gy * LIFE_CELL_SIZE + 2u;
        if (py >= h) break;
        const uint8_t *row = y + (size_t)py * stride;
        for (uint32_t gx = 0u; gx < LIFE_GRID_W; gx++) {
            uint32_t px = gx * LIFE_CELL_SIZE + 2u;
            if (px >= w) break;
            if (row[px] >= 64u) alive++;
        }
    }
    return alive;
}

static void render_hud(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* Top Header Bar (y=0..38) */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 39u, COL_BAR_BG);
    hdmi_draw_hline(&fb, 0u, 38u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 10u, 8u, "CONWAY'S GAME OF LIFE IN H.264 SILICON",
                   COL_CYAN, HDMI_BG_TRANSPARENT, 1u);

    /* Stats line (y=22) with fixed columns to avoid horizontal jitter */
    hdmi_draw_text(&fb, 10u, 22u, "GEN:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 46u, 22u, gens_done, COL_WHITE, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 114u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 130u, 22u, "ALIVE:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 182u, 22u, alive_cells, COL_LIFE_ALIVE, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 230u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 246u, 22u, "H.264 FRM:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 330u, 22u, last_frames_total, COL_WHITE, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 410u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 426u, 22u, "FPS:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 462u, 22u, fps_val, COL_EMERALD, HDMI_BG_TRANSPARENT, 1u);

    /* Main Grid (x=0, y=44, w=640, h=384): exact 2x scale of 320x192 */
    hdmi_draw_hline(&fb, 0u, 43u, 640u, COL_BORDER);
    hdmi_blit_y_life(&fb, 0u, 44u, 640u, 384u, y, stride, w, h);
    hdmi_draw_hline(&fb, 0u, 428u, 640u, COL_BORDER);

    /* Bottom Info Bar (y=432..479) */
    hdmi_fill_rect(&fb, 0u, 432u, 640u, 48u, COL_BAR_BG);
    hdmi_draw_hline(&fb, 0u, 432u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 10u, 440u,
                   "GOSPER GLIDER GUN + PULSAR | 16 B-FRAMES/GEN | 80x48 GRID",
                   COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 10u, 458u,
                   "KEYS: [SPC] PAUSE/RESUME  [S] STEP  [R] RESET",
                   COL_MUTED, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_fill_rect(&fb, 556u, 455u, 72u, 14u, COL_PAUSE_BG);
        hdmi_draw_rect(&fb, 556u, 455u, 72u, 14u, COL_AMBER);
        hdmi_draw_text(&fb, 568u, 458u, "PAUSED", COL_PAUSE_TEXT, HDMI_BG_TRANSPARENT, 1u);
    }

    hdmi_flip(&fb);
}

static void update_fps(uint32_t frames_total, uint32_t now_us) {
    uint32_t dt_us = now_us - fps_last_us;
    if (frames_total < fps_last_frames) {
        fps_last_frames = frames_total;
        fps_last_us = now_us;
        return;
    }
    uint32_t df = frames_total - fps_last_frames;
    if (dt_us >= 500000u || (fps_val == 0u && dt_us >= 50000u && df > 0u)) {
        uint32_t dt_ms = dt_us / 1000u;
        if (dt_ms > 0u) {
            fps_val = hdmi_udiv32(df * 1000u, dt_ms);
        }
        if (dt_us >= 500000u) {
            fps_last_us = now_us;
            fps_last_frames = frames_total;
        }
    }
}

static void snapshot_y(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    uint32_t cw = (w < LIFE_WIDTH) ? w : LIFE_WIDTH;
    uint32_t ch = (h < LIFE_HEIGHT) ? h : LIFE_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y + (size_t)row * LIFE_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_y = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;
    if (frame_idx < gen_frame_base) return;
    uint32_t rel = frame_idx - gen_frame_base;
    if ((rel % LIFE_LOOP_FRAMES) != 0u) return;

    uint32_t now_us = timer_get_usec();
    gens_done = rel / LIFE_LOOP_FRAMES;
    last_frames_total = frame_idx + 1u;
    alive_cells = count_alive(y, stride, w, h);
    update_fps(last_frames_total, now_us);

    if (SMOKE_TICKS == 0u) {
        snapshot_y(y, stride, w, h);
    }
    if (fb.initialized) {
        render_hud(y, stride, w, h);
    }

    if (gens_done == 0u || gens_done == 1u || (gens_done % 10u) == 0u || SMOKE_TICKS > 0u) {
        uint32_t ms = (now_us - t_boot) / 1000u;
        printk("LIFE_GEN: gen=%u alive=%u frames=%u fps=%u elapsed_ms=%u\n",
               gens_done, alive_cells, last_frames_total, fps_val, ms);
    }
}

static void pump_until_frames(uint32_t target_frames, uint32_t timeout_us) {
    uint32_t t0 = timer_get_usec();
    while (eng.frames_out < target_frames &&
           (uint32_t)(timer_get_usec() - t0) < timeout_us) {
        if (mmal_poll(&eng.mmal) < 0) break;
        if (eng.format_dirty || eng.draining || !eng.out_port.port.is_enabled) break;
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

void notmain(void) {
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    if (hdmi_init(&fb, 640u, 480u) < 0) {
        printk("LIFE_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("LIFE_HDMI: 640x480 double-buffered framebuffer active (pitch=%u)\n", fb.pitch_bytes);
    }

    uint8_t *init_buf = kmalloc_notzero(LIFE_INIT_LEN);
    uint8_t *loop_buf = kmalloc_notzero(LIFE_LOOP_LEN);
    if (vpu8_lz_decode(life_init_lz, sizeof(life_init_lz), init_buf, LIFE_INIT_LEN) != LIFE_INIT_LEN ||
        vpu8_lz_decode(life_loop_lz, sizeof(life_loop_lz), loop_buf, LIFE_LOOP_LEN) != LIFE_LOOP_LEN) {
        panic("lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, LIFE_WIDTH, LIFE_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frames = 0u;
    fps_val = 0u;
    gen_frame_base = 0u;
    paused = 0;

    if (SMOKE_TICKS > 0u) {
        rc = h264_engine_run_loop(&eng, init_buf, LIFE_INIT_LEN, loop_buf, LIFE_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * LIFE_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: life gens=%u frames=%u\n", gens_done, eng.frames_out);
        clean_reboot();
    }

    uint32_t frames_submitted = 1u;
    rc = h264_engine_feed(&eng, init_buf, LIFE_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("init feed failed: %d\n", rc);

    for (;;) {
        int step_req = 0;
        int reset_req = 0;
        int pause_toggled = 0;

        while (uart_has_data()) {
            uint8_t ch = (uint8_t)uart_get8();
            if (ch == ' ') {
                paused = !paused;
                pause_toggled = 1;
                printk("LIFE_CTRL: %s\n", paused ? "paused" : "resumed");
            } else if ((ch == 's' || ch == 'S') && paused) {
                step_req = 1;
            } else if (ch == 'r' || ch == 'R') {
                reset_req = 1;
            }
        }

        if (reset_req) {
            pump_until_frames(frames_submitted, 250000u);
            gen_frame_base = frames_submitted;
            frames_submitted += 1u;
            gens_done = 0u;
            fps_last_us = timer_get_usec();
            fps_last_frames = eng.frames_out;
            rc = h264_engine_feed(&eng, init_buf, LIFE_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("reset feed failed: %d\n", rc);
            pump_until_frames(frames_submitted, 300000u);
            printk("LIFE_CTRL: reset (frame_base=%u)\n", gen_frame_base);
            continue;
        }

        if (pause_toggled) {
            if (paused) {
                pump_until_frames(frames_submitted, 200000u);
            } else {
                fps_last_us = timer_get_usec();
                fps_last_frames = eng.frames_out;
            }
            if (fb.initialized && has_last_y) {
                render_hud(last_y, LIFE_WIDTH, LIFE_WIDTH, LIFE_HEIGHT);
            }
        }

        if (!paused) {
            frames_submitted += LIFE_LOOP_FRAMES;
            rc = h264_engine_feed(&eng, loop_buf, LIFE_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("loop feed failed: %d\n", rc);
        } else if (step_req) {
            pump_until_frames(frames_submitted, 250000u);
            frames_submitted += LIFE_LOOP_FRAMES;
            rc = h264_engine_feed(&eng, loop_buf, LIFE_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("step feed failed: %d\n", rc);
            pump_until_frames(frames_submitted, 500000u);
        } else if (eng.frames_out < frames_submitted) {
            pump_until_frames(frames_submitted, 20000u);
        }
    }
}
