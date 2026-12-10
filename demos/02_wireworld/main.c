#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "wireworld_stream.h"
#include <string.h>

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

/* Color palette (0x00RRGGBB). */
#define COL_BG          0x070B14u
#define COL_BAR_BG      0x0F172Au
#define COL_CARD_BG     0x0B1221u
#define COL_CARD_BORDER 0x1E293Bu
#define COL_BORDER      0x334155u
#define COL_SEP         0x475569u
#define COL_DIM         0x64748Bu
#define COL_MUTED       0x94A3B8u
#define COL_LIGHT       0xCBD5E1u
#define COL_WHITE       0xF8FAFCu
#define COL_COPPER      0xF59E0Bu
#define COL_HEAD        0x38BDF8u
#define COL_TAIL        0xEF4444u
#define COL_EMPTY       0x000810u
#define COL_EMERALD     0x10B981u
#define COL_PAUSE_BG    0x78350Fu
#define COL_PAUSE_TEXT  0xFEF08Au

/* Circuit viewport: exact 2x scale of 256x128 (64x32 grid, 8px per cell). */
#define WW_DST_X        64u
#define WW_DST_Y        68u
#define WW_DST_W        512u
#define WW_DST_H        256u

/* Showcase lane center rows in grid coordinates (see vpu8/wireworld/circuits.py):
 *   Top lane (Forward Diode):  gy=4  -> screen_y = 68 + 4*8 + 4  = 104
 *   Mid lane (Reverse Diode):  gy=11 -> screen_y = 68 + 11*8 + 4 = 160
 *   Bot lane (XOR Gate out):   gy=22 -> screen_y = 68 + 22*8 + 4 = 248 */
#define LANE_TOP_CY     (WW_DST_Y + 4u * 8u + 4u)
#define LANE_MID_CY     (WW_DST_Y + 11u * 8u + 4u)
#define LANE_BOT_CY     (WW_DST_Y + 22u * 8u + 4u)

static h264_engine_t eng;
static hdmi_fb_t fb;

static uint32_t ticks_done;
static uint32_t active_heads;
static uint32_t last_frames_total;
static uint32_t tick_frame_base;
static uint32_t t_boot;
static uint32_t fps_last_us;
static uint32_t fps_last_frames;
static uint32_t fps_val;
static int paused;

static uint8_t last_y[WW_WIDTH * WW_HEIGHT];
static int has_last_y;

static uint32_t count_heads(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    uint32_t heads = 0u;
    for (uint32_t gy = 0u; gy < WW_GRID_H; gy++) {
        uint32_t py = gy * WW_CELL_SIZE + 2u;
        if (py >= h) break;
        const uint8_t *row = y + (size_t)py * stride;
        for (uint32_t gx = 0u; gx < WW_GRID_W; gx++) {
            uint32_t px = gx * WW_CELL_SIZE + 2u;
            if (px >= w) break;
            if (row[px] >= 160u) heads++;
        }
    }
    return heads;
}

static void render_hud(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h) {
    if (!fb.initialized) return;

    hdmi_clear_back(&fb, COL_BG);

    /* Top Header Bar (y=0..38) */
    hdmi_fill_rect(&fb, 0u, 0u, 640u, 39u, COL_BAR_BG);
    hdmi_draw_hline(&fb, 0u, 38u, 640u, COL_BORDER);
    hdmi_draw_text(&fb, 10u, 8u, "WIREWORLD H.264 SILICON GPU (64x32)",
                   COL_COPPER, HDMI_BG_TRANSPARENT, 1u);

    /* Stats line (y=22) with fixed columns */
    hdmi_draw_text(&fb, 10u, 22u, "TICK:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 54u, 22u, ticks_done, COL_WHITE, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 118u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 134u, 22u, "HEADS:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 186u, 22u, active_heads, COL_HEAD, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 234u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 250u, 22u, "H.264 FRM:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 334u, 22u, last_frames_total, COL_WHITE, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 414u, 22u, "|", COL_SEP, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 430u, 22u, "FPS:", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_uint(&fb, 466u, 22u, fps_val, COL_EMERALD, HDMI_BG_TRANSPARENT, 1u);

    /* Column labels above circuit */
    hdmi_draw_text(&fb, 82u, 52u, "CLOCKS", COL_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 220u, 52u, "DIODES / XOR", COL_DIM, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 408u, 52u, "OUTPUT HIGHWAYS", COL_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* Circuit Display (x=64, y=68, w=512, h=256) + 1px border */
    hdmi_draw_rect(&fb, WW_DST_X - 1u, WW_DST_Y - 1u, WW_DST_W + 2u, WW_DST_H + 2u, COL_BORDER);
    hdmi_blit_y_wireworld(&fb, WW_DST_X, WW_DST_Y, WW_DST_W, WW_DST_H, y, stride, w, h);

    /* Left & right lane callout labels aligned with make_showcase_circuit() rows */
    hdmi_draw_text(&fb, 8u, LANE_TOP_CY - 9u, "FWD", COL_EMERALD, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 8u, LANE_TOP_CY + 1u, "PASS", COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 54u, LANE_TOP_CY, 8u, COL_EMERALD);
    hdmi_draw_hline(&fb, 578u, LANE_TOP_CY, 6u, COL_EMERALD);
    hdmi_draw_text(&fb, 588u, LANE_TOP_CY - 4u, "PASS", COL_EMERALD, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 8u, LANE_MID_CY - 9u, "REV", COL_TAIL, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 8u, LANE_MID_CY + 1u, "BLOCK", COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 54u, LANE_MID_CY, 8u, COL_TAIL);
    hdmi_draw_hline(&fb, 578u, LANE_MID_CY, 6u, COL_TAIL);
    hdmi_draw_text(&fb, 588u, LANE_MID_CY - 4u, "BLOCK", COL_TAIL, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 8u, LANE_BOT_CY - 9u, "XOR", COL_HEAD, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 8u, LANE_BOT_CY + 1u, "GATE", COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_hline(&fb, 54u, LANE_BOT_CY, 8u, COL_HEAD);
    hdmi_draw_hline(&fb, 578u, LANE_BOT_CY, 6u, COL_HEAD);
    hdmi_draw_text(&fb, 588u, LANE_BOT_CY - 4u, "A ^ B", COL_HEAD, HDMI_BG_TRANSPARENT, 1u);

    /* 3-Line Circuit Key (y=338..396) */
    hdmi_fill_rect(&fb, 63u, 336u, 514u, 64u, COL_CARD_BG);
    hdmi_draw_rect(&fb, 63u, 336u, 514u, 64u, COL_CARD_BORDER);

    hdmi_draw_text(&fb, 76u, 346u, "TOP:   ", COL_EMERALD, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 140u, 346u, "CLOCK -> FORWARD DIODE (ELECTRONS PASS)",
                   COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 76u, 364u, "MIDDLE:", COL_TAIL, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 140u, 364u, "CLOCK -> REVERSE DIODE (SIGNAL BLOCKED)",
                   COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 76u, 382u, "BOTTOM:", COL_HEAD, HDMI_BG_TRANSPARENT, 1u);
    hdmi_draw_text(&fb, 140u, 382u, "2 CLOCKS -> XOR GATE (1^0=1, 1^1=0 CANCEL)",
                   COL_LIGHT, HDMI_BG_TRANSPARENT, 1u);

    /* Bottom Legend & Controls Bar (y=414..479) */
    hdmi_fill_rect(&fb, 0u, 414u, 640u, 66u, COL_BAR_BG);
    hdmi_draw_hline(&fb, 0u, 414u, 640u, COL_BORDER);

    /* State Color Legend */
    hdmi_fill_rect(&fb, 16u, 425u, 10u, 10u, COL_COPPER);
    hdmi_draw_text(&fb, 32u, 426u, "COPPER", COL_COPPER, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 112u, 425u, 10u, 10u, COL_HEAD);
    hdmi_draw_text(&fb, 128u, 426u, "HEAD", COL_HEAD, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 192u, 425u, 10u, 10u, COL_TAIL);
    hdmi_draw_text(&fb, 208u, 426u, "TAIL", COL_TAIL, HDMI_BG_TRANSPARENT, 1u);

    hdmi_fill_rect(&fb, 272u, 425u, 10u, 10u, COL_EMPTY);
    hdmi_draw_rect(&fb, 272u, 425u, 10u, 10u, COL_DIM);
    hdmi_draw_text(&fb, 288u, 426u, "EMPTY", COL_MUTED, HDMI_BG_TRANSPARENT, 1u);

    hdmi_draw_text(&fb, 432u, 426u, "48 B-FRAMES/TICK | 64x32",
                   COL_DIM, HDMI_BG_TRANSPARENT, 1u);

    /* Controls Line */
    hdmi_draw_text(&fb, 16u, 454u,
                   "KEYS: [SPC] PAUSE/RESUME  [S] STEP  [R] RESET",
                   COL_MUTED, HDMI_BG_TRANSPARENT, 1u);

    if (paused) {
        hdmi_fill_rect(&fb, 556u, 451u, 72u, 14u, COL_PAUSE_BG);
        hdmi_draw_rect(&fb, 556u, 451u, 72u, 14u, COL_COPPER);
        hdmi_draw_text(&fb, 568u, 454u, "PAUSED", COL_PAUSE_TEXT, HDMI_BG_TRANSPARENT, 1u);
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
    uint32_t cw = (w < WW_WIDTH) ? w : WW_WIDTH;
    uint32_t ch = (h < WW_HEIGHT) ? h : WW_HEIGHT;
    for (uint32_t row = 0u; row < ch; row++) {
        memcpy(last_y + (size_t)row * WW_WIDTH, y + (size_t)row * stride, cw);
    }
    has_last_y = 1;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;
    if (frame_idx < tick_frame_base) return;
    uint32_t rel = frame_idx - tick_frame_base;
    if ((rel % WW_LOOP_FRAMES) != 0u) return;

    uint32_t now_us = timer_get_usec();
    ticks_done = rel / WW_LOOP_FRAMES;
    last_frames_total = frame_idx + 1u;
    active_heads = count_heads(y, stride, w, h);
    update_fps(last_frames_total, now_us);

    if (SMOKE_TICKS == 0u) {
        snapshot_y(y, stride, w, h);
    }
    if (fb.initialized) {
        render_hud(y, stride, w, h);
    }

    if (ticks_done == 0u || ticks_done == 1u || (ticks_done % 10u) == 0u || SMOKE_TICKS > 0u) {
        uint32_t ms = (now_us - t_boot) / 1000u;
        printk("WW_TICK: tick=%u heads=%u frames=%u fps=%u elapsed_ms=%u\n",
               ticks_done, active_heads, last_frames_total, fps_val, ms);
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
        printk("WW_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("WW_HDMI: 640x480 double-buffered framebuffer active (pitch=%u)\n", fb.pitch_bytes);
    }

    uint8_t *init_buf = kmalloc_notzero(WW_INIT_LEN);
    uint8_t *loop_buf = kmalloc_notzero(WW_LOOP_LEN);
    if (vpu8_lz_decode(ww_init_lz, sizeof(ww_init_lz), init_buf, WW_INIT_LEN) != WW_INIT_LEN ||
        vpu8_lz_decode(ww_loop_lz, sizeof(ww_loop_lz), loop_buf, WW_LOOP_LEN) != WW_LOOP_LEN) {
        panic("lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, WW_WIDTH, WW_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    fps_last_us = t_boot;
    fps_last_frames = 0u;
    fps_val = 0u;
    tick_frame_base = 0u;
    paused = 0;

    if (SMOKE_TICKS > 0u) {
        rc = h264_engine_run_loop(&eng, init_buf, WW_INIT_LEN, loop_buf, WW_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * WW_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: wireworld ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    uint32_t frames_submitted = 1u;
    rc = h264_engine_feed(&eng, init_buf, WW_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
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
                printk("WW_CTRL: %s\n", paused ? "paused" : "resumed");
            } else if ((ch == 's' || ch == 'S') && paused) {
                step_req = 1;
            } else if (ch == 'r' || ch == 'R') {
                reset_req = 1;
            }
        }

        if (reset_req) {
            pump_until_frames(frames_submitted, 250000u);
            tick_frame_base = frames_submitted;
            frames_submitted += 1u;
            ticks_done = 0u;
            fps_last_us = timer_get_usec();
            fps_last_frames = eng.frames_out;
            rc = h264_engine_feed(&eng, init_buf, WW_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("reset feed failed: %d\n", rc);
            pump_until_frames(frames_submitted, 300000u);
            printk("WW_CTRL: reset (frame_base=%u)\n", tick_frame_base);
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
                render_hud(last_y, WW_WIDTH, WW_WIDTH, WW_HEIGHT);
            }
        }

        if (!paused) {
            frames_submitted += WW_LOOP_FRAMES;
            rc = h264_engine_feed(&eng, loop_buf, WW_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("loop feed failed: %d\n", rc);
        } else if (step_req) {
            pump_until_frames(frames_submitted, 250000u);
            frames_submitted += WW_LOOP_FRAMES;
            rc = h264_engine_feed(&eng, loop_buf, WW_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
            if (rc < 0) panic("step feed failed: %d\n", rc);
            pump_until_frames(frames_submitted, 500000u);
        } else if (eng.frames_out < frames_submitted) {
            pump_until_frames(frames_submitted, 20000u);
        }
    }
}
