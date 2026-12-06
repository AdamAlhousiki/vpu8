#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "wireworld_stream.h"

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

static h264_engine_t eng;
static hdmi_fb_t fb;
static uint32_t ticks_done;
static uint32_t t_boot;

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;
    if ((frame_idx % WW_LOOP_FRAMES) != 0u) return;
    if (fb.initialized) {
        hdmi_present_wireworld(&fb, y, stride, w, h);
    }
    ticks_done = frame_idx / WW_LOOP_FRAMES;
    if (ticks_done == 1u || (ticks_done % 10u) == 0u || SMOKE_TICKS > 0u) {
        uint32_t ms = (timer_get_usec() - t_boot) / 1000u;
        printk("WW_TICK: tick=%u frames=%u elapsed_ms=%u\n", ticks_done, frame_idx + 1u, ms);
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
    if (SMOKE_TICKS > 0u) {
        rc = h264_engine_run_loop(&eng, init_buf, WW_INIT_LEN, loop_buf, WW_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * WW_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: wireworld ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    rc = h264_engine_feed(&eng, init_buf, WW_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("init feed failed: %d\n", rc);
    for (;;) {
        rc = h264_engine_feed(&eng, loop_buf, WW_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("loop feed failed: %d\n", rc);
    }
}
