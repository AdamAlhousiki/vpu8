#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "hdmi.h"
#include "lz.h"
#include "vpu8_stream.h"

#ifndef SMOKE_TICKS
#define SMOKE_TICKS 0u
#endif

static h264_engine_t eng;
static hdmi_fb_t fb;
static uint32_t ticks_done;
static uint32_t t_boot;

static uint32_t sample_u8(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                          const uint16_t coords[8][2]) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < 8u; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < w && py < h && y[py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static uint32_t sample_nbits(const uint8_t *y, uint32_t stride, uint32_t w, uint32_t h,
                             const uint16_t coords[][2], uint32_t nbits) {
    uint32_t val = 0u;
    for (uint32_t b = 0u; b < nbits; b++) {
        uint32_t px = coords[b][0];
        uint32_t py = coords[b][1];
        if (px < w && py < h && y[py * stride + px] >= 64u) val |= (1u << b);
    }
    return val;
}

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {
    (void)slice_h;
    (void)ud;
    if ((frame_idx % VPU8_LOOP_FRAMES) != 0u) return;
    ticks_done = frame_idx / VPU8_LOOP_FRAMES;
    if (fb.initialized && (ticks_done == 0u || (ticks_done % 2u) == 0u || SMOKE_TICKS > 0u)) {
        hdmi_present_vpu8(&fb, y, stride, w, h);
    }
    if (ticks_done == 0u || ticks_done == 1u || (ticks_done % 64u) == 0u ||
        (SMOKE_TICKS > 0u && ticks_done == SMOKE_TICKS)) {
        uint32_t pc = sample_u8(y, stride, w, h, vpu8_pc_xy);
        uint32_t t_rot = sample_nbits(y, stride, w, h, vpu8_t_xy, VPU8_T_BITS);
        uint32_t ms = (timer_get_usec() - t_boot) / 1000u;
        printk("VPU8_TICK: tick=%u PC=%u T=%u elapsed_ms=%u\n", ticks_done, pc, t_rot, ms);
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
        printk("VPU8_HDMI: framebuffer init skipped (headless); decoding only\n");
    } else {
        printk("VPU8_HDMI: 640x480 double-buffered framebuffer active (pitch=%u)\n", fb.pitch_bytes);
    }

    uint8_t *init_buf = kmalloc_notzero(VPU8_INIT_LEN);
    uint8_t *loop_buf = kmalloc_notzero(VPU8_LOOP_LEN);
    if (vpu8_lz_decode(vpu8_init_lz, sizeof(vpu8_init_lz), init_buf, VPU8_INIT_LEN) != VPU8_INIT_LEN ||
        vpu8_lz_decode(vpu8_loop_lz, sizeof(vpu8_loop_lz), loop_buf, VPU8_LOOP_LEN) != VPU8_LOOP_LEN) {
        panic("lz decode failed\n");
    }

    int rc = h264_engine_init(&eng, VPU8_WIDTH, VPU8_HEIGHT, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\n", rc);

    t_boot = timer_get_usec();
    if (SMOKE_TICKS > 0u) {
        rc = h264_engine_run_loop(&eng, init_buf, VPU8_INIT_LEN, loop_buf, VPU8_LOOP_LEN, SMOKE_TICKS);
        if (rc < 0) panic("h264_engine_run_loop failed: %d\n", rc);
        if (eng.frames_out != 1u + SMOKE_TICKS * VPU8_LOOP_FRAMES)
            panic("unexpected frame count: %u\n", eng.frames_out);
        printk("DEMO_SMOKE_PASS: vpu8 ticks=%u frames=%u\n", ticks_done, eng.frames_out);
        clean_reboot();
    }

    rc = h264_engine_feed(&eng, init_buf, VPU8_INIT_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) panic("init feed failed: %d\n", rc);
    for (;;) {
        rc = h264_engine_feed(&eng, loop_buf, VPU8_LOOP_LEN, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) panic("loop feed failed: %d\n", rc);
    }
}
