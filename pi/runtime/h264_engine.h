#ifndef VPU8_H264_ENGINE_H
#define VPU8_H264_ENGINE_H

#include <stdint.h>
#include "mmal.h"

#define H264_IN_BUFS  4
#define H264_IN_SIZE  65536u
#define H264_OUT_BUFS 2

typedef void (*h264_frame_cb_t)(const uint8_t *y_plane,
                                uint32_t stride,
                                uint32_t slice_height,
                                uint32_t width,
                                uint32_t height,
                                uint32_t frame_idx,
                                void *userdata);

typedef struct {
    vchiq_state_t transport;
    mmal_state_t mmal;
    mmal_component_t decoder;
    mmal_port_t input;
    mmal_port_t out_port;

    mbox_buf_t in_mbox[H264_IN_BUFS];
    mmal_buffer_t in_bufs[H264_IN_BUFS];
    int in_busy[H264_IN_BUFS];

    mbox_buf_t out_mbox[H264_OUT_BUFS];
    mmal_buffer_t out_bufs[H264_OUT_BUFS];
    int out_busy[H264_OUT_BUFS];

    uint32_t out_stride;
    uint32_t out_slice_h;
    uint32_t out_width;
    uint32_t out_height;
    uint32_t frames_out;
    uint32_t eos_seen;

    int format_dirty;
    int draining;
    struct mmal_msg_event_to_host last_fmt_event;

    h264_frame_cb_t frame_cb;
    void *frame_ud;
} h264_engine_t;

/* Initialize VCHIQ, MMAL, and ril.video_decode for H264 -> I420 at `width x height`.
 * Must be called once per boot with identity-mapped RAM and data cache off. */
int h264_engine_init(h264_engine_t *eng, uint32_t width, uint32_t height,
                     h264_frame_cb_t cb, void *userdata);

/* Feed raw Annex-B H.264 bytes in chunks, pumping output frames & format changes. */
int h264_engine_feed(h264_engine_t *eng, const uint8_t *data, uint32_t len, uint32_t end_flags);

/* Send EOS and drain all remaining decoded output frames. */
int h264_engine_finish(h264_engine_t *eng);

/* Run `init_bytes` once, then `loop_repeats` passes of static `loop_bytes` (zero patching). */
int h264_engine_run_loop(h264_engine_t *eng,
                         const uint8_t *init_bytes, uint32_t init_len,
                         const uint8_t *loop_bytes, uint32_t loop_len,
                         uint32_t loop_repeats);

#endif
