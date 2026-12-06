#include "h264_engine.h"
#include "rpi.h"
#include <string.h>

#define MEM_FLAG_L1_NONALLOCATING 0xCu

static int alloc_out_buffers(h264_engine_t *eng) {
    uint32_t need = (eng->out_port.port.buffer_size + 4u + 4095u) & ~4095u;
    if (need < 4096u) need = 4096u;
    for (unsigned i = 0; i < H264_OUT_BUFS; i++) {
        if (eng->out_mbox[i].handle && eng->out_mbox[i].size < need) {
            mbox_free(&eng->out_mbox[i]);
            eng->out_mbox[i] = (mbox_buf_t){0};
        }
        if (!eng->out_mbox[i].handle) {
            eng->out_mbox[i] = mbox_alloc(need, 4096u, MEM_FLAG_L1_NONALLOCATING);
            if (!eng->out_mbox[i].handle) return -1;
        }
        eng->out_bufs[i] = (mmal_buffer_t){
            .data = (void *)eng->out_mbox[i].cpu,
            .bus = eng->out_mbox[i].bus,
            .size = eng->out_mbox[i].size,
            .userdata = eng,
        };
    }
    return 0;
}

static void on_in_buf(void *ud, mmal_buffer_t *buf, int status) {
    h264_engine_t *eng = (h264_engine_t *)ud;
    (void)status;
    unsigned idx = (unsigned)(buf - eng->in_bufs);
    if (idx < H264_IN_BUFS) eng->in_busy[idx] = 0;
}

static void on_out_buf(void *ud, mmal_buffer_t *buf, int status) {
    h264_engine_t *eng = (h264_engine_t *)ud;
    unsigned idx = (unsigned)(buf - eng->out_bufs);
    if (idx < H264_OUT_BUFS) eng->out_busy[idx] = 0;
    if (status == 0 && !(buf->flags & MMAL_BUFFER_HEADER_FLAG_CORRUPTED) &&
        buf->length > 0 && eng->frame_cb &&
        eng->out_width > 0u && eng->out_height > 0u &&
        eng->out_stride >= eng->out_width &&
        buf->offset <= buf->size &&
        buf->length <= buf->size - buf->offset &&
        buf->length >= (eng->out_height - 1u) * eng->out_stride + eng->out_width) {
        eng->frame_cb((const uint8_t *)buf->data + buf->offset,
                      eng->out_stride,
                      eng->out_slice_h,
                      eng->out_width,
                      eng->out_height,
                      eng->frames_out,
                      eng->frame_ud);
        eng->frames_out++;
    }
    if (status == 0 && (buf->flags & MMAL_BUFFER_HEADER_FLAG_EOS)) {
        eng->eos_seen = 1;
    }
}

static void on_event(void *ud, const struct mmal_msg_event_to_host *ev) {
    h264_engine_t *eng = (h264_engine_t *)ud;
    if (ev->cmd == MMAL_EVENT_FORMAT_CHANGED) {
        if (ev->length >= offsetof(struct mmal_msg_event_format_changed, extradata)) {
            eng->last_fmt_event = *ev;
            eng->format_dirty = 1;
        }
    } else if (ev->cmd == MMAL_EVENT_EOS && !eng->out_port.port.is_enabled) {
        eng->eos_seen = 1;
    }
}

static int submit_free_outputs(h264_engine_t *eng) {
    if (eng->format_dirty || eng->draining || !eng->out_port.port.is_enabled) return 0;
    for (unsigned i = 0; i < H264_OUT_BUFS; i++) {
        if (eng->out_busy[i]) continue;
        eng->out_bufs[i].length = 0;
        eng->out_bufs[i].offset = 0;
        eng->out_bufs[i].flags = 0;
        eng->out_bufs[i].callback = on_out_buf;
        eng->out_bufs[i].userdata = eng;
        eng->out_busy[i] = 1;
        int rc = mmal_port_send_buffer(&eng->mmal, &eng->out_port, &eng->out_bufs[i]);
        if (rc == VCHIQ_RETRY) {
            eng->out_busy[i] = 0;
            return 0;
        }
        if (rc != 0) {
            eng->out_busy[i] = 0;
            return rc;
        }
    }
    return 0;
}

static int handle_format_change(h264_engine_t *eng) {
    _Static_assert(sizeof(struct mmal_msg_event_format_changed) <=
                       sizeof(((struct mmal_msg_event_to_host *)0)->data),
                   "format changed struct exceeds event buffer");
    struct mmal_msg_event_format_changed fc;
    uint32_t copy_len = eng->last_fmt_event.length;
    if (copy_len > sizeof(fc)) copy_len = sizeof(fc);
    memset(&fc, 0, sizeof(fc));
    memcpy(&fc, eng->last_fmt_event.data, copy_len);
    eng->format_dirty = 0;
    eng->draining = 1;
    int rc = mmal_port_disable(&eng->mmal, &eng->out_port);
    if (rc < 0) return rc;
    uint32_t t0 = timer_get_usec();
    while (1) {
        int any = 0;
        for (unsigned i = 0; i < H264_OUT_BUFS; i++) {
            if (eng->out_busy[i]) any = 1;
        }
        if (!any) break;
        rc = mmal_poll(&eng->mmal);
        if (rc < 0) return rc;
        if (timer_get_usec() - t0 > 3000000u) return MMAL_ERROR_TIMEOUT;
    }

    eng->out_port.format = fc.format;
    eng->out_port.es = fc.es;
    eng->out_port.format.encoding = MMAL_ENCODING_I420;
    eng->out_port.format.encoding_variant = 0;
    uint32_t bnum = fc.buffer_num_recommended ? fc.buffer_num_recommended : fc.buffer_num_min;
    if (fc.buffer_num_min > H264_OUT_BUFS) return -1;
    if (bnum < H264_OUT_BUFS) bnum = H264_OUT_BUFS;
    if (bnum > H264_OUT_BUFS) bnum = H264_OUT_BUFS;
    uint32_t bsize = fc.buffer_size_recommended >= fc.buffer_size_min
                         ? fc.buffer_size_recommended
                         : fc.buffer_size_min;
    eng->out_port.port.buffer_num = bnum;
    eng->out_port.port.buffer_size = bsize;

    rc = mmal_port_info_set(&eng->mmal, &eng->out_port);
    if (rc < 0) return rc;

    eng->out_stride = eng->out_port.es.video.width;
    eng->out_slice_h = eng->out_port.es.video.height;
    eng->out_width = eng->out_port.es.video.crop.width > 0
                         ? (uint32_t)eng->out_port.es.video.crop.width
                         : eng->out_stride;
    eng->out_height = eng->out_port.es.video.crop.height > 0
                          ? (uint32_t)eng->out_port.es.video.crop.height
                          : eng->out_slice_h;

    if (alloc_out_buffers(eng) < 0) return -1;
    rc = mmal_port_enable(&eng->mmal, &eng->out_port);
    if (rc < 0) return rc;

    eng->draining = 0;
    return submit_free_outputs(eng);
}

static int engine_pump(h264_engine_t *eng) {
    int rc = mmal_poll(&eng->mmal);
    if (rc < 0) return rc;
    if (eng->format_dirty) {
        rc = handle_format_change(eng);
        if (rc < 0) return rc;
    }
    return submit_free_outputs(eng);
}

int h264_engine_init(h264_engine_t *eng, uint32_t width, uint32_t height,
                     h264_frame_cb_t cb, void *userdata) {
    if (!eng || !width || !height || width > 4096u || height > 4096u) return -1;
    memset(eng, 0, sizeof(*eng));
    eng->frame_cb = cb;
    eng->frame_ud = userdata;

    int rc = vchiq_init(&eng->transport);
    if (rc < 0) return rc;
    rc = vchiq_connect(&eng->transport);
    if (rc < 0) return rc;
    rc = mmal_init(&eng->mmal, &eng->transport);
    if (rc < 0) return rc;
    eng->mmal.event_callback = on_event;
    eng->mmal.event_userdata = eng;

    rc = mmal_component_create(&eng->mmal, "ril.video_decode", 1, &eng->decoder);
    if (rc < 0) return rc;
    rc = mmal_port_info_get(&eng->mmal, &eng->decoder, MMAL_PORT_TYPE_INPUT, 0, &eng->input);
    if (rc < 0) return rc;

    eng->input.format.encoding = MMAL_ENCODING_H264;
    eng->input.format.encoding_variant = 0;
    eng->input.format.flags = 0; /* unframed Annex-B byte stream */
    eng->input.es.video.width = width;
    eng->input.es.video.height = height;
    eng->input.es.video.crop = (struct mmal_rect){0, 0, (int32_t)width, (int32_t)height};
    eng->input.es.video.frame_rate = (struct s32_fract){0, 1};
    eng->input.es.video.par = (struct s32_fract){1, 1};
    eng->input.format.extradata_size = 0;
    eng->input.port.buffer_num = H264_IN_BUFS;
    eng->input.port.buffer_size = H264_IN_SIZE;
    rc = mmal_port_info_set(&eng->mmal, &eng->input);
    if (rc < 0) return rc;

    rc = mmal_port_info_get(&eng->mmal, &eng->decoder, MMAL_PORT_TYPE_OUTPUT, 0, &eng->out_port);
    if (rc < 0) return rc;
    eng->out_port.format.encoding = MMAL_ENCODING_I420;
    eng->out_port.format.encoding_variant = 0;
    uint32_t aligned_w = (width + 31u) & ~31u;
    uint32_t aligned_h = (height + 15u) & ~15u;
    eng->out_port.es.video.width = aligned_w;
    eng->out_port.es.video.height = aligned_h;
    eng->out_port.es.video.crop = (struct mmal_rect){0, 0, (int32_t)width, (int32_t)height};
    uint32_t yuv_sz = aligned_w * aligned_h * 3u / 2u;
    if (yuv_sz < eng->out_port.port.buffer_size_min) yuv_sz = eng->out_port.port.buffer_size_min;
    eng->out_port.port.buffer_num = H264_OUT_BUFS;
    eng->out_port.port.buffer_size = yuv_sz;
    rc = mmal_port_info_set(&eng->mmal, &eng->out_port);
    if (rc < 0) return rc;

    eng->out_stride = eng->out_port.es.video.width;
    eng->out_slice_h = eng->out_port.es.video.height;
    eng->out_width = eng->out_port.es.video.crop.width > 0
                         ? (uint32_t)eng->out_port.es.video.crop.width
                         : width;
    eng->out_height = eng->out_port.es.video.crop.height > 0
                          ? (uint32_t)eng->out_port.es.video.crop.height
                          : height;

    for (unsigned i = 0; i < H264_IN_BUFS; i++) {
        eng->in_mbox[i] = mbox_alloc(H264_IN_SIZE, 4096u, MEM_FLAG_L1_NONALLOCATING);
        if (!eng->in_mbox[i].handle) return -1;
        eng->in_bufs[i] = (mmal_buffer_t){
            .data = (void *)eng->in_mbox[i].cpu,
            .bus = eng->in_mbox[i].bus,
            .size = H264_IN_SIZE,
            .userdata = eng,
        };
    }
    if (alloc_out_buffers(eng) < 0) return -1;

    rc = mmal_port_enable(&eng->mmal, &eng->input);
    if (rc < 0) return rc;
    rc = mmal_port_enable(&eng->mmal, &eng->out_port);
    if (rc < 0) return rc;
    rc = mmal_component_enable(&eng->mmal, &eng->decoder);
    if (rc < 0) return rc;

    return submit_free_outputs(eng);
}

int h264_engine_feed(h264_engine_t *eng, const uint8_t *data, uint32_t len, uint32_t end_flags) {
    uint32_t off = 0;
    while (off < len || len == 0) {
        int slot = -1;
        uint32_t t0 = timer_get_usec();
        while (slot < 0) {
            int rc = engine_pump(eng);
            if (rc < 0) return rc;
            for (unsigned i = 0; i < H264_IN_BUFS; i++) {
                if (!eng->in_busy[i]) {
                    slot = (int)i;
                    break;
                }
            }
            if (slot < 0 && timer_get_usec() - t0 > 5000000u) return MMAL_ERROR_TIMEOUT;
        }

        uint32_t chunk = len - off;
        if (chunk > H264_IN_SIZE) chunk = H264_IN_SIZE;
        if (chunk) memcpy((void *)eng->in_mbox[slot].cpu, data + off, chunk);

        eng->in_bufs[slot].length = chunk;
        eng->in_bufs[slot].offset = 0;
        eng->in_bufs[slot].flags = (off + chunk == len) ? end_flags : 0;
        eng->in_bufs[slot].pts = 0;
        eng->in_bufs[slot].dts = 0;
        eng->in_bufs[slot].callback = on_in_buf;
        eng->in_bufs[slot].userdata = eng;

        uint32_t t1 = timer_get_usec();
        while (1) {
            eng->in_busy[slot] = 1;
            int rc = mmal_port_send_buffer(&eng->mmal, &eng->input, &eng->in_bufs[slot]);
            if (rc == 0) break;
            eng->in_busy[slot] = 0;
            if (rc != VCHIQ_RETRY) return rc;
            rc = engine_pump(eng);
            if (rc < 0) return rc;
            if (timer_get_usec() - t1 > 3000000u) return MMAL_ERROR_TIMEOUT;
        }
        off += chunk;
        if (len == 0) break;
    }
    return 0;
}

int h264_engine_finish(h264_engine_t *eng) {
    int rc = h264_engine_feed(eng, NULL, 0, MMAL_BUFFER_HEADER_FLAG_EOS);
    if (rc < 0) return rc;
    uint32_t t0 = timer_get_usec();
    while (!eng->eos_seen) {
        rc = engine_pump(eng);
        if (rc < 0) return rc;
        if (timer_get_usec() - t0 > 5000000u) return MMAL_ERROR_TIMEOUT;
    }
    /* Drain any remaining in-flight input buffers. */
    t0 = timer_get_usec();
    while (1) {
        int any = 0;
        for (unsigned i = 0; i < H264_IN_BUFS; i++) if (eng->in_busy[i]) any = 1;
        if (!any) break;
        rc = engine_pump(eng);
        if (rc < 0) return rc;
        if (timer_get_usec() - t0 > 3000000u) return MMAL_ERROR_TIMEOUT;
    }
    return 0;
}

int h264_engine_run_loop(h264_engine_t *eng,
                         const uint8_t *init_bytes, uint32_t init_len,
                         const uint8_t *loop_bytes, uint32_t loop_len,
                         uint32_t loop_repeats) {
    int rc = h264_engine_feed(eng, init_bytes, init_len, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
    if (rc < 0) return rc;
    for (uint32_t r = 0; r < loop_repeats; r++) {
        rc = h264_engine_feed(eng, loop_bytes, loop_len, MMAL_BUFFER_HEADER_FLAG_FRAME_END);
        if (rc < 0) return rc;
    }
    return h264_engine_finish(eng);
}
