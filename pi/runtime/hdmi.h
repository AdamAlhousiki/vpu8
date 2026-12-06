#ifndef VPU8_HDMI_H
#define VPU8_HDMI_H

#include <stdint.h>

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t pitch_bytes;
    uint32_t pitch_words;
    uint32_t fb_bus;
    volatile uint32_t *cpu_base;
    uint32_t front;
    int initialized;
} hdmi_fb_t;

/* Initialize a double-buffered 32-bpp RGB HDMI framebuffer (`width x height`).
 * Returns 0 on success, -1 if VC firmware refuses or fails mailbox allocation. */
int hdmi_init(hdmi_fb_t *fb, uint32_t width, uint32_t height);

/* Clear both buffers to 0x00RRGGBB color. */
void hdmi_clear(hdmi_fb_t *fb, uint32_t color);

/* Render an I420 luma plane (`src_w x src_h`, row stride `src_stride`) as Wireworld
 * states (Empty/Copper/Tail/Head) onto the back buffer and flip cleanly. */
void hdmi_present_wireworld(hdmi_fb_t *fb,
                            const uint8_t *y_plane,
                            uint32_t src_stride,
                            uint32_t src_w,
                            uint32_t src_h);

/* Render an I420 luma plane (`src_w x src_h`, row stride `src_stride`) as VPU-8
 * binary logic cells onto the back buffer and flip cleanly. */
void hdmi_present_vpu8(hdmi_fb_t *fb,
                       const uint8_t *y_plane,
                       uint32_t src_stride,
                       uint32_t src_w,
                       uint32_t src_h);

/* Flip virtual Y offset to display the newly rendered back buffer. */
void hdmi_flip(hdmi_fb_t *fb);

#endif
