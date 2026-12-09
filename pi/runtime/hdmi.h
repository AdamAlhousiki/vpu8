#ifndef VPU8_HDMI_H
#define VPU8_HDMI_H

#include <stdint.h>

/* Transparent background sentinel for text rendering functions. */
#define HDMI_BG_TRANSPARENT 0xFF000000u

/* Built-in bitmap font dimensions in unscaled pixels. */
#define HDMI_FONT_W 8u
#define HDMI_FONT_H 8u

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

/* ---- Back-buffer Canvas Primitives (do not call hdmi_flip) ---- */

/* Fill only the current back buffer with 0x00RRGGBB color. */
void hdmi_clear_back(hdmi_fb_t *fb, uint32_t color);

/* Fill a clipped rectangle on the back buffer with 0x00RRGGBB color. */
void hdmi_fill_rect(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color);

/* Draw a 1px outline rectangle on the back buffer (clipped to bounds). */
void hdmi_draw_rect(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color);

/* Draw a 1px horizontal line on the back buffer (clipped to bounds). */
void hdmi_draw_hline(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t color);

/* Draw a 1px vertical line on the back buffer (clipped to bounds). */
void hdmi_draw_vline(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t h, uint32_t color);

/* ---- Built-in 8x8 ASCII Bitmap Font (0x20..0x7E) ---- */

/* Draw a single ASCII glyph at (x, y) on the back buffer with integer `scale` (>= 1).
 * Characters outside 0x20..0x7E render as '?'. Pass HDMI_BG_TRANSPARENT for `bg`
 * to leave background pixels untouched. */
void hdmi_draw_char(hdmi_fb_t *fb, uint32_t x, uint32_t y, char c,
                    uint32_t fg, uint32_t bg, uint32_t scale);

/* Draw a NUL-terminated ASCII string at (x, y) on the back buffer.
 * Supports '\n' to advance by 8 * scale pixels vertically and reset X. */
void hdmi_draw_text(hdmi_fb_t *fb, uint32_t x, uint32_t y, const char *s,
                    uint32_t fg, uint32_t bg, uint32_t scale);

/* Draw a byte as 2 uppercase hexadecimal digits (e.g., "3F") on the back buffer. */
void hdmi_draw_hex8(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint8_t val,
                    uint32_t fg, uint32_t bg, uint32_t scale);

/* Draw an unsigned decimal integer on the back buffer.
 * Returns the number of characters drawn (1..10), or 0 if `fb` is uninitialized. */
uint32_t hdmi_draw_uint(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t val,
                        uint32_t fg, uint32_t bg, uint32_t scale);

/* ---- Back-buffer Region Blitters (do not call hdmi_flip) ---- */

/* Nearest-neighbor scale a decoded VPU-8 luma plane into (dst_x, dst_y, dst_w, dst_h).
 * Active bits (v >= 64) are colorized by source row `sy`:
 *   sy < tape_rows_px                  -> 0x38BDF8 (electric cyan: Rotating RAM Tape)
 *   tape_rows_px <= sy < state_rows_px -> 0xF59E0B (amber gold: CPU Registers)
 *   sy >= state_rows_px                -> 0x10B981 (emerald green: Gate Scratchpad)
 * Inactive bits (v < 64) render as 0x0B1120 (deep slate). */
void hdmi_blit_y_vpu8(hdmi_fb_t *fb,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                      const uint8_t *y_plane, uint32_t src_stride,
                      uint32_t src_w, uint32_t src_h,
                      uint32_t tape_rows_px, uint32_t state_rows_px);

/* Nearest-neighbor scale a decoded Wireworld luma plane into (dst_x, dst_y, dst_w, dst_h). */
void hdmi_blit_y_wireworld(hdmi_fb_t *fb,
                           uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                           const uint8_t *y_plane, uint32_t src_stride,
                           uint32_t src_w, uint32_t src_h);

/* Nearest-neighbor scale a decoded Game of Life luma plane into (dst_x, dst_y, dst_w, dst_h).
 * Dead (v < 64) renders as 0x070B14; alive (v >= 64) renders as 0x22D3EE. */
void hdmi_blit_y_life(hdmi_fb_t *fb,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                      const uint8_t *y_plane, uint32_t src_stride,
                      uint32_t src_w, uint32_t src_h);

/* Pure software 32-bit unsigned division (avoids __aeabi_uidiv on bare-metal ARMv6). */
static inline uint32_t hdmi_udiv32(uint32_t n, uint32_t d) {
    if (d == 0u) return 0u;
    uint32_t q = 0u, r = 0u;
    for (int i = 31; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1u);
        if (r >= d) {
            r -= d;
            q |= (1u << i);
        }
    }
    return q;
}

#endif
