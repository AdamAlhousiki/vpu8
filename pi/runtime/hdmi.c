#include "hdmi.h"
#include "mbox.h"
#include "rpi.h"
#include <string.h>

static volatile uint32_t hdmi_mbox[64] __attribute__((aligned(16)));

static unsigned tag_put(unsigned i, uint32_t id, unsigned nwords, uint32_t a0, uint32_t a1) {
    hdmi_mbox[i++] = id;
    hdmi_mbox[i++] = nwords * 4u;
    hdmi_mbox[i++] = 0u;
    hdmi_mbox[i++] = a0;
    if (nwords > 1u) hdmi_mbox[i++] = a1;
    return i;
}

int hdmi_init(hdmi_fb_t *fb, uint32_t width, uint32_t height) {
    memset(fb, 0, sizeof(*fb));
    if (!width || !height || width > 4096u || height > 4096u) return -1;

    unsigned i = 2u;
    unsigned phys_idx = i;
    i = tag_put(i, 0x48003u, 2u, width, height);       /* physical size */
    unsigned virt_idx = i;
    i = tag_put(i, 0x48004u, 2u, width, 2u * height);  /* virtual size: 2x height for page flip */
    i = tag_put(i, 0x48009u, 2u, 0u, 0u);              /* virtual offset */
    unsigned depth_idx = i;
    i = tag_put(i, 0x48005u, 1u, 32u, 0u);             /* 32 bpp */
    i = tag_put(i, 0x48006u, 1u, 1u, 0u);              /* pixel order RGB (0x00RRGGBB) */
    i = tag_put(i, 0x48007u, 1u, 2u, 0u);              /* alpha mode: ignore */
    unsigned alloc_idx = i;
    i = tag_put(i, 0x40001u, 2u, 4096u, 0u);           /* allocate buffer */
    unsigned pitch_idx = i;
    i = tag_put(i, 0x40008u, 1u, 0u, 0u);              /* pitch */
    hdmi_mbox[i++] = 0u;
    hdmi_mbox[0] = i * 4u;
    hdmi_mbox[1] = 0u;

    if (mbox_property(hdmi_mbox) != 0) return -1;
    if (!(hdmi_mbox[phys_idx + 2u] & 0x80000000u) ||
        !(hdmi_mbox[virt_idx + 2u] & 0x80000000u) ||
        !(hdmi_mbox[depth_idx + 2u] & 0x80000000u) ||
        !(hdmi_mbox[alloc_idx + 2u] & 0x80000000u) ||
        !(hdmi_mbox[pitch_idx + 2u] & 0x80000000u)) {
        return -1;
    }
    uint32_t bus = hdmi_mbox[alloc_idx + 3u];
    uint32_t alloc_size = hdmi_mbox[alloc_idx + 4u];
    uint32_t pitch = hdmi_mbox[pitch_idx + 3u];
    uint32_t pw = hdmi_mbox[phys_idx + 3u];
    uint32_t ph = hdmi_mbox[phys_idx + 4u];
    uint32_t vw = hdmi_mbox[virt_idx + 3u];
    uint32_t vh = hdmi_mbox[virt_idx + 4u];
    uint32_t depth = hdmi_mbox[depth_idx + 3u];
    if (!bus || depth != 32u || pw != width || ph != height || vw != width || vh != 2u * height || pitch < width * 4u)
        return -1;
    uint32_t needed = 2u * height * pitch;
    if (alloc_size < needed) return -1;

    fb->width = width;
    fb->height = height;
    fb->pitch_bytes = pitch;
    fb->pitch_words = pitch / 4u;
    fb->fb_bus = bus;
    fb->cpu_base = (volatile uint32_t *)(uintptr_t)(bus & 0x3fffffffu);
    fb->front = 0u;
    fb->initialized = 1;
    hdmi_clear(fb, 0x00070b14u);
    return 0;
}

static volatile uint32_t *back_ptr(hdmi_fb_t *fb) {
    uint32_t back = 1u - (fb->front & 1u);
    return (volatile uint32_t *)((uintptr_t)fb->cpu_base + (uintptr_t)back * fb->height * fb->pitch_bytes);
}

void hdmi_clear(hdmi_fb_t *fb, uint32_t color) {
    if (!fb->initialized) return;
    for (uint32_t page = 0; page < 2u; page++) {
        volatile uint32_t *p =
            (volatile uint32_t *)((uintptr_t)fb->cpu_base + (uintptr_t)page * fb->height * fb->pitch_bytes);
        for (uint32_t y = 0; y < fb->height; y++) {
            volatile uint32_t *row = p + y * fb->pitch_words;
            for (uint32_t x = 0; x < fb->width; x++) row[x] = color;
        }
    }
    dev_barrier();
}

void hdmi_flip(hdmi_fb_t *fb) {
    if (!fb->initialized) return;
    uint32_t back = 1u - (fb->front & 1u);
    dev_barrier();
    unsigned i = tag_put(2u, 0x48009u, 2u, 0u, back * fb->height);
    hdmi_mbox[i++] = 0u;
    hdmi_mbox[0] = i * 4u;
    hdmi_mbox[1] = 0u;
    if (mbox_property(hdmi_mbox) == 0 &&
        (hdmi_mbox[4] & 0x80000000u) &&
        hdmi_mbox[5] == 0u &&
        hdmi_mbox[6] == back * fb->height) {
        fb->front = back;
    }
}

static inline uint32_t wireworld_color(uint8_t v) {
    if (v < 32u)  return 0x000810u; /* Empty: deep slate */
    if (v < 96u)  return 0xF59E0Bu; /* Copper: amber gold */
    if (v < 160u) return 0xEF4444u; /* Electron Tail: crimson red */
    return 0x38BDF8u;               /* Electron Head: electric cyan */
}

typedef struct {
    uint32_t bg_top;
    uint32_t bg_bot;
    int wireworld;
} present_mode_t;

static void present_scaled(hdmi_fb_t *fb,
                           const uint8_t *y_plane,
                           uint32_t src_stride,
                           uint32_t src_w,
                           uint32_t src_h,
                           present_mode_t mode) {
    if (!fb->initialized || !y_plane || !src_w || !src_h) return;
    volatile uint32_t *dst = back_ptr(fb);
    uint32_t sy = 0u, acc_y = 0u;
    uint32_t half_h = src_h >> 1;
    for (uint32_t dy = 0u; dy < fb->height; dy++) {
        const uint8_t *src_row = y_plane + sy * src_stride;
        volatile uint32_t *dst_row = dst + dy * fb->pitch_words;
        uint32_t on_col = (sy < half_h) ? mode.bg_top : mode.bg_bot;
        uint32_t sx = 0u, acc_x = 0u;
        for (uint32_t dx = 0u; dx < fb->width; dx++) {
            uint8_t v = src_row[sx];
            dst_row[dx] = mode.wireworld ? wireworld_color(v) : ((v >= 64u) ? on_col : 0x070B14u);
            acc_x += src_w;
            while (acc_x >= fb->width) {
                acc_x -= fb->width;
                if (sx + 1u < src_w) sx++;
            }
        }
        acc_y += src_h;
        while (acc_y >= fb->height) {
            acc_y -= fb->height;
            if (sy + 1u < src_h) sy++;
        }
    }
    hdmi_flip(fb);
}

void hdmi_present_wireworld(hdmi_fb_t *fb,
                            const uint8_t *y_plane,
                            uint32_t src_stride,
                            uint32_t src_w,
                            uint32_t src_h) {
    present_scaled(fb, y_plane, src_stride, src_w, src_h,
                   (present_mode_t){0u, 0u, 1});
}

void hdmi_present_vpu8(hdmi_fb_t *fb,
                       const uint8_t *y_plane,
                       uint32_t src_stride,
                       uint32_t src_w,
                       uint32_t src_h) {
    present_scaled(fb, y_plane, src_stride, src_w, src_h,
                   (present_mode_t){0x38BDF8u, 0x10B981u, 0});
}
