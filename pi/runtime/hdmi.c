#include "hdmi.h"
#include "mbox.h"
#include "rpi.h"
#include <stddef.h>
#include <string.h>

static volatile uint32_t hdmi_mbox[64] __attribute__((aligned(16)));

/* Compact 8x8 monospace ASCII bitmap font covering printable glyphs 0x20..0x7E.
 * MSB (0x80) is the leftmost pixel; bit 0 (0x01) is kept clear for inter-glyph spacing. */
static const uint8_t font8x8[95][8] = {
    /* 0x20 ' ' */ {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    /* 0x21 '!' */ {0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00},
    /* 0x22 '"' */ {0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00},
    /* 0x23 '#' */ {0x24, 0x24, 0x7E, 0x24, 0x7E, 0x24, 0x24, 0x00},
    /* 0x24 '$' */ {0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00},
    /* 0x25 '%' */ {0x62, 0x64, 0x08, 0x10, 0x20, 0x46, 0x86, 0x00},
    /* 0x26 '&' */ {0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00},
    /* 0x27 '\''*/ {0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00},
    /* 0x28 '(' */ {0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00},
    /* 0x29 ')' */ {0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00},
    /* 0x2A '*' */ {0x00, 0x44, 0x28, 0x7C, 0x28, 0x44, 0x00, 0x00},
    /* 0x2B '+' */ {0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00},
    /* 0x2C ',' */ {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30},
    /* 0x2D '-' */ {0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00},
    /* 0x2E '.' */ {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00},
    /* 0x2F '/' */ {0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x00},
    /* 0x30 '0' */ {0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00},
    /* 0x31 '1' */ {0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00},
    /* 0x32 '2' */ {0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00},
    /* 0x33 '3' */ {0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00},
    /* 0x34 '4' */ {0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00},
    /* 0x35 '5' */ {0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00},
    /* 0x36 '6' */ {0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00},
    /* 0x37 '7' */ {0x7E, 0x06, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x00},
    /* 0x38 '8' */ {0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00},
    /* 0x39 '9' */ {0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00},
    /* 0x3A ':' */ {0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00},
    /* 0x3B ';' */ {0x00, 0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30},
    /* 0x3C '<' */ {0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00},
    /* 0x3D '=' */ {0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00},
    /* 0x3E '>' */ {0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00},
    /* 0x3F '?' */ {0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00},
    /* 0x40 '@' */ {0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00},
    /* 0x41 'A' */ {0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00},
    /* 0x42 'B' */ {0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00},
    /* 0x43 'C' */ {0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00},
    /* 0x44 'D' */ {0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00},
    /* 0x45 'E' */ {0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x7E, 0x00},
    /* 0x46 'F' */ {0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x60, 0x00},
    /* 0x47 'G' */ {0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00},
    /* 0x48 'H' */ {0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00},
    /* 0x49 'I' */ {0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00},
    /* 0x4A 'J' */ {0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00},
    /* 0x4B 'K' */ {0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00},
    /* 0x4C 'L' */ {0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00},
    /* 0x4D 'M' */ {0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0x00},
    /* 0x4E 'N' */ {0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00},
    /* 0x4F 'O' */ {0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00},
    /* 0x50 'P' */ {0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00},
    /* 0x51 'Q' */ {0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00},
    /* 0x52 'R' */ {0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00},
    /* 0x53 'S' */ {0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00},
    /* 0x54 'T' */ {0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00},
    /* 0x55 'U' */ {0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00},
    /* 0x56 'V' */ {0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00},
    /* 0x57 'W' */ {0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00},
    /* 0x58 'X' */ {0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00},
    /* 0x59 'Y' */ {0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00},
    /* 0x5A 'Z' */ {0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00},
    /* 0x5B '[' */ {0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00},
    /* 0x5C '\\'*/ {0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00},
    /* 0x5D ']' */ {0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00},
    /* 0x5E '^' */ {0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00},
    /* 0x5F '_' */ {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E},
    /* 0x60 '`' */ {0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00},
    /* 0x61 'a' */ {0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x3E, 0x00},
    /* 0x62 'b' */ {0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00},
    /* 0x63 'c' */ {0x00, 0x00, 0x3C, 0x60, 0x60, 0x60, 0x3C, 0x00},
    /* 0x64 'd' */ {0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00},
    /* 0x65 'e' */ {0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x3C, 0x00},
    /* 0x66 'f' */ {0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00},
    /* 0x67 'g' */ {0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x3C},
    /* 0x68 'h' */ {0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00},
    /* 0x69 'i' */ {0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00},
    /* 0x6A 'j' */ {0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x6C, 0x38},
    /* 0x6B 'k' */ {0x60, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0x00},
    /* 0x6C 'l' */ {0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00},
    /* 0x6D 'm' */ {0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00},
    /* 0x6E 'n' */ {0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00},
    /* 0x6F 'o' */ {0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00},
    /* 0x70 'p' */ {0x00, 0x00, 0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60},
    /* 0x71 'q' */ {0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x06},
    /* 0x72 'r' */ {0x00, 0x00, 0x6C, 0x76, 0x60, 0x60, 0x60, 0x00},
    /* 0x73 's' */ {0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x00},
    /* 0x74 't' */ {0x30, 0x30, 0x7C, 0x30, 0x30, 0x34, 0x18, 0x00},
    /* 0x75 'u' */ {0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00},
    /* 0x76 'v' */ {0x00, 0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00},
    /* 0x77 'w' */ {0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xFE, 0x6C, 0x00},
    /* 0x78 'x' */ {0x00, 0x00, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x00},
    /* 0x79 'y' */ {0x00, 0x00, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x3C},
    /* 0x7A 'z' */ {0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x7E, 0x00},
    /* 0x7B '{' */ {0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00},
    /* 0x7C '|' */ {0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00},
    /* 0x7D '}' */ {0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00},
    /* 0x7E '~' */ {0x00, 0x00, 0x00, 0x32, 0x4C, 0x00, 0x00, 0x00},
};

static unsigned tag_put(unsigned i, uint32_t id, unsigned nwords, uint32_t a0, uint32_t a1) {
    hdmi_mbox[i++] = id;
    hdmi_mbox[i++] = nwords * 4u;
    hdmi_mbox[i++] = 0u;
    hdmi_mbox[i++] = a0;
    if (nwords > 1u) hdmi_mbox[i++] = a1;
    return i;
}

int hdmi_init(hdmi_fb_t *fb, uint32_t width, uint32_t height) {
    if (!fb) return -1;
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
    if (!fb || !fb->initialized) return;
    for (uint32_t page = 0; page < 2u; page++) {
        volatile uint32_t *p =
            (volatile uint32_t *)((uintptr_t)fb->cpu_base + (uintptr_t)page * fb->height * fb->pitch_bytes);
        for (uint32_t y = 0; y < fb->height; y++) {
            volatile uint32_t *row = p + (size_t)y * fb->pitch_words;
            for (uint32_t x = 0; x < fb->width; x++) row[x] = color;
        }
    }
    dev_barrier();
}

void hdmi_flip(hdmi_fb_t *fb) {
    if (!fb || !fb->initialized) return;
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

/* ---- Back-buffer Canvas Primitives ---- */

void hdmi_clear_back(hdmi_fb_t *fb, uint32_t color) {
    if (!fb || !fb->initialized) return;
    hdmi_fill_rect(fb, 0u, 0u, fb->width, fb->height, color);
}

void hdmi_fill_rect(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color) {
    if (!fb || !fb->initialized || w == 0u || h == 0u) return;
    if (x >= fb->width || y >= fb->height) return;
    uint32_t max_w = fb->width - x;
    uint32_t max_h = fb->height - y;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;

    volatile uint32_t *dst = back_ptr(fb) + (size_t)y * fb->pitch_words + x;
    for (uint32_t row = 0u; row < h; row++) {
        volatile uint32_t *p = dst + (size_t)row * fb->pitch_words;
        for (uint32_t col = 0u; col < w; col++) p[col] = color;
    }
}

void hdmi_draw_hline(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t color) {
    if (!fb || !fb->initialized || w == 0u) return;
    if (x >= fb->width || y >= fb->height) return;
    uint32_t max_w = fb->width - x;
    if (w > max_w) w = max_w;

    volatile uint32_t *row = back_ptr(fb) + (size_t)y * fb->pitch_words + x;
    for (uint32_t i = 0u; i < w; i++) row[i] = color;
}

void hdmi_draw_vline(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t h, uint32_t color) {
    if (!fb || !fb->initialized || h == 0u) return;
    if (x >= fb->width || y >= fb->height) return;
    uint32_t max_h = fb->height - y;
    if (h > max_h) h = max_h;

    volatile uint32_t *p = back_ptr(fb) + (size_t)y * fb->pitch_words + x;
    for (uint32_t i = 0u; i < h; i++) {
        *p = color;
        p += fb->pitch_words;
    }
}

void hdmi_draw_rect(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color) {
    if (!fb || !fb->initialized || w == 0u || h == 0u) return;
    if (x >= fb->width || y >= fb->height) return;
    hdmi_draw_hline(fb, x, y, w, color);
    if (h > 1u && (h - 1u) < fb->height - y) {
        hdmi_draw_hline(fb, x, y + (h - 1u), w, color);
    }
    hdmi_draw_vline(fb, x, y, h, color);
    if (w > 1u && (w - 1u) < fb->width - x) {
        hdmi_draw_vline(fb, x + (w - 1u), y, h, color);
    }
}

/* ---- Built-in 8x8 ASCII Bitmap Font ---- */

void hdmi_draw_char(hdmi_fb_t *fb, uint32_t x, uint32_t y, char c,
                    uint32_t fg, uint32_t bg, uint32_t scale) {
    if (!fb || !fb->initialized) return;
    if (x >= fb->width || y >= fb->height) return;
    if (scale == 0u) scale = 1u;

    unsigned char uc = (unsigned char)c;
    if (uc < 0x20u || uc > 0x7Eu) uc = (unsigned char)'?';
    const uint8_t *glyph = font8x8[uc - 0x20u];

    volatile uint32_t *base = back_ptr(fb);
    uint32_t ry = y;
    for (uint32_t gy = 0u; gy < 8u; gy++) {
        uint32_t rh = scale;
        if (rh > fb->height - ry) rh = fb->height - ry;
        uint8_t bits = glyph[gy];
        uint32_t rx = x;
        for (uint32_t gx = 0u; gx < 8u; gx++) {
            int on = (bits & (uint8_t)(0x80u >> gx)) != 0u;
            uint32_t rw = scale;
            if (rw > fb->width - rx) rw = fb->width - rx;
            if (on || bg != HDMI_BG_TRANSPARENT) {
                uint32_t col = on ? fg : bg;
                for (uint32_t sy = 0u; sy < rh; sy++) {
                    volatile uint32_t *dst = base + (size_t)(ry + sy) * fb->pitch_words + rx;
                    for (uint32_t sx = 0u; sx < rw; sx++) dst[sx] = col;
                }
            }
            if (scale >= fb->width - rx) break;
            rx += scale;
        }
        if (scale >= fb->height - ry) break;
        ry += scale;
    }
}

void hdmi_draw_text(hdmi_fb_t *fb, uint32_t x, uint32_t y, const char *s,
                    uint32_t fg, uint32_t bg, uint32_t scale) {
    if (!fb || !fb->initialized || !s) return;
    if (scale == 0u) scale = 1u;
    if (y >= fb->height) return;

    uint64_t adv = (uint64_t)scale * 8u;
    uint64_t cx = x;
    uint64_t cy = y;

    for (size_t i = 0u; s[i] != '\0'; i++) {
        char ch = s[i];
        if (ch == '\n') {
            cx = x;
            cy += adv;
            if (cy >= fb->height) break;
            continue;
        }
        if (cx < fb->width) {
            hdmi_draw_char(fb, (uint32_t)cx, (uint32_t)cy, ch, fg, bg, scale);
            cx += adv;
        }
    }
}

void hdmi_draw_hex8(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint8_t val,
                    uint32_t fg, uint32_t bg, uint32_t scale) {
    static const char hex_digits[] = "0123456789ABCDEF";
    char buf[3];
    buf[0] = hex_digits[(val >> 4) & 0x0Fu];
    buf[1] = hex_digits[val & 0x0Fu];
    buf[2] = '\0';
    hdmi_draw_text(fb, x, y, buf, fg, bg, scale);
}

uint32_t hdmi_draw_uint(hdmi_fb_t *fb, uint32_t x, uint32_t y, uint32_t val,
                        uint32_t fg, uint32_t bg, uint32_t scale) {
    if (!fb || !fb->initialized) return 0u;
    char rev[10];
    uint32_t len = 0u;
    do {
        rev[len++] = (char)('0' + (val % 10u));
        val /= 10u;
    } while (val != 0u);

    char buf[11];
    for (uint32_t i = 0u; i < len; i++) {
        buf[i] = rev[len - 1u - i];
    }
    buf[len] = '\0';
    hdmi_draw_text(fb, x, y, buf, fg, bg, scale);
    return len;
}

/* ---- Region Blitters & Legacy Presenters ---- */

static inline uint32_t wireworld_color(uint8_t v) {
    if (v < 32u)  return 0x000810u; /* Empty: deep slate */
    if (v < 96u)  return 0xF59E0Bu; /* Copper: amber gold */
    if (v < 160u) return 0xEF4444u; /* Electron Tail: crimson red */
    return 0x38BDF8u;               /* Electron Head: electric cyan */
}

typedef enum {
    BLIT_WIREWORLD = 0,
    BLIT_LIFE,
    BLIT_VPU8_3BAND,
    BLIT_VPU8_LEGACY
} blit_kind_t;

typedef struct {
    blit_kind_t kind;
    uint32_t band0_rows;
    uint32_t band1_rows;
} blit_cfg_t;

static void blit_scaled(hdmi_fb_t *fb,
                        uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                        const uint8_t *y_plane, uint32_t src_stride,
                        uint32_t src_w, uint32_t src_h,
                        blit_cfg_t cfg) {
    if (!fb || !fb->initialized || !y_plane || !src_w || !src_h || !dst_w || !dst_h) return;
    if (dst_x >= fb->width || dst_y >= fb->height) return;

    uint32_t vis_w = fb->width - dst_x;
    if (dst_w < vis_w) vis_w = dst_w;
    uint32_t vis_h = fb->height - dst_y;
    if (dst_h < vis_h) vis_h = dst_h;

    volatile uint32_t *dst = back_ptr(fb) + (size_t)dst_y * fb->pitch_words + dst_x;
    uint32_t step_x = hdmi_udiv32(src_w, dst_w);
    uint32_t rem_x  = src_w - step_x * dst_w;
    uint32_t step_y = hdmi_udiv32(src_h, dst_h);
    uint32_t rem_y  = src_h - step_y * dst_h;

    uint32_t sy = 0u, acc_y = 0u;
    for (uint32_t dy = 0u; dy < vis_h; dy++) {
        const uint8_t *src_row = y_plane + (size_t)sy * src_stride;
        volatile uint32_t *dst_row = dst + (size_t)dy * fb->pitch_words;

        if (cfg.kind == BLIT_WIREWORLD) {
            uint32_t sx = 0u, acc_x = 0u;
            for (uint32_t dx = 0u; dx < vis_w; dx++) {
                dst_row[dx] = wireworld_color(src_row[sx]);
                sx += step_x;
                if (acc_x >= dst_w - rem_x) {
                    acc_x -= (dst_w - rem_x);
                    sx++;
                } else {
                    acc_x += rem_x;
                }
            }
        } else {
            uint32_t on_col, off_col;
            if (cfg.kind == BLIT_LIFE) {
                on_col = 0x22D3EEu;
                off_col = 0x070B14u;
            } else if (cfg.kind == BLIT_VPU8_3BAND) {
                off_col = 0x0B1120u;
                if (sy < cfg.band0_rows)      on_col = 0x38BDF8u;
                else if (sy < cfg.band1_rows) on_col = 0xF59E0Bu;
                else                          on_col = 0x10B981u;
            } else {
                off_col = 0x070B14u;
                on_col = (sy < cfg.band0_rows) ? 0x38BDF8u : 0x10B981u;
            }

            uint32_t sx = 0u, acc_x = 0u;
            for (uint32_t dx = 0u; dx < vis_w; dx++) {
                dst_row[dx] = (src_row[sx] >= 64u) ? on_col : off_col;
                sx += step_x;
                if (acc_x >= dst_w - rem_x) {
                    acc_x -= (dst_w - rem_x);
                    sx++;
                } else {
                    acc_x += rem_x;
                }
            }
        }

        sy += step_y;
        if (acc_y >= dst_h - rem_y) {
            acc_y -= (dst_h - rem_y);
            sy++;
        } else {
            acc_y += rem_y;
        }
    }
}

void hdmi_blit_y_vpu8(hdmi_fb_t *fb,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                      const uint8_t *y_plane, uint32_t src_stride,
                      uint32_t src_w, uint32_t src_h,
                      uint32_t tape_rows_px, uint32_t state_rows_px) {
    blit_scaled(fb, dst_x, dst_y, dst_w, dst_h, y_plane, src_stride, src_w, src_h,
                (blit_cfg_t){BLIT_VPU8_3BAND, tape_rows_px, state_rows_px});
}

void hdmi_blit_y_wireworld(hdmi_fb_t *fb,
                           uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                           const uint8_t *y_plane, uint32_t src_stride,
                           uint32_t src_w, uint32_t src_h) {
    blit_scaled(fb, dst_x, dst_y, dst_w, dst_h, y_plane, src_stride, src_w, src_h,
                (blit_cfg_t){BLIT_WIREWORLD, 0u, 0u});
}

void hdmi_blit_y_life(hdmi_fb_t *fb,
                      uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h,
                      const uint8_t *y_plane, uint32_t src_stride,
                      uint32_t src_w, uint32_t src_h) {
    blit_scaled(fb, dst_x, dst_y, dst_w, dst_h, y_plane, src_stride, src_w, src_h,
                (blit_cfg_t){BLIT_LIFE, 0u, 0u});
}

void hdmi_present_wireworld(hdmi_fb_t *fb,
                            const uint8_t *y_plane,
                            uint32_t src_stride,
                            uint32_t src_w,
                            uint32_t src_h) {
    if (!fb || !fb->initialized || !y_plane || !src_w || !src_h) return;
    hdmi_blit_y_wireworld(fb, 0u, 0u, fb->width, fb->height,
                          y_plane, src_stride, src_w, src_h);
    hdmi_flip(fb);
}

void hdmi_present_vpu8(hdmi_fb_t *fb,
                       const uint8_t *y_plane,
                       uint32_t src_stride,
                       uint32_t src_w,
                       uint32_t src_h) {
    if (!fb || !fb->initialized || !y_plane || !src_w || !src_h) return;
    blit_scaled(fb, 0u, 0u, fb->width, fb->height, y_plane, src_stride, src_w, src_h,
                (blit_cfg_t){BLIT_VPU8_LEGACY, src_h >> 1, 0u});
    hdmi_flip(fb);
}
