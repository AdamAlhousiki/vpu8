/* Host UBSan unit tests for the bare-metal HDMI framebuffer library. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hdmi.h"
#include "mbox.h"
#include "rpi.h"

#define TEST_W 640u
#define TEST_H 480u
/* Use a padded pitch (> width) to verify pitch_words != width is handled everywhere. */
#define TEST_PITCH_WORDS 656u
#define TEST_PITCH_BYTES (TEST_PITCH_WORDS * 4u)
#define CANARY_COLOR 0xDEADCAFEu

static uint32_t fb_mem[2u * TEST_H * TEST_PITCH_WORDS];
static uint32_t barrier_count;
static uint32_t flip_mbox_calls;
static int mbox_fail;

void dsb(void) { barrier_count++; }
void dev_barrier(void) { barrier_count++; }
uint32_t timer_get_usec(void) { return 0u; }
uint32_t GET32(unsigned addr) { (void)addr; return 0u; }
void PUT32(unsigned addr, unsigned val) { (void)addr; (void)val; }

int mbox_property(volatile uint32_t *msg) {
    if (mbox_fail) return -1;
    if (msg[2] == 0x48009u) {
        flip_mbox_calls++;
        msg[1] = 0x80000000u;
        msg[4] = 0x80000000u | 8u;
        return 0;
    }
    return -1;
}

static void init_mock_fb(hdmi_fb_t *fb) {
    for (size_t i = 0; i < sizeof(fb_mem) / sizeof(fb_mem[0]); i++) {
        fb_mem[i] = CANARY_COLOR;
    }
    memset(fb, 0, sizeof(*fb));
    fb->width = TEST_W;
    fb->height = TEST_H;
    fb->pitch_bytes = TEST_PITCH_BYTES;
    fb->pitch_words = TEST_PITCH_WORDS;
    fb->fb_bus = 0x10000000u;
    fb->cpu_base = fb_mem;
    fb->front = 0u;
    fb->initialized = 1;
}

static uint32_t *page_ptr(const hdmi_fb_t *fb, uint32_t page) {
    return (uint32_t *)((uintptr_t)fb->cpu_base + (uintptr_t)(page & 1u) * fb->height * fb->pitch_bytes);
}

static uint32_t *back_page(const hdmi_fb_t *fb) {
    return page_ptr(fb, 1u - (fb->front & 1u));
}

static uint32_t *front_page(const hdmi_fb_t *fb) {
    return page_ptr(fb, fb->front & 1u);
}

static uint32_t get_px(const uint32_t *page, uint32_t x, uint32_t y) {
    return page[(size_t)y * TEST_PITCH_WORDS + x];
}

static void assert_padding_intact(const hdmi_fb_t *fb) {
    for (uint32_t page = 0; page < 2u; page++) {
        const uint32_t *p = page_ptr(fb, page);
        for (uint32_t y = 0; y < fb->height; y++) {
            for (uint32_t x = fb->width; x < fb->pitch_words; x++) {
                assert(p[(size_t)y * fb->pitch_words + x] == CANARY_COLOR);
            }
        }
    }
}

static void test_null_and_uninit(void) {
    hdmi_fb_t uninit;
    memset(&uninit, 0, sizeof(uninit));
    uint8_t dummy[16] = {0};

    assert(hdmi_init(NULL, 640u, 480u) == -1);
    assert(hdmi_init(&uninit, 0u, 480u) == -1);
    assert(hdmi_init(&uninit, 640u, 0u) == -1);
    assert(hdmi_init(&uninit, 4097u, 480u) == -1);
    mbox_fail = 1;
    assert(hdmi_init(&uninit, 640u, 480u) == -1);
    mbox_fail = 0;

    /* NULL fb must be a no-op everywhere. */
    hdmi_clear(NULL, 0u);
    hdmi_clear_back(NULL, 0u);
    hdmi_flip(NULL);
    hdmi_fill_rect(NULL, 0u, 0u, 10u, 10u, 1u);
    hdmi_draw_rect(NULL, 0u, 0u, 10u, 10u, 1u);
    hdmi_draw_hline(NULL, 0u, 0u, 10u, 1u);
    hdmi_draw_vline(NULL, 0u, 0u, 10u, 1u);
    hdmi_draw_char(NULL, 0u, 0u, 'A', 1u, 0u, 1u);
    hdmi_draw_text(NULL, 0u, 0u, "hi", 1u, 0u, 1u);
    hdmi_draw_hex8(NULL, 0u, 0u, 0x3Fu, 1u, 0u, 1u);
    assert(hdmi_draw_uint(NULL, 0u, 0u, 123u, 1u, 0u, 1u) == 0u);
    hdmi_blit_y_vpu8(NULL, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u, 1u, 2u);
    hdmi_blit_y_wireworld(NULL, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u);
    hdmi_blit_y_life(NULL, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u);
    hdmi_present_wireworld(NULL, dummy, 4u, 4u, 4u);
    hdmi_present_vpu8(NULL, dummy, 4u, 4u, 4u);

    /* Uninitialized fb must be a no-op everywhere. */
    hdmi_clear(&uninit, 0u);
    hdmi_clear_back(&uninit, 0u);
    hdmi_flip(&uninit);
    hdmi_fill_rect(&uninit, 0u, 0u, 10u, 10u, 1u);
    hdmi_draw_rect(&uninit, 0u, 0u, 10u, 10u, 1u);
    hdmi_draw_hline(&uninit, 0u, 0u, 10u, 1u);
    hdmi_draw_vline(&uninit, 0u, 0u, 10u, 1u);
    hdmi_draw_char(&uninit, 0u, 0u, 'A', 1u, 0u, 1u);
    hdmi_draw_text(&uninit, 0u, 0u, "hi", 1u, 0u, 1u);
    hdmi_draw_hex8(&uninit, 0u, 0u, 0x3Fu, 1u, 0u, 1u);
    assert(hdmi_draw_uint(&uninit, 0u, 0u, 123u, 1u, 0u, 1u) == 0u);
    hdmi_blit_y_vpu8(&uninit, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u, 1u, 2u);
    hdmi_blit_y_wireworld(&uninit, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u);
    hdmi_blit_y_life(&uninit, 0u, 0u, 10u, 10u, dummy, 4u, 4u, 4u);
    hdmi_present_wireworld(&uninit, dummy, 4u, 4u, 4u);
    hdmi_present_vpu8(&uninit, dummy, 4u, 4u, 4u);
}

static void test_double_buffer_and_clear(void) {
    hdmi_fb_t fb;
    init_mock_fb(&fb);

    uint32_t b0 = barrier_count;
    hdmi_clear(&fb, 0x00112233u);
    assert(barrier_count == b0 + 1u);
    assert(get_px(front_page(&fb), 0u, 0u) == 0x00112233u);
    assert(get_px(front_page(&fb), TEST_W - 1u, TEST_H - 1u) == 0x00112233u);
    assert(get_px(back_page(&fb), 0u, 0u) == 0x00112233u);
    assert(get_px(back_page(&fb), TEST_W - 1u, TEST_H - 1u) == 0x00112233u);
    assert_padding_intact(&fb);

    /* hdmi_clear_back modifies only back buffer. */
    hdmi_clear_back(&fb, 0x00445566u);
    assert(get_px(front_page(&fb), 100u, 100u) == 0x00112233u);
    assert(get_px(back_page(&fb), 100u, 100u) == 0x00445566u);
    assert(fb.front == 0u);

    uint32_t f0 = flip_mbox_calls;
    hdmi_flip(&fb);
    assert(flip_mbox_calls == f0 + 1u);
    assert(fb.front == 1u);
    assert(get_px(front_page(&fb), 100u, 100u) == 0x00445566u);
    assert(get_px(back_page(&fb), 100u, 100u) == 0x00112233u);

    /* Failed flip must not toggle front. */
    mbox_fail = 1;
    hdmi_flip(&fb);
    mbox_fail = 0;
    assert(fb.front == 1u);

    hdmi_clear_back(&fb, 0x00778899u);
    assert(get_px(front_page(&fb), 0u, 0u) == 0x00445566u);
    assert(get_px(back_page(&fb), 0u, 0u) == 0x00778899u);
    assert_padding_intact(&fb);
}

static void test_canvas_primitives(void) {
    hdmi_fb_t fb;
    init_mock_fb(&fb);
    hdmi_clear(&fb, 0x00010203u);

    /* Fill rect inside bounds. */
    hdmi_fill_rect(&fb, 10u, 20u, 15u, 8u, 0x00AABBCCu);
    const uint32_t *back = back_page(&fb);
    for (uint32_t y = 19u; y <= 28u; y++) {
        for (uint32_t x = 9u; x <= 25u; x++) {
            uint32_t exp = (x >= 10u && x < 25u && y >= 20u && y < 28u) ? 0x00AABBCCu : 0x00010203u;
            assert(get_px(back, x, y) == exp);
        }
    }

    /* Draw rect outline inside bounds. */
    hdmi_clear_back(&fb, 0x00000000u);
    hdmi_draw_rect(&fb, 50u, 60u, 10u, 6u, 0x00FF00FFu);
    for (uint32_t y = 59u; y <= 66u; y++) {
        for (uint32_t x = 49u; x <= 60u; x++) {
            int on_edge = ((x == 50u || x == 59u) && y >= 60u && y <= 65u) ||
                          ((y == 60u || y == 65u) && x >= 50u && x <= 59u);
            assert(get_px(back, x, y) == (on_edge ? 0x00FF00FFu : 0x00000000u));
        }
    }

    /* 1x1 rect, hline, vline. */
    hdmi_clear_back(&fb, 0x00000000u);
    hdmi_draw_rect(&fb, 5u, 5u, 1u, 1u, 0x00123456u);
    assert(get_px(back, 5u, 5u) == 0x00123456u);
    assert(get_px(back, 6u, 5u) == 0x00000000u);
    assert(get_px(back, 5u, 6u) == 0x00000000u);

    hdmi_draw_hline(&fb, 100u, 200u, 5u, 0x0000FF00u);
    for (uint32_t x = 99u; x <= 105u; x++) {
        assert(get_px(back, x, 200u) == ((x >= 100u && x < 105u) ? 0x0000FF00u : 0x00000000u));
    }
    hdmi_draw_vline(&fb, 120u, 200u, 4u, 0x00FF0000u);
    for (uint32_t y = 199u; y <= 204u; y++) {
        assert(get_px(back, 120u, y) == ((y >= 200u && y < 204u) ? 0x00FF0000u : 0x00000000u));
    }

    /* Clipping and UINT32_MAX overflow edge cases. */
    hdmi_clear_back(&fb, 0x00000000u);
    hdmi_fill_rect(&fb, 0u, 0u, 0u, 10u, 0x00FFFFFFu);
    hdmi_fill_rect(&fb, 0u, 0u, 10u, 0u, 0x00FFFFFFu);
    hdmi_fill_rect(&fb, TEST_W, 0u, 10u, 10u, 0x00FFFFFFu);
    hdmi_fill_rect(&fb, 0u, TEST_H, 10u, 10u, 0x00FFFFFFu);
    hdmi_fill_rect(&fb, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, 0x00FFFFFFu);
    assert(get_px(back, 0u, 0u) == 0x00000000u);

    /* Clipped draw_rect: bottom/right edges outside screen must NOT be drawn at screen edge. */
    hdmi_draw_rect(&fb, TEST_W - 4u, TEST_H - 3u, 20u, 20u, 0x0000FFFFu);
    for (uint32_t x = TEST_W - 4u; x < TEST_W; x++) {
        assert(get_px(back, x, TEST_H - 3u) == 0x0000FFFFu); /* top edge */
    }
    for (uint32_t y = TEST_H - 3u; y < TEST_H; y++) {
        assert(get_px(back, TEST_W - 4u, y) == 0x0000FFFFu); /* left edge */
    }
    /* Interior (clipped) pixel at bottom-right corner must remain untouched. */
    assert(get_px(back, TEST_W - 1u, TEST_H - 1u) == 0x00000000u);

    /* Huge w/h overflow check on draw_rect, hline, vline, fill_rect. */
    hdmi_draw_rect(&fb, TEST_W - 2u, TEST_H - 2u, UINT32_MAX, UINT32_MAX, 0x00ABCDEFu);
    assert(get_px(back, TEST_W - 2u, TEST_H - 2u) == 0x00ABCDEFu);
    assert(get_px(back, TEST_W - 1u, TEST_H - 2u) == 0x00ABCDEFu);
    assert(get_px(back, TEST_W - 2u, TEST_H - 1u) == 0x00ABCDEFu);
    assert(get_px(back, TEST_W - 1u, TEST_H - 1u) == 0x00000000u);

    hdmi_draw_hline(&fb, TEST_W - 3u, 0u, UINT32_MAX, 0x00111111u);
    assert(get_px(back, TEST_W - 1u, 0u) == 0x00111111u);
    hdmi_draw_vline(&fb, 0u, TEST_H - 3u, UINT32_MAX, 0x00222222u);
    assert(get_px(back, 0u, TEST_H - 1u) == 0x00222222u);
    hdmi_fill_rect(&fb, TEST_W - 2u, TEST_H - 2u, UINT32_MAX, UINT32_MAX, 0x00333333u);
    assert(get_px(back, TEST_W - 1u, TEST_H - 1u) == 0x00333333u);

    /* Front buffer never touched by back-buffer primitives. */
    assert(get_px(front_page(&fb), 10u, 20u) == 0x00010203u);
    assert_padding_intact(&fb);
}

static uint32_t count_color_in_box(const uint32_t *page, uint32_t x, uint32_t y,
                                   uint32_t w, uint32_t h, uint32_t color) {
    uint32_t n = 0u;
    for (uint32_t dy = 0u; dy < h; dy++) {
        for (uint32_t dx = 0u; dx < w; dx++) {
            if (get_px(page, x + dx, y + dy) == color) n++;
        }
    }
    return n;
}

static int boxes_equal(const uint32_t *page, uint32_t x1, uint32_t y1,
                       uint32_t x2, uint32_t y2, uint32_t w, uint32_t h) {
    for (uint32_t dy = 0u; dy < h; dy++) {
        for (uint32_t dx = 0u; dx < w; dx++) {
            if (get_px(page, x1 + dx, y1 + dy) != get_px(page, x2 + dx, y2 + dy)) return 0;
        }
    }
    return 1;
}

static void test_font_and_text(void) {
    hdmi_fb_t fb;
    init_mock_fb(&fb);
    const uint32_t *back = back_page(&fb);
    const uint32_t FG = 0x00FFFFFFu;
    const uint32_t BG = 0x00102030u;
    const uint32_t CANVAS = 0x00554433u;

    /* Every printable ASCII char 0x20..0x7E renders cleanly; non-space glyphs have fg pixels. */
    for (int ch = 0x20; ch <= 0x7E; ch++) {
        hdmi_clear_back(&fb, CANVAS);
        hdmi_draw_char(&fb, 16u, 16u, (char)ch, FG, BG, 1u);
        uint32_t fg_cnt = count_color_in_box(back, 16u, 16u, 8u, 8u, FG);
        uint32_t bg_cnt = count_color_in_box(back, 16u, 16u, 8u, 8u, BG);
        assert(fg_cnt + bg_cnt == 64u);
        if (ch == ' ') assert(fg_cnt == 0u);
        else           assert(fg_cnt > 0u);
        /* Column 7 must always be clear (inter-character gap). */
        assert(count_color_in_box(back, 23u, 16u, 1u, 8u, FG) == 0u);
    }

    /* Scale clamping (scale == 0 behaves identically to scale == 1). */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_char(&fb, 10u, 10u, 'A', FG, BG, 0u);
    hdmi_draw_char(&fb, 30u, 10u, 'A', FG, BG, 1u);
    assert(boxes_equal(back, 10u, 10u, 30u, 10u, 8u, 8u));

    /* Scale == 2 replicates each pixel into a 2x2 block. */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_char(&fb, 10u, 10u, 'R', FG, BG, 1u);
    hdmi_draw_char(&fb, 40u, 10u, 'R', FG, BG, 2u);
    for (uint32_t gy = 0u; gy < 8u; gy++) {
        for (uint32_t gx = 0u; gx < 8u; gx++) {
            uint32_t c = get_px(back, 10u + gx, 10u + gy);
            assert(get_px(back, 40u + gx * 2u,      10u + gy * 2u)      == c);
            assert(get_px(back, 40u + gx * 2u + 1u, 10u + gy * 2u)      == c);
            assert(get_px(back, 40u + gx * 2u,      10u + gy * 2u + 1u) == c);
            assert(get_px(back, 40u + gx * 2u + 1u, 10u + gy * 2u + 1u) == c);
        }
    }

    /* Transparent background preserves underlying canvas. */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_char(&fb, 10u, 10u, 'A', FG, BG, 1u);
    hdmi_draw_char(&fb, 30u, 10u, 'A', FG, HDMI_BG_TRANSPARENT, 1u);
    for (uint32_t gy = 0u; gy < 8u; gy++) {
        for (uint32_t gx = 0u; gx < 8u; gx++) {
            uint32_t expected = (get_px(back, 10u + gx, 10u + gy) == FG) ? FG : CANVAS;
            assert(get_px(back, 30u + gx, 10u + gy) == expected);
        }
    }

    /* Out-of-range characters render as '?'. */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_char(&fb, 10u, 10u, '?', FG, BG, 1u);
    hdmi_draw_char(&fb, 30u, 10u, '\x01', FG, BG, 1u);
    hdmi_draw_char(&fb, 50u, 10u, '\x7F', FG, BG, 1u);
    hdmi_draw_char(&fb, 70u, 10u, (char)0xFE, FG, BG, 1u);
    assert(boxes_equal(back, 10u, 10u, 30u, 10u, 8u, 8u));
    assert(boxes_equal(back, 10u, 10u, 50u, 10u, 8u, 8u));
    assert(boxes_equal(back, 10u, 10u, 70u, 10u, 8u, 8u));

    /* Text layout including newline and NULL safety. */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_text(&fb, 20u, 20u, NULL, FG, BG, 1u);
    hdmi_draw_text(&fb, 20u, 20u, "AB\nCD", FG, BG, 2u);
    hdmi_draw_char(&fb, 200u, 20u, 'A', FG, BG, 2u);
    hdmi_draw_char(&fb, 216u, 20u, 'B', FG, BG, 2u);
    hdmi_draw_char(&fb, 200u, 36u, 'C', FG, BG, 2u);
    hdmi_draw_char(&fb, 216u, 36u, 'D', FG, BG, 2u);
    assert(boxes_equal(back, 20u, 20u, 200u, 20u, 32u, 32u));

    /* hdmi_draw_hex8 matches hdmi_draw_text uppercase hex. */
    const struct { uint8_t v; const char *s; } hex_cases[] = {
        {0x00u, "00"}, {0x09u, "09"}, {0x3Fu, "3F"}, {0xA5u, "A5"}, {0xFFu, "FF"}
    };
    for (size_t i = 0; i < sizeof(hex_cases) / sizeof(hex_cases[0]); i++) {
        hdmi_clear_back(&fb, CANVAS);
        hdmi_draw_hex8(&fb, 10u, 10u, hex_cases[i].v, FG, BG, 1u);
        hdmi_draw_text(&fb, 50u, 10u, hex_cases[i].s, FG, BG, 1u);
        assert(boxes_equal(back, 10u, 10u, 50u, 10u, 16u, 8u));
    }

    /* hdmi_draw_uint matches hdmi_draw_text and returns exact char count. */
    const struct { uint32_t v; const char *s; uint32_t n; } uint_cases[] = {
        {0u, "0", 1u},
        {7u, "7", 1u},
        {42u, "42", 2u},
        {640u, "640", 3u},
        {100000u, "100000", 6u},
        {4294967295u, "4294967295", 10u},
    };
    for (size_t i = 0; i < sizeof(uint_cases) / sizeof(uint_cases[0]); i++) {
        hdmi_clear_back(&fb, CANVAS);
        uint32_t n = hdmi_draw_uint(&fb, 10u, 10u, uint_cases[i].v, FG, BG, 1u);
        assert(n == uint_cases[i].n);
        hdmi_draw_text(&fb, 120u, 10u, uint_cases[i].s, FG, BG, 1u);
        assert(boxes_equal(back, 10u, 10u, 120u, 10u, n * 8u, 8u));
    }

    /* Clipping near screen edges and huge scale without UB/overflow. */
    hdmi_clear_back(&fb, CANVAS);
    hdmi_draw_text(&fb, TEST_W - 4u, TEST_H - 4u, "CLIPPING TEST\nLINE2", FG, BG, 2u);
    hdmi_draw_char(&fb, TEST_W - 2u, TEST_H - 2u, '#', FG, BG, UINT32_MAX);
    hdmi_draw_text(&fb, TEST_W - 2u, TEST_H - 2u, "AB\nCD", FG, BG, UINT32_MAX);
    hdmi_draw_char(&fb, TEST_W, 0u, 'X', FG, BG, 1u);
    hdmi_draw_char(&fb, 0u, TEST_H, 'X', FG, BG, 1u);
    assert_padding_intact(&fb);
}

static void test_region_blitters_and_present(void) {
    hdmi_fb_t fb;
    init_mock_fb(&fb);
    hdmi_clear(&fb, 0x00121314u);
    const uint32_t *back = back_page(&fb);
    uint32_t flips_before = flip_mbox_calls;

    /* VPU-8 3-band colorization with src_stride > src_w. */
    enum { SW = 16, SH = 12, STRIDE = 32 };
    uint8_t ybuf[SH * STRIDE];
    memset(ybuf, 0, sizeof(ybuf));
    for (uint32_t sy = 0u; sy < SH; sy++) {
        for (uint32_t sx = 0u; sx < SW; sx++) {
            /* Alternate inactive (63) and active (64) across columns, with row 0 col 0 = 255. */
            ybuf[sy * STRIDE + sx] = (sx & 1u) ? 64u : 63u;
        }
    }
    ybuf[0] = 255u;

    /* Blit 16x12 -> 160x120 (10x scale) at (40, 30) with tape=4, state=8. */
    hdmi_blit_y_vpu8(&fb, 40u, 30u, 160u, 120u, ybuf, STRIDE, SW, SH, 4u, 8u);
    assert(flip_mbox_calls == flips_before);
    assert(fb.front == 0u);

    /* Outside region untouched. */
    assert(get_px(back, 39u, 30u) == 0x00121314u);
    assert(get_px(back, 200u, 30u) == 0x00121314u);
    assert(get_px(back, 40u, 29u) == 0x00121314u);
    assert(get_px(back, 40u, 150u) == 0x00121314u);

    /* Band 0 (sy=0..3 -> dy=0..39): active = cyan 0x38BDF8, inactive = slate 0x0B1120. */
    assert(get_px(back, 40u, 30u) == 0x38BDF8u);        /* sy=0, sx=0 (255) */
    assert(get_px(back, 40u, 40u) == 0x0B1120u);        /* sy=1, sx=0 (63) */
    assert(get_px(back, 50u, 69u) == 0x38BDF8u);        /* sy=3, sx=1 (64) */

    /* Band 1 (sy=4..7 -> dy=40..79): active = amber 0xF59E0B. */
    assert(get_px(back, 40u, 70u) == 0x0B1120u);        /* sy=4, sx=0 (63) */
    assert(get_px(back, 50u, 70u) == 0xF59E0Bu);        /* sy=4, sx=1 (64) */
    assert(get_px(back, 50u, 109u) == 0xF59E0Bu);       /* sy=7, sx=1 (64) */

    /* Band 2 (sy=8..11 -> dy=80..119): active = emerald 0x10B981. */
    assert(get_px(back, 40u, 110u) == 0x0B1120u);       /* sy=8, sx=0 (63) */
    assert(get_px(back, 50u, 110u) == 0x10B981u);       /* sy=8, sx=1 (64) */
    assert(get_px(back, 199u, 149u) == 0x10B981u);      /* sy=11, sx=15 (64) */

    /* Wireworld blitter: verify all 4 luma threshold bands without flip. */
    uint8_t ww[4 * 8] = {
        0u, 31u, 32u, 95u, 96u, 159u, 160u, 255u,
        0u, 31u, 32u, 95u, 96u, 159u, 160u, 255u,
        0u, 31u, 32u, 95u, 96u, 159u, 160u, 255u,
        0u, 31u, 32u, 95u, 96u, 159u, 160u, 255u,
    };
    hdmi_clear_back(&fb, 0x00121314u);
    hdmi_blit_y_wireworld(&fb, 10u, 10u, 8u, 4u, ww, 8u, 8u, 4u);
    assert(flip_mbox_calls == flips_before);
    assert(get_px(back, 10u, 10u) == 0x000810u);
    assert(get_px(back, 11u, 10u) == 0x000810u);
    assert(get_px(back, 12u, 10u) == 0xF59E0Bu);
    assert(get_px(back, 13u, 10u) == 0xF59E0Bu);
    assert(get_px(back, 14u, 10u) == 0xEF4444u);
    assert(get_px(back, 15u, 10u) == 0xEF4444u);
    assert(get_px(back, 16u, 10u) == 0x38BDF8u);
    assert(get_px(back, 17u, 10u) == 0x38BDF8u);
    assert(get_px(back, 18u, 10u) == 0x00121314u);

    /* Life blitter: dead (<64) = 0x070B14, alive (>=64) = 0x22D3EE, no flip. */
    uint8_t life[4] = {0u, 63u, 64u, 255u};
    hdmi_clear_back(&fb, 0x00121314u);
    hdmi_blit_y_life(&fb, 20u, 20u, 4u, 2u, life, 4u, 4u, 1u);
    assert(flip_mbox_calls == flips_before);
    assert(get_px(back, 20u, 20u) == 0x070B14u);
    assert(get_px(back, 21u, 20u) == 0x070B14u);
    assert(get_px(back, 22u, 20u) == 0x22D3EEu);
    assert(get_px(back, 23u, 20u) == 0x22D3EEu);
    assert(get_px(back, 22u, 21u) == 0x22D3EEu);
    assert(get_px(back, 24u, 20u) == 0x00121314u);

    /* Downscaling and clipping off right/bottom edges. */
    hdmi_blit_y_vpu8(&fb, TEST_W - 5u, TEST_H - 3u, 20u, 12u, ybuf, STRIDE, SW, SH, 4u, 8u);
    hdmi_blit_y_life(&fb, 100u, 100u, 4u, 3u, ybuf, STRIDE, SW, SH);
    /* Huge dst_w/dst_h clipping and zero/NULL guards. */
    hdmi_blit_y_life(&fb, TEST_W - 2u, TEST_H - 2u, UINT32_MAX, UINT32_MAX, life, 4u, 4u, 1u);
    hdmi_blit_y_vpu8(&fb, 0u, 0u, 0u, 10u, ybuf, STRIDE, SW, SH, 4u, 8u);
    hdmi_blit_y_vpu8(&fb, 0u, 0u, 10u, 0u, ybuf, STRIDE, SW, SH, 4u, 8u);
    hdmi_blit_y_vpu8(&fb, 0u, 0u, 10u, 10u, NULL, STRIDE, SW, SH, 4u, 8u);
    hdmi_blit_y_wireworld(&fb, TEST_W, 0u, 10u, 10u, ww, 8u, 8u, 4u);
    assert(flip_mbox_calls == flips_before);

    /* Legacy present functions DO flip and keep original full-screen colors. */
    hdmi_present_wireworld(&fb, ww, 8u, 8u, 4u);
    assert(flip_mbox_calls == flips_before + 1u);
    assert(fb.front == 1u);
    assert(get_px(front_page(&fb), 0u, 0u) == 0x000810u);
    assert(get_px(front_page(&fb), TEST_W - 1u, TEST_H - 1u) == 0x38BDF8u);

    hdmi_present_vpu8(&fb, ybuf, STRIDE, SW, SH);
    assert(flip_mbox_calls == flips_before + 2u);
    assert(fb.front == 0u);
    assert(get_px(front_page(&fb), 0u, 0u) == 0x38BDF8u);
    assert(get_px(front_page(&fb), 0u, TEST_H - 1u) == 0x070B14u);
    assert(get_px(front_page(&fb), TEST_W - 1u, TEST_H - 1u) == 0x10B981u);

    assert_padding_intact(&fb);
}

int main(void) {
    test_null_and_uninit();
    test_double_buffer_and_clear();
    test_canvas_primitives();
    test_font_and_text();
    test_region_blitters_and_present();
    puts("PASS: hdmi canvas primitives, 8x8 font/hex/uint, clipping, region blitters, double-buffering");
    return 0;
}
