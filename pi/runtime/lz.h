#ifndef VPU8_LZ_H
#define VPU8_LZ_H

#include <stdint.h>

/* Compact LZSS decompressor matching Python vpu8.runtime.pi._lz_encode.
 * Format: literal byte != 0xA5; (0xA5, 0) -> literal 0xA5;
 * (0xA5, c>0, dist_lo, dist_hi) -> copy (c + 3) bytes from dst[di - dist].
 * Returns actual number of bytes written (dst_len on valid input, < dst_len or 0 on error). */
static inline uint32_t vpu8_lz_decode(const uint8_t *src, uint32_t src_len,
                                      uint8_t *dst, uint32_t dst_len) {
    uint32_t si = 0u, di = 0u;
    while (si < src_len && di < dst_len) {
        uint8_t b = src[si++];
        if (b == 0xA5u) {
            if (si >= src_len) return 0u;
            uint8_t c = src[si++];
            if (c == 0u) {
                dst[di++] = 0xA5u;
            } else {
                if (si + 1u >= src_len) return 0u;
                uint32_t len = (uint32_t)c + 3u;
                uint32_t dist = (uint32_t)src[si] | ((uint32_t)src[si + 1u] << 8);
                si += 2u;
                if (dist == 0u || dist > di) return 0u;
                for (uint32_t k = 0u; k < len && di < dst_len; k++) {
                    dst[di] = dst[di - dist];
                    di++;
                }
            }
        } else {
            dst[di++] = b;
        }
    }
    return di;
}

#endif
