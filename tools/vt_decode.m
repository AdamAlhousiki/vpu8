/*
 * vt_decode.m - Native Apple Silicon Hardware H.264 Decoder (VideoToolbox)
 *
 * Compiles with:
 *   clang -O2 -Wall -Wextra -Werror -fobjc-arc tools/vt_decode.m \
 *     -framework VideoToolbox -framework CoreMedia -framework CoreVideo \
 *     -framework Foundation -o tools/vt_decode
 *
 * CLI:
 *   vt_decode --in <stream.h264> [--out-y <final_y.bin>] [--hashes <hashes.txt>]
 *             [--require-hw 0|1] [--max-frames N]
 */

#import <Foundation/Foundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const uint8_t *data;
    size_t len;
} nal_slice_t;

typedef struct {
    pthread_mutex_t mu;
    uint32_t frames_out;
    uint32_t width;
    uint32_t height;
    uint32_t decode_errors;
    uint8_t *final_y;
    size_t final_y_cap;
    int64_t final_pts_val;
    int has_final_pts;
    int save_final_y;
    FILE *hash_fp;
} decode_ctx_t;

static uint64_t fnv1a_64_y_plane(const uint8_t *base, size_t stride, uint32_t w, uint32_t h) {
    uint64_t hval = 0xcbf29ce484222325ULL;
    for (uint32_t r = 0; r < h; r++) {
        const uint8_t *row = base + (size_t)r * stride;
        for (uint32_t c = 0; c < w; c++) {
            hval ^= (uint64_t)row[c];
            hval *= 0x100000001b3ULL;
        }
    }
    return hval;
}

static void vt_output_callback(void *decompressionOutputRefCon,
                               void *sourceFrameRefCon,
                               OSStatus status,
                               VTDecodeInfoFlags infoFlags,
                               CVImageBufferRef imageBuffer,
                               CMTime presentationTimeStamp,
                               CMTime presentationDuration) {
    (void)sourceFrameRefCon;
    (void)infoFlags;
    (void)presentationDuration;

    decode_ctx_t *ctx = (decode_ctx_t *)decompressionOutputRefCon;
    pthread_mutex_lock(&ctx->mu);

    if (status != noErr || imageBuffer == NULL) {
        if (ctx->decode_errors < 8u) {
            fprintf(stderr, "vt_decode: frame callback error status=%d (imageBuffer=%p)\n",
                    (int)status, (void *)imageBuffer);
        }
        ctx->decode_errors++;
        pthread_mutex_unlock(&ctx->mu);
        return;
    }

    CVPixelBufferRef pb = (CVPixelBufferRef)imageBuffer;
    CVReturn lock_rc = CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    if (lock_rc != kCVReturnSuccess) {
        if (ctx->decode_errors < 8u) {
            fprintf(stderr, "vt_decode: CVPixelBufferLockBaseAddress failed: %d\n", (int)lock_rc);
        }
        ctx->decode_errors++;
        pthread_mutex_unlock(&ctx->mu);
        return;
    }

    const uint8_t *y_base = NULL;
    size_t y_stride = 0;
    uint32_t w = 0;
    uint32_t h = 0;

    if (CVPixelBufferIsPlanar(pb)) {
        y_base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
        y_stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
        w = (uint32_t)CVPixelBufferGetWidthOfPlane(pb, 0);
        h = (uint32_t)CVPixelBufferGetHeightOfPlane(pb, 0);
    } else {
        y_base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
        y_stride = CVPixelBufferGetBytesPerRow(pb);
        w = (uint32_t)CVPixelBufferGetWidth(pb);
        h = (uint32_t)CVPixelBufferGetHeight(pb);
    }

    if (y_base != NULL && w > 0u && h > 0u) {
        uint32_t out_idx = ctx->frames_out;
        ctx->frames_out++;
        ctx->width = w;
        ctx->height = h;

        if (ctx->hash_fp != NULL) {
            uint64_t digest = fnv1a_64_y_plane(y_base, y_stride, w, h);
            fprintf(ctx->hash_fp, "%u %016llx\n", out_idx, (unsigned long long)digest);
        }

        if (ctx->save_final_y) {
            int64_t pts_val = CMTIME_IS_VALID(presentationTimeStamp)
                                  ? CMTimeConvertScale(presentationTimeStamp, 30,
                                                       kCMTimeRoundingMethod_RoundHalfAwayFromZero)
                                        .value
                                  : (int64_t)out_idx;
            if (!ctx->has_final_pts || pts_val >= ctx->final_pts_val) {
                size_t need = (size_t)w * (size_t)h;
                if (need > ctx->final_y_cap) {
                    uint8_t *grown = (uint8_t *)realloc(ctx->final_y, need);
                    if (grown != NULL) {
                        ctx->final_y = grown;
                        ctx->final_y_cap = need;
                    }
                }
                if (ctx->final_y != NULL && ctx->final_y_cap >= need) {
                    for (uint32_t r = 0; r < h; r++) {
                        memcpy(ctx->final_y + (size_t)r * w, y_base + (size_t)r * y_stride, w);
                    }
                    ctx->final_pts_val = pts_val;
                    ctx->has_final_pts = 1;
                }
            }
        }
    } else {
        if (ctx->decode_errors < 8u) {
            fprintf(stderr, "vt_decode: empty pixel buffer plane (w=%u h=%u)\n", w, h);
        }
        ctx->decode_errors++;
    }

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    pthread_mutex_unlock(&ctx->mu);
}

static int parse_annex_b(const uint8_t *buf, size_t len, nal_slice_t **out_nals, size_t *out_count) {
    size_t cap = 1024;
    size_t count = 0;
    nal_slice_t *nals = (nal_slice_t *)malloc(cap * sizeof(nal_slice_t));
    if (!nals) return -1;

    size_t i = 0;
    size_t cur_start = 0;
    int have_start = 0;

    while (i + 2 < len) {
        if (buf[i] == 0x00u && buf[i + 1] == 0x00u) {
            size_t sc_len = 0;
            if (i + 3 < len && buf[i + 2] == 0x00u && buf[i + 3] == 0x01u) {
                sc_len = 4;
            } else if (buf[i + 2] == 0x01u) {
                sc_len = 3;
            }
            if (sc_len > 0) {
                if (have_start && i > cur_start) {
                    if (count == cap) {
                        cap *= 2;
                        nal_slice_t *grown = (nal_slice_t *)realloc(nals, cap * sizeof(nal_slice_t));
                        if (!grown) {
                            free(nals);
                            return -1;
                        }
                        nals = grown;
                    }
                    nals[count].data = buf + cur_start;
                    nals[count].len = i - cur_start;
                    count++;
                }
                i += sc_len;
                cur_start = i;
                have_start = 1;
                continue;
            }
        }
        i++;
    }

    if (have_start && len > cur_start) {
        if (count == cap) {
            cap *= 2;
            nal_slice_t *grown = (nal_slice_t *)realloc(nals, cap * sizeof(nal_slice_t));
            if (!grown) {
                free(nals);
                return -1;
            }
            nals = grown;
        }
        nals[count].data = buf + cur_start;
        nals[count].len = len - cur_start;
        count++;
    }

    *out_nals = nals;
    *out_count = count;
    return 0;
}

static OSStatus create_vt_session(CMVideoFormatDescriptionRef fmt,
                                  int require_hw,
                                  decode_ctx_t *ctx,
                                  VTDecompressionSessionRef *out_session,
                                  int *out_hw_accel) {
    /* Prefer native video-range planar/biplanar YUV so CoreVideo does NOT
     * rescale raw decoded luma values (0/127) when SPS VUI omits full-range. */
    static const OSType pix_fmts[3] = {
        kCVPixelFormatType_420YpCbCr8Planar,
        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        kCVPixelFormatType_420YpCbCr8PlanarFullRange,
    };

    CFMutableDictionaryRef dec_spec = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (!dec_spec) return kVTAllocationFailedErr;

    CFDictionarySetValue(dec_spec,
                         kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder,
                         kCFBooleanTrue);
    if (require_hw) {
        CFDictionarySetValue(dec_spec,
                             kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
                             kCFBooleanTrue);
    }

    VTDecompressionOutputCallbackRecord cb_rec;
    cb_rec.decompressionOutputCallback = vt_output_callback;
    cb_rec.decompressionOutputRefCon = ctx;

    OSStatus st = -1;
    VTDecompressionSessionRef session = NULL;

    for (int attempt = 0; attempt < 3; attempt++) {
        SInt32 pf = (SInt32)pix_fmts[attempt];
        CFNumberRef pf_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pf);
        CFMutableDictionaryRef dst_attrs = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFDictionarySetValue(dst_attrs, kCVPixelBufferPixelFormatTypeKey, pf_num);

        st = VTDecompressionSessionCreate(kCFAllocatorDefault,
                                          fmt,
                                          dec_spec,
                                          dst_attrs,
                                          &cb_rec,
                                          &session);
        CFRelease(dst_attrs);
        CFRelease(pf_num);
        if (st == noErr && session != NULL) {
            break;
        }
        session = NULL;
    }

    CFRelease(dec_spec);
    if (st != noErr || session == NULL) {
        return st;
    }

    int hw = 0;
    CFTypeRef hw_val = NULL;
    if (VTSessionCopyProperty(session,
                              kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
                              kCFAllocatorDefault,
                              &hw_val) == noErr &&
        hw_val != NULL) {
        if (CFGetTypeID(hw_val) == CFBooleanGetTypeID() && CFBooleanGetValue((CFBooleanRef)hw_val)) {
            hw = 1;
        }
        CFRelease(hw_val);
    }

    *out_session = session;
    *out_hw_accel = hw;
    return noErr;
}

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --in <stream.h264> [--out-y <final_y.bin>] [--hashes <hashes.txt>] "
            "[--require-hw 0|1] [--max-frames N]\n",
            argv0);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const char *in_path = NULL;
        const char *out_y_path = NULL;
        const char *hashes_path = NULL;
        int require_hw = 1;
        uint32_t max_frames = 0u;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
                in_path = argv[++i];
            } else if (strcmp(argv[i], "--out-y") == 0 && i + 1 < argc) {
                out_y_path = argv[++i];
            } else if (strcmp(argv[i], "--hashes") == 0 && i + 1 < argc) {
                hashes_path = argv[++i];
            } else if (strcmp(argv[i], "--require-hw") == 0 && i + 1 < argc) {
                require_hw = atoi(argv[++i]) != 0 ? 1 : 0;
            } else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) {
                long v = strtol(argv[++i], NULL, 10);
                if (v < 0) {
                    fprintf(stderr, "vt_decode: invalid --max-frames %ld\n", v);
                    return 2;
                }
                max_frames = (uint32_t)v;
            } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
                print_usage(argv[0]);
                return 0;
            } else {
                fprintf(stderr, "vt_decode: unknown argument: %s\n", argv[i]);
                print_usage(argv[0]);
                return 2;
            }
        }

        if (!in_path) {
            print_usage(argv[0]);
            return 2;
        }

        NSError *read_err = nil;
        NSString *ns_path = [NSString stringWithUTF8String:in_path];
        NSData *file_data = [NSData dataWithContentsOfFile:ns_path
                                                   options:NSDataReadingMappedIfSafe
                                                     error:&read_err];
        if (!file_data || file_data.length == 0) {
            fprintf(stderr, "vt_decode: failed to read %s: %s\n",
                    in_path,
                    read_err ? [[read_err localizedDescription] UTF8String] : "empty file");
            return 1;
        }

        nal_slice_t *nals = NULL;
        size_t nal_count = 0;
        if (parse_annex_b((const uint8_t *)file_data.bytes, file_data.length, &nals, &nal_count) != 0) {
            fprintf(stderr, "vt_decode: out of memory parsing Annex-B stream\n");
            return 1;
        }

        decode_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        pthread_mutex_init(&ctx.mu, NULL);
        ctx.save_final_y = (out_y_path != NULL) ? 1 : 0;

        if (hashes_path != NULL) {
            ctx.hash_fp = fopen(hashes_path, "w");
            if (!ctx.hash_fp) {
                fprintf(stderr, "vt_decode: failed to open --hashes %s: %s\n",
                        hashes_path, strerror(errno));
                free(nals);
                pthread_mutex_destroy(&ctx.mu);
                return 1;
            }
        }

        const uint8_t *sps_data = NULL;
        size_t sps_len = 0;
        const uint8_t *pps_data = NULL;
        size_t pps_len = 0;

        CMVideoFormatDescriptionRef fmt = NULL;
        VTDecompressionSessionRef session = NULL;
        int hw_accel = 0;
        int printed_hw = 0;
        int exit_code = 0;

        uint32_t frames_fed = 0u;
        uint8_t *avcc_scratch = NULL;
        size_t avcc_scratch_cap = 0;

        double t_start_ms = monotonic_ms();

        for (size_t idx = 0; idx < nal_count; idx++) {
            const uint8_t *nd = nals[idx].data;
            size_t nl = nals[idx].len;
            if (nl == 0) continue;

            uint8_t nal_type = nd[0] & 0x1Fu;
            if (nal_type == 7u) {
                int changed = (!sps_data || sps_len != nl || memcmp(sps_data, nd, nl) != 0);
                sps_data = nd;
                sps_len = nl;
                if (changed && session != NULL) {
                    VTDecompressionSessionWaitForAsynchronousFrames(session);
                    VTDecompressionSessionInvalidate(session);
                    CFRelease(session);
                    session = NULL;
                    if (fmt) {
                        CFRelease(fmt);
                        fmt = NULL;
                    }
                }
                continue;
            }
            if (nal_type == 8u) {
                int changed = (!pps_data || pps_len != nl || memcmp(pps_data, nd, nl) != 0);
                pps_data = nd;
                pps_len = nl;
                if (changed && session != NULL) {
                    VTDecompressionSessionWaitForAsynchronousFrames(session);
                    VTDecompressionSessionInvalidate(session);
                    CFRelease(session);
                    session = NULL;
                    if (fmt) {
                        CFRelease(fmt);
                        fmt = NULL;
                    }
                }
                continue;
            }
            if (nal_type != 1u && nal_type != 5u) {
                continue;
            }

            if (max_frames > 0u && frames_fed >= max_frames) {
                break;
            }

            if (session == NULL) {
                if (!sps_data || !pps_data) {
                    fprintf(stderr, "vt_decode: VCL NAL encountered before SPS/PPS\n");
                    exit_code = 1;
                    break;
                }
                const uint8_t *param_ptrs[2] = { sps_data, pps_data };
                const size_t param_sizes[2] = { sps_len, pps_len };
                OSStatus fmt_st = CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    kCFAllocatorDefault, 2, param_ptrs, param_sizes, 4, &fmt);
                if (fmt_st != noErr || fmt == NULL) {
                    fprintf(stderr,
                            "vt_decode: CMVideoFormatDescriptionCreateFromH264ParameterSets failed: %d\n",
                            (int)fmt_st);
                    exit_code = 1;
                    break;
                }
                OSStatus ses_st = create_vt_session(fmt, require_hw, &ctx, &session, &hw_accel);
                if (ses_st != noErr || session == NULL) {
                    fprintf(stderr,
                            "vt_decode: VTDecompressionSessionCreate failed (require_hw=%d): %d\n",
                            require_hw, (int)ses_st);
                    exit_code = 1;
                    break;
                }
                if (!printed_hw) {
                    printf("VT_HW_ACCEL=%d\n", hw_accel);
                    fflush(stdout);
                    printed_hw = 1;
                }
                if (require_hw && !hw_accel) {
                    fprintf(stderr, "vt_decode: --require-hw 1 specified but VT_HW_ACCEL=0\n");
                    exit_code = 1;
                    break;
                }
                t_start_ms = monotonic_ms();
            }

            size_t avcc_len = 4u + nl;
            if (avcc_len > avcc_scratch_cap) {
                size_t new_cap = avcc_len < 65536u ? 65536u : avcc_len;
                uint8_t *grown = (uint8_t *)realloc(avcc_scratch, new_cap);
                if (!grown) {
                    fprintf(stderr, "vt_decode: out of memory allocating AVCC buffer (%zu B)\n", avcc_len);
                    exit_code = 1;
                    break;
                }
                avcc_scratch = grown;
                avcc_scratch_cap = new_cap;
            }
            avcc_scratch[0] = (uint8_t)((nl >> 24) & 0xFFu);
            avcc_scratch[1] = (uint8_t)((nl >> 16) & 0xFFu);
            avcc_scratch[2] = (uint8_t)((nl >> 8) & 0xFFu);
            avcc_scratch[3] = (uint8_t)(nl & 0xFFu);
            memcpy(avcc_scratch + 4u, nd, nl);

            CMBlockBufferRef block_buf = NULL;
            OSStatus bb_st = CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault,
                NULL,
                avcc_len,
                kCFAllocatorDefault,
                NULL,
                0,
                avcc_len,
                0,
                &block_buf);
            if (bb_st != kCMBlockBufferNoErr || !block_buf) {
                fprintf(stderr, "vt_decode: CMBlockBufferCreateWithMemoryBlock failed: %d\n", (int)bb_st);
                exit_code = 1;
                break;
            }
            bb_st = CMBlockBufferReplaceDataBytes(avcc_scratch, block_buf, 0, avcc_len);
            if (bb_st != kCMBlockBufferNoErr) {
                CFRelease(block_buf);
                fprintf(stderr, "vt_decode: CMBlockBufferReplaceDataBytes failed: %d\n", (int)bb_st);
                exit_code = 1;
                break;
            }

            CMSampleTimingInfo timing;
            timing.duration = CMTimeMake(1, 30);
            timing.presentationTimeStamp = CMTimeMake((int64_t)frames_fed, 30);
            timing.decodeTimeStamp = kCMTimeInvalid;

            size_t sample_size = avcc_len;
            CMSampleBufferRef sample_buf = NULL;
            OSStatus sb_st = CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                block_buf,
                fmt,
                1,
                1,
                &timing,
                1,
                &sample_size,
                &sample_buf);
            CFRelease(block_buf);
            if (sb_st != noErr || !sample_buf) {
                fprintf(stderr, "vt_decode: CMSampleBufferCreateReady failed: %d\n", (int)sb_st);
                exit_code = 1;
                break;
            }

            VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
            VTDecodeInfoFlags info_out = 0;
            OSStatus dec_st = VTDecompressionSessionDecodeFrame(
                session, sample_buf, flags, NULL, &info_out);
            CFRelease(sample_buf);
            if (dec_st != noErr) {
                fprintf(stderr, "vt_decode: VTDecompressionSessionDecodeFrame failed at frame %u: %d\n",
                        frames_fed, (int)dec_st);
                exit_code = 1;
                break;
            }
            frames_fed++;
        }

        if (session != NULL) {
            OSStatus wait_st = VTDecompressionSessionWaitForAsynchronousFrames(session);
            if (wait_st != noErr) {
                fprintf(stderr, "vt_decode: WaitForAsynchronousFrames failed: %d\n", (int)wait_st);
                exit_code = 1;
            }
        }

        double elapsed_ms = monotonic_ms() - t_start_ms;
        if (elapsed_ms < 0.001) elapsed_ms = 0.001;

        if (session != NULL) {
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
        }
        if (fmt != NULL) {
            CFRelease(fmt);
        }
        free(avcc_scratch);
        free(nals);

        if (ctx.hash_fp != NULL) {
            fclose(ctx.hash_fp);
            ctx.hash_fp = NULL;
        }

        if (exit_code == 0 && (ctx.decode_errors > 0u || ctx.frames_out == 0u)) {
            fprintf(stderr, "vt_decode: decode finished with errors=%u frames_out=%u\n",
                    ctx.decode_errors, ctx.frames_out);
            exit_code = 1;
        }

        if (exit_code == 0 && out_y_path != NULL) {
            if (!ctx.final_y || ctx.width == 0u || ctx.height == 0u) {
                fprintf(stderr, "vt_decode: no final Y plane captured\n");
                exit_code = 1;
            } else {
                FILE *fp = fopen(out_y_path, "wb");
                if (!fp) {
                    fprintf(stderr, "vt_decode: failed to open --out-y %s: %s\n",
                            out_y_path, strerror(errno));
                    exit_code = 1;
                } else {
                    size_t nbytes = (size_t)ctx.width * (size_t)ctx.height;
                    if (fwrite(ctx.final_y, 1, nbytes, fp) != nbytes) {
                        fprintf(stderr, "vt_decode: failed writing %zu bytes to %s\n",
                                nbytes, out_y_path);
                        exit_code = 1;
                    }
                    fclose(fp);
                }
            }
        }

        double fps = (double)ctx.frames_out / (elapsed_ms / 1000.0);
        if (exit_code == 0) {
            printf("VT_DONE: frames=%u hw_accel=%d width=%u height=%u elapsed_ms=%.1f fps=%.1f\n",
                   ctx.frames_out, hw_accel, ctx.width, ctx.height, elapsed_ms, fps);
        }

        free(ctx.final_y);
        pthread_mutex_destroy(&ctx.mu);
        return exit_code;
    }
}
