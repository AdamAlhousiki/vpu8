#ifndef VPU8_MBOX_H
#define VPU8_MBOX_H
#include <stdint.h>
typedef struct {
    uint32_t handle, bus;
    volatile void *cpu;
    uint32_t size;
} mbox_buf_t;
/* CPU mappings require identity-mapped RAM with the data cache disabled.
 * Property messages must be 16-byte aligned and remain live until return.
 * On timeout their storage must remain live until reboot (no cancellation). */
int mbox_property(volatile uint32_t *msg);
mbox_buf_t mbox_alloc(uint32_t size, uint32_t align, uint32_t flags);
int mbox_free(mbox_buf_t *b);
int mbox_vchiq_init(uint32_t slot_zero_bus);
int mbox_vc_mem(uint32_t *base, uint32_t *size);
uint32_t mbox_clock_hz(uint32_t clock_id, int max);
#endif
