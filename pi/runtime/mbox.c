#include "rpi.h"
#include "mbox.h"
#define MBOX_READ   0x2000b880u
#define MBOX_STATUS 0x2000b898u
#define MBOX_WRITE  0x2000b8a0u
#define TIMEOUT_US  3000000u
/* A timed-out property request cannot be cancelled. Keep internal message RAM
 * alive and refuse reuse until reboot, since VC may still write the response. */
static int mailbox_failed;

int mbox_property(volatile uint32_t *msg)
{
    uint32_t addr = (uint32_t)(uintptr_t)msg;
    uint32_t start = timer_get_usec();
    if (!msg || (addr & 15u) || mailbox_failed) return -1;
    dev_barrier();
    while (GET32(MBOX_STATUS) & 0x80000000u)
        if ((uint32_t)(timer_get_usec() - start) > TIMEOUT_US) goto fail;
    PUT32(MBOX_WRITE, addr | 8u);
    for (;;) {
        if (!(GET32(MBOX_STATUS) & 0x40000000u)) {
            uint32_t reply = GET32(MBOX_READ);
            if ((reply & 15u) == 8u && (reply & ~15u) == addr) break;
        }
        if ((uint32_t)(timer_get_usec() - start) > TIMEOUT_US) goto fail;
    }
    dev_barrier();
    return msg[1] == 0x80000000u ? 0 : -1;
fail:
    mailbox_failed=1;
    dev_barrier();
    return -1;
}

/* Single-tag messages, with response length checked as well as global status. */
static int property(uint32_t tag, uint32_t words, uint32_t a, uint32_t b,
                    uint32_t c, uint32_t *x, uint32_t *y, uint32_t response)
{
    static volatile uint32_t msg[12] __attribute__((aligned(16)));
    if (mailbox_failed) return -1;
    for (unsigned i=0; i<12; i++) msg[i]=0;
    msg[0] = (6 + words) * 4;
    msg[2] = tag; msg[3] = words * 4;
    msg[5] = a; msg[6] = b; msg[7] = c;
    if (mbox_property(msg) || !(msg[4] & 0x80000000u) ||
        (msg[4] & 0x7fffffffu) < response) return -1;
    if (x) *x = msg[5];
    if (y) *y = msg[6];
    return 0;
}
mbox_buf_t mbox_alloc(uint32_t size, uint32_t align, uint32_t flags)
{
    mbox_buf_t b = {0};
    if (!size || !align || (align & (align - 1))) return b;
    if (property(0x3000c, 3, size, align, flags, &b.handle, 0, 4) ||
        !b.handle) return (mbox_buf_t){0};
    if (property(0x3000d, 1, b.handle, 0, 0, &b.bus, 0, 4) || !b.bus) {
        property(0x3000f, 1, b.handle, 0, 0, 0, 0, 4);
        return (mbox_buf_t){0};
    }
    b.cpu = (volatile void *)(uintptr_t)(b.bus & 0x3fffffffu);
    b.size = size;
    return b;
}
int mbox_free(mbox_buf_t *b)
{
    uint32_t result;
    if (!b || !b->handle) return 0;
    if (b->bus) {
        if (property(0x3000e, 1, b->handle, 0, 0, &result, 0, 4) || result)
            return -1;
        b->bus = 0; b->cpu = 0;
    }
    if (property(0x3000f, 1, b->handle, 0, 0, &result, 0, 4) || result)
        return -1;
    *b = (mbox_buf_t){0};
    return 0;
}
int mbox_vchiq_init(uint32_t bus)
{
    uint32_t result;
    return property(0x48010, 1, bus, 0, 0, &result, 0, 4) || result ? -1 : 0;
}
int mbox_vc_mem(uint32_t *base, uint32_t *size)
{
    if (!base || !size) return -1;
    return property(0x10006, 2, 0, 0, 0, base, size, 8);
}
uint32_t mbox_clock_hz(uint32_t id, int max)
{
    uint32_t hz;
    return property(max ? 0x30004 : 0x30002, 2, id, 0, 0, 0, &hz, 8) ? 0 : hz;
}
