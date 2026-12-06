/* Compile the actual mailbox implementation against fake register access. */
#include <assert.h>
#include <stdio.h>
#include "../pi/runtime/mbox.c"
static uint32_t ticks, response, alias=0xc0000000u, last_tag, writes, barriers;
static uint32_t full_reads, unlocks, frees;
static int have_response, stuck, bad_response;
void dsb(void) { barriers++; }
void dev_barrier(void) { barriers++; }
uint32_t timer_get_usec(void) { ticks+=100; return ticks; }
uint32_t GET32(unsigned addr)
{
    if (addr==MBOX_STATUS) {
        if (stuck) return 0x80000000u;
        if (full_reads) { full_reads--; return 0x80000000u; }
        return have_response ? 0 : 0x40000000u;
    }
    assert(addr==MBOX_READ && have_response);
    have_response=0; return response;
}
void PUT32(unsigned addr,unsigned value)
{
    assert(addr==MBOX_WRITE && (value&15)==8 && barriers);
    /* Production is 32-bit. Reconstitute this executable's high address bits
     * solely to access its static property buffer in this 64-bit host model. */
    uintptr_t high=(uintptr_t)&mailbox_failed & ~(uintptr_t)UINT32_MAX;
    volatile uint32_t *msg=(volatile uint32_t *)(high|(value&~15u));
    assert(!(msg[0]&3) && msg[1]==0 && msg[4]==0);
    last_tag=msg[2]; writes++;
    msg[1]=bad_response ? 0x80000001u : 0x80000000u;
    msg[4]=0x80000000u|msg[3];
    switch (msg[2]) {
    case 0x3000c: assert(msg[5]==8192 && msg[6]==4096 && msg[7]==0xc); msg[5]=123; break;
    case 0x3000d: assert(msg[5]==123); msg[5]=alias|0x1c100000u; break;
    case 0x3000e: assert(msg[5]==123); msg[5]=0; unlocks++; break;
    case 0x3000f: assert(msg[5]==123); msg[5]=0; frees++; break;
    case 0x48010: assert(msg[3]==4 && msg[5]==0xc1c00000u); msg[5]=0; break;
    case 0x10006: msg[5]=0x1c000000u; msg[6]=0x4000000; break;
    case 0x30002: assert(msg[5]==4); msg[6]=250000000; break;
    case 0x30004: assert(msg[5]==4); msg[6]=400000000; break;
    default: break;
    }
    response=value; have_response=1;
}
int main(void)
{
    uint32_t base,size;
    full_reads=2;
    mbox_buf_t b=mbox_alloc(8192,4096,0xc);
    assert(b.handle==123 && b.bus==0xdc100000u && (uintptr_t)b.cpu==0x1c100000u && b.size==8192);
    assert(!mbox_free(&b) && !b.handle && !b.cpu && unlocks==1 && frees==1);
    assert(!mbox_free(&b));
    alias=0x40000000;
    b=mbox_alloc(8192,4096,0xc);
    assert(b.bus==0x5c100000u && (uintptr_t)b.cpu==0x1c100000u);
    assert(!mbox_free(&b));
    assert(!mbox_vchiq_init(0xc1c00000u) && last_tag==0x48010);
    assert(!mbox_vc_mem(&base,&size) && base==0x1c000000u && size==0x4000000);
    assert(mbox_clock_hz(4,0)==250000000 && mbox_clock_hz(4,1)==400000000);
    assert(!mbox_alloc(8192,3,0xc).handle);
    bad_response=1; assert(mbox_vc_mem(&base,&size)<0); bad_response=0;
    static volatile uint32_t general[8] __attribute__((aligned(16)))={32,0,0x12345678,4,0,42,0,0};
    assert(!mbox_property(general) && general[5]==42 && last_tag==0x12345678);
    assert(mbox_property(general+1)<0);
    uint32_t before=writes;
    stuck=1; assert(mbox_vchiq_init(0xc1c00000u)<0);
    stuck=0; assert(mbox_vchiq_init(0xc1c00000u)<0 && writes==before);
    puts("PASS: property tags/lengths, both GPU aliases, unlock/free, response errors, timeout storage");
    return 0;
}
