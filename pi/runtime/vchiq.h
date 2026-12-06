/* Wire ABI: docs/vc04_ref/{vchiq.h,vchiq_cfg.h,vchiq_core.h}. */
#ifndef VPU8_VCHIQ_H
#define VPU8_VCHIQ_H
#include <stdint.h>
#include <stddef.h>
#include "mbox.h"
#define VCHIQ_MAKE_FOURCC(a,b,c,d) \
    (((uint32_t)(a)<<24)|((uint32_t)(b)<<16)|((uint32_t)(c)<<8)|(d))
#define VCHIQ_BELL0 0x2000b840u
#define VCHIQ_BELL2 0x2000b848u
#define VCHIQ_SLOT_SIZE 4096u
#define VCHIQ_MAX_SLOTS 128
#define VCHIQ_MAX_SLOTS_PER_SIDE 64
#define VCHIQ_VERSION 8
#define VCHIQ_VERSION_MIN 3
#define MAX_FRAGMENTS 64
#define VCHIQ_SERVICES 8
#define VCHIQ_BULKS 4
#define VCHIQ_TIMEOUT_US 3000000u
#define VCHIQ_SUCCESS 0
#define VCHIQ_ERROR (-1)
#define VCHIQ_RETRY 1
#define VCHIQ_MAKE_MSG(t,s,d) (((uint32_t)(t)<<24)|((s)<<12)|(d))
enum vchiq_msg_type {
    VCHIQ_MSG_PADDING, VCHIQ_MSG_CONNECT, VCHIQ_MSG_OPEN, VCHIQ_MSG_OPENACK,
    VCHIQ_MSG_CLOSE, VCHIQ_MSG_DATA, VCHIQ_MSG_BULK_RX, VCHIQ_MSG_BULK_TX,
    VCHIQ_MSG_BULK_RX_DONE, VCHIQ_MSG_BULK_TX_DONE, VCHIQ_MSG_PAUSE,
    VCHIQ_MSG_RESUME, VCHIQ_MSG_REMOTE_USE, VCHIQ_MSG_REMOTE_RELEASE,
    VCHIQ_MSG_REMOTE_USE_ACTIVE
};
enum vchiq_connstate {
    VCHIQ_CONNSTATE_DISCONNECTED, VCHIQ_CONNSTATE_CONNECTING,
    VCHIQ_CONNSTATE_CONNECTED, VCHIQ_CONNSTATE_PAUSING,
    VCHIQ_CONNSTATE_PAUSE_SENT, VCHIQ_CONNSTATE_PAUSED,
    VCHIQ_CONNSTATE_RESUMING, VCHIQ_CONNSTATE_PAUSE_TIMEOUT,
    VCHIQ_CONNSTATE_RESUME_TIMEOUT
};
enum vchiq_srvstate {
    VCHIQ_SRVSTATE_FREE, VCHIQ_SRVSTATE_HIDDEN, VCHIQ_SRVSTATE_LISTENING,
    VCHIQ_SRVSTATE_OPENING, VCHIQ_SRVSTATE_OPEN, VCHIQ_SRVSTATE_OPENSYNC,
    VCHIQ_SRVSTATE_CLOSESENT, VCHIQ_SRVSTATE_CLOSERECVD,
    VCHIQ_SRVSTATE_CLOSEWAIT, VCHIQ_SRVSTATE_CLOSED
};
struct remote_event { int32_t armed, fired; uint32_t reserved; /* Linux __unused; name avoids libpi macro. */ };
struct vchiq_header { int32_t msgid; uint32_t size; char data[]; };
struct vchiq_slot_info { int16_t use_count, release_count; };
struct vchiq_shared_state {
    int32_t initialised, slot_first, slot_last, slot_sync;
    struct remote_event trigger;
    int32_t tx_pos;
    struct remote_event recycle;
    int32_t slot_queue_recycle;
    struct remote_event sync_trigger, sync_release;
    int32_t slot_queue[64];
    int32_t debug[11]; /* DEBUG_MAX with VCHIQ_ENABLE_DEBUG=1 */
};
struct vchiq_slot_zero {
    int32_t magic;
    int16_t version, version_min;
    int32_t slot_zero_size, slot_size, max_slots, max_slots_per_side;
    int32_t platform_data[2];
    struct vchiq_shared_state master, slave;
    struct vchiq_slot_info slots[128];
};
#define VCHIQ_SLOT_ZERO_SLOTS ((sizeof(struct vchiq_slot_zero)+4095)/4096)
#define TOTAL_SLOTS (VCHIQ_SLOT_ZERO_SLOTS + 2*32)
struct vchiq_open_payload {
    uint32_t fourcc, client_id;
    int16_t version, version_min; /* Low halfword is version, NOT version_min. */
};
struct vchiq_openack_payload { int16_t version; };
struct pagelist { uint32_t length; uint16_t type, offset; uint32_t addrs[1]; };
#define PAGELIST_WRITE 0
#define PAGELIST_READ 1
#define PAGELIST_READ_WITH_FRAGMENTS 2
struct vchiq_bulk_payload { uint32_t pagelist_bus, size; };
_Static_assert(sizeof(struct remote_event)==12, "remote_event ABI");
_Static_assert(sizeof(struct vchiq_header)==8, "header ABI");
_Static_assert(sizeof(struct vchiq_slot_info)==4, "slot_info ABI");
_Static_assert(sizeof(struct vchiq_shared_state)==372, "shared ABI");
_Static_assert(offsetof(struct vchiq_shared_state,tx_pos)==28, "tx_pos ABI");
_Static_assert(offsetof(struct vchiq_shared_state,slot_queue_recycle)==44, "recycle ABI");
_Static_assert(offsetof(struct vchiq_shared_state,slot_queue)==72, "queue ABI");
_Static_assert(offsetof(struct vchiq_slot_zero,master)==32, "master ABI");
_Static_assert(offsetof(struct vchiq_slot_zero,slave)==404, "slave ABI");
_Static_assert(offsetof(struct vchiq_slot_zero,slots)==776, "slots ABI");
_Static_assert(sizeof(struct vchiq_slot_zero)==1288, "slot_zero ABI");
_Static_assert(sizeof(struct vchiq_open_payload)==12, "OPEN ABI");
_Static_assert(offsetof(struct vchiq_open_payload,version)==8, "OPEN version ABI");
_Static_assert(sizeof(struct vchiq_openack_payload)==2, "OPENACK ABI");
_Static_assert(sizeof(struct pagelist)==12 && offsetof(struct pagelist,addrs)==8, "pagelist ABI");
_Static_assert(sizeof(struct vchiq_bulk_payload)==8, "bulk ABI");

typedef struct vchiq_state vchiq_state_t;
typedef struct vchiq_service vchiq_service_t;
/* DATA callback copies/consumes the message before returning. RETRY leaves it
 * queued. Do not call poll or synchronous operations from callbacks. */
typedef int (*vchiq_data_fn)(void *, const void *, uint32_t);
typedef void (*vchiq_bulk_fn)(void *, int32_t);
typedef struct {
    void *buf;
    uint32_t size, descriptor;
    vchiq_bulk_fn callback;
    void *userdata;
} vchiq_bulk_t;
typedef struct {
    uint32_t insert, remove;
    vchiq_bulk_t entry[VCHIQ_BULKS];
} vchiq_bulk_queue_t;
struct vchiq_service {
    vchiq_state_t *state;
    uint32_t localport, remoteport, fourcc;
    int srvstate;
    uint16_t peer_version;
    vchiq_data_fn callback;
    void *userdata;
    vchiq_bulk_queue_t bulk[2]; /* 0 = TX, 1 = RX */
};
struct vchiq_state {
    mbox_buf_t memory, pagelists;
    volatile struct vchiq_slot_zero *zero;
    volatile struct vchiq_shared_state *local, *remote;
    vchiq_service_t service[VCHIQ_SERVICES];
    /* These counters are ARM-private, as in Linux: slot_zero.slots is reserved. */
    struct vchiq_slot_info slot_info[VCHIQ_MAX_SLOTS];
    uint32_t tx_pos, rx_pos, tx_available, tx_recycle, rx_slot;
    uint32_t remote_uses, remote_active, bells, remote_event_flags;
    int conn_state, rx_live, polling, error;
};
int vchiq_init(vchiq_state_t *s);
int vchiq_poll(vchiq_state_t *s);
int vchiq_connect(vchiq_state_t *s);
int vchiq_open_service(vchiq_state_t *s, uint32_t fourcc, uint16_t version,
                       uint16_t version_min, uint32_t client_id,
                       vchiq_data_fn callback, void *userdata, vchiq_service_t **out);
int vchiq_close_service(vchiq_service_t *service);
/* Queue operations never wait: RETRY means caller must poll and retry. */
int vchiq_queue_message(vchiq_service_t *service, const void *data, uint32_t size);
/* Physically contiguous RAM, data cache off. bus=0 derives the 0xc0000000
 * alias from buf; pass mbox_buf.bus + offset to preserve a mailbox alias.
 * Buffers remain owned by VC until callback, including after a timeout. */
/* Preflight before submitting a control message that promises a bulk. */
int vchiq_bulk_buffer_valid(const void *buf, uint32_t bus, uint32_t size);
int vchiq_bulk_transmit(vchiq_service_t *, void *buf, uint32_t bus, uint32_t size,
                        vchiq_bulk_fn, void *);
int vchiq_bulk_receive(vchiq_service_t *, void *buf, uint32_t bus, uint32_t size,
                       vchiq_bulk_fn, void *);
#endif
