#include "rpi.h"
#include "vchiq.h"

static void signal_event(volatile struct remote_event *event)
{
    dsb();
    event->fired = 1;
    dsb();
    if (event->armed) PUT32(VCHIQ_BELL2, 0);
    dev_barrier();
}
static volatile struct vchiq_header *slot_header(vchiq_state_t *s,
                                               uint32_t slot, uint32_t offset)
{
    return (volatile struct vchiq_header *)((volatile uint8_t *)s->memory.cpu +
                                           slot * 4096 + offset);
}
/* Read peer recycling on every attempt, independently of doorbell delivery.
 * The peer writes local.slot_queue before publishing slot_queue_recycle. */
static int recycle_tx(vchiq_state_t *s)
{
    uint32_t end;
    dev_barrier();
    end = (uint32_t)s->local->slot_queue_recycle;
    dsb();
    if (end - s->tx_recycle > 31) return s->error = -2;
    while (s->tx_recycle != end) {
        uint32_t slot = s->local->slot_queue[s->tx_recycle & 63];
        if (slot < (uint32_t)s->local->slot_first ||
            slot > (uint32_t)s->local->slot_last) return s->error = -3;
        s->tx_recycle++;
        s->tx_available++;
    }
    return 0;
}
static int send_message(vchiq_state_t *s, uint32_t type, uint32_t src,
                        uint32_t dst, const void *data, uint32_t size)
{
    uint32_t stride, offset, slot;
    volatile struct vchiq_header *h;
    if (s->error || size > 4088 || (size && !data)) return VCHIQ_ERROR;
    if (recycle_tx(s)) return VCHIQ_ERROR;
    stride = (size + 15) & ~7u;
    offset = s->tx_pos & 4095;
    if (offset && stride > 4096 - offset) {
        slot = s->local->slot_queue[(s->tx_pos >> 12) & 63];
        h = slot_header(s, slot, offset);
        h->size = 4096 - offset - 8;
        h->msgid = VCHIQ_MAKE_MSG(VCHIQ_MSG_PADDING,0,0);
        s->tx_pos += 4096 - offset;
        dsb(); s->local->tx_pos = s->tx_pos;
        signal_event(&s->remote->trigger);
        offset = 0;
    }
    if (!offset && (s->tx_pos >> 12) == (s->tx_available & 0xfffffu)) return VCHIQ_RETRY;
    slot = s->local->slot_queue[(s->tx_pos >> 12) & 63];
    if (slot < (uint32_t)s->local->slot_first ||
        slot > (uint32_t)s->local->slot_last) return s->error = -4;
    h = slot_header(s, slot, offset);
    if (size) memcpy((void *)h->data, data, size);
    h->size = size;
    dsb();
    h->msgid = VCHIQ_MAKE_MSG(type, src, dst);
    s->tx_pos += stride;
    dsb(); s->local->tx_pos = s->tx_pos;
    signal_event(&s->remote->trigger);
    return 0;
}
int vchiq_init(vchiq_state_t *s)
{
    const uint32_t slot_bytes = TOTAL_SLOTS * 4096;
    volatile struct vchiq_slot_zero *z;
    uint32_t i;
    if (!s) return -1;
    memset(s, 0, sizeof(*s));
    s->memory = mbox_alloc(slot_bytes + MAX_FRAGMENTS * 64, 4096, 0xc);
    if (!s->memory.handle) return -1;
    s->pagelists = mbox_alloc(4096, 4096, 0xc);
    if (!s->pagelists.handle) { mbox_free(&s->memory); return -1; }
    memset((void *)s->memory.cpu, 0, s->memory.size);
    memset((void *)s->pagelists.cpu, 0, 4096);
    z = s->zero = s->memory.cpu;
    z->magic = VCHIQ_MAKE_FOURCC('V','C','H','I');
    z->version = VCHIQ_VERSION; z->version_min = VCHIQ_VERSION_MIN;
    z->slot_zero_size = sizeof(*z); z->slot_size = 4096;
    z->max_slots = 128; z->max_slots_per_side = 64;
    z->platform_data[0] = s->memory.bus + slot_bytes;
    z->platform_data[1] = MAX_FRAGMENTS;
    z->master.slot_sync = VCHIQ_SLOT_ZERO_SLOTS;
    z->master.slot_first = VCHIQ_SLOT_ZERO_SLOTS + 1;
    z->master.slot_last = VCHIQ_SLOT_ZERO_SLOTS + 31;
    z->slave.slot_sync = VCHIQ_SLOT_ZERO_SLOTS + 32;
    z->slave.slot_first = VCHIQ_SLOT_ZERO_SLOTS + 33;
    z->slave.slot_last = VCHIQ_SLOT_ZERO_SLOTS + 63;
    s->local = &z->slave; s->remote = &z->master;
    for (i = 0; i < 31; i++) s->local->slot_queue[i] = s->local->slot_first + i;
    s->tx_available = s->tx_recycle = 31;
    s->local->slot_queue_recycle = 31;
    s->local->sync_release.fired = 1;
    s->local->debug[0] = 11;
    slot_header(s, s->local->slot_sync, 0)->msgid = 0;
    dsb(); s->local->initialised = 1; dsb();
    /* Keep allocations alive even on mailbox failure: firmware may have seen
     * the address. Reboot is the only supported whole-transport teardown. */
    return mbox_vchiq_init(s->memory.bus);
}
static void release_slot(vchiq_state_t *s, uint32_t slot)
{
    struct vchiq_slot_info *info = &s->slot_info[slot];
    info->release_count++;
    if (info->use_count == info->release_count) {
        uint32_t recycle = s->remote->slot_queue_recycle;
        s->remote->slot_queue[recycle & 63] = slot;
        dsb();
        s->remote->slot_queue_recycle = recycle + 1;
        signal_event(&s->remote->recycle);
    }
}
static void complete_bulk(vchiq_state_t *s, vchiq_service_t *svc,
                           unsigned dir, int32_t actual)
{
    vchiq_bulk_queue_t *q = &svc->bulk[dir];
    vchiq_bulk_t b;
    volatile struct pagelist *p;
    if (q->insert == q->remove) { s->error = -5; return; }
    b = q->entry[q->remove & 3];
    if (actual < -1 || actual > (int32_t)b.size) { s->error = -6; return; }
    p = (volatile struct pagelist *)((volatile uint8_t *)s->pagelists.cpu +
                                     b.descriptor * 16);
    dsb();
    if (actual > 0 && p->type >= PAGELIST_READ_WITH_FRAGMENTS) {
        uint8_t *fragments = (uint8_t *)s->memory.cpu + TOTAL_SLOTS * 4096 +
                             b.descriptor * 64;
        uint32_t head = (32 - p->offset) & 31;
        uint32_t tail = (p->offset + actual) & 31;
        if (head > (uint32_t)actual) head = actual;
        if (head) memcpy(b.buf, fragments, head);
        if (head < (uint32_t)actual && tail)
            memcpy((uint8_t *)b.buf + actual - tail, fragments + 32, tail);
    }
    q->remove++;
    if (b.callback) b.callback(b.userdata, actual);
}
static int parse_message(vchiq_state_t *s, volatile struct vchiq_header *h,
                          uint32_t slot, int sync)
{
    uint32_t id = h->msgid, type = id >> 24;
    uint32_t src = (id >> 12) & 4095, dst = id & 4095;
    vchiq_service_t *svc = dst && dst <= VCHIQ_SERVICES ? &s->service[dst-1] : 0;
    uint32_t size = h->size;
    switch (type) {
    case VCHIQ_MSG_CONNECT:
        if (s->zero->version < VCHIQ_VERSION_MIN ||
            s->zero->version_min > VCHIQ_VERSION) return s->error = -7;
        s->conn_state = VCHIQ_CONNSTATE_CONNECTED;
        break;
    case VCHIQ_MSG_OPEN: /* No listening services on this minimal ARM slave. */
        return send_message(s, VCHIQ_MSG_CLOSE, 0, src, 0, 0);
    case VCHIQ_MSG_OPENACK:
        if (!svc || svc->srvstate != VCHIQ_SRVSTATE_OPENING) return s->error = -8;
        svc->remoteport = src;
        if (size >= 2) memcpy(&svc->peer_version, (const void *)h->data, 2);
        svc->srvstate = VCHIQ_SRVSTATE_OPEN;
        break;
    case VCHIQ_MSG_CLOSE:
        if (svc && svc->srvstate == VCHIQ_SRVSTATE_OPENING) {
            /* A rejected OPEN is completed locally, without a CLOSE echo. */
            svc->srvstate = VCHIQ_SRVSTATE_CLOSEWAIT;
            break;
        }
        if (svc && svc->srvstate != VCHIQ_SRVSTATE_FREE &&
            svc->srvstate != VCHIQ_SRVSTATE_CLOSED) {
            /* Established services must match the peer port. */
            if (svc->srvstate != VCHIQ_SRVSTATE_OPENING && src != svc->remoteport)
                return s->error = -9;
            if (svc->srvstate != VCHIQ_SRVSTATE_CLOSESENT) {
                int rc = send_message(s, VCHIQ_MSG_CLOSE, dst, src, 0, 0);
                if (rc) return rc;
            }
            svc->srvstate = VCHIQ_SRVSTATE_CLOSED;
            for (unsigned d = 0; d < 2; d++)
                while (svc->bulk[d].remove != svc->bulk[d].insert)
                    complete_bulk(s, svc, d, -1);
        }
        break;
    case VCHIQ_MSG_DATA:
        if (svc && svc->remoteport == src && svc->srvstate == VCHIQ_SRVSTATE_OPEN) {
            int rc;
            if (!sync) s->slot_info[slot].use_count++;
            rc = svc->callback ? svc->callback(svc->userdata, (const void *)h->data, size) : 0;
            if (!sync) {
                if (rc == VCHIQ_RETRY) s->slot_info[slot].use_count--;
                else release_slot(s, slot);
            }
            if (rc < 0) return s->error = -18;
            if (rc) return rc;
        }
        break;
    case VCHIQ_MSG_BULK_RX:
    case VCHIQ_MSG_BULK_TX:
        /* Reference explicitly rejects these: only VC master performs DMA. */
        return s->error = -10;
    case VCHIQ_MSG_BULK_RX_DONE:
    case VCHIQ_MSG_BULK_TX_DONE:
        if (!svc || src != svc->remoteport || size != 4) return s->error = -11;
        {
            int32_t actual;
            memcpy(&actual, (const void *)h->data, 4);
            complete_bulk(s, svc, type == VCHIQ_MSG_BULK_RX_DONE, actual);
        }
        break;
    case VCHIQ_MSG_PAUSE:
        /* Always-awake polled runtime: acknowledge then immediately resume.
         * Linux requires PAUSE/PAUSE before RESUME, not a lone RESUME ack. */
        if (s->conn_state != VCHIQ_CONNSTATE_PAUSE_SENT) {
            int rc = send_message(s, VCHIQ_MSG_PAUSE, 0, 0, 0, 0);
            if (rc) return rc;
        }
        s->conn_state = VCHIQ_CONNSTATE_PAUSED;
        break;
    case VCHIQ_MSG_RESUME:
        s->conn_state = VCHIQ_CONNSTATE_CONNECTED;
        break;
    case VCHIQ_MSG_REMOTE_USE:
        {
            int rc = send_message(s, VCHIQ_MSG_REMOTE_USE_ACTIVE,0,0,0,0);
            if (rc) return rc;
            s->remote_uses++;
        }
        break;
    case VCHIQ_MSG_REMOTE_RELEASE:
        if (s->remote_uses) s->remote_uses--;
        break;
    case VCHIQ_MSG_REMOTE_USE_ACTIVE: s->remote_active++; break;
    case VCHIQ_MSG_PADDING: break;
    default: return s->error = -12;
    }
    return s->error ? VCHIQ_ERROR : 0;
}
int vchiq_poll(vchiq_state_t *s)
{
    uint32_t end;
    if (!s || !s->zero || s->error) return -1;
    if (s->polling) return VCHIQ_RETRY;
    s->polling = 1;
    s->bells |= GET32(VCHIQ_BELL0);
    dev_barrier();
    /* Owner's local events wake its receiver; remote flags belong to VC and
     * must never be cleared by ARM. Snapshot all four for diagnostics. */
    s->remote_event_flags = (s->remote->trigger.fired ? 1u : 0u) |
        (s->remote->recycle.fired ? 2u : 0u) |
        (s->remote->sync_trigger.fired ? 4u : 0u) |
        (s->remote->sync_release.fired ? 8u : 0u);
    s->local->trigger.fired = 0;
    s->local->recycle.fired = 0;
    if (recycle_tx(s)) goto done;
    if (s->local->sync_trigger.fired) {
        volatile struct vchiq_header *h = slot_header(s,s->remote->slot_sync,0);
        int rc;
        dsb();
        if (h->size > 4088) { s->error = -13; goto done; }
        rc = parse_message(s,h,0,1);
        if (rc < 0) { if (!s->error) s->error = -19; goto done; }
        if (!rc) {
            h->msgid = 0;
            s->local->sync_trigger.fired = 0;
            signal_event(&s->remote->sync_release);
        }
    }
    dev_barrier();
    end = s->remote->tx_pos;
    dsb();
    while (s->rx_pos != end && !s->error) {
        uint32_t offset = s->rx_pos & 4095, size, stride;
        volatile struct vchiq_header *h;
        int rc;
        if (end - s->rx_pos > 31 * 4096u) { s->error = -14; break; }
        if (!s->rx_live) {
            s->rx_slot = s->remote->slot_queue[(s->rx_pos >> 12) & 63];
            if (s->rx_slot < (uint32_t)s->remote->slot_first ||
                s->rx_slot > (uint32_t)s->remote->slot_last || s->rx_slot >= TOTAL_SLOTS) {
                s->error = -15; break;
            }
            s->slot_info[s->rx_slot] = (struct vchiq_slot_info){1,0};
            s->rx_live = 1;
        }
        h = slot_header(s,s->rx_slot,offset);
        size = h->size;
        if (size > 4088) { s->error = -16; break; }
        stride = (size + 15) & ~7u;
        if (stride > 4096-offset || stride > end-s->rx_pos) { s->error = -17; break; }
        rc = parse_message(s,h,s->rx_slot,0);
        if (rc < 0 && !s->error) s->error = -19;
        if (rc) break;
        s->rx_pos += stride;
        if (!(s->rx_pos & 4095)) {
            release_slot(s,s->rx_slot);
            s->rx_live = 0;
        }
    }
    if (s->conn_state == VCHIQ_CONNSTATE_PAUSED && !s->error) {
        int rc = send_message(s,VCHIQ_MSG_RESUME,0,0,0,0);
        if (!rc) s->conn_state = VCHIQ_CONNSTATE_CONNECTED;
    }
done:
    dsb(); s->polling = 0;
    return s->error ? -1 : 0;
}
static int wait_state(vchiq_state_t *s, const int *value, int expected)
{
    uint32_t start = timer_get_usec();
    while (*value != expected) {
        if (vchiq_poll(s) < 0) return -1;
        if (expected == VCHIQ_SRVSTATE_OPEN &&
            (*value == VCHIQ_SRVSTATE_CLOSEWAIT || *value == VCHIQ_SRVSTATE_CLOSED)) return -1;
        if ((uint32_t)(timer_get_usec()-start) > VCHIQ_TIMEOUT_US) return -1;
    }
    return 0;
}
int vchiq_connect(vchiq_state_t *s)
{
    uint32_t start = timer_get_usec();
    if (!s || !s->zero) return -1;
    while (!s->remote->initialised) {
        dev_barrier();
        if ((uint32_t)(timer_get_usec()-start)>VCHIQ_TIMEOUT_US) return -1;
    }
    s->conn_state = VCHIQ_CONNSTATE_CONNECTING;
    if (send_message(s,VCHIQ_MSG_CONNECT,0,0,0,0)) return -1;
    return wait_state(s,&s->conn_state,VCHIQ_CONNSTATE_CONNECTED);
}
int vchiq_open_service(vchiq_state_t *s, uint32_t fourcc, uint16_t version,
                       uint16_t min, uint32_t client_id, vchiq_data_fn cb,
                       void *userdata, vchiq_service_t **out)
{
    struct vchiq_open_payload payload = {fourcc,client_id,(int16_t)version,(int16_t)min};
    if (!s || !out || s->conn_state != VCHIQ_CONNSTATE_CONNECTED || min > version) return -1;
    for (unsigned i=0; i<VCHIQ_SERVICES; i++) {
        vchiq_service_t *svc = &s->service[i];
        if (svc->srvstate != VCHIQ_SRVSTATE_FREE && svc->srvstate != VCHIQ_SRVSTATE_CLOSED) continue;
        memset(svc,0,sizeof(*svc));
        svc->state=s; svc->localport=i+1; svc->fourcc=fourcc;
        svc->callback=cb; svc->userdata=userdata;
        svc->srvstate=VCHIQ_SRVSTATE_OPENING;
        if (send_message(s,VCHIQ_MSG_OPEN,svc->localport,0,&payload,sizeof(payload))) {
            svc->srvstate=VCHIQ_SRVSTATE_FREE; return -1;
        }
        if (wait_state(s,&svc->srvstate,VCHIQ_SRVSTATE_OPEN)) {
            if (svc->srvstate == VCHIQ_SRVSTATE_CLOSEWAIT) svc->srvstate = VCHIQ_SRVSTATE_FREE;
            return -1;
        }
        if (svc->peer_version < min) { vchiq_close_service(svc); return -1; }
        *out=svc;
        return 0;
    }
    return -1;
}
int vchiq_close_service(vchiq_service_t *svc)
{
    if (!svc || svc->srvstate != VCHIQ_SRVSTATE_OPEN) return -1;
    if (send_message(svc->state,VCHIQ_MSG_CLOSE,svc->localport,svc->remoteport,0,0)) return -1;
    svc->srvstate=VCHIQ_SRVSTATE_CLOSESENT;
    return wait_state(svc->state,&svc->srvstate,VCHIQ_SRVSTATE_CLOSED);
}
int vchiq_queue_message(vchiq_service_t *svc, const void *data, uint32_t size)
{
    if (!svc || svc->srvstate != VCHIQ_SRVSTATE_OPEN) return -1;
    if (svc->state->conn_state != VCHIQ_CONNSTATE_CONNECTED) return VCHIQ_RETRY;
    return send_message(svc->state,VCHIQ_MSG_DATA,svc->localport,svc->remoteport,data,size);
}
int vchiq_bulk_buffer_valid(const void *buf, uint32_t bus, uint32_t size)
{
    uint32_t phys=(uint32_t)(uintptr_t)buf;
    if (!buf || !size || size>0x1000000u || phys>=0x40000000u ||
        size>0x40000000u-phys) return 0;
    if (bus && (bus&0x3fffffffu)!=phys) return 0;
    return ((phys&4095)+size+4095)/4096 <= 4096;
}
static int bulk(vchiq_service_t *svc, void *buf, uint32_t bus, uint32_t size,
                 unsigned dir, vchiq_bulk_fn cb, void *userdata)
{
    vchiq_state_t *s;
    vchiq_bulk_queue_t *q;
    uint32_t index, pages, phys = (uint32_t)(uintptr_t)buf;
    volatile struct pagelist *p;
    struct vchiq_bulk_payload payload;
    int rc;
    if (!svc || svc->srvstate != VCHIQ_SRVSTATE_OPEN ||
        !vchiq_bulk_buffer_valid(buf,bus,size)) return -1;
    s=svc->state;
    if (s->conn_state != VCHIQ_CONNSTATE_CONNECTED) return VCHIQ_RETRY;
    if (!bus) bus=phys|0xc0000000u;
    if ((bus & 0x3fffffffu) != phys) return -1;
    q=&svc->bulk[dir];
    if (q->insert-q->remove == VCHIQ_BULKS) return VCHIQ_RETRY;
    index=((svc->localport-1)*2+dir)*4+(q->insert&3);
    p=(volatile struct pagelist *)((volatile uint8_t *)s->pagelists.cpu+index*16);
    pages=((bus&4095)+size+4095)>>12;
    /* One contiguous run; low 12 bits encode additional pages (max 4095). */
    if (pages>4096) return -1;
    p->length=size; p->offset=bus&4095;
    p->type=dir ? PAGELIST_READ : PAGELIST_WRITE;
    if (dir && ((bus|size)&31)) p->type=PAGELIST_READ_WITH_FRAGMENTS+index;
    p->addrs[0]=(bus&~4095u)|(pages-1);
    payload=(struct vchiq_bulk_payload){s->pagelists.bus+index*16,size};
    q->entry[q->insert&3]=(vchiq_bulk_t){buf,size,index,cb,userdata};
    dsb();
    rc=send_message(s,dir ? VCHIQ_MSG_BULK_RX : VCHIQ_MSG_BULK_TX,
                    svc->localport,svc->remoteport,&payload,sizeof(payload));
    if (!rc) q->insert++;
    return rc;
}
int vchiq_bulk_transmit(vchiq_service_t *svc, void *buf, uint32_t bus,
                        uint32_t size, vchiq_bulk_fn cb, void *userdata)
{ return bulk(svc,buf,bus,size,0,cb,userdata); }
int vchiq_bulk_receive(vchiq_service_t *svc, void *buf, uint32_t bus,
                       uint32_t size, vchiq_bulk_fn cb, void *userdata)
{ return bulk(svc,buf,bus,size,1,cb,userdata); }
