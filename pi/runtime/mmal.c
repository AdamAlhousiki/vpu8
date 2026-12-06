#include "rpi.h"
#include "mmal.h"

static int bad_message(mmal_state_t *m)
{
    m->error = MMAL_ERROR_PROTOCOL;
    return VCHIQ_ERROR;
}
/* This callback never waits or starts another RPC. Copying releases the VCHIQ
 * slot immediately; bulk work is submitted later in mmal_poll. */
static int message_received(void *userdata, const void *data, uint32_t size)
{
    mmal_state_t *m = userdata;
    struct mmal_msg msg = {0};
    if (size < sizeof(msg.h) || size > sizeof(msg)) return bad_message(m);
    memcpy(&msg, data, size);
    if (msg.h.magic != MMAL_MAGIC) return bad_message(m);
    if (msg.h.type == MMAL_MSG_TYPE_EVENT_TO_HOST) {
        struct mmal_msg_event_to_host *e = &msg.u.event_to_host;
        if (size < 24 + 20 || e->length > MMAL_WORKER_EVENT_SPACE ||
            size < 24 + 20 + e->length) return bad_message(m);
        if ((e->cmd==MMAL_EVENT_FORMAT_CHANGED && e->length<offsetof(struct mmal_msg_event_format_changed, extradata)) ||
            (e->cmd==MMAL_EVENT_EOS && e->length<sizeof(struct mmal_msg_event_eos)) ||
            (e->cmd==MMAL_EVENT_ERROR && e->length<4)) return bad_message(m);
        if (m->event_write - m->event_read == MMAL_EVENTS) return VCHIQ_RETRY;
        m->events[m->event_write++ & (MMAL_EVENTS-1)] = *e;
    } else if (msg.h.type == MMAL_MSG_TYPE_BUFFER_TO_HOST) {
        struct mmal_msg_buffer_from_host *r = &msg.u.buffer_from_host;
        mmal_pending_buffer_t *p = 0;
        if (size < 24 + offsetof(struct mmal_msg_buffer_from_host,short_data) ||
            r->drvbuf.magic != MMAL_MAGIC || r->has_reference ||
            r->payload_in_message > MMAL_VC_SHORT_DATA ||
            (r->payload_in_message && size < 24 + 140 + r->payload_in_message))
            return bad_message(m);
        for (unsigned i=0; i<MMAL_BUFFERS; i++)
            if (m->pending[i].active && m->pending[i].token == r->drvbuf.client_context)
                p = &m->pending[i];
        if (!p || p->returned || p->rx_pending || p->rx_busy ||
            r->drvbuf.component_handle != p->port->component_handle ||
            r->drvbuf.port_handle != p->port->port_handle) return bad_message(m);
        p->reply = *r;
        p->status = -(int)msg.h.status;
        p->rx_pending = 1;
        p->rx_order = m->next_rx_order++;
    } else if (m->rpc_busy && msg.h.context == m->waiting_context) {
        if (msg.h.type != m->waiting_type || m->reply_ready) return bad_message(m);
        m->reply = msg;
        m->reply_size = size;
        m->reply_ready = 1;
    } /* Late RPC responses have expired contexts and are discarded. */
    return 0;
}
int mmal_init(mmal_state_t *m, vchiq_state_t *s)
{
    if (!m || !s) return MMAL_ERROR_ARGUMENT;
    memset(m,0,sizeof(*m));
    m->vchiq = s;
    m->next_context = 1;
    int rc=vchiq_open_service(s,VCHIQ_MAKE_FOURCC('m','m','a','l'),
                              VC_MMAL_VER,VC_MMAL_MIN_VER,0,message_received,m,&m->service);
    uint32_t major,minor,minimum;
    if (rc) return rc;
    /* Version-gate the legacy EOS and bulk-flush workarounds. */
    return mmal_get_version(m,&major,&minor,&minimum);
}
static void finish_buffer(mmal_pending_buffer_t *p)
{
    mmal_buffer_t *b = p->buffer;
    int status = p->status;
    if (!p->returned || p->tx_busy || p->tx_pending || p->rx_busy || p->rx_pending) return;
    dsb();
    p->active = 0;
    if (b->callback) b->callback(b->userdata,b,status);
}
static void tx_done(void *userdata, int32_t actual)
{
    mmal_pending_buffer_t *p = userdata;
    p->tx_busy = 0;
    if (actual < 0) p->status = MMAL_ERROR_PROTOCOL;
    /* User callbacks are deferred until mmal_poll exits the VCHIQ parser. */
}
static void rx_done(void *userdata, int32_t actual)
{
    mmal_pending_buffer_t *p = userdata;
    uint32_t length = p->reply.buffer_header.length;
    p->rx_busy = 0;
    p->returned = 1;
    if (actual < 0 || (uint32_t)actual < length) p->status = MMAL_ERROR_PROTOCOL;
}
static void rpc_bulk_done(void *userdata, int32_t actual)
{
    mmal_state_t *m=userdata;
    m->rpc_bulk_busy=0;
    m->rpc_bulk_status=actual==8 ? 0 : MMAL_ERROR_PROTOCOL;
}
/* Process returns in firmware arrival order, since bulk requests are paired
 * FIFO per service/direction, independently of the buffer context IDs. */
static int receive_buffer(mmal_pending_buffer_t *p)
{
    mmal_state_t *m = p->owner;
    mmal_buffer_t *b = p->buffer;
    const struct mmal_msg_buffer_from_host *r = &p->reply;
    const struct mmal_buffer_header *h = &r->buffer_header;
    uint32_t transfer;
    int rc;
    if (h->offset > b->size || h->length > b->size-h->offset) return bad_message(m);
    if (r->is_zero_copy && !p->port->zero_copy) return bad_message(m);
    if (r->payload_in_message && r->payload_in_message != h->length) return bad_message(m);
    b->length = h->length; b->offset = h->offset; b->flags = h->flags;
    b->pts = h->pts; b->dts = h->dts; b->cmd = h->cmd;
    if (!p->status && !r->is_zero_copy && !r->payload_in_message &&
        (h->length || (h->flags & MMAL_BUFFER_HEADER_FLAG_EOS))) {
        /* Legacy firmware sends an 8-byte dummy bulk with an empty EOS. */
        transfer = h->length ? (h->length+3)&~3u : 8;
        if (transfer > b->size-b->offset) return bad_message(m);
        rc = vchiq_bulk_receive(m->service,(uint8_t *)b->data+b->offset,
                                b->bus ? b->bus+b->offset : 0,transfer,rx_done,p);
        if (rc) return rc;
        p->rx_busy = 1;
    } else {
        if (!p->status && r->payload_in_message)
            memcpy((uint8_t *)b->data+b->offset,r->short_data,r->payload_in_message);
        p->returned = 1;
    }
    p->rx_pending = 0;
    return 0;
}
int mmal_poll(mmal_state_t *m)
{
    int rc = 0;
    if (!m || !m->service) return MMAL_ERROR_ARGUMENT;
    if (m->polling) return MMAL_ERROR_BUSY;
    if (m->error) return m->error;
    m->polling = 1;
    if (vchiq_poll(m->vchiq) < 0) { rc = VCHIQ_ERROR; goto done; }
    if (m->service->srvstate != VCHIQ_SRVSTATE_OPEN) {
        /* CLOSE completed/aborted all submitted bulks; unsent work is also
         * safe to return now. Fatal transport errors retain buffer ownership. */
        m->rpc_bulk_pending=0;
        for (unsigned i=0; i<MMAL_BUFFERS; i++) {
            mmal_pending_buffer_t *p=&m->pending[i];
            if (!p->active) continue;
            p->tx_pending=p->rx_pending=0;
            p->returned=1; p->status=VCHIQ_ERROR;
            finish_buffer(p);
        }
        m->error = VCHIQ_ERROR; rc = VCHIQ_ERROR; goto done;
    }
    for (unsigned dir=0; dir<2 && !m->error; dir++) {
        for (;;) {
            mmal_pending_buffer_t *next = 0;
            for (unsigned i=0; i<MMAL_BUFFERS; i++) {
                mmal_pending_buffer_t *p = &m->pending[i];
                if (!p->active || !(dir ? p->rx_pending : p->tx_pending)) continue;
                if (!next || (int32_t)((dir ? p->rx_order : p->tx_order)-
                    (dir ? next->rx_order : next->tx_order)) < 0) next=p;
            }
            if (!dir && m->rpc_bulk_pending && (!next ||
                (int32_t)(m->rpc_bulk_order-next->tx_order)<0)) {
                /* The descriptor pool uses bytes 0..1023. Reserve a separate,
                 * persistent cache line per service for the flush dummy. */
                uint32_t offset=2048+m->service->localport*32;
                rc=vchiq_bulk_transmit(m->service,
                    (uint8_t *)m->vchiq->pagelists.cpu+offset,
                    m->vchiq->pagelists.bus+offset,8,rpc_bulk_done,m);
                if (rc==VCHIQ_RETRY) { rc=0; break; }
                if (rc<0) { m->error=rc; break; }
                m->rpc_bulk_pending=0; m->rpc_bulk_busy=1;
                continue;
            }
            if (!next) break;
            if (dir) rc = receive_buffer(next);
            else {
                mmal_buffer_t *b = next->buffer;
                rc = vchiq_bulk_transmit(m->service,(uint8_t *)b->data+next->tx_offset,
                    b->bus ? b->bus+next->tx_offset : 0,next->tx_size,tx_done,next);
                if (!rc) { next->tx_pending=0; next->tx_busy=1; }
            }
            if (rc == VCHIQ_RETRY) { rc=0; break; }
            if (rc < 0) { m->error=rc; break; }
        }
    }
    for (unsigned i=0; i<MMAL_BUFFERS; i++)
        if (m->pending[i].active) finish_buffer(&m->pending[i]);
    while (m->event_read != m->event_write) {
        struct mmal_msg_event_to_host *e = &m->events[m->event_read++ & (MMAL_EVENTS-1)];
        m->last_event = *e;
        if (e->cmd == MMAL_EVENT_FORMAT_CHANGED) m->format_changed++;
        else if (e->cmd == MMAL_EVENT_EOS) m->eos++;
        else if (e->cmd == MMAL_EVENT_ERROR) {
            if (e->length < 4) { m->error=MMAL_ERROR_PROTOCOL; break; }
            memcpy(&m->event_error,e->data,4);
        }
        if (m->event_callback) m->event_callback(m->event_userdata,e);
    }
done:
    m->polling=0;
    return m->error ? m->error : rc;
}
static int rpc_with_bulk(mmal_state_t *m, uint32_t type, const void *request, uint32_t size,
                         uint32_t reply_min, int dummy_bulk)
{
    struct mmal_msg msg = {0};
    uint32_t start;
    int rc;
    if (!m || !m->service || size>sizeof(msg.u)) return MMAL_ERROR_ARGUMENT;
    if (m->rpc_busy || m->polling || m->rpc_bulk_pending || m->rpc_bulk_busy)
        return MMAL_ERROR_BUSY;
    if (m->error) return m->error;
    m->rpc_busy=1; m->reply_ready=0;
    msg.h.magic=MMAL_MAGIC; msg.h.type=type;
    msg.h.context=m->waiting_context=m->next_context++;
    m->waiting_type=type;
    if (size) memcpy(&msg.u,request,size);
    start=timer_get_usec();
    do {
        rc=vchiq_queue_message(m->service,&msg,24+size);
        if (rc != VCHIQ_RETRY) break;
        rc=mmal_poll(m);
        if (rc<0) goto done;
        if ((uint32_t)(timer_get_usec()-start)>VCHIQ_TIMEOUT_US) {
            rc=MMAL_ERROR_TIMEOUT; goto done;
        }
    } while (1);
    if (rc) goto done;
    if (dummy_bulk) {
        m->rpc_bulk_pending=1; m->rpc_bulk_status=0;
        m->rpc_bulk_order=m->next_tx_order++;
    }
    while (!m->reply_ready || (dummy_bulk && (m->rpc_bulk_pending || m->rpc_bulk_busy))) {
        rc=mmal_poll(m);
        if (rc<0) goto done;
        if ((uint32_t)(timer_get_usec()-start)>VCHIQ_TIMEOUT_US) {
            rc=MMAL_ERROR_TIMEOUT; goto done;
        }
    }
    rc=-(int)m->reply.h.status;
    if (!rc && m->reply_size < 24+reply_min) rc=MMAL_ERROR_PROTOCOL;
    if (!rc && dummy_bulk) rc=m->rpc_bulk_status;
done:
    m->rpc_busy=0;
    return rc;
}
static int rpc(mmal_state_t *m, uint32_t type, const void *request, uint32_t size,
                uint32_t reply_min)
{ return rpc_with_bulk(m,type,request,size,reply_min,0); }
int mmal_get_version(mmal_state_t *m,uint32_t *major,uint32_t *minor,uint32_t *minimum)
{
    struct mmal_msg_version request={0};
    int rc;
    if (!major || !minor || !minimum) return MMAL_ERROR_ARGUMENT;
    rc=rpc(m,MMAL_MSG_TYPE_GET_VERSION,&request,sizeof(request),sizeof(request));
    if (rc) return rc;
    *major=m->reply.u.version.major; *minor=m->reply.u.version.minor;
    *minimum=m->reply.u.version.minimum;
    m->version_major=*major; m->version_minor=*minor;
    return 0;
}
int mmal_component_create(mmal_state_t *m,const char *name,uint32_t client,mmal_component_t *c)
{
    struct mmal_msg_component_create req={0};
    struct mmal_msg_component_create_reply *r;
    size_t n;
    int rc;
    if (!name || !c) return MMAL_ERROR_ARGUMENT;
    n=strlen(name);
    if (n>=sizeof(req.name)) return MMAL_ERROR_ARGUMENT;
    req.client_component=client; memcpy(req.name,name,n+1);
    rc=rpc(m,MMAL_MSG_TYPE_COMPONENT_CREATE,&req,sizeof(req),sizeof(*r));
    if (rc) return rc;
    r=&m->reply.u.component_create_reply;
    if (r->status) return -(int)r->status;
    *c=(mmal_component_t){r->component_handle,r->input_num,r->output_num,r->clock_num,client};
    return 0;
}
static int component_action(mmal_state_t *m,const mmal_component_t *c,uint32_t type)
{
    int rc;
    if (!c || !c->component_handle) return MMAL_ERROR_ARGUMENT;
    rc=rpc(m,type,&c->component_handle,4,4);
    return rc ? rc : -(int)m->reply.u.component_enable_reply.status;
}
int mmal_component_enable(mmal_state_t *m,const mmal_component_t *c)
{ return component_action(m,c,MMAL_MSG_TYPE_COMPONENT_ENABLE); }
int mmal_component_disable(mmal_state_t *m,const mmal_component_t *c)
{ return component_action(m,c,MMAL_MSG_TYPE_COMPONENT_DISABLE); }
int mmal_component_destroy(mmal_state_t *m,mmal_component_t *c)
{
    int rc=component_action(m,c,MMAL_MSG_TYPE_COMPONENT_DESTROY);
    if (!rc) memset(c,0,sizeof(*c));
    return rc;
}
int mmal_port_info_get(mmal_state_t *m,const mmal_component_t *c,uint32_t type,
                       uint32_t index,mmal_port_t *p)
{
    struct mmal_msg_port_info_get req;
    const struct mmal_msg_port_info_get_reply *r;
    uint32_t zero_copy,bulk_sent;
    int rc;
    if (!c || !p || type<MMAL_PORT_TYPE_CONTROL || type>MMAL_PORT_TYPE_CLOCK)
        return MMAL_ERROR_ARGUMENT;
    req=(struct mmal_msg_port_info_get){c->component_handle,type,index};
    rc=rpc(m,MMAL_MSG_TYPE_PORT_INFO_GET,&req,sizeof(req),sizeof(*r));
    if (rc) return rc;
    r=&m->reply.u.port_info_get_reply;
    if (r->status) return -(int)r->status;
    if (r->component_handle!=c->component_handle || r->port_type!=type ||
        r->port_index!=index || r->format.extradata_size>sizeof(p->extradata))
        return MMAL_ERROR_PROTOCOL;
    /* Caller initializes port storage to zero before its first query. */
    zero_copy=p->zero_copy; bulk_sent=p->bulk_sent;
    memset(p,0,sizeof(*p));
    p->zero_copy=zero_copy; p->bulk_sent=bulk_sent;
    p->component_handle=c->component_handle; p->port_handle=r->port_handle;
    p->type=type; p->index=index; p->port=r->port;
    p->format=r->format; p->es=r->es;
    memcpy(p->extradata,r->extradata,r->format.extradata_size);
    return 0;
}
int mmal_port_info_set(mmal_state_t *m,mmal_port_t *p)
{
    struct mmal_msg_port_info_set req={0};
    mmal_component_t c={0};
    int rc;
    if (!p || p->format.extradata_size>sizeof(req.extradata)) return MMAL_ERROR_ARGUMENT;
    req.component_handle=p->component_handle; req.port_type=p->type; req.port_index=p->index;
    req.port=p->port; req.format=p->format; req.es=p->es;
    req.format.es=0; req.format.extradata=0;
    memcpy(req.extradata,p->extradata,p->format.extradata_size);
    rc=rpc(m,MMAL_MSG_TYPE_PORT_INFO_SET,&req,sizeof(req),4);
    if (!rc) rc=-(int)m->reply.u.port_info_set_reply.status;
    if (rc) return rc;
    c.component_handle=p->component_handle;
    return mmal_port_info_get(m,&c,p->type,p->index,p);
}
static int port_action(mmal_state_t *m,mmal_port_t *p,uint32_t action)
{
    struct mmal_msg_port_action_port req;
    int rc;
    if (!p) return MMAL_ERROR_ARGUMENT;
    req=(struct mmal_msg_port_action_port){p->component_handle,p->port_handle,action,p->port};
    rc=rpc(m,MMAL_MSG_TYPE_PORT_ACTION,&req,sizeof(req),4);
    return rc ? rc : -(int)m->reply.u.port_action_reply.status;
}
int mmal_port_enable(mmal_state_t *m,mmal_port_t *p)
{
    int rc=port_action(m,p,MMAL_MSG_PORT_ACTION_TYPE_ENABLE);
    if (!rc) p->port.is_enabled=1;
    return rc;
}
int mmal_port_disable(mmal_state_t *m,mmal_port_t *p)
{
    int rc=port_action(m,p,MMAL_MSG_PORT_ACTION_TYPE_DISABLE);
    if (!rc) p->port.is_enabled=0;
    return rc;
}
int mmal_port_flush(mmal_state_t *m,mmal_port_t *p)
{
    struct mmal_msg_buffer_from_host request={0};
    int rc;
    if (!m || !p) return MMAL_ERROR_ARGUMENT;
    if (p->zero_copy || !p->bulk_sent)
        return port_action(m,p,MMAL_MSG_PORT_ACTION_TYPE_FLUSH);
    /* Older firmware cannot guarantee ordered flushing of bulk inputs. */
    if (m->version_major<15) return -MMAL_MSG_STATUS_ENOSYS;
    request.drvbuf=(struct mmal_driver_buffer){MMAL_MAGIC,p->component_handle,
                                              p->port_handle,m->next_context};
    rc=rpc_with_bulk(m,MMAL_MSG_TYPE_PORT_FLUSH,&request,sizeof(request),4,1);
    return rc ? rc : -(int)m->reply.u.port_action_reply.status;
}
int mmal_port_connect(mmal_state_t *m,mmal_port_t *p,const mmal_port_t *dest)
{
    struct mmal_msg_port_action_handle req;
    int rc;
    if (!p || !dest) return MMAL_ERROR_ARGUMENT;
    req=(struct mmal_msg_port_action_handle){p->component_handle,p->port_handle,
        MMAL_MSG_PORT_ACTION_TYPE_CONNECT,dest->component_handle,dest->port_handle};
    rc=rpc(m,MMAL_MSG_TYPE_PORT_ACTION,&req,sizeof(req),4);
    return rc ? rc : -(int)m->reply.u.port_action_reply.status;
}
int mmal_port_parameter_set(mmal_state_t *m,mmal_port_t *p,uint32_t id,
                            const void *value,uint32_t size)
{
    struct mmal_msg_port_parameter_set req={0};
    int rc;
    if (!p || size>sizeof(req.value) || (size && !value) ||
        (id==MMAL_PARAMETER_ZERO_COPY && size!=4)) return MMAL_ERROR_ARGUMENT;
    req.component_handle=p->component_handle; req.port_handle=p->port_handle;
    req.id=id; req.size=size+8;
    if (size) memcpy(req.value,value,size);
    rc=rpc(m,MMAL_MSG_TYPE_PORT_PARAMETER_SET,&req,sizeof(req),4);
    if (!rc) rc=-(int)m->reply.u.port_parameter_set_reply.status;
    if (!rc && id==MMAL_PARAMETER_ZERO_COPY) {
        uint32_t enabled;
        memcpy(&enabled,value,4); p->zero_copy=!!enabled;
    }
    return rc;
}
int mmal_port_parameter_get(mmal_state_t *m,const mmal_port_t *p,uint32_t id,
                            void *value,uint32_t *size)
{
    struct mmal_msg_port_parameter_get req;
    struct mmal_msg_port_parameter_get_reply *r;
    uint32_t actual,capacity;
    int rc;
    if (!p || !size || *size>384 || (*size && !value)) return MMAL_ERROR_ARGUMENT;
    capacity=*size;
    req=(struct mmal_msg_port_parameter_get){p->component_handle,p->port_handle,id,capacity+8};
    rc=rpc(m,MMAL_MSG_TYPE_PORT_PARAMETER_GET,&req,sizeof(req),12);
    if (rc) return rc;
    r=&m->reply.u.port_parameter_get_reply;
    if (r->id!=id || r->size<8) return MMAL_ERROR_PROTOCOL;
    actual=r->size-8; *size=actual;
    if (r->status) return -(int)r->status;
    if (actual>capacity) return -MMAL_MSG_STATUS_ENOSPC;
    if (actual>sizeof(r->value) || m->reply_size<24+12+actual) return MMAL_ERROR_PROTOCOL;
    if (actual) memcpy(value,r->value,actual);
    return 0;
}
int mmal_port_send_buffer(mmal_state_t *m,mmal_port_t *port,mmal_buffer_t *b)
{
    struct mmal_msg msg={0};
    struct mmal_msg_buffer_from_host *r=&msg.u.buffer_from_host;
    struct mmal_buffer_header *h=&r->buffer_header;
    mmal_pending_buffer_t *p=0;
    int rc;
    if (!m || !m->service || !port || !b || !b->data || !b->size ||
        !port->port.is_enabled || b->offset>b->size || b->length>b->size-b->offset ||
        (port->zero_copy && !b->vc_handle)) return MMAL_ERROR_ARGUMENT;
    if (m->error) return m->error;
    /* Preserve the bulk FIFO around the flush dummy even when user callbacks
     * try to submit another input during the synchronous flush. */
    if (m->rpc_bulk_pending || m->rpc_bulk_busy) return VCHIQ_RETRY;
    if (!port->zero_copy) {
        uint32_t offset=port->type==MMAL_PORT_TYPE_OUTPUT ? 0 : b->offset;
        uint32_t transfer=port->type==MMAL_PORT_TYPE_OUTPUT ? b->size : b->length;
        if (port->type!=MMAL_PORT_TYPE_OUTPUT && !transfer &&
            (b->flags&MMAL_BUFFER_HEADER_FLAG_EOS)) transfer=8;
        if (transfer>0x1000000u) return MMAL_ERROR_ARGUMENT;
        if (port->type==MMAL_PORT_TYPE_OUTPUT || transfer>MMAL_VC_SHORT_DATA ||
            (!b->length && (b->flags&MMAL_BUFFER_HEADER_FLAG_EOS))) {
            transfer=port->type==MMAL_PORT_TYPE_OUTPUT ? transfer : (transfer+3)&~3u;
            if (transfer>b->size-offset || !vchiq_bulk_buffer_valid(
                    (uint8_t *)b->data+offset,b->bus ? b->bus+offset : 0,transfer))
                return MMAL_ERROR_ARGUMENT;
        }
    }
    for (unsigned i=0; i<MMAL_BUFFERS; i++) {
        if (m->pending[i].active && m->pending[i].buffer==b) return MMAL_ERROR_BUSY;
        if (!m->pending[i].active && !p) p=&m->pending[i];
    }
    if (!p) return VCHIQ_RETRY;
    memset(p,0,sizeof(*p));
    p->owner=m; p->buffer=b; p->port=port; p->token=m->next_context++;
    msg.h.magic=MMAL_MAGIC; msg.h.type=MMAL_MSG_TYPE_BUFFER_FROM_HOST; msg.h.context=p->token;
    r->drvbuf=(struct mmal_driver_buffer){MMAL_MAGIC,port->component_handle,port->port_handle,p->token};
    r->is_zero_copy=!!port->zero_copy;
    h->data=port->zero_copy ? b->vc_handle : (uint32_t)(uintptr_t)b->data;
    h->alloc_size=b->size;
    h->pts=h->dts=MMAL_TIME_UNKNOWN;
    if (port->type!=MMAL_PORT_TYPE_OUTPUT) {
        h->length=b->length; h->offset=port->zero_copy ? b->offset : 0;
        h->flags=b->flags;
        h->pts=b->pts; h->dts=b->dts;
        if (!port->zero_copy && b->length && b->length<=MMAL_VC_SHORT_DATA) {
            r->payload_in_message=b->length;
            memcpy(r->short_data,(uint8_t *)b->data+b->offset,b->length);
        } else if (!port->zero_copy && (b->length || (b->flags&MMAL_BUFFER_HEADER_FLAG_EOS))) {
            if (!b->length) {
                if (m->version_major<12 || (m->version_major==12 && m->version_minor<2))
                    return -MMAL_MSG_STATUS_ENOSYS;
                msg.h.type=MMAL_MSG_TYPE_BUFFER_FROM_HOST_ZEROLEN;
            }
            p->tx_size=b->length ? (b->length+3)&~3u : 8;
            p->tx_offset=b->offset;
            if (p->tx_size>b->size-b->offset) return MMAL_ERROR_ARGUMENT;
            p->tx_pending=1; p->tx_order=m->next_tx_order++;
        }
    }
    dsb();
    rc=vchiq_queue_message(m->service,&msg,24+sizeof(*r));
    if (!rc) {
        p->active=1;
        if (p->tx_pending) port->bulk_sent=1;
    }
    return rc;
}
