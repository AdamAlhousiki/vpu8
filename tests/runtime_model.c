/* Host-only firmware model. No MMIO, serial ports, installers, or Pi access. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include "rpi.h"
#include "mmal.h"

static vchiq_state_t transport;
static mmal_state_t mmal;
static uint32_t clock_us, peer_rx, bell_writes, allocations;
static int auto_peer, reject_open, retry_data, delivered, bulk_completions;
static int buffer_completions, last_buffer_status;
static uint32_t pending_tx_len[32], pending_tx_count;
static uint32_t rx_requests, tx_requests, last_bulk_type, last_bulk_size;
static uint32_t request_count[32];
static struct mmal_msg flush_request;
static unsigned flush_src,flush_dst;
static int flush_waiting;
static uint8_t payload[4088];
static void firmware_poll(void);
void dsb(void) { }
void dev_barrier(void) { }
uint32_t timer_get_usec(void) { clock_us+=100; if (auto_peer) firmware_poll(); return clock_us; }
uint32_t GET32(unsigned addr)
{
    assert(addr==VCHIQ_BELL0);
    if (auto_peer) firmware_poll();
    return 0; /* Exercise progress even when the doorbell was read elsewhere. */
}
void PUT32(unsigned addr,unsigned value)
{ assert(addr==VCHIQ_BELL2 && value==0); bell_writes++; }
mbox_buf_t mbox_alloc(uint32_t size,uint32_t align,uint32_t flags)
{
    assert(flags==0xc && align==4096 && !(size&4095));
    allocations++;
    uint32_t physical=0x01000000u+allocations*0x100000u;
    void *p=mmap((void *)(uintptr_t)(0x500000000ull+physical),size,
                 PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_FIXED,-1,0);
    assert(p!=MAP_FAILED);
    return (mbox_buf_t){allocations,physical|0xc0000000u,p,size};
}
int mbox_free(mbox_buf_t *b) { assert(!munmap((void *)b->cpu,b->size)); *b=(mbox_buf_t){0}; return 0; }
int mbox_vchiq_init(uint32_t bus)
{
    assert(bus==transport.memory.bus);
    assert(transport.zero->magic==0x56434849);
    assert(transport.zero->slot_zero_size==1288);
    assert(transport.local->initialised==1);
    assert(transport.local->slot_queue_recycle==31);
    assert(transport.zero->platform_data[0]==(int32_t)(bus+TOTAL_SLOTS*4096));
    for (unsigned i=0;i<31;i++) transport.remote->slot_queue[i]=transport.remote->slot_first+i;
    transport.remote->slot_queue_recycle=31;
    transport.remote->initialised=1;
    transport.remote->trigger.armed=1;
    transport.remote->recycle.armed=1;
    return 0;
}
static struct vchiq_header *header(uint32_t slot,uint32_t offset)
{ return (struct vchiq_header *)((uint8_t *)transport.memory.cpu+slot*4096+offset); }
static void peer_message(unsigned type,unsigned src,unsigned dst,const void *data,uint32_t size)
{
    uint32_t pos=transport.remote->tx_pos,off=pos&4095,stride=(size+15)&~7u;
    struct vchiq_header *h;
    if (off && stride>4096-off) {
        h=header(transport.remote->slot_queue[(pos>>12)&63],off);
        h->msgid=0; h->size=4096-off-8;
        pos+=4096-off; off=0;
    }
    h=header(transport.remote->slot_queue[(pos>>12)&63],off);
    h->msgid=VCHIQ_MAKE_MSG(type,src,dst); h->size=size;
    if (size) memcpy(h->data,data,size);
    transport.remote->tx_pos=pos+stride;
    transport.local->trigger.fired=1;
}
static void peer_pad(void)
{
    uint32_t pos=transport.remote->tx_pos,off=pos&4095;
    if (off) peer_message(VCHIQ_MSG_PADDING,0,0,payload,4096-off-8);
}
static void control_reply(const struct mmal_msg *request,uint32_t size,unsigned src,unsigned dst)
{
    struct mmal_msg reply={0};
    uint32_t bytes=4;
    reply.h=request->h;
    request_count[request->h.type]++;
    switch (request->h.type) {
    case MMAL_MSG_TYPE_GET_VERSION:
        assert(size==40);
        reply.u.version=(struct mmal_msg_version){0,15,7,10}; bytes=16;
        break;
    case MMAL_MSG_TYPE_COMPONENT_CREATE:
        assert(!strcmp(request->u.component_create.name,"ril.video_decode"));
        reply.u.component_create_reply=(struct mmal_msg_component_create_reply){0,0x123,1,1,0};
        bytes=20; break;
    case MMAL_MSG_TYPE_PORT_INFO_GET: {
        const struct mmal_msg_port_info_get *q=&request->u.port_info_get;
        struct mmal_msg_port_info_get_reply *r=&reply.u.port_info_get_reply;
        r->component_handle=q->component_handle; r->port_type=q->port_type;
        r->port_index=q->index; r->port_handle=0x200+q->port_type;
        r->port.type=q->port_type; r->port.buffer_num_min=1;
        r->port.buffer_size_min=4096; r->port.buffer_num=1; r->port.buffer_size=4096;
        bytes=sizeof(*r); break;
    }
    case MMAL_MSG_TYPE_PORT_PARAMETER_GET:
        reply.u.port_parameter_get_reply.id=request->u.port_parameter_get.id;
        reply.u.port_parameter_get_reply.size=12;
        reply.u.port_parameter_get_reply.value[0]=0x11223344; bytes=16; break;
    case MMAL_MSG_TYPE_PORT_FLUSH:
        assert(request->u.buffer_from_host.drvbuf.magic==MMAL_MAGIC);
        flush_request=*request; flush_src=src; flush_dst=dst; flush_waiting=1;
        return; /* Reply only after the dummy bulk. */
    case MMAL_MSG_TYPE_BUFFER_FROM_HOST_ZEROLEN:
        assert(request->u.buffer_from_host.buffer_header.length==0);
        assert(request->u.buffer_from_host.buffer_header.flags&MMAL_BUFFER_HEADER_FLAG_EOS);
        return;
    case MMAL_MSG_TYPE_BUFFER_FROM_HOST:
        if (request->u.buffer_from_host.buffer_header.length>128 &&
            !request->u.buffer_from_host.is_zero_copy) {
            pending_tx_len[pending_tx_count++]=request->u.buffer_from_host.buffer_header.length;
        }
        return; /* Firmware returns streaming buffers separately. */
    default: break;
    }
    peer_message(VCHIQ_MSG_DATA,src,dst,&reply,24+bytes);
}
static void firmware_poll(void)
{
    uint32_t end=transport.local->tx_pos;
    while (peer_rx!=end) {
        uint32_t off=peer_rx&4095,slot=transport.local->slot_queue[(peer_rx>>12)&63];
        struct vchiq_header *h=header(slot,off);
        uint32_t type=(uint32_t)h->msgid>>24,src=((uint32_t)h->msgid>>12)&4095;
        if (type==VCHIQ_MSG_CONNECT) peer_message(VCHIQ_MSG_CONNECT,0,0,0,0);
        else if (type==VCHIQ_MSG_OPEN) {
            struct vchiq_open_payload open;
            assert(h->size==12); memcpy(&open,h->data,12);
            assert(open.fourcc==0x6d6d616c && open.version==15 && open.version_min==10);
            if (reject_open) peer_message(VCHIQ_MSG_CLOSE,0,src,0,0);
            else { uint16_t version=15; peer_message(VCHIQ_MSG_OPENACK,77,src,&version,2); }
        } else if (type==VCHIQ_MSG_CLOSE) peer_message(VCHIQ_MSG_CLOSE,77,src,0,0);
        else if (type==VCHIQ_MSG_DATA) {
            struct mmal_msg msg={0};
            assert(h->size<=sizeof(msg)); memcpy(&msg,h->data,h->size);
            assert(msg.h.magic==MMAL_MAGIC);
            control_reply(&msg,h->size,77,src);
        } else if (type==VCHIQ_MSG_BULK_RX || type==VCHIQ_MSG_BULK_TX) {
            struct vchiq_bulk_payload bulk;
            memcpy(&bulk,h->data,8); assert(h->size==8);
            assert(bulk.pagelist_bus>=transport.pagelists.bus);
            last_bulk_type=type; last_bulk_size=bulk.size;
            if (type==VCHIQ_MSG_BULK_RX) rx_requests++; else tx_requests++;
            if (type==VCHIQ_MSG_BULK_TX && flush_waiting) {
                assert(bulk.size==8);
                int32_t actual=8;
                peer_message(VCHIQ_MSG_BULK_TX_DONE,77,src,&actual,4);
                struct mmal_msg reply={0}; reply.h=flush_request.h;
                peer_message(VCHIQ_MSG_DATA,flush_src,flush_dst,&reply,28);
                flush_waiting=0;
            }
        }
        peer_rx+=(h->size+15)&~7u;
        if (!(peer_rx&4095)) {
            uint32_t r=transport.local->slot_queue_recycle;
            transport.local->slot_queue[r&63]=slot;
            transport.local->slot_queue_recycle=r+1;
        }
    }
}
static void reset(void)
{
    if (transport.memory.cpu) mbox_free(&transport.memory);
    if (transport.pagelists.cpu) mbox_free(&transport.pagelists);
    memset(&transport,0,sizeof(transport)); memset(&mmal,0,sizeof(mmal));
    peer_rx=0; auto_peer=0; reject_open=0; flush_waiting=0; delivered=0; retry_data=0;
    memset(request_count,0,sizeof(request_count));
    assert(!vchiq_init(&transport));
}
static int consume(void *ctx,const void *data,uint32_t size)
{
    (void)ctx; assert(size==3 && !memcmp(data,"abc",3));
    if (retry_data) return VCHIQ_RETRY;
    delivered++; return 0;
}
static void bulk_done(void *ctx,int32_t actual)
{ assert(actual==*(int32_t *)ctx); bulk_completions++; }
static void buffer_done(void *ctx,mmal_buffer_t *b,int status)
{ (void)ctx; assert(b); buffer_completions++; last_buffer_status=status; }
static void returned_buffer(unsigned i,uint32_t length,uint32_t inline_len,uint32_t flags)
{
    struct mmal_msg msg={0};
    mmal_pending_buffer_t *p=&mmal.pending[i];
    msg.h.magic=MMAL_MAGIC; msg.h.type=MMAL_MSG_TYPE_BUFFER_TO_HOST;
    msg.u.buffer_from_host.drvbuf=(struct mmal_driver_buffer){MMAL_MAGIC,
        p->port->component_handle,p->port->port_handle,p->token};
    msg.u.buffer_from_host.buffer_header.length=length;
    msg.u.buffer_from_host.buffer_header.flags=flags;
    msg.u.buffer_from_host.payload_in_message=inline_len;
    memset(msg.u.buffer_from_host.short_data,0x5a,128);
    peer_message(VCHIQ_MSG_DATA,77,mmal.service->localport,&msg,24+sizeof(msg.u.buffer_from_host));
}
static void test_slots(void)
{
    uint32_t recycled;
    reset();
    vchiq_service_t *svc=&transport.service[0];
    svc->state=&transport; svc->localport=1; svc->remoteport=77;
    svc->srvstate=VCHIQ_SRVSTATE_OPEN; svc->callback=consume;
    transport.conn_state=VCHIQ_CONNSTATE_CONNECTED;
    peer_message(VCHIQ_MSG_DATA,77,1,"abc",3);
    retry_data=1;
    assert(!vchiq_poll(&transport)); assert(!transport.rx_pos && !delivered);
    retry_data=0;
    assert(!vchiq_poll(&transport)); assert(delivered==1);
    recycled=transport.remote->slot_queue_recycle;
    assert(recycled==31); /* Partial RX slot retains the baseline reference. */
    peer_pad(); assert(!vchiq_poll(&transport));
    assert(transport.remote->slot_queue_recycle==32);
    assert(transport.slot_info[2].use_count==transport.slot_info[2].release_count);
    for (unsigned i=0;i<200;i++) {
        peer_message(VCHIQ_MSG_DATA,77,1,"abc",3); peer_pad();
        assert(!vchiq_poll(&transport));
    }
    assert(delivered==201 && transport.remote->slot_queue_recycle==232);
    /* Fill all TX credits, verify RETRY, then let VC recycle and continue. */
    for (unsigned i=0;i<31;i++) assert(!vchiq_queue_message(svc,payload,sizeof(payload)));
    assert(vchiq_queue_message(svc,payload,sizeof(payload))==VCHIQ_RETRY);
    for (unsigned i=0;i<31;i++) {
        uint32_t r=transport.local->slot_queue_recycle;
        transport.local->slot_queue[r&63]=transport.local->slot_first+i;
        transport.local->slot_queue_recycle=r+1;
    }
    assert(!vchiq_queue_message(svc,payload,sizeof(payload)));
    assert(transport.tx_available==62);
    /* Mixed sizes force a padding header and a new TX slot. */
    assert(!vchiq_queue_message(svc,payload,4000));
    assert(!vchiq_queue_message(svc,payload,128));
    /* Published TX position wraps after 4 GiB; queue credits must wrap too. */
    transport.tx_pos=0xfffff000u; transport.tx_available=0x100001;
    transport.tx_recycle=transport.local->slot_queue_recycle;
    for (unsigned i=0;i<64;i++) transport.local->slot_queue[i]=34+(i%31);
    assert(!vchiq_queue_message(svc,payload,4088));
    assert(transport.tx_pos==0);
    assert(!vchiq_queue_message(svc,payload,4088));
    assert(vchiq_queue_message(svc,payload,4088)==VCHIQ_RETRY);
    puts("PASS: RX references/retry, 200 slot recycles, TX exhaustion/padding/reuse/wrap");
}
static void test_control_and_stream(void *data)
{
    uint32_t major,minor,min,value,size;
    mmal_component_t c;
    mmal_port_t input={0},out={0};
    mmal_buffer_t buffers[6]={0};
    reset(); auto_peer=1;
    assert(!vchiq_connect(&transport)); assert(!mmal_init(&mmal,&transport));
    assert(!mmal_get_version(&mmal,&major,&minor,&min));
    assert(major==15 && minor==7 && min==10);
    assert(!mmal_component_create(&mmal,"ril.video_decode",1,&c));
    assert(c.component_handle==0x123 && c.input_num==1 && c.output_num==1);
    assert(!mmal_port_info_get(&mmal,&c,MMAL_PORT_TYPE_INPUT,0,&input));
    assert(!mmal_port_info_get(&mmal,&c,MMAL_PORT_TYPE_OUTPUT,0,&out));
    input.format.encoding=MMAL_ENCODING_H264;
    assert(!mmal_port_info_set(&mmal,&input));
    assert(!mmal_port_enable(&mmal,&input)); assert(!mmal_port_enable(&mmal,&out));
    assert(!mmal_component_enable(&mmal,&c));
    value=1; assert(!mmal_port_parameter_set(&mmal,&out,MMAL_PARAMETER_ZERO_COPY,&value,4));
    assert(out.zero_copy==1);
    value=0; assert(!mmal_port_parameter_set(&mmal,&out,MMAL_PARAMETER_ZERO_COPY,&value,4));
    size=4; assert(!mmal_port_parameter_get(&mmal,&out,99,&value,&size));
    assert(value==0x11223344 && size==4);
    for (unsigned i=0;i<6;i++) {
        buffers[i].data=(uint8_t *)data+i*4096;
        buffers[i].size=4096; buffers[i].callback=buffer_done;
    }
    buffers[0].length=17;
    assert(!mmal_port_send_buffer(&mmal,&input,&buffers[0]));
    { /* Check the inline message actually contains the advertised bytes. */
        uint32_t pos=peer_rx,slot=transport.local->slot_queue[(pos>>12)&63];
        struct mmal_msg msg;
        memcpy(&msg,header(slot,pos&4095)->data,24+sizeof(msg.u.buffer_from_host));
        assert(msg.u.buffer_from_host.payload_in_message==17);
        assert(!memcmp(msg.u.buffer_from_host.short_data,data,17));
    }
    assert(!mmal_poll(&mmal));
    returned_buffer(0,0,0,0); assert(!mmal_poll(&mmal));
    assert(buffer_completions==1 && !last_buffer_status);
    buffers[0].length=131; buffers[0].offset=5;
    assert(!mmal_port_send_buffer(&mmal,&input,&buffers[0]));
    {
        uint32_t pos=peer_rx;
        struct mmal_msg msg={0};
        memcpy(&msg,header(transport.local->slot_queue[(pos>>12)&63],pos&4095)->data,
               24+sizeof(msg.u.buffer_from_host));
        assert(msg.u.buffer_from_host.buffer_header.offset==0);
    }
    assert(!mmal_poll(&mmal)); firmware_poll();
    assert(last_bulk_type==VCHIQ_MSG_BULK_TX && last_bulk_size==132);
    /* A buffer return may be parsed before bulk TX completion. It must remain
     * owned and use the original TX length for completion validation. */
    returned_buffer(0,0,0,0); assert(!mmal_poll(&mmal));
    assert(buffer_completions==1);
    int32_t actual=132;
    peer_message(VCHIQ_MSG_BULK_TX_DONE,77,1,&actual,4);
    assert(!mmal_poll(&mmal));
    assert(buffer_completions==2 && !last_buffer_status);
    for (unsigned i=0;i<5;i++) assert(!mmal_port_send_buffer(&mmal,&out,&buffers[i]));
    assert(!mmal_poll(&mmal));
    /* Five receives, four descriptor credits: RETRY must not lose the fifth. */
    for (unsigned i=0;i<5;i++) returned_buffer(i,36,0,0);
    assert(!mmal_poll(&mmal)); firmware_poll();
    assert(rx_requests==4);
    actual=36;
    peer_message(VCHIQ_MSG_BULK_RX_DONE,77,1,&actual,4);
    assert(!mmal_poll(&mmal)); firmware_poll(); assert(rx_requests==5);
    for (unsigned i=0;i<4;i++) peer_message(VCHIQ_MSG_BULK_RX_DONE,77,1,&actual,4);
    assert(!mmal_poll(&mmal)); assert(buffer_completions==7);
    assert(!mmal_port_send_buffer(&mmal,&out,&buffers[0]));
    returned_buffer(0,9,9,0); assert(!mmal_poll(&mmal));
    assert(!memcmp(data,"ZZZZZZZZZ",9) && buffers[0].length==9);
    assert(!mmal_port_send_buffer(&mmal,&out,&buffers[0]));
    returned_buffer(0,0,0,MMAL_BUFFER_HEADER_FLAG_EOS);
    assert(!mmal_poll(&mmal)); firmware_poll(); assert(last_bulk_size==8);
    actual=8; peer_message(VCHIQ_MSG_BULK_RX_DONE,77,1,&actual,4);
    assert(!mmal_poll(&mmal));
    { struct mmal_msg event={0};
      event.h.magic=MMAL_MAGIC; event.h.type=MMAL_MSG_TYPE_EVENT_TO_HOST;
      event.u.event_to_host.cmd=MMAL_EVENT_FORMAT_CHANGED;
      event.u.event_to_host.length=sizeof(struct mmal_msg_event_format_changed);
      peer_message(VCHIQ_MSG_DATA,77,1,&event,24+sizeof(event.u.event_to_host));
      event.u.event_to_host.cmd=MMAL_EVENT_EOS; event.u.event_to_host.length=8;
      peer_message(VCHIQ_MSG_DATA,77,1,&event,24+sizeof(event.u.event_to_host));
      event.u.event_to_host.cmd=MMAL_EVENT_ERROR; event.u.event_to_host.length=4;
      value=7; memcpy(event.u.event_to_host.data,&value,4);
      peer_message(VCHIQ_MSG_DATA,77,1,&event,24+sizeof(event.u.event_to_host));
      assert(!mmal_poll(&mmal)); assert(mmal.format_changed==1 && mmal.eos==1 && mmal.event_error==7);
    }
    buffers[0].length=0; buffers[0].offset=0; buffers[0].flags=MMAL_BUFFER_HEADER_FLAG_EOS;
    assert(!mmal_port_send_buffer(&mmal,&input,&buffers[0]));
    assert(!mmal_poll(&mmal)); firmware_poll();
    assert(last_bulk_type==VCHIQ_MSG_BULK_TX && last_bulk_size==8);
    actual=8; peer_message(VCHIQ_MSG_BULK_TX_DONE,77,1,&actual,4);
    returned_buffer(0,0,0,0); assert(!mmal_poll(&mmal));
    assert(request_count[MMAL_MSG_TYPE_BUFFER_FROM_HOST_ZEROLEN]==1);
    assert(!mmal_port_flush(&mmal,&input));
    assert(request_count[MMAL_MSG_TYPE_PORT_FLUSH]==1 && !flush_waiting);
    assert(!mmal_port_flush(&mmal,&out));
    assert(!mmal_port_connect(&mmal,&input,&out));
    assert(!mmal_port_disable(&mmal,&input)); assert(!mmal_port_disable(&mmal,&out));
    assert(!mmal_component_disable(&mmal,&c)); assert(!mmal_component_destroy(&mmal,&c));
    assert(!c.component_handle);
    assert(!vchiq_close_service(mmal.service));
    puts("PASS: CONNECT/OPEN, all control RPCs, inline/padded TX, ordered RX backpressure, EOS TX/RX, bulk flush/events");
}
static void test_fragments(void *data)
{
    reset();
    vchiq_service_t *svc=&transport.service[0];
    svc->state=&transport; svc->localport=1; svc->remoteport=77; svc->srvstate=VCHIQ_SRVSTATE_OPEN;
    transport.conn_state=VCHIQ_CONNSTATE_CONNECTED;
    uint8_t *buf=(uint8_t *)data+5;
    int32_t actual=50;
    assert(!vchiq_bulk_receive(svc,buf,((uint32_t)(uintptr_t)buf)|0x40000000u,64,bulk_done,&actual));
    vchiq_bulk_t *b=&svc->bulk[1].entry[0];
    struct pagelist *p=(struct pagelist *)((uint8_t *)transport.pagelists.cpu+b->descriptor*16);
    assert(p->type==PAGELIST_READ_WITH_FRAGMENTS+b->descriptor && p->offset==5);
    assert((p->addrs[0]&0xc0000000u)==0x40000000u); /* Preserve the supplied alias. */
    uint8_t *frag=(uint8_t *)transport.memory.cpu+TOTAL_SLOTS*4096+b->descriptor*64;
    memset(buf,0xcc,64); memset(frag,0xaa,32); memset(frag+32,0xbb,32);
    peer_message(VCHIQ_MSG_BULK_RX_DONE,77,1,&actual,4); assert(!vchiq_poll(&transport));
    for (unsigned i=0;i<27;i++) assert(buf[i]==0xaa);
    for (unsigned i=27;i<50;i++) assert(buf[i]==0xbb);
    for (unsigned i=50;i<64;i++) assert(buf[i]==0xcc);
    assert(bulk_completions==1);
    puts("PASS: pagelist DMA alias, receive fragments, short actual length, completion ownership");
}
static void test_failures_and_zero_copy(void *data)
{
    uint32_t major,minor,min;
    mmal_buffer_t b={0};
    mmal_port_t out={0};
    reset(); auto_peer=1;
    assert(!vchiq_connect(&transport) && !mmal_init(&mmal,&transport));
    auto_peer=0;
    assert(mmal_get_version(&mmal,&major,&minor,&min)==MMAL_ERROR_TIMEOUT);
    assert(!mmal.rpc_busy);
    auto_peer=1;
    assert(!mmal_get_version(&mmal,&major,&minor,&min)); /* Discard the late reply. */
    out.component_handle=0x123; out.port_handle=0x203;
    out.type=MMAL_PORT_TYPE_OUTPUT; out.port.is_enabled=1; out.zero_copy=1;
    b.data=data; b.size=4096; b.vc_handle=0x12345678; b.callback=buffer_done;
    assert(!mmal_port_send_buffer(&mmal,&out,&b));
    {
        uint32_t pos=peer_rx;
        struct mmal_msg msg={0};
        memcpy(&msg,header(transport.local->slot_queue[(pos>>12)&63],pos&4095)->data,
               24+sizeof(msg.u.buffer_from_host));
        assert(msg.u.buffer_from_host.is_zero_copy==1);
        assert(msg.u.buffer_from_host.buffer_header.data==b.vc_handle);
        assert(!msg.u.buffer_from_host.payload_in_message);
    }
    /* A peer CLOSE safely aborts and returns buffers even if MMAL has not
     * received their BUFFER_TO_HOST notifications yet. */
    int before=buffer_completions;
    peer_message(VCHIQ_MSG_CLOSE,77,1,0,0);
    assert(mmal_poll(&mmal)<0);
    assert(buffer_completions==before+1 && last_buffer_status<0);
    reset();
    peer_message(VCHIQ_MSG_PADDING,0,0,0,0);
    header(transport.remote->slot_first,0)->size=4096;
    assert(vchiq_poll(&transport)<0 && transport.error);
    reset();
    vchiq_service_t *svc=&transport.service[0];
    svc->state=&transport; svc->srvstate=VCHIQ_SRVSTATE_OPEN;
    svc->localport=1; svc->remoteport=77;
    int32_t actual=4;
    peer_message(VCHIQ_MSG_BULK_RX_DONE,77,1,&actual,4);
    assert(vchiq_poll(&transport)<0); /* Unsolicited completion. */
    puts("PASS: RPC timeout/late reply, zero-copy handle, close ownership, malformed frame/completion");
}
int main(void)
{
    /* Host pointer can be above 4 GiB; its low 32 bits model physical RAM.
     * Reserve a predictable low-32-bit address without mapping device memory. */
    void *data=mmap((void *)(uintptr_t)0x510000000ull,65536,PROT_READ|PROT_WRITE,
                    MAP_PRIVATE|MAP_ANON|MAP_FIXED,-1,0);
    assert(data!=MAP_FAILED);
    memset(data,0x45,65536);
    test_slots(); test_control_and_stream(data); test_fragments(data);
    test_failures_and_zero_copy(data);
    reset(); auto_peer=1; assert(!vchiq_connect(&transport)); reject_open=1;
    assert(mmal_init(&mmal,&transport)<0);
    assert(!transport.error);
    puts("PASS: rejected service OPEN fails without corrupting transport");
    mbox_free(&transport.memory); mbox_free(&transport.pagelists);
    assert(!munmap(data,65536));
    return 0;
}
