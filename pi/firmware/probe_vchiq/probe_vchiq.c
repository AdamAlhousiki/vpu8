#include "rpi.h"
#include "mmal.h"

/* Large state belongs in BSS, not the boot stack. */
static vchiq_state_t transport;
static mmal_state_t mmal;
static mmal_component_t decoder;
static mmal_port_t input, out_port;
static void check(int result, const char *step)
{
    if (!result) return;
    printk("PROBE_VCHIQ: FAIL %s: status=%d transport=%d rx=%x tx=%x peer_tx=%x bells=%x\n",
           step,result,transport.error,transport.rx_pos,transport.tx_pos,
           transport.remote ? transport.remote->tx_pos : 0,transport.bells);
    clean_reboot();
}
static void print_port(const char *name, const mmal_port_t *p)
{
    printk("%s: handle=%x type=%u index=%u enabled=%u encoding=%x %ux%u flags=%x\n",
           name,p->port_handle,p->type,p->index,p->port.is_enabled,
           p->format.encoding,p->es.video.width,p->es.video.height,p->format.flags);
    printk("  buffers min=%u/%u recommended=%u/%u current=%u/%u align=%u\n",
           p->port.buffer_num_min,p->port.buffer_size_min,
           p->port.buffer_num_recommended,p->port.buffer_size_recommended,
           p->port.buffer_num,p->port.buffer_size,p->port.buffer_alignment_min);
}
static void buffer_requirements(mmal_port_t *p)
{
    p->port.buffer_num=p->port.buffer_num_recommended;
    if (p->port.buffer_num<p->port.buffer_num_min) p->port.buffer_num=p->port.buffer_num_min;
    p->port.buffer_size=p->port.buffer_size_recommended;
    if (p->port.buffer_size<p->port.buffer_size_min) p->port.buffer_size=p->port.buffer_size_min;
}
void notmain(void)
{
    uint32_t vc_base,vc_size,major,minor,minimum;
    /* The probe leaves the MMU and data cache off, as required by the shared
     * memory identity mappings. Check both the image and the 1..5 MiB heap. */
    check(mbox_vc_mem(&vc_base,&vc_size),"query VC memory");
    printk("VC memory: base=%x size=%x image_end=%x\n",vc_base,vc_size,(unsigned)program_end());
    if (vc_base < 5u*1024*1024 || (uintptr_t)program_end()>=1024*1024)
        check(-1,"image/heap/VC memory overlap");
    kmalloc_init(4);
    check(vchiq_init(&transport),"vchiq_init");
    printk("VCHIQ slots: cpu=%x bus=%x bytes=%u\n",(unsigned)transport.memory.cpu,
           transport.memory.bus,transport.memory.size);
    check(vchiq_connect(&transport),"vchiq_connect");
    printk("VCHIQ connected: state=%d peer version=%u min=%u initialised=%u slots=%u..%u\n",
           transport.conn_state,(unsigned)transport.zero->version,
           (unsigned)transport.zero->version_min,transport.remote->initialised,
           transport.remote->slot_first,transport.remote->slot_last);
    check(mmal_init(&mmal,&transport),"mmal_init");
    printk("MMAL service: local=%u remote=%u peer_version=%u\n",
           mmal.service->localport,mmal.service->remoteport,mmal.service->peer_version);
    check(mmal_get_version(&mmal,&major,&minor,&minimum),"mmal_get_version");
    printk("MMAL version: major=%u minor=%u minimum=%u\n",major,minor,minimum);
    check(mmal_component_create(&mmal,"ril.video_decode",1,&decoder),"component_create");
    printk("Decoder: component_handle=%x input_num=%u output_num=%u clock_num=%u\n",
           decoder.component_handle,decoder.input_num,decoder.output_num,decoder.clock_num);
    if (!decoder.input_num || !decoder.output_num) check(-1,"decoder missing ports");
    check(mmal_port_info_get(&mmal,&decoder,MMAL_PORT_TYPE_INPUT,0,&input),"input defaults");
    check(mmal_port_info_get(&mmal,&decoder,MMAL_PORT_TYPE_OUTPUT,0,&out_port),"output defaults");
    print_port("input defaults",&input); print_port("output defaults",&out_port);
    input.format.encoding=MMAL_ENCODING_H264;
    input.format.encoding_variant=0;
    input.format.flags=MMAL_ES_FORMAT_FLAG_FRAMED;
    input.es.video.width=64; input.es.video.height=64;
    input.es.video.crop=(struct mmal_rect){0,0,64,64};
    input.es.video.frame_rate=(struct s32_fract){0,1};
    input.es.video.par=(struct s32_fract){1,1};
    input.format.extradata_size=0;
    buffer_requirements(&input);
    check(mmal_port_info_set(&mmal,&input),"set input H264");
    check(mmal_port_info_get(&mmal,&decoder,MMAL_PORT_TYPE_OUTPUT,0,&out_port),"output after input");
    print_port("output after input",&out_port);
    out_port.format.encoding=MMAL_ENCODING_I420;
    out_port.format.encoding_variant=0;
    out_port.es.video.width=64; out_port.es.video.height=64;
    out_port.es.video.crop=(struct mmal_rect){0,0,64,64};
    buffer_requirements(&out_port);
    if (out_port.port.buffer_size < 64u*64u*3u/2u) out_port.port.buffer_size=64u*64u*3u/2u;
    check(mmal_port_info_set(&mmal,&out_port),"set output I420");
    /* Re-read sizes may increase after committing the format. */
    buffer_requirements(&input); buffer_requirements(&out_port);
    check(mmal_port_enable(&mmal,&input),"enable input");
    check(mmal_port_enable(&mmal,&out_port),"enable output");
    check(mmal_component_enable(&mmal,&decoder),"enable decoder");
    print_port("input configured",&input); print_port("output configured",&out_port);
    printk("PROBE_VCHIQ: PASS\n");
    clean_reboot();
}
