#ifndef VPU8_MMAL_H
#define VPU8_MMAL_H
#include "vchiq.h"
#include "mmal-wire.h"
#define MMAL_BUFFERS 16
#define MMAL_EVENTS 16
#define MMAL_ERROR_TIMEOUT (-100)
#define MMAL_ERROR_PROTOCOL (-101)
#define MMAL_ERROR_ARGUMENT (-102)
#define MMAL_ERROR_BUSY (-103)

typedef struct mmal_state mmal_state_t;
typedef struct {
    uint32_t component_handle, input_num, output_num, clock_num, client_component;
} mmal_component_t;
typedef struct {
    uint32_t component_handle, port_handle, type, index, zero_copy, bulk_sent;
    struct mmal_port port;
    struct mmal_es_format format;
    union mmal_es_specific_format es;
    uint8_t extradata[MMAL_FORMAT_EXTRADATA_MAX_SIZE];
} mmal_port_t;
typedef struct mmal_buffer mmal_buffer_t;
typedef void (*mmal_buffer_fn)(void *, mmal_buffer_t *, int status);
typedef void (*mmal_event_fn)(void *, const struct mmal_msg_event_to_host *);
/* All callbacks run within mmal_poll; do not issue synchronous RPCs there.
 * Buffers and data stay live until callback. size includes any 4-byte bulk
 * receive padding. bus may be zero for identity-mapped ARM RAM.
 * Zero copy uses a native firmware allocation handle (e.g. mbox_buf.handle),
 * never a CPU or bus address, after enabling MMAL_PARAMETER_ZERO_COPY. */
struct mmal_buffer {
    void *data;
    uint32_t bus, size, length, offset, flags, cmd, vc_handle;
    int64_t pts, dts;
    mmal_buffer_fn callback;
    void *userdata;
};
typedef struct {
    mmal_state_t *owner;
    mmal_buffer_t *buffer;
    mmal_port_t *port;
    uint32_t token, tx_order, rx_order, tx_size, tx_offset;
    int active, tx_pending, tx_busy, rx_pending, rx_busy, returned, status;
    struct mmal_msg_buffer_from_host reply;
} mmal_pending_buffer_t;
struct mmal_state {
    vchiq_state_t *vchiq;
    vchiq_service_t *service;
    uint32_t next_context, waiting_context, waiting_type, reply_size;
    uint32_t next_tx_order, next_rx_order, event_read, event_write;
    uint32_t version_major, version_minor, rpc_bulk_order;
    int rpc_bulk_pending, rpc_bulk_busy, rpc_bulk_status;
    int rpc_busy, reply_ready, polling, error;
    struct mmal_msg reply;
    struct mmal_msg_event_to_host events[MMAL_EVENTS];
    struct mmal_msg_event_to_host last_event;
    uint32_t format_changed, eos, event_error;
    mmal_event_fn event_callback;
    void *event_userdata;
    mmal_pending_buffer_t pending[MMAL_BUFFERS];
};
int mmal_init(mmal_state_t *, vchiq_state_t *);
int mmal_poll(mmal_state_t *);
int mmal_get_version(mmal_state_t *, uint32_t *major, uint32_t *minor, uint32_t *minimum);
int mmal_component_create(mmal_state_t *, const char *, uint32_t client_id, mmal_component_t *);
int mmal_component_enable(mmal_state_t *, const mmal_component_t *);
int mmal_component_disable(mmal_state_t *, const mmal_component_t *);
int mmal_component_destroy(mmal_state_t *, mmal_component_t *);
int mmal_port_info_get(mmal_state_t *, const mmal_component_t *, uint32_t type, uint32_t index, mmal_port_t *);
int mmal_port_info_set(mmal_state_t *, mmal_port_t *);
int mmal_port_enable(mmal_state_t *, mmal_port_t *);
int mmal_port_disable(mmal_state_t *, mmal_port_t *);
int mmal_port_flush(mmal_state_t *, mmal_port_t *);
int mmal_port_connect(mmal_state_t *, mmal_port_t *source, const mmal_port_t *destination);
/* value excludes the MMAL parameter id/size header; sizes are bytes. */
int mmal_port_parameter_set(mmal_state_t *, mmal_port_t *, uint32_t id, const void *value, uint32_t size);
int mmal_port_parameter_get(mmal_state_t *, const mmal_port_t *, uint32_t id, void *value, uint32_t *size);
int mmal_port_send_buffer(mmal_state_t *, mmal_port_t *, mmal_buffer_t *);
#endif
