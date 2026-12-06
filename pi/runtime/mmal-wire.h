/* Wire definitions adapted verbatim from the Linux reference headers in
 * docs/vc04_ref. Original SPDX/copyright notices are retained below.
 * Only Linux includes/types have been replaced; no wire fields are changed. */
#ifndef VPU8_MMAL_WIRE_H
#define VPU8_MMAL_WIRE_H
#include <stdint.h>
#include <stddef.h>
#define BIT(n) (1u << (n))
struct s32_fract { int32_t numerator, denominator; };
#define MMAL_FORMAT_EXTRADATA_MAX_SIZE 128

/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Broadcom BCM2835 V4L2 driver
 *
 * Copyright © 2013 Raspberry Pi (Trading) Ltd.
 *
 * Authors: Vincent Sanders @ Collabora
 *          Dave Stevenson @ Broadcom
 *		(now dave.stevenson@raspberrypi.org)
 *          Simon Mellor @ Broadcom
 *          Luke Diamand @ Broadcom
 */

#ifndef MMAL_MSG_COMMON_H
#define MMAL_MSG_COMMON_H


enum mmal_msg_status {
	MMAL_MSG_STATUS_SUCCESS = 0, /**< Success */
	MMAL_MSG_STATUS_ENOMEM,      /**< Out of memory */
	MMAL_MSG_STATUS_ENOSPC,      /**< Out of resources other than memory */
	MMAL_MSG_STATUS_EINVAL,      /**< Argument is invalid */
	MMAL_MSG_STATUS_ENOSYS,      /**< Function not implemented */
	MMAL_MSG_STATUS_ENOENT,      /**< No such file or directory */
	MMAL_MSG_STATUS_ENXIO,       /**< No such device or address */
	MMAL_MSG_STATUS_EIO,         /**< I/O error */
	MMAL_MSG_STATUS_ESPIPE,      /**< Illegal seek */
	MMAL_MSG_STATUS_ECORRUPT,    /**< Data is corrupt \attention */
	MMAL_MSG_STATUS_ENOTREADY,   /**< Component is not ready */
	MMAL_MSG_STATUS_ECONFIG,     /**< Component is not configured */
	MMAL_MSG_STATUS_EISCONN,     /**< Port is already connected */
	MMAL_MSG_STATUS_ENOTCONN,    /**< Port is disconnected */
	MMAL_MSG_STATUS_EAGAIN,      /**< Resource temporarily unavailable. */
	MMAL_MSG_STATUS_EFAULT,      /**< Bad address */
};

struct mmal_rect {
	int32_t x;      /**< x coordinate (from left) */
	int32_t y;      /**< y coordinate (from top) */
	int32_t width;  /**< width */
	int32_t height; /**< height */
};

#endif /* MMAL_MSG_COMMON_H */

/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Broadcom BCM2835 V4L2 driver
 *
 * Copyright © 2013 Raspberry Pi (Trading) Ltd.
 *
 * Authors: Vincent Sanders @ Collabora
 *          Dave Stevenson @ Broadcom
 *		(now dave.stevenson@raspberrypi.org)
 *          Simon Mellor @ Broadcom
 *          Luke Diamand @ Broadcom
 */

#ifndef MMAL_MSG_FORMAT_H
#define MMAL_MSG_FORMAT_H



/* MMAL_ES_FORMAT_T */

struct mmal_audio_format {
	uint32_t channels;		/* Number of audio channels */
	uint32_t sample_rate;	/* Sample rate */

	uint32_t bits_per_sample;	/* Bits per sample */
	uint32_t block_align;	/* Size of a block of data */
};

struct mmal_video_format {
	uint32_t width;		/* Width of frame in pixels */
	uint32_t height;		/* Height of frame in rows of pixels */
	struct mmal_rect crop;	/* Visible region of the frame */
	struct s32_fract frame_rate;	/* Frame rate */
	struct s32_fract par;		/* Pixel aspect ratio */

	/*
	 * FourCC specifying the color space of the video stream. See the
	 * MmalColorSpace "pre-defined color spaces" for some examples.
	 */
	uint32_t color_space;
};

struct mmal_subpicture_format {
	uint32_t x_offset;
	uint32_t y_offset;
};

union mmal_es_specific_format {
	struct mmal_audio_format audio;
	struct mmal_video_format video;
	struct mmal_subpicture_format subpicture;
};

/* The elementary stream will already be framed */
#define MMAL_ES_FORMAT_FLAG_FRAMED				BIT(0)
/*
 * For column formats we ideally want to pass in the column stride. This hasn't
 * been the past behaviour, so require a new flag to be set should
 * es->video.width be the column stride (in lines) instead of an ignored width
 * value.
 */
#define MMAL_ES_FORMAT_FLAG_COL_FMTS_WIDTH_IS_COL_STRIDE	BIT(1)

/* Definition of an elementary stream format (MMAL_ES_FORMAT_T) */
struct mmal_es_format_local {
	uint32_t type;	/* enum mmal_es_type */

	uint32_t encoding;	/* FourCC specifying encoding of the elementary
			 * stream.
			 */
	uint32_t encoding_variant;	/* FourCC specifying the specific
				 * encoding variant of the elementary
				 * stream.
				 */

	union mmal_es_specific_format *es;	/* Type specific
						 * information for the
						 * elementary stream
						 */

	uint32_t bitrate;	/* Bitrate in bits per second */
	uint32_t flags;	/* Flags describing properties of the elementary
			 * stream.
			 */

	uint32_t extradata_size;	/* Size of the codec specific data */
	uint8_t  *extradata;		/* Codec specific data */
};

/* Remote definition of an elementary stream format (MMAL_ES_FORMAT_T) */
struct mmal_es_format {
	uint32_t type;	/* enum mmal_es_type */

	uint32_t encoding;	/* FourCC specifying encoding of the elementary
			 * stream.
			 */
	uint32_t encoding_variant;	/* FourCC specifying the specific
				 * encoding variant of the elementary
				 * stream.
				 */

	uint32_t es;	/* Type specific
		 * information for the
		 * elementary stream
		 */

	uint32_t bitrate;	/* Bitrate in bits per second */
	uint32_t flags;	/* Flags describing properties of the elementary
			 * stream.
			 */

	uint32_t extradata_size;	/* Size of the codec specific data */
	uint32_t extradata;		/* Codec specific data */
};

#endif /* MMAL_MSG_FORMAT_H */

/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Broadcom BCM2835 V4L2 driver
 *
 * Copyright © 2013 Raspberry Pi (Trading) Ltd.
 *
 * Authors: Vincent Sanders @ Collabora
 *          Dave Stevenson @ Broadcom
 *		(now dave.stevenson@raspberrypi.org)
 *          Simon Mellor @ Broadcom
 *          Luke Diamand @ Broadcom
 */

/* MMAL_PORT_TYPE_T */
enum mmal_port_type {
	MMAL_PORT_TYPE_UNKNOWN = 0,	/* Unknown port type */
	MMAL_PORT_TYPE_CONTROL,		/* Control port */
	MMAL_PORT_TYPE_INPUT,		/* Input port */
	MMAL_PORT_TYPE_OUTPUT,		/* Output port */
	MMAL_PORT_TYPE_CLOCK,		/* Clock port */
};

/* The port is pass-through and doesn't need buffer headers allocated */
#define MMAL_PORT_CAPABILITY_PASSTHROUGH                       0x01
/*
 *The port wants to allocate the buffer payloads.
 * This signals a preference that payload allocation should be done
 * on this port for efficiency reasons.
 */
#define MMAL_PORT_CAPABILITY_ALLOCATION                        0x02
/*
 * The port supports format change events.
 * This applies to input ports and is used to let the client know
 * whether the port supports being reconfigured via a format
 * change event (i.e. without having to disable the port).
 */
#define MMAL_PORT_CAPABILITY_SUPPORTS_EVENT_FORMAT_CHANGE      0x04

/*
 * mmal port structure (MMAL_PORT_T)
 *
 * most elements are informational only, the pointer values for
 * interogation messages are generally provided as additional
 * structures within the message. When used to set values only the
 * buffer_num, buffer_size and userdata parameters are writable.
 */
struct mmal_port {
	uint32_t priv;	/* Private member used by the framework */
	uint32_t name;	/* Port name. Used for debugging purposes (RO) */

	uint32_t type;	/* Type of the port (RO) enum mmal_port_type */
	uint16_t index;	/* Index of the port in its type list (RO) */
	uint16_t index_all;	/* Index of the port in the list of all ports (RO) */

	uint32_t is_enabled;	/* Indicates whether the port is enabled or not (RO) */
	uint32_t format;	/* Format of the elementary stream */

	uint32_t buffer_num_min;	/* Minimum number of buffers the port
				 *   requires (RO).  This is set by the
				 *   component.
				 */

	uint32_t buffer_size_min;	/* Minimum size of buffers the port
				 * requires (RO).  This is set by the
				 * component.
				 */

	uint32_t buffer_alignment_min;/* Minimum alignment requirement for
				  * the buffers (RO).  A value of
				  * zero means no special alignment
				  * requirements.  This is set by the
				  * component.
				  */

	uint32_t buffer_num_recommended;	/* Number of buffers the port
					 * recommends for optimal
					 * performance (RO).  A value of
					 * zero means no special
					 * recommendation.  This is set
					 * by the component.
					 */

	uint32_t buffer_size_recommended;	/* Size of buffers the port
					 * recommends for optimal
					 * performance (RO).  A value of
					 * zero means no special
					 * recommendation.  This is set
					 * by the component.
					 */

	uint32_t buffer_num;	/* Actual number of buffers the port will use.
			 * This is set by the client.
			 */

	uint32_t buffer_size; /* Actual maximum size of the buffers that
			  * will be sent to the port. This is set by
			  * the client.
			  */

	uint32_t component;	/* Component this port belongs to (Read Only) */

	uint32_t userdata;	/* Field reserved for use by the client */

	uint32_t capabilities;	/* Flags describing the capabilities of a
				 * port (RO).  Bitwise combination of \ref
				 * portcapabilities "Port capabilities"
				 * values.
				 */
};

/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Broadcom BCM2835 V4L2 driver
 *
 * Copyright © 2013 Raspberry Pi (Trading) Ltd.
 *
 * Authors: Vincent Sanders @ Collabora
 *          Dave Stevenson @ Broadcom
 *		(now dave.stevenson@raspberrypi.org)
 *          Simon Mellor @ Broadcom
 *          Luke Diamand @ Broadcom
 */

/*
 * all the data structures which serialise the MMAL protocol. note
 * these are directly mapped onto the recived message data.
 *
 * BEWARE: They seem to *assume* pointers are uint32_t and that there is no
 * structure padding!
 *
 * NOTE: this implementation uses kernel types to ensure sizes. Rather
 * than assigning values to enums to force their size the
 * implementation uses fixed size types and not the enums (though the
 * comments have the actual enum type
 */
#ifndef MMAL_MSG_H
#define MMAL_MSG_H

#define VC_MMAL_VER 15
#define VC_MMAL_MIN_VER 10

/* max total message size is 512 bytes */
#define MMAL_MSG_MAX_SIZE 512
/* with six 32bit header elements max payload is therefore 488 bytes */
#define MMAL_MSG_MAX_PAYLOAD 488


enum mmal_msg_type {
	MMAL_MSG_TYPE_QUIT = 1,
	MMAL_MSG_TYPE_SERVICE_CLOSED,
	MMAL_MSG_TYPE_GET_VERSION,
	MMAL_MSG_TYPE_COMPONENT_CREATE,
	MMAL_MSG_TYPE_COMPONENT_DESTROY,	/* 5 */
	MMAL_MSG_TYPE_COMPONENT_ENABLE,
	MMAL_MSG_TYPE_COMPONENT_DISABLE,
	MMAL_MSG_TYPE_PORT_INFO_GET,
	MMAL_MSG_TYPE_PORT_INFO_SET,
	MMAL_MSG_TYPE_PORT_ACTION,		/* 10 */
	MMAL_MSG_TYPE_BUFFER_FROM_HOST,
	MMAL_MSG_TYPE_BUFFER_TO_HOST,
	MMAL_MSG_TYPE_GET_STATS,
	MMAL_MSG_TYPE_PORT_PARAMETER_SET,
	MMAL_MSG_TYPE_PORT_PARAMETER_GET,	/* 15 */
	MMAL_MSG_TYPE_EVENT_TO_HOST,
	MMAL_MSG_TYPE_GET_CORE_STATS_FOR_PORT,
	MMAL_MSG_TYPE_OPAQUE_ALLOCATOR,
	MMAL_MSG_TYPE_CONSUME_MEM,
	MMAL_MSG_TYPE_LMK,			/* 20 */
	MMAL_MSG_TYPE_OPAQUE_ALLOCATOR_DESC,
	MMAL_MSG_TYPE_DRM_GET_LHS32,
	MMAL_MSG_TYPE_DRM_GET_TIME,
	MMAL_MSG_TYPE_BUFFER_FROM_HOST_ZEROLEN,
	MMAL_MSG_TYPE_PORT_FLUSH,		/* 25 */
	MMAL_MSG_TYPE_HOST_LOG,
	MMAL_MSG_TYPE_MSG_LAST
};

/* port action request messages differ depending on the action type */
enum mmal_msg_port_action_type {
	MMAL_MSG_PORT_ACTION_TYPE_UNKNOWN = 0,	/* Unknown action */
	MMAL_MSG_PORT_ACTION_TYPE_ENABLE,	/* Enable a port */
	MMAL_MSG_PORT_ACTION_TYPE_DISABLE,	/* Disable a port */
	MMAL_MSG_PORT_ACTION_TYPE_FLUSH,	/* Flush a port */
	MMAL_MSG_PORT_ACTION_TYPE_CONNECT,	/* Connect ports */
	MMAL_MSG_PORT_ACTION_TYPE_DISCONNECT,	/* Disconnect ports */
	MMAL_MSG_PORT_ACTION_TYPE_SET_REQUIREMENTS, /* Set buffer requirements*/
};

struct mmal_msg_header {
	uint32_t magic;
	uint32_t type;	/* enum mmal_msg_type */

	/* Opaque handle to the control service */
	uint32_t control_service;

	uint32_t context;	/* a uint32_t per message context */
	uint32_t status;	/* The status of the vchiq operation */
	uint32_t padding;
};

/* Send from VC to host to report version */
struct mmal_msg_version {
	uint32_t flags;
	uint32_t major;
	uint32_t minor;
	uint32_t minimum;
};

/* request to VC to create component */
struct mmal_msg_component_create {
	uint32_t client_component;	/* component context */
	char name[128];
	uint32_t pid;		/* For debug */
};

/* reply from VC to component creation request */
struct mmal_msg_component_create_reply {
	uint32_t status;	/* enum mmal_msg_status - how does this differ to
			 * the one in the header?
			 */
	uint32_t component_handle; /* VideoCore handle for component */
	uint32_t input_num;        /* Number of input ports */
	uint32_t output_num;       /* Number of output ports */
	uint32_t clock_num;        /* Number of clock ports */
};

/* request to VC to destroy a component */
struct mmal_msg_component_destroy {
	uint32_t component_handle;
};

struct mmal_msg_component_destroy_reply {
	uint32_t status; /* The component destruction status */
};

/* request and reply to VC to enable a component */
struct mmal_msg_component_enable {
	uint32_t component_handle;
};

struct mmal_msg_component_enable_reply {
	uint32_t status; /* The component enable status */
};

/* request and reply to VC to disable a component */
struct mmal_msg_component_disable {
	uint32_t component_handle;
};

struct mmal_msg_component_disable_reply {
	uint32_t status; /* The component disable status */
};

/* request to VC to get port information */
struct mmal_msg_port_info_get {
	uint32_t component_handle;  /* component handle port is associated with */
	uint32_t port_type;         /* enum mmal_msg_port_type */
	uint32_t index;             /* port index to query */
};

/* reply from VC to get port info request */
struct mmal_msg_port_info_get_reply {
	uint32_t status;		/* enum mmal_msg_status */
	uint32_t component_handle;	/* component handle port is associated with */
	uint32_t port_type;		/* enum mmal_msg_port_type */
	uint32_t port_index;		/* port indexed in query */
	int32_t found;		/* unused */
	uint32_t port_handle;	/* Handle to use for this port */
	struct mmal_port port;
	struct mmal_es_format format; /* elementary stream format */
	union mmal_es_specific_format es; /* es type specific data */
	uint8_t extradata[MMAL_FORMAT_EXTRADATA_MAX_SIZE]; /* es extra data */
};

/* request to VC to set port information */
struct mmal_msg_port_info_set {
	uint32_t component_handle;
	uint32_t port_type;		/* enum mmal_msg_port_type */
	uint32_t port_index;		/* port indexed in query */
	struct mmal_port port;
	struct mmal_es_format format;
	union mmal_es_specific_format es;
	uint8_t extradata[MMAL_FORMAT_EXTRADATA_MAX_SIZE];
};

/* reply from VC to port info set request */
struct mmal_msg_port_info_set_reply {
	uint32_t status;
	uint32_t component_handle;	/* component handle port is associated with */
	uint32_t port_type;		/* enum mmal_msg_port_type */
	uint32_t index;		/* port indexed in query */
	int32_t found;		/* unused */
	uint32_t port_handle;	/* Handle to use for this port */
	struct mmal_port port;
	struct mmal_es_format format;
	union mmal_es_specific_format es;
	uint8_t extradata[MMAL_FORMAT_EXTRADATA_MAX_SIZE];
};

/* port action requests that take a mmal_port as a parameter */
struct mmal_msg_port_action_port {
	uint32_t component_handle;
	uint32_t port_handle;
	uint32_t action;		/* enum mmal_msg_port_action_type */
	struct mmal_port port;
};

/* port action requests that take handles as a parameter */
struct mmal_msg_port_action_handle {
	uint32_t component_handle;
	uint32_t port_handle;
	uint32_t action;		/* enum mmal_msg_port_action_type */
	uint32_t connect_component_handle;
	uint32_t connect_port_handle;
};

struct mmal_msg_port_action_reply {
	uint32_t status;	/* The port action operation status */
};

/* MMAL buffer transfer */

/* Size of space reserved in a buffer message for short messages. */
#define MMAL_VC_SHORT_DATA 128

/* Signals that the current payload is the end of the stream of data */
#define MMAL_BUFFER_HEADER_FLAG_EOS                    BIT(0)
/* Signals that the start of the current payload starts a frame */
#define MMAL_BUFFER_HEADER_FLAG_FRAME_START            BIT(1)
/* Signals that the end of the current payload ends a frame */
#define MMAL_BUFFER_HEADER_FLAG_FRAME_END              BIT(2)
/* Signals that the current payload contains only complete frames (>1) */
#define MMAL_BUFFER_HEADER_FLAG_FRAME                  \
	(MMAL_BUFFER_HEADER_FLAG_FRAME_START | \
	 MMAL_BUFFER_HEADER_FLAG_FRAME_END)
/* Signals that the current payload is a keyframe (i.e. self decodable) */
#define MMAL_BUFFER_HEADER_FLAG_KEYFRAME               BIT(3)
/*
 * Signals a discontinuity in the stream of data (e.g. after a seek).
 * Can be used for instance by a decoder to reset its state
 */
#define MMAL_BUFFER_HEADER_FLAG_DISCONTINUITY          BIT(4)
/*
 * Signals a buffer containing some kind of config data for the component
 * (e.g. codec config data)
 */
#define MMAL_BUFFER_HEADER_FLAG_CONFIG                 BIT(5)
/* Signals an encrypted payload */
#define MMAL_BUFFER_HEADER_FLAG_ENCRYPTED              BIT(6)
/* Signals a buffer containing side information */
#define MMAL_BUFFER_HEADER_FLAG_CODECSIDEINFO          BIT(7)
/*
 * Signals a buffer which is the snapshot/postview image from a stills
 * capture
 */
#define MMAL_BUFFER_HEADER_FLAGS_SNAPSHOT              BIT(8)
/* Signals a buffer which contains data known to be corrupted */
#define MMAL_BUFFER_HEADER_FLAG_CORRUPTED              BIT(9)
/* Signals that a buffer failed to be transmitted */
#define MMAL_BUFFER_HEADER_FLAG_TRANSMISSION_FAILED    BIT(10)

/* Video buffer header flags
 * videobufferheaderflags
 * The following flags describe properties of a video buffer header.
 * As there is no collision with the MMAL_BUFFER_HEADER_FLAGS_ defines, these
 * flags will also be present in the MMAL_BUFFER_HEADER_T flags field.
 */
#define MMAL_BUFFER_HEADER_FLAG_FORMAT_SPECIFIC_START_BIT 16
#define MMAL_BUFFER_HEADER_FLAG_FORMAT_SPECIFIC_START \
			(1 << MMAL_BUFFER_HEADER_FLAG_FORMAT_SPECIFIC_START_BIT)
/* Signals an interlaced video frame */
#define MMAL_BUFFER_HEADER_VIDEO_FLAG_INTERLACED \
			(MMAL_BUFFER_HEADER_FLAG_FORMAT_SPECIFIC_START << 0)
/*
 * Signals that the top field of the current interlaced frame should be
 * displayed first
 */
#define MMAL_BUFFER_HEADER_VIDEO_FLAG_TOP_FIELD_FIRST \
			(MMAL_BUFFER_HEADER_FLAG_FORMAT_SPECIFIC_START << 1)

struct mmal_driver_buffer {
	uint32_t magic;
	uint32_t component_handle;
	uint32_t port_handle;
	uint32_t client_context;
};

/* buffer header */
struct mmal_buffer_header {
	uint32_t next;	/* next header */
	uint32_t priv;	/* framework private data */
	uint32_t cmd;
	uint32_t data;
	uint32_t alloc_size;
	uint32_t length;
	uint32_t offset;
	uint32_t flags;
	int64_t pts;
	int64_t dts;
	uint32_t type;
	uint32_t user_data;
};

struct mmal_buffer_header_type_specific {
	union {
		struct {
		uint32_t planes;
		uint32_t offset[4];
		uint32_t pitch[4];
		uint32_t flags;
		} video;
	} u;
};

struct mmal_msg_buffer_from_host {
	/*
	 *The front 32 bytes of the buffer header are copied
	 * back to us in the reply to allow for context. This
	 * area is used to store two mmal_driver_buffer structures to
	 * allow for multiple concurrent service users.
	 */
	/* control data */
	struct mmal_driver_buffer drvbuf;

	/* referenced control data for passthrough buffer management */
	struct mmal_driver_buffer drvbuf_ref;
	struct mmal_buffer_header buffer_header; /* buffer header itself */
	struct mmal_buffer_header_type_specific buffer_header_type_specific;
	int32_t is_zero_copy;
	int32_t has_reference;

	/* allows short data to be xfered in control message */
	uint32_t payload_in_message;
	uint8_t short_data[MMAL_VC_SHORT_DATA];
};

/* port parameter setting */

#define MMAL_WORKER_PORT_PARAMETER_SPACE      96

struct mmal_msg_port_parameter_set {
	uint32_t component_handle;	/* component */
	uint32_t port_handle;	/* port */
	uint32_t id;			/* Parameter ID  */
	uint32_t size;		/* Parameter size */
	uint32_t value[MMAL_WORKER_PORT_PARAMETER_SPACE];
};

struct mmal_msg_port_parameter_set_reply {
	uint32_t status;	/* enum mmal_msg_status todo: how does this
			 * differ to the one in the header?
			 */
};

/* port parameter getting */

struct mmal_msg_port_parameter_get {
	uint32_t component_handle;	/* component */
	uint32_t port_handle;	/* port */
	uint32_t id;			/* Parameter ID  */
	uint32_t size;		/* Parameter size */
};

struct mmal_msg_port_parameter_get_reply {
	uint32_t status;		/* Status of mmal_port_parameter_get call */
	uint32_t id;			/* Parameter ID  */
	uint32_t size;		/* Parameter size */
	uint32_t value[MMAL_WORKER_PORT_PARAMETER_SPACE];
};

/* event messages */
#define MMAL_WORKER_EVENT_SPACE 256

/* Four CC's for events */
#define MMAL_FOURCC(a, b, c, d) ((a) | (b << 8) | (c << 16) | (d << 24))

#define MMAL_EVENT_ERROR		MMAL_FOURCC('E', 'R', 'R', 'O')
#define MMAL_EVENT_EOS			MMAL_FOURCC('E', 'E', 'O', 'S')
#define MMAL_EVENT_FORMAT_CHANGED	MMAL_FOURCC('E', 'F', 'C', 'H')
#define MMAL_EVENT_PARAMETER_CHANGED	MMAL_FOURCC('E', 'P', 'C', 'H')

/* Structs for each of the event message payloads */
struct mmal_msg_event_eos {
	uint32_t port_type;	/**< Type of port that received the end of stream */
	uint32_t port_index;	/**< Index of port that received the end of stream */
};

/** Format changed event data. */
struct mmal_msg_event_format_changed {
	/* Minimum size of buffers the port requires */
	uint32_t buffer_size_min;
	/* Minimum number of buffers the port requires */
	uint32_t buffer_num_min;
	/* Size of buffers the port recommends for optimal performance.
	 * A value of zero means no special recommendation.
	 */
	uint32_t buffer_size_recommended;
	/* Number of buffers the port recommends for optimal
	 * performance. A value of zero means no special recommendation.
	 */
	uint32_t buffer_num_recommended;

	uint32_t es_ptr;
	struct mmal_es_format format;
	union mmal_es_specific_format es;
	uint8_t extradata[MMAL_FORMAT_EXTRADATA_MAX_SIZE];
};

struct mmal_msg_event_to_host {
	uint32_t client_component;	/* component context */

	uint32_t port_type;
	uint32_t port_num;

	uint32_t cmd;
	uint32_t length;
	uint8_t data[MMAL_WORKER_EVENT_SPACE];
	uint32_t delayed_buffer;
};

/* all mmal messages are serialised through this structure */
struct mmal_msg {
	/* header */
	struct mmal_msg_header h;
	/* payload */
	union {
		struct mmal_msg_version version;

		struct mmal_msg_component_create component_create;
		struct mmal_msg_component_create_reply component_create_reply;

		struct mmal_msg_component_destroy component_destroy;
		struct mmal_msg_component_destroy_reply component_destroy_reply;

		struct mmal_msg_component_enable component_enable;
		struct mmal_msg_component_enable_reply component_enable_reply;

		struct mmal_msg_component_disable component_disable;
		struct mmal_msg_component_disable_reply component_disable_reply;

		struct mmal_msg_port_info_get port_info_get;
		struct mmal_msg_port_info_get_reply port_info_get_reply;

		struct mmal_msg_port_info_set port_info_set;
		struct mmal_msg_port_info_set_reply port_info_set_reply;

		struct mmal_msg_port_action_port port_action_port;
		struct mmal_msg_port_action_handle port_action_handle;
		struct mmal_msg_port_action_reply port_action_reply;

		struct mmal_msg_buffer_from_host buffer_from_host;

		struct mmal_msg_port_parameter_set port_parameter_set;
		struct mmal_msg_port_parameter_set_reply
			port_parameter_set_reply;
		struct mmal_msg_port_parameter_get
			port_parameter_get;
		struct mmal_msg_port_parameter_get_reply
			port_parameter_get_reply;

		struct mmal_msg_event_to_host event_to_host;

		uint8_t payload[MMAL_MSG_MAX_PAYLOAD];
	} u;
};
#endif

/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Broadcom BCM2835 V4L2 driver
 *
 * Copyright © 2013 Raspberry Pi (Trading) Ltd.
 *
 * Authors: Vincent Sanders @ Collabora
 *          Dave Stevenson @ Broadcom
 *		(now dave.stevenson@raspberrypi.org)
 *          Simon Mellor @ Broadcom
 *          Luke Diamand @ Broadcom
 */
#ifndef MMAL_ENCODINGS_H
#define MMAL_ENCODINGS_H

#define MMAL_ENCODING_H264             MMAL_FOURCC('H', '2', '6', '4')
#define MMAL_ENCODING_H263             MMAL_FOURCC('H', '2', '6', '3')
#define MMAL_ENCODING_MP4V             MMAL_FOURCC('M', 'P', '4', 'V')
#define MMAL_ENCODING_MP2V             MMAL_FOURCC('M', 'P', '2', 'V')
#define MMAL_ENCODING_MP1V             MMAL_FOURCC('M', 'P', '1', 'V')
#define MMAL_ENCODING_WMV3             MMAL_FOURCC('W', 'M', 'V', '3')
#define MMAL_ENCODING_WMV2             MMAL_FOURCC('W', 'M', 'V', '2')
#define MMAL_ENCODING_WMV1             MMAL_FOURCC('W', 'M', 'V', '1')
#define MMAL_ENCODING_WVC1             MMAL_FOURCC('W', 'V', 'C', '1')
#define MMAL_ENCODING_VP8              MMAL_FOURCC('V', 'P', '8', ' ')
#define MMAL_ENCODING_VP7              MMAL_FOURCC('V', 'P', '7', ' ')
#define MMAL_ENCODING_VP6              MMAL_FOURCC('V', 'P', '6', ' ')
#define MMAL_ENCODING_THEORA           MMAL_FOURCC('T', 'H', 'E', 'O')
#define MMAL_ENCODING_SPARK            MMAL_FOURCC('S', 'P', 'R', 'K')
#define MMAL_ENCODING_MJPEG            MMAL_FOURCC('M', 'J', 'P', 'G')

#define MMAL_ENCODING_JPEG             MMAL_FOURCC('J', 'P', 'E', 'G')
#define MMAL_ENCODING_GIF              MMAL_FOURCC('G', 'I', 'F', ' ')
#define MMAL_ENCODING_PNG              MMAL_FOURCC('P', 'N', 'G', ' ')
#define MMAL_ENCODING_PPM              MMAL_FOURCC('P', 'P', 'M', ' ')
#define MMAL_ENCODING_TGA              MMAL_FOURCC('T', 'G', 'A', ' ')
#define MMAL_ENCODING_BMP              MMAL_FOURCC('B', 'M', 'P', ' ')

#define MMAL_ENCODING_I420             MMAL_FOURCC('I', '4', '2', '0')
#define MMAL_ENCODING_I420_SLICE       MMAL_FOURCC('S', '4', '2', '0')
#define MMAL_ENCODING_YV12             MMAL_FOURCC('Y', 'V', '1', '2')
#define MMAL_ENCODING_I422             MMAL_FOURCC('I', '4', '2', '2')
#define MMAL_ENCODING_I422_SLICE       MMAL_FOURCC('S', '4', '2', '2')
#define MMAL_ENCODING_YUYV             MMAL_FOURCC('Y', 'U', 'Y', 'V')
#define MMAL_ENCODING_YVYU             MMAL_FOURCC('Y', 'V', 'Y', 'U')
#define MMAL_ENCODING_UYVY             MMAL_FOURCC('U', 'Y', 'V', 'Y')
#define MMAL_ENCODING_VYUY             MMAL_FOURCC('V', 'Y', 'U', 'Y')
#define MMAL_ENCODING_NV12             MMAL_FOURCC('N', 'V', '1', '2')
#define MMAL_ENCODING_NV21             MMAL_FOURCC('N', 'V', '2', '1')
#define MMAL_ENCODING_ARGB             MMAL_FOURCC('A', 'R', 'G', 'B')
#define MMAL_ENCODING_RGBA             MMAL_FOURCC('R', 'G', 'B', 'A')
#define MMAL_ENCODING_ABGR             MMAL_FOURCC('A', 'B', 'G', 'R')
#define MMAL_ENCODING_BGRA             MMAL_FOURCC('B', 'G', 'R', 'A')
#define MMAL_ENCODING_RGB16            MMAL_FOURCC('R', 'G', 'B', '2')
#define MMAL_ENCODING_RGB24            MMAL_FOURCC('R', 'G', 'B', '3')
#define MMAL_ENCODING_RGB32            MMAL_FOURCC('R', 'G', 'B', '4')
#define MMAL_ENCODING_BGR16            MMAL_FOURCC('B', 'G', 'R', '2')
#define MMAL_ENCODING_BGR24            MMAL_FOURCC('B', 'G', 'R', '3')
#define MMAL_ENCODING_BGR32            MMAL_FOURCC('B', 'G', 'R', '4')

/** SAND Video (YUVUV128) format, native format understood by VideoCore.
 * This format is *not* opaque - if requested you will receive full frames
 * of YUV_UV video.
 */
#define MMAL_ENCODING_YUVUV128         MMAL_FOURCC('S', 'A', 'N', 'D')

/** VideoCore opaque image format, image handles are returned to
 * the host but not the actual image data.
 */
#define MMAL_ENCODING_OPAQUE           MMAL_FOURCC('O', 'P', 'Q', 'V')

/* Bayer formats
 * FourCC values copied from V4L2 where defined.
 */
/* 8 bit per pixel Bayer formats. */
#define MMAL_ENCODING_BAYER_SBGGR8     MMAL_FOURCC('B', 'A', '8', '1')
#define MMAL_ENCODING_BAYER_SGBRG8     MMAL_FOURCC('G', 'B', 'R', 'G')
#define MMAL_ENCODING_BAYER_SGRBG8     MMAL_FOURCC('G', 'R', 'B', 'G')
#define MMAL_ENCODING_BAYER_SRGGB8     MMAL_FOURCC('R', 'G', 'G', 'B')

/* 10 bit per pixel packed Bayer formats. */
#define MMAL_ENCODING_BAYER_SBGGR10P   MMAL_FOURCC('p', 'B', 'A', 'A')
#define MMAL_ENCODING_BAYER_SGRBG10P   MMAL_FOURCC('p', 'g', 'A', 'A')
#define MMAL_ENCODING_BAYER_SGBRG10P   MMAL_FOURCC('p', 'G', 'A', 'A')
#define MMAL_ENCODING_BAYER_SRGGB10P   MMAL_FOURCC('p', 'R', 'A', 'A')

/* 12 bit per pixel packed Bayer formats. */
#define MMAL_ENCODING_BAYER_SBGGR12P   MMAL_FOURCC('p', 'B', '1', '2')
#define MMAL_ENCODING_BAYER_SGRBG12P   MMAL_FOURCC('p', 'g', '1', '2')
#define MMAL_ENCODING_BAYER_SGBRG12P   MMAL_FOURCC('p', 'G', '1', '2')
#define MMAL_ENCODING_BAYER_SRGGB12P   MMAL_FOURCC('p', 'R', '1', '2')

//14 bit per pixel Bayer formats.
#define MMAL_ENCODING_BAYER_SBGGR14P   MMAL_FOURCC('p', 'B', 'E', 'E')
#define MMAL_ENCODING_BAYER_SGBRG14P   MMAL_FOURCC('p', 'G', 'E', 'E')
#define MMAL_ENCODING_BAYER_SGRBG14P   MMAL_FOURCC('p', 'g', 'E', 'E')
#define MMAL_ENCODING_BAYER_SRGGB14P   MMAL_FOURCC('p', 'R', 'E', 'E')

/* 16 bit per pixel Bayer formats. */
#define MMAL_ENCODING_BAYER_SBGGR16    MMAL_FOURCC('B', 'G', '1', '6')
#define MMAL_ENCODING_BAYER_SGBRG16    MMAL_FOURCC('G', 'B', '1', '6')
#define MMAL_ENCODING_BAYER_SGRBG16    MMAL_FOURCC('G', 'R', '1', '6')
#define MMAL_ENCODING_BAYER_SRGGB16    MMAL_FOURCC('R', 'G', '1', '6')

/* 10 bit per pixel unpacked (16bit) Bayer formats. */
#define MMAL_ENCODING_BAYER_SBGGR10    MMAL_FOURCC('B', 'G', '1', '0')
#define MMAL_ENCODING_BAYER_SGRBG10    MMAL_FOURCC('B', 'A', '1', '0')
#define MMAL_ENCODING_BAYER_SGBRG10    MMAL_FOURCC('G', 'B', '1', '0')
#define MMAL_ENCODING_BAYER_SRGGB10    MMAL_FOURCC('R', 'G', '1', '0')

/* 12 bit per pixel unpacked (16bit) Bayer formats */
#define MMAL_ENCODING_BAYER_SBGGR12    MMAL_FOURCC('B', 'G', '1', '2')
#define MMAL_ENCODING_BAYER_SGRBG12    MMAL_FOURCC('B', 'A', '1', '2')
#define MMAL_ENCODING_BAYER_SGBRG12    MMAL_FOURCC('G', 'B', '1', '2')
#define MMAL_ENCODING_BAYER_SRGGB12    MMAL_FOURCC('R', 'G', '1', '2')

/* 14 bit per pixel unpacked (16bit) Bayer formats */
#define MMAL_ENCODING_BAYER_SBGGR14    MMAL_FOURCC('B', 'G', '1', '4')
#define MMAL_ENCODING_BAYER_SGBRG14    MMAL_FOURCC('G', 'B', '1', '4')
#define MMAL_ENCODING_BAYER_SGRBG14    MMAL_FOURCC('G', 'R', '1', '4')
#define MMAL_ENCODING_BAYER_SRGGB14    MMAL_FOURCC('R', 'G', '1', '4')

/* MIPI packed monochrome images */
#define MMAL_ENCODING_GREY    MMAL_FOURCC('G', 'R', 'E', 'Y')
#define MMAL_ENCODING_Y10P    MMAL_FOURCC('Y', '1', '0', 'P')
#define MMAL_ENCODING_Y12P    MMAL_FOURCC('Y', '1', '2', 'P')
#define MMAL_ENCODING_Y14P    MMAL_FOURCC('Y', '1', '4', 'P')
#define MMAL_ENCODING_Y16     MMAL_FOURCC('Y', '1', '6', ' ')
/* Unpacked monochrome formats (16bit per sample, but only N LSBs used) */
#define MMAL_ENCODING_Y10     MMAL_FOURCC('Y', '1', '0', ' ')
#define MMAL_ENCODING_Y12     MMAL_FOURCC('Y', '1', '2', ' ')
#define MMAL_ENCODING_Y14     MMAL_FOURCC('Y', '1', '4', ' ')

/** An EGL image handle
 */
#define MMAL_ENCODING_EGL_IMAGE        MMAL_FOURCC('E', 'G', 'L', 'I')

/** ISP image statistics format
 */
#define MMAL_ENCODING_BRCM_STATS       MMAL_FOURCC('S', 'T', 'A', 'T')

/* }@ */

/** \name Pre-defined audio encodings */
/* @{ */
#define MMAL_ENCODING_PCM_UNSIGNED_BE  MMAL_FOURCC('P', 'C', 'M', 'U')
#define MMAL_ENCODING_PCM_UNSIGNED_LE  MMAL_FOURCC('p', 'c', 'm', 'u')
#define MMAL_ENCODING_PCM_SIGNED_BE    MMAL_FOURCC('P', 'C', 'M', 'S')
#define MMAL_ENCODING_PCM_SIGNED_LE    MMAL_FOURCC('p', 'c', 'm', 's')
#define MMAL_ENCODING_PCM_FLOAT_BE     MMAL_FOURCC('P', 'C', 'M', 'F')
#define MMAL_ENCODING_PCM_FLOAT_LE     MMAL_FOURCC('p', 'c', 'm', 'f')

/* Pre-defined H264 encoding variants */

/** ISO 14496-10 Annex B byte stream format */
#define MMAL_ENCODING_VARIANT_H264_DEFAULT   0
/** ISO 14496-15 AVC stream format */
#define MMAL_ENCODING_VARIANT_H264_AVC1      MMAL_FOURCC('A', 'V', 'C', '1')
/** Implicitly delineated NAL units without emulation prevention */
#define MMAL_ENCODING_VARIANT_H264_RAW       MMAL_FOURCC('R', 'A', 'W', ' ')

/** \defgroup MmalColorSpace List of pre-defined video color spaces
 * This defines a list of common color spaces. This list isn't exhaustive and
 * is only provided as a convenience to avoid clients having to use FourCC
 * codes directly. However components are allowed to define and use their own
 * FourCC codes.
 */
/* @{ */

/** Unknown color space */
#define MMAL_COLOR_SPACE_UNKNOWN       0
/** ITU-R BT.601-5 [SDTV] */
#define MMAL_COLOR_SPACE_ITUR_BT601    MMAL_FOURCC('Y', '6', '0', '1')
/** ITU-R BT.709-3 [HDTV] */
#define MMAL_COLOR_SPACE_ITUR_BT709    MMAL_FOURCC('Y', '7', '0', '9')
/** JPEG JFIF */
#define MMAL_COLOR_SPACE_JPEG_JFIF     MMAL_FOURCC('Y', 'J', 'F', 'I')
/** Title 47 Code of Federal Regulations (2003) 73.682 (a) (20) */
#define MMAL_COLOR_SPACE_FCC           MMAL_FOURCC('Y', 'F', 'C', 'C')
/** Society of Motion Picture and Television Engineers 240M (1999) */
#define MMAL_COLOR_SPACE_SMPTE240M     MMAL_FOURCC('Y', '2', '4', '0')
/** ITU-R BT.470-2 System M */
#define MMAL_COLOR_SPACE_BT470_2_M     MMAL_FOURCC('Y', '_', '_', 'M')
/** ITU-R BT.470-2 System BG */
#define MMAL_COLOR_SPACE_BT470_2_BG    MMAL_FOURCC('Y', '_', 'B', 'G')
/** JPEG JFIF, but with 16..255 luma */
#define MMAL_COLOR_SPACE_JFIF_Y16_255  MMAL_FOURCC('Y', 'Y', '1', '6')
/* @} MmalColorSpace List */

#endif /* MMAL_ENCODINGS_H */


/* mmal-parameters.h: enum mmal_parameter_common_type, fifth entry. */
#define MMAL_PARAMETER_ZERO_COPY 4u
/* Supplemental reference (not present in docs/vc04_ref):
 * https://github.com/raspberrypi/linux/blob/rpi-6.1.y/drivers/staging/vc04_services/vchiq-mmal/mmal-common.h
 * MMAL_MAGIC and the bit-63 unknown timestamp sentinel. */
#define MMAL_MAGIC MMAL_FOURCC('m','m','a','l')
#define MMAL_TIME_UNKNOWN INT64_MIN
_Static_assert(sizeof(struct mmal_msg_header) == 24, "MMAL header ABI");
_Static_assert(offsetof(struct mmal_msg_header,context) == 12, "context ABI");
_Static_assert(sizeof(struct mmal_port) == 64, "MMAL port ABI");
_Static_assert(offsetof(struct mmal_port,index) == 12, "port index ABI");
_Static_assert(offsetof(struct mmal_port,buffer_num) == 44, "port buffers ABI");
_Static_assert(offsetof(struct mmal_port,capabilities) == 60, "port caps ABI");
_Static_assert(sizeof(struct mmal_es_format) == 32, "ES ABI");
_Static_assert(sizeof(struct mmal_video_format) == 44, "video ABI");
_Static_assert(sizeof(union mmal_es_specific_format) == 44, "ES specific ABI");
_Static_assert(sizeof(struct mmal_msg_component_create) == 136, "create ABI");
_Static_assert(sizeof(struct mmal_msg_component_create_reply) == 20, "create reply ABI");
_Static_assert(offsetof(struct mmal_msg_port_info_get_reply,port) == 24, "get port ABI");
_Static_assert(offsetof(struct mmal_msg_port_info_get_reply,format) == 88, "get format ABI");
_Static_assert(offsetof(struct mmal_msg_port_info_get_reply,es) == 120, "get ES ABI");
_Static_assert(offsetof(struct mmal_msg_port_info_get_reply,extradata) == 164, "get extra ABI");
_Static_assert(sizeof(struct mmal_msg_port_info_get_reply) == 292, "get reply ABI");
_Static_assert(sizeof(struct mmal_msg_port_info_set) == 280, "set ABI");
_Static_assert(sizeof(struct mmal_msg_port_action_port) == 76, "action port ABI");
_Static_assert(sizeof(struct mmal_msg_port_action_handle) == 20, "action handle ABI");
_Static_assert(sizeof(struct mmal_driver_buffer) == 16, "driver buffer ABI");
_Static_assert(sizeof(struct mmal_buffer_header) == 56, "buffer header ABI");
_Static_assert(offsetof(struct mmal_buffer_header,pts) == 32, "PTS ABI");
_Static_assert(offsetof(struct mmal_msg_buffer_from_host,buffer_header) == 32, "buffer ABI");
_Static_assert(offsetof(struct mmal_msg_buffer_from_host,is_zero_copy) == 128, "zero copy ABI");
_Static_assert(offsetof(struct mmal_msg_buffer_from_host,payload_in_message) == 136, "inline ABI");
_Static_assert(offsetof(struct mmal_msg_buffer_from_host,short_data) == 140, "short data ABI");
_Static_assert(sizeof(struct mmal_msg_buffer_from_host) == 272, "buffer message ABI");
_Static_assert(sizeof(struct mmal_msg_port_parameter_set) == 400, "parameter set ABI");
_Static_assert(sizeof(struct mmal_msg_port_parameter_get_reply) == 396, "parameter reply ABI");
_Static_assert(offsetof(struct mmal_msg_event_to_host,data) == 20, "event data ABI");
_Static_assert(sizeof(struct mmal_msg_event_to_host) == 280, "event ABI");
_Static_assert(sizeof(struct mmal_msg_event_format_changed) == 224, "format change ABI");
_Static_assert(offsetof(struct mmal_msg,u) == 24, "payload ABI");
_Static_assert(sizeof(struct mmal_msg) <= 512, "MMAL max size");
#endif
