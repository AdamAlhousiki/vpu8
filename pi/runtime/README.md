# BCM2835 polled VCHIQ / MMAL runtime

Build without installing or accessing hardware:

```sh
make -C pi/runtime
make -C pi/firmware/probe_vchiq
make -C tests
```

The firmware is `pi/firmware/probe_vchiq/probe_vchiq.bin`. The makefiles use the
course `Makefile.robust-v2`, GNU C11, `-Wall -Wextra -Werror`, and ARM1176 code.
`RUN=0` prevents installation during the default build. Installed `libpi.a` and
`staff-start.o` are treated as read-only inputs; the course checkout is never
rebuilt. Set `CS240LX_2025_PATH` if its location differs from the supplied path.
The course toolchain must be on `PATH` (here `/opt/homebrew/bin`).

## Execution and ownership

This runtime requires BCM2835, little-endian ARM32, identity-mapped physical RAM,
and the MMU/data cache disabled. There are no interrupts, threads, or background
workers. Call `mmal_poll()` continuously while streaming; it also polls VCHIQ.
For VCHIQ-only applications call `vchiq_poll()`. Initialize each transport once
per boot. Reboot is the supported transport teardown; never free the slot memory
while VC can still access it. Firmware must support VCHIQ and MMAL.

VCHIQ queue and bulk functions are nonblocking: `0` means accepted, `1` means poll
and retry, negative means failure. Control RPCs, CONNECT, OPEN, CLOSE, and mailbox
calls time out after three seconds. An expired MMAL RPC has a unique context, so
a late response cannot complete the next RPC. A timed-out OPEN retains its port
and callback storage; keep the transport and client state alive until reboot.

A VCHIQ DATA callback consumes/copies its message before return; returning RETRY
leaves it queued. A bulk callback owns its buffer only after completion/abort.
Callbacks must not call poll or synchronous functions. MMAL callbacks run outside
the transport parser; they may enqueue buffers but must not issue control RPCs.
MMAL state, ports, buffers, and payload storage must remain live until completion.
Zero-initialize port storage before its first `mmal_port_info_get` query.

Non-zero-copy payloads must occupy physically contiguous RAM. For mailbox-backed
buffers use `buffer.data = (void *)allocation.cpu` and `buffer.bus = allocation.bus`.
The pagelist preserves a supplied GPU alias; otherwise it derives the direct
`0xc0000000` bus alias. Low 12 pagelist address bits encode **page count minus one**.
A single contiguous run supports at most 4096 pages including the initial offset.
Receive fragments preserve partial 32-byte cache lines and use the returned actual
length for tail placement. The pool has 64 fragment records and persistent
pagelists, so no per-transfer GPU allocation or early descriptor release occurs.

MMAL input of 1..128 bytes travels inline; larger input is submitted as VCHIQ bulk TX
in message order. Bulk lengths round up to four bytes: reserve up to three bytes
of padding after input/output data. Firmware may return an empty EOS with an
8-byte dummy bulk. Empty input EOS uses `BUFFER_FROM_HOST_ZEROLEN` plus an
8-byte dummy TX on firmware >=12.2. Bulk-used ports flush with `PORT_FLUSH` and
an ordered dummy TX on firmware >=15; older firmware returns ENOSYS for this
flush case. Initialization queries the firmware version for these decisions.
Reserve at least eight bytes for a non-zero-copy buffer.
Keep input padding initialized if its contents matter. Firmware-returned lengths,
offsets, contexts, message types, and inline lengths are checked before copying.
The runtime supports eight VCHIQ services, four outstanding bulks per direction
per service, sixteen MMAL buffers, and sixteen queued events. Full queues apply
backpressure and are retried by polling; they do not overwrite live entries.

For zero copy, set `MMAL_PARAMETER_ZERO_COPY` with a 32-bit nonzero value, then set
`buffer.vc_handle` to the firmware memory handle (for example `mbox_buf_t.handle`).
A handle is distinct from a bus address. Cache coherency and lifetime requirements
still apply. Passthrough buffer references and events larger than 256 bytes are
rejected; the required format-change/EOS/error events fit inline. Normal service
opens use asynchronous messages; synchronous incoming slots are consumed and
released, but no synchronous-service transmit API is exposed.

After a fatal transport error, outstanding DMA ownership is retained until reboot.
An orderly peer CLOSE aborts bulks and returns MMAL buffers with an error. A property
mailbox timeout cannot cancel firmware writes: internal property storage remains
allocated and future property calls fail until reboot. Callers of the general
`mbox_property()` interface must also retain timed-out message storage until reboot.

## Reference decisions and validation

`mmal-wire.h` preserves the supplied Linux wire definitions, including their
license notices; only Linux includes and integer types were adapted. Fixed-width
wire addresses never use native pointers. Headers contain ARM ABI static asserts.
`tests/check_wire_abi.py` independently compiles the original on-disk definitions
and the runtime definitions for ARM and compares all wire member offsets, type
sizes/alignments, and protocol constants (554 comparisons across 44 wire types).
The host models use fake register/property/firmware functions and run with the
undefined-behavior sanitizer. They do not access hardware or execute firmware.

Details verified against `docs/vc04_ref`:

- `vchiq_cfg.h`, `vchiq.h`, `vchiq_core.h`: VCHIQ FourCC is most-significant-byte
  first, shared state is 372 bytes, slot zero is 1288 bytes, and its reserved
  `slots[]` array is distinct from ARM-private receive counters.
- `vchiq_core.c`: OPEN contains `{u32 fourcc, u32 client_id, s16 version,
  s16 version_min}`. Its last word on ARM is `(version_min << 16) | version`.
  Rejected OPEN receives CLOSE without echo. Each receive slot retains a baseline
  reference until its end, in addition to DATA references. Bulk requests are
  `{pagelist_bus, size}` (8 bytes); DONE carries signed `actual` (4 bytes).
- `vchiq_2835_arm.c`, `vchiq_pagelist.h`: VC is DMA master; incoming BULK_RX/TX
  requests are protocol errors on ARM. Pagelists contain DMA bus addresses, not
  CPU pointers. ARM consumes **slave/local** event flags and signals
  **master/remote** events. Peer event flags are inspected but never cleared by
  ARM. Polling always checks TX/recycle positions even with no doorbell bit set.
- `vchiq_core.c`: PAUSE is answered with PAUSE; this always-awake runtime then
  sends RESUME. Sending only RESUME as the acknowledgement would omit the
  reference protocol's PAUSE handshake.
- All supplied MMAL message/common/format/port/encoding/parameter headers and
  `mmal-vchiq.c`: MMAL FourCC is least-significant-byte first. Parameter `size`
  includes its 8-byte id/size header. Port actions use the appropriate port or
  handle payload. Header, payload, and service errors are checked separately.

Supplied-reference gaps were checked against primary upstream sources:
[mmal-common.h](https://github.com/raspberrypi/linux/blob/rpi-6.1.y/drivers/staging/vc04_services/vchiq-mmal/mmal-common.h)
for MMAL magic and the bit-63 unknown-time sentinel, and
[mmal_vc_client.c](https://github.com/raspberrypi/userland/blob/master/interface/mmal/vc/mmal_vc_client.c)
for input bulk TX, four-byte rounding, and message-before-bulk ordering.
[mmal_vc_api.c](https://github.com/raspberrypi/userland/blob/master/interface/mmal/vc/mmal_vc_api.c)
provides input offset normalization and the versioned EOS/flush workarounds. The
supplied Linux MMAL driver has no input bulk-TX implementation.

The probe checks VC memory before initializing a 1..5 MiB heap, prints transport,
version, component and port defaults, configures H264/I420, and enables both ports
and the component. `PROBE_VCHIQ: PASS` means those runtime operations succeeded.
Compilation and host models cannot establish firmware compatibility or decoding
success on a physical Pi; this probe does not submit a bitstream.
