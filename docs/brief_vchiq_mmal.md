# Task Brief: Implement Bare-Metal BCM2835 VCHIQ + MMAL Runtime & Probe Firmware

## Workspace & Environment
- Working directory: `/Users/adamalhusaiki/Desktop/CS340LX/vpu8`
- Course `libpi` path: `/Users/adamalhusaiki/Desktop/CS240LX/cs240lx-25spr` (`CS240LX_2025_PATH`)
- Cross compiler: `/opt/homebrew/bin/arm-none-eabi-gcc`
- Exact Linux kernel `vc04_services` reference files are already on disk in `docs/vc04_ref/`:
  - `docs/vc04_ref/vchiq_cfg.h`
  - `docs/vc04_ref/vchiq.h`
  - `docs/vc04_ref/vchiq_core.h`
  - `docs/vc04_ref/vchiq_core.c`
  - `docs/vc04_ref/vchiq_2835_arm.c`
  - `docs/vc04_ref/vchiq_pagelist.h`
  - `docs/vc04_ref/mmal-msg.h`
  - `docs/vc04_ref/mmal-msg-common.h`
  - `docs/vc04_ref/mmal-msg-format.h`
  - `docs/vc04_ref/mmal-msg-port.h`
  - `docs/vc04_ref/mmal-encodings.h`
  - `docs/vc04_ref/mmal-parameters.h`
  - `docs/vc04_ref/mmal-vchiq.h`
  - `docs/vc04_ref/mmal-vchiq.c`
- Reference libpi header: `/Users/adamalhusaiki/Desktop/CS240LX/cs240lx-25spr/libpi/include/rpi.h`
- Reference PIton mailbox code: `/Users/adamalhusaiki/Desktop/CS340LX/PIton/pi/runtime/piton_rt.c`

## Safety Constraints
- **Do NOT run `git push` or modify git remotes.**
- Do NOT modify files outside `/Users/adamalhusaiki/Desktop/CS340LX/vpu8`.
- Do NOT run `my-install` or touch the Pi hardware yourself — only build the `.bin` using `arm-none-eabi-gcc` / `make` to verify zero compile/link errors and warnings.

## Exact Requirements

Implement a clean, minimal, polled bare-metal VCHIQ + MMAL C library for BCM2835 (Raspberry Pi Zero W, ARMv6, 32-bit, little-endian, no interrupts needed — poll doorbell `0x2000B840` + `remote_event` flags with `dsb()`/`dev_barrier()`):

### 1. `pi/runtime/mbox.h` and `pi/runtime/mbox.c`
- Property mailbox interface (channel 8, `0x2000B880`..`0x2000B8A0`), using `dev_barrier()` before/after mailbox calls.
- Struct `mbox_buf_t { uint32_t handle; uint32_t bus; volatile void *cpu; uint32_t size; }`.
- `mbox_alloc(uint32_t size, uint32_t align, uint32_t flags)`: allocates via `0x3000c`, locks via `0x3000d`, sets `cpu = (volatile void *)(bus & 0x3FFFFFFFu)` (works regardless of `0x40000000` vs `0xC0000000` alias).
- `mbox_free(mbox_buf_t *b)`: unlocks `0x3000e` and frees `0x3000f`.
- `mbox_vchiq_init(uint32_t slot_zero_bus)`: sends property tag `0x00048010` (`RPI_FIRMWARE_VCHIQ_INIT`) with 4-byte arg `slot_zero_bus`; returns 0 on success (tag response word == 0).
- `mbox_vc_mem(uint32_t *base, uint32_t *size)` (`0x00010006`) and `mbox_clock_hz(uint32_t clock_id, int max)` (`0x30002` / `0x30004`).
- `mbox_property(volatile uint32_t *msg)` for general property messages (e.g., framebuffer later).

### 2. `pi/runtime/vchiq.h` and `pi/runtime/vchiq.c`
Verify EVERY wire struct layout, constant, enum, and state transition directly against `docs/vc04_ref/vchiq_core.h`, `vchiq_core.c`, `vchiq_2835_arm.c`, `vchiq_pagelist.h`, `vchiq_cfg.h`, and `vchiq.h`. Add `_Static_assert` checks on key wire struct sizes/offsets!
- Doorbells: `VCHIQ_BELL0 = 0x2000B840` (ARM read/clear), `VCHIQ_BELL2 = 0x2000B848` (VC trigger write `0`).
- Memory allocation: allocate `TOTAL_SLOTS * 4096` (where `TOTAL_SLOTS = VCHIQ_SLOT_ZERO_SLOTS + 2 * 32`, `VCHIQ_SLOT_SIZE = 4096`) + `fragments` pool (`2 * 32 * 64` bytes, 4KB aligned) via `mbox_alloc(..., 4096, 0xC)` (`MEM_FLAG_L1_NONALLOCATING`).
- Initialize `vchiq_slot_zero` identically to `vchiq_init_slots` + `vchiq_init_state` + `vchiq_platform_init`:
  - `magic = 'VCHI'` (`VCHIQ_MAKE_FOURCC('V','C','H','I')`), `version = 8`, `version_min = 3`, `slot_zero_size = sizeof(struct vchiq_slot_zero)`, `slot_size = 4096`, `max_slots = 128`, `max_slots_per_side = 64`.
  - `platform_data[0] = slot_zero_bus + slot_mem_size` (fragments bus base), `platform_data[1] = MAX_FRAGMENTS`.
  - Initialize `master`/`slave` `slot_sync`, `slot_first`, `slot_last`, `slave.slot_queue`, `slave.slot_queue_recycle`, `slave.initialised = 1`, `dsb()`.
  - Call `mbox_vchiq_init(slot_zero_bus)`.
- Implement polled `vchiq_poll(vchiq_state_t *s)`:
  - Read `BELL0` (`GET32(0x2000B840)`), check `remote->trigger.fired`, `remote->recycle.fired`, `remote->sync_trigger.fired`, `remote->sync_release.fired` (and even if `BELL0` was already polled, check `remote->tx_pos` / `fired` directly after `dev_barrier()`!).
  - Implement `parse_rx_slots` carefully: handle `VCHIQ_MSG_CONNECT`, `VCHIQ_MSG_OPENACK`, `VCHIQ_MSG_CLOSE`, `VCHIQ_MSG_DATA`, `VCHIQ_MSG_BULK_RX`, `VCHIQ_MSG_BULK_TX`, `VCHIQ_MSG_BULK_RX_DONE`, `VCHIQ_MSG_BULK_TX_DONE`, `VCHIQ_MSG_PAUSE` (ack with `RESUME`), `VCHIQ_MSG_REMOTE_USE`/`RELEASE`/`ACTIVE`, and `VCHIQ_MSG_PADDING`.
  - **CRITICAL**: Correctly maintain `rx_pos`, `slot_info[slot].release_count` / `use_count`, and recycle `remote` slots when `use_count == release_count` (writing slot index to `remote->slot_queue[remote->slot_queue_recycle & 63]` and incrementing `remote->slot_queue_recycle`, then signaling `remote->recycle` -> write `BELL2` if `armed`!). Also properly handle slot recycling from `local->slot_queue` when VC recycles our TX slots!
  - Implement `vchiq_connect`, `vchiq_open_service` (sends `MAKE_OPEN` with `{fourcc, client_id, (version << 16) | version_min}` — verify exact payload struct in `vchiq_core.c` `vchiq_open_service_internal`!), `vchiq_close_service`, `vchiq_queue_message`, `vchiq_bulk_transmit`, `vchiq_bulk_receive`.
  - For `vchiq_bulk_transmit` / `vchiq_bulk_receive`: build a `struct pagelist` in uncached GPU memory (using `mbox_alloc` or a pre-allocated pagelist pool in `vchiq_state_t`!), using `bus_addr = (uintptr_t)buf | 0xC0000000u` (or passed `bus_addr`), verify exact `VCHIQ_MSG_BULK_TX`/`RX` payload and `pagelist` layout from `vchiq_core.c` and `vchiq_2835_arm.c`! Note: if `buf` is inside a `mbox_alloc` buffer, pass its GPU `bus` address directly (with `0xC0000000` or `0x40000000`? Check what `vchiq_2835_arm.c` puts in `pagelist->addrs`!). Also handle `PAGELIST_READ_WITH_FRAGMENTS` or require 32-byte aligned size & offset for `PAGELIST_READ` so no partial cache line corruption occurs.
  - Note on `vchiq_bulk_receive` / `vchiq_bulk_transmit` ordering with VC master: check `vchiq_core.c` `vchiq_bulk_transfer`! On VC master, ARM sends `VCHIQ_MSG_BULK_RX` (or `TX`) with `(pagelist_bus, size)` in `vchiq_header.data`? Verify the exact 8-byte payload of `VCHIQ_MSG_BULK_RX` / `TX` and `VCHIQ_MSG_BULK_RX_DONE` / `TX_DONE` in `vchiq_core.c`!

### 3. `pi/runtime/mmal.h` and `pi/runtime/mmal.c`
Verify EVERY wire struct layout and constant against `docs/vc04_ref/mmal-msg.h`, `mmal-msg-common.h`, `mmal-msg-format.h`, `mmal-msg-port.h`, `mmal-encodings.h`, `mmal-parameters.h`, and `mmal-vchiq.c`. Add `_Static_assert` on `sizeof(struct mmal_msg_header) == 24`, `sizeof(struct mmal_port) == 64`, `sizeof(struct mmal_msg) <= 512`.
- Open VCHIQ service `'mmal'` (`VCHIQ_MAKE_FOURCC('m','m','a','l')`, `version = 15`, `version_min = 10`).
- Implement synchronous control RPCs (`mmal_get_version`, `mmal_component_create`, `mmal_component_enable`, `mmal_component_disable`, `mmal_component_destroy`, `mmal_port_info_get`, `mmal_port_info_set`, `mmal_port_enable`, `mmal_port_disable`, `mmal_port_flush`, `mmal_port_connect`, `mmal_port_parameter_set`, `mmal_port_parameter_get`).
- Implement buffer streaming + event handling:
  - `mmal_port_send_buffer`: sends `MMAL_MSG_TYPE_BUFFER_FROM_HOST` (including `payload_in_message` for short input buffers <= 128 bytes or VCHIQ bulk TX for larger input buffers, AND `is_zero_copy` option if supported!). Check `mmal-vchiq.c` lines 380-472 and `bulk_transmit` in `mmal-vchiq.c`!
  - Poll incoming `MMAL_MSG_TYPE_BUFFER_TO_HOST` (calls `vchiq_bulk_receive` if `length > 0 && payload_in_message == 0`, or copies `short_data`) and `MMAL_MSG_TYPE_EVENT_TO_HOST` (captures `MMAL_EVENT_FORMAT_CHANGED`, `MMAL_EVENT_EOS`, `MMAL_EVENT_ERROR`).

### 4. `pi/runtime/Makefile` and `pi/firmware/probe_vchiq/`
- `pi/runtime/Makefile`: builds `libvpu8rt.a` using `$(CS240LX_2025_PATH)/libpi/mk/Makefile.robust-v2`. Note `Makefile.robust-v2` requires `LIBNAME = libvpu8rt.a` and `COMMON_SRC = mbox.c vchiq.c mmal.c`.
- `pi/firmware/probe_vchiq/Makefile`: builds `probe_vchiq.bin` linking `../../runtime/libvpu8rt.a` and `libpi.a` (`BOOTLOADER = my-install`, `RUN = 0`).
- `pi/firmware/probe_vchiq/probe_vchiq.c`:
  - `kmalloc_init(16);` (or appropriate heap size — check `memmap` / `mbox_vc_mem` so heap never overlaps VC memory! E.g. `vc_base` is `0x1c000000` with `gpu_mem=64`, so `kmalloc_init(4)` at 1MB..5MB is completely safe!).
  - Initializes `vchiq`, connects, prints connection & peer info.
  - Initializes `mmal`, prints `mmal_get_version` (`major`, `minor`, `minimum`).
  - Creates `"ril.video_decode"` component, prints `component_handle`, `input_num`, `output_num`, `clock_num`.
  - Queries input port 0 and output port 0 via `mmal_port_info_get`, prints defaults.
  - Configures input port 0 to `MMAL_ENCODING_H264` (`width=64, height=64`, `flags=MMAL_ES_FORMAT_FLAG_FRAMED`), output port 0 to `MMAL_ENCODING_I420`, enables both ports and enables the component.
  - Prints clear `PROBE_VCHIQ: PASS` on success (or detailed `FAIL` reason) and calls `clean_reboot()`.

## Output Expectations
- Write clean, well-commented C11 code that compiles cleanly with `-Wall -Werror` (or whatever flags `Makefile.robust-v2` passes — test `make` in `pi/runtime` and `pi/firmware/probe_vchiq`!).
- Verify every single `struct` field against `docs/vc04_ref/` before finishing.
