# VPU-8

A programmable 8-bit **SUBLEQ** computer (`VPU-8`) and **Wireworld** cellular-automaton GPU running inside the Raspberry Pi Zero's VideoCore IV hardware H.264 decoder (`ril.video_decode`) with live HDMI framebuffer output.

Instead of running logic on the ARM CPU, computation is compiled into a static looping H.264 B-slice bitstream using explicit weighted prediction (`w = -2`, `o = 127` for hardware `NOR`/`NOT` gates on `[0, 127]` luma logic levels), `B_8x8` motion vectors, and circular shift-register memory. Frame 0 (`I_PCM`) boots arbitrary programs or Wireworld circuits, and repeating the static B-frame loop forever steps the state machine in H.264 silicon.

## Repository Layout

- `vpu8/h264/` — Main Profile CAVLC Annex-B H.264 bitstream compiler (`I_PCM`, `P_L0_16x16`, `B_L0`/`B_L1`/`B_Bi_16x16`, `B_8x8`, `PredWeightTable`) and Python reference decoder (`RefH264Decoder`).
- `vpu8/wireworld/` — 4-state Wireworld cellular-automaton H.264 compiler (`48`-frame static loop) and sample circuits (clocks, forward/reverse diodes).
- `vpu8/cpu/` — 8-bit SUBLEQ assembler/emulator (`subleq.py`), pure `NOT`/`NOR` gate-level netlist (`netlist.py`), and 2-frame DPB floorplan compiler (`floorplan.py`).
- `vpu8/runtime/` — Bare-metal Pi Zero host runner (`pi.py`, LZSS stream compression + `pty` UART capture) and CP2102N power-cycle helper (`power.py`).
- `pi/runtime/` — Bare-metal ARMv6 (`libpi`) VCHIQ + MMAL driver, H.264 decode engine (`h264_engine.{c,h}`), LZSS decoder (`lz.h`), and double-buffered 32-bpp HDMI mailbox framebuffer (`hdmi.{c,h}`).
- `pi/firmware/` — Standalone bare-metal Pi Zero firmware:
  - `probe_vchiq/` — VCHIQ/MMAL hardware bring-up probe.
  - `demo_wireworld_hdmi/` — Bootable live Wireworld HDMI demo (`256x128` -> `640x480` HDMI).
  - `demo_vpu8_hdmi/` — Bootable live VPU-8 Fibonacci HDMI demo (`320x240` -> `640x480` HDMI).
- `tests/` — Host C ABI/UBSan models (`mailbox_model.c`, `runtime_model.c`, `check_wire_abi.py`), offline PyAV verification suites, and real Pi Zero hardware tests (`test_hw.py`).
- `tools/` — HDMI demo header generator (`gen_hdmi_demos.py`) and `pi_power.c`.

## Building & Testing

### Host C & Bare-Metal ARM Builds

```bash
make -C tests
make -C pi/runtime RUN=0
make -C pi/firmware/probe_vchiq RUN=0
make -C pi/firmware/demo_wireworld_hdmi RUN=0
make -C pi/firmware/demo_vpu8_hdmi RUN=0
```

### Offline H.264 / Wireworld / SUBLEQ Suite (PyAV + RefH264Decoder)

```bash
.venv/bin/python -m pytest tests/test_h264_gates.py tests/test_wireworld.py tests/test_subleq_cpu.py -v
```

### Raspberry Pi Zero W Hardware Suite

Requires an attached Raspberry Pi Zero W on UART (`my-install`) and `CS240LX_2025_PATH`:

```bash
VPU8_HW=1 .venv/bin/python -m pytest tests/test_hw.py -v -s
```

### Booting Live HDMI Demos

Connect mini-HDMI to a monitor and flash either standalone binary:

```bash
my-install /dev/cu.usbserial-110 pi/firmware/demo_wireworld_hdmi/main.bin
my-install /dev/cu.usbserial-110 pi/firmware/demo_vpu8_hdmi/main.bin
```
