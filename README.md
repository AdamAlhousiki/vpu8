# VPU-8 — Computing Inside a Hardware H.264 Video Decoder

**VPU-8** turns the Raspberry Pi Zero's fixed-function **VideoCore IV H.264 video decoder (`ril.video_decode`)** into a programmable computing fabric with live `640×480` bare-metal HDMI dashboards.

It includes:
- **H.264 AI Plays DOOM** (`vpu8/ai_doom/`, `demo_ai_doom_hdmi`): A **24-column 3D DOOM raycaster**, a **trained 2-layer recurrent Neural Network AI agent (`17 → 8 → 4`)**, and a **self-rendered 24×8 3D corridor display** fused into **ONE 100% static looping `480×320` H.264 video bitstream** (`0` external inputs, `8,665` gates!)
- **H.264 DOOM — A Playable 24-Column Parallel 3D Raycaster** (`vpu8/doom/`, [examples/verilog/doom_raycaster.v](examples/verilog/doom_raycaster.v)) with fish-eye-free perspective rays, 3 wall materials, N/S vs. E/W 3D shading, wall-sliding collision, plasma blaster muzzle flash, and live `I_PCM` `W/A/S/D` controls
- A **32-bit RISC-V (`RV32E`) Processor (`H264-RV32`)** (`vpu8/riscv/`, [examples/verilog/riscv_rv32e.v](examples/verilog/riscv_rv32e.v)) executing standard 32-bit RISC-V machine code (`LUI`, `AUIPC`, `JAL`/`JALR`, all 6 branches, `LW`/`SW`, ALU, shifts, `SLT`/`SLTU`, `EBREAK`) inside a `640×480` H.264 video bitstream
- A **Verilog → H.264 Silicon Compiler** (`vpu8/verilog/`, plus Yosys JSON import) that synthesizes real `.v` hardware designs into H.264 bitstreams
- **Playable Pong** compiled straight from Verilog ([examples/verilog/pong.v](examples/verilog/pong.v)) with live controller input injected via `I_PCM` macroblocks
- A **Hardware Neural Network ("Video-Codec NPU")** (`vpu8/nn/`) classifying `8×8` handwritten digits (`0..9`) natively via H.264 addition trees and hardware ReLU clamping
- A programmable 8-bit **SUBLEQ CPU (`VPU-8`)** and **4-Core Parallel SIMD Cluster**
- **Conway's Game of Life** (16 frames/gen) and **Wireworld** (48 frames/tick) cellular-automaton GPUs

> **New to how a video decoder can act like a computer?** Read the ground-up, zero-jargon guide in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** — starting from `0`/`1` bits and the `NOR` gate all the way through H.264 fade/copy math, bare-metal Pi Zero DMA readout, Verilog synthesis, Pong, and neural network inference.

---

## How It Works (Short Version)

The ARM CPU executes **zero** program logic, game physics, cellular rules, or neural-network math. Instead, computation is compiled into standard **Main Profile Level 4.1 Annex-B H.264 video bitstreams**:

1. **Pixels = Bits & Activations:** Each `8×8` (or `4×4`) luma block stores logic levels (`0`/`127`), cellular states, or quantized neural activations (`0..255`).
2. **Motion Vectors = Wires & Routing:** Integer `B_8x8` / `B_16x16` motion vectors connect arbitrary `(x, y)` cells across reference frames with zero blur (no DCT residuals, no sub-pel interpolation, deblocking disabled).
3. **Weighted Prediction + Clamping = `NOR` Gates & Hardware ReLU:**
   - **Digital Logic (`w = -2, o = 127`):** `PRED_L0` computes $\operatorname{clip}(-2A+127) = \text{NOT}(A)$; `PRED_BI` computes $\operatorname{clip}(127-A-B) = \text{NOR}(A, B)$.
   - **Neural Networks:** `PRED_BI` with `w0=2, w1=2` computes $\operatorname{clip}(A+B)$ binary adder trees, and `w0=2, w1=-2` computes exact hardware $\operatorname{ReLU}(P - N) = \operatorname{clip}(P - N)$ in a single video frame!
4. **Live Inputs & Passive Readout:** Frame 0 (`I_PCM`) boots any program or input digit, trailing `I_PCM` macroblocks in Frame 1 inject live keyboard/button pins (for Pong), and the ARM passively samples the decoded grayscale `Y` plane from shared DMA memory to render readable HDMI dashboards.

---

## Bootable HDMI Demos (Bare-Metal Raspberry Pi Zero)

Connect mini-HDMI to a monitor and flash any standalone binary.

> **Interactive Keyboard Controls (IMPORTANT):** Standard `my-install` is **one-way** (Pi → Mac output only) and does not forward your keyboard to the Pi’s UART. Use **[tools/pi_play.py](tools/pi_play.py)** to flash **and** open a live bidirectional raw-mode UART terminal (no Enter key needed; `Ctrl-C` to exit):
> ```bash
> python3 tools/pi_play.py pi/firmware/demo_doom_hdmi/main.bin   # Playable 3D H.264 DOOM!
> python3 tools/pi_play.py pi/firmware/demo_pong_hdmi/main.bin   # Playable Verilog Pong!
> python3 tools/pi_play.py                                       # Or attach to an already-running Pi (after Ctrl-C'ing my-install)
> ```

### 1. AI Neural Network Playing 3D DOOM — 100% Static Video Loop (`demo_ai_doom_hdmi`)
```bash
python3 tools/pi_play.py pi/firmware/demo_ai_doom_hdmi/main.bin
```
Fuses the **24-column 3D DOOM raycaster**, a **trained 2-layer recurrent ternary Neural Network (`17 → 8 → 4`, `98.7%` policy accuracy, explores 25/26 dungeon tiles with 0 wall clips)**, and a **self-rendered 24×8 3D corridor viewport** inside **ONE 100% static looping `480×320` H.264 bitstream (`0` external inputs, `0` ARM AI!)**:
- Displays the full textured 3D viewport, live **On-Silicon Neural Network Brain** (`H0..H7` hidden neurons + `MEM` recurrent neuron + `[FWD]/[LEFT]/[RIGHT]/[FIRE]` action pills read directly from H.264 pixels), 2D ray minimap, and raw H.264 frame (showing the glowing self-rendered 24×8 corridor at the bottom!).
- **UART Controls:** `[SPACE]` pause, `[S]` step 1 3D frame, `[X]` Ray-March X-Ray, `[R]` reset.

### 2. Playable 3D Raycaster — "H.264 DOOM" (`demo_doom_hdmi` — `148 KB`)
```bash
python3 tools/pi_play.py pi/firmware/demo_doom_hdmi/main.bin
```
A **24-column parallel hardware 3D raycaster** (`480×320`, `8,123` `NOT`/`NOR` gates, `749` flip-flops, `32` H.264 B-frames/step, `16` steps = complete 3D view) with live `W/A/S/D/Fire/Reset` injected via 2 trailing `I_PCM` macroblocks in Frame 1:
- **3D First-Person Viewport:** Textured & directionally shaded Crimson Brick walls, Cyan Cyber-Steel pillars, and a Glowing Emerald Exit Portal, ceiling/floor gradients, center crosshair, and a bobbing first-person plasma blaster with H.264-driven muzzle flash.
- **2D Minimap + Raw H.264 Silicon:** Live 8×8 dungeon map showing all 24 real-time H.264 raycast beams hitting walls alongside the live decoded H.264 gate frame.
- **UART Controls:** Boots into a smooth continuous dungeon **Auto-Tour**; press **`W`/`S`** (walk), **`A`/`D`** (turn), or **`F`/`SPACE`** (fire plasma) at any time for instant human takeover! **`T`** toggle Auto-Tour, **`X`** Ray-March X-Ray Mode (watch all 24 rays march step-by-step on the minimap), **`R`** hardware reset.

### 2. 32-Bit RISC-V (`RV32E`) Silicon Debugger (`demo_riscv_hdmi` — `152 KB`)
```bash
my-install pi/firmware/demo_riscv_hdmi/main.bin
```
A **SERV-inspired resonant bit-serial 32-bit RISC-V (`RV32E`) processor** (`1,595` flip-flops with `1,457` free-rotated via zero-gate motion vectors, `1,722` `NOT`/`NOR` gates, `640×480`, `48` B-frames/tick) executing genuine 32-bit RISC-V machine code:
- **Live `640×480` Debugger HUD:** Real-time **built-in 32-bit RISC-V disassembler** (`PC`, `IR`, mnemonic like `ADD x5, x1, x2` or `BNE x3, x0, -24`), all **16 × 32-bit registers (`x0..x15`)** with amber write highlights, an **un-rotated 32-word RAM dump**, live output banner, and the raw `640×480` H.264 silicon frame.
- **3 Selectable RISC-V Programs on the Same Static H.264 CPU Loop:**
  - **`[1]` 32-Bit Stream-Cipher Decrypt** *(default)* — Decrypts `"RISC-V RV32E IN H.264!! "` 4 bytes at a time via `LW`/`XOR`/`SRLI`/`ADD`/`SW`.
  - **`[2]` 32-Bit Fibonacci** — Computes 16 full 32-bit terms `[1, 1, 2, 3, ..., 610, 987]`.
  - **`[3]` 32-Bit Primes** — Trial-division prime generator finding `[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]`.
- **UART Controls:** `[1]`/`[2]`/`[3]` switch RISC-V program, `[X]` Gate X-Ray Mode, `[SPACE]` pause, `[S]` step, `[R]` reset.

### 3. Playable Pong in H.264 Silicon (`demo_pong_hdmi` — `54 KB`)
```bash
my-install pi/firmware/demo_pong_hdmi/main.bin
```
A complete Pong console compiled directly from **[examples/verilog/pong.v](examples/verilog/pong.v)** into `911` `NOT`/`NOR` gates (`320×240`, `32` H.264 B-frames/tick). Live controller pins (`p1_up`, `p1_dn`, `p2_up`, `p2_dn`, `ai_en`, `rst`) are patched into 2 trailing `I_PCM` macroblocks in Frame 1 every tick:
- **Top Court:** Live arcade court + hardware-decoded 7-segment scores (`seg1`, `seg2` computed inside H.264!) + live Verilog pin telemetry.
- **Bottom Panel:** Live raw `320×240` H.264 gate silicon view.
- **UART Controls:** Boots into a live rally; press **`W`/`S`** at any time to take over Player 1! **`I`/`K`** Player 2, **`A`** toggle built-in H.264 Verilog AI opponent, **`D`** toggle P1 auto-demo, **`R`** reset, **`SPACE`** pause.

### 4. H.264 Video-Codec NPU — Handwritten Digit Classifier (`demo_nn_hdmi` — `53 KB`)
```bash
my-install pi/firmware/demo_nn_hdmi/main.bin
```
A trained quantized 2-layer MLP (**`64 → 16 ReLU → 10`**, `100%` on 20 showcase digits, `97.6%` on 500 noisy shifted digits) compiled into **16 static H.264 B-frames** using native H.264 addition trees and single-frame `Clip1Y(P - N)` ReLU:
- Shows the `8×8` handwritten input digit, Layer-1 hidden ReLU activation bars (from H.264 Frame 6), Layer-2 `0..9` confidence meters (from H.264 Frame 12), giant predicted digit + live accuracy, and a live raw Frame 16 silicon minimap.
- **UART Controls:** Auto-cycles through all 20 clean + noisy handwritten digits; **`0..9`** pick digit, **`N`** next sample, **`SPACE`** toggle auto-cycle, **`R`** reset stats.

### 5. Verilog → H.264 Silicon Showcase (`demo_verilog_hdmi` — `54 KB`)
```bash
my-install pi/firmware/demo_verilog_hdmi/main.bin
```
Runs two real `.v` hardware designs compiled straight to H.264 silicon (`320×240`), switchable live over UART:
- **`[1]` [counter_7seg.v](examples/verilog/counter_7seg.v)** (`115` gates, `32` frames/tick): 4-bit BCD counter (`0..9`) with a **self-rendered glowing 7-segment display** embedded directly inside the raw H.264 video frame!
- **`[2]` [simon_cipher.v](examples/verilog/simon_cipher.v)** (`223` gates, `16` frames/tick): 16-bit Simon-style Feistel block cipher executing 1 full cryptographic round per H.264 tick, with live binary LED bars and rolling hex state history.
- **UART Controls:** `[1]`/`[2]` switch Verilog circuit, `[SPACE]` pause, `[S]` step, `[R]` reset.

### 6. VPU-8 Interactive Silicon Debugger (`demo_vpu8_hdmi` — `77 KB`)
```bash
my-install pi/firmware/demo_vpu8_hdmi/main.bin
```
Split-screen `640×480` debugger for an 8-bit **SUBLEQ** processor (`320×240`, `48` frames/tick) showing the live 3-band raw H.264 frame (**Cyan** = rotating 64-byte RAM tape, **Amber** = registers, **Emerald** = `NOR`/`NOT` gates) alongside live decoded output, CPU registers + `SUBLEQ` disassembly, and an **un-rotated 64-byte hex RAM dump**:
- **3 Selectable Programs on the Same Shared 48-Frame H.264 Loop** (only Frame 0 changes!):
  - **`[1]` Live H.264 Decryption** *(default)* — Decrypts `"DECODED BY H264!"` in-place from rolling-key ciphertext.
  - **`[2]` Fibonacci** — Computes `[1, 1, 2, 3, 5, 8, 13, 21]`.
  - **`[3]` Counter** — Counts `0 → 42` with a progress bar.
- **UART Controls:** `[1]`/`[2]`/`[3]` switch program, **`[X]` Gate X-Ray Mode** (slows down to animate all 48 intermediate B-frames rippling through the gate layers), `[SPACE]` pause, `[S]` step, `[R]` reset.

### 7. 4-Core Parallel VPU-8 SIMD Cluster (`demo_cluster_hdmi` — `95 KB`)
```bash
my-install pi/firmware/demo_cluster_hdmi/main.bin
```
Tiles **4 independent VPU-8 CPUs** into a single `640×480` H.264 stream (`48` frames/tick) executing 4 different programs simultaneously in lockstep (**Core 0:** `"CORE0: H264!"`, **Core 1:** Fibonacci, **Core 2:** `"CORE2: SIMD!"`, **Core 3:** Counter `0→99`).

### 8. Conway's Game of Life GPU (`demo_life_hdmi` — `36 KB`)
```bash
my-install pi/firmware/demo_life_hdmi/main.bin
```
An `80×48` world (`320×192`, crisp 2× scaled on HDMI) running a **Gosper Glider Gun** + **Pulsar** in a **16-frame static H.264 loop** (`[SPACE]` pause, `[S]` step, `[R]` reset).

### 9. Wireworld Logic Showcase GPU (`demo_wireworld_hdmi` — `36 KB`)
```bash
my-install pi/firmware/demo_wireworld_hdmi/main.bin
```
A `64×32` Wireworld circuit (`256×128`, 48 frames/tick) demonstrating **Forward Diode (pass)**, **Reverse Diode (block)**, and a **Dual-Clock XOR Gate (`1^1=0`)** with lane callouts and color swatch legend (`[SPACE]` pause, `[S]` step, `[R]` reset).

---

## Writing & Compiling Your Own Verilog to H.264

You can write standard synthesizable Verilog RTL (or export a Yosys JSON netlist via `yosys -p "read_verilog foo.v; synth; abc -g NOR; write_json foo.json"`) and compile it straight into a playable H.264 bitstream:

```python
from vpu8.verilog import compile_verilog_to_h264, make_7seg_visual_layout

src = open("examples/verilog/counter_7seg.v").read()
prog = compile_verilog_to_h264(
    src,
    width=320,
    height=240,
    visual_output_cells=make_7seg_visual_layout(320, 240, "seg"),
)
h264_bytes = prog.full_stream(ticks=20)  # legal Main Profile Level 4.1 H.264!
```

See [examples/verilog/counter_7seg.v](examples/verilog/counter_7seg.v), [examples/verilog/simon_cipher.v](examples/verilog/simon_cipher.v), and [examples/verilog/pong.v](examples/verilog/pong.v) for complete working designs.

---

## Proof Videos: Play the Exact Computation in VLC / QuickTime / FFmpeg

Every demo exports as a 100% standard `.h264` or `.mp4` video file—play it on your Mac/PC with zero Raspberry Pi or C code running to prove the computation lives inside standard H.264 decoding:

```bash
# AI Neural Network playing 3D DOOM + self-rendered 3D corridor inside ONE static .mp4!
python3 tools/export_video.py --demo ai-doom --ticks 480 --out ai_doom.h264 --mp4 ai_doom.mp4 --verify

# Playable 3D Raycaster ("H.264 DOOM" — 3D dungeon walkthrough + plasma fire!)
python3 tools/export_video.py --demo doom --ticks 96 --out doom.h264 --mp4 doom.mp4 --verify

# 32-Bit RISC-V (RV32E) executing real RISC-V machine code inside QuickTime / VLC / FFmpeg!
python3 tools/export_video.py --demo riscv-decrypt --ticks 4500 --out rv32_decrypt.h264 --mp4 rv32_decrypt.mp4 --verify
python3 tools/export_video.py --demo riscv-fib --ticks 3900 --out rv32_fib.h264 --mp4 rv32_fib.mp4 --verify
python3 tools/export_video.py --demo riscv-primes --ticks 4000 --out rv32_primes.h264 --mp4 rv32_primes.mp4 --verify

# Playable Verilog Pong (120-tick rally + live scoring)
python3 tools/export_video.py --demo pong --ticks 120 --out pong.h264 --mp4 pong.mp4 --verify

# H.264 Neural Network Digit Classifier (all 10 digits 0..9, or --digit 7)
python3 tools/export_video.py --demo nn --digit all --out nn.h264 --mp4 nn.mp4 --verify

# Verilog 7-Segment Counter (glowing 7-segment digit visible directly in QuickTime/VLC!)
python3 tools/export_video.py --demo verilog-7seg --ticks 20 --out 7seg.h264 --mp4 7seg.mp4 --verify

# Verilog Simon Feistel Block Cipher
python3 tools/export_video.py --demo verilog-simon --ticks 16 --out simon.h264 --mp4 simon.mp4 --verify

# Conway's Game of Life & Wireworld
python3 tools/export_video.py --demo life --ticks 60 --out life.h264 --mp4 life.mp4 --verify
python3 tools/export_video.py --demo wireworld --ticks 60 --out ww.h264 --mp4 ww.mp4 --verify

# VPU-8 SUBLEQ Live Decryption, Fibonacci, and 4-Core Cluster
python3 tools/export_video.py --demo vpu8-decrypt --message "HELLO H264!" --ticks 1200 --out decrypt.h264 --mp4 decrypt.mp4 --verify
python3 tools/export_video.py --demo vpu8-fib --ticks 600 --out fib.h264 --mp4 fib.mp4 --verify
python3 tools/export_video.py --demo vpu8-cluster --ticks 600 --out cluster.h264 --mp4 cluster.mp4 --verify
```

---

## Repository Layout

- `docs/HOW_IT_WORKS.md` — Ground-up, zero-jargon visual guide to the entire project.
- `examples/verilog/` — Real synthesizable Verilog hardware designs (`counter_7seg.v`, `simon_cipher.v`, `pong.v`, `riscv_rv32e.v`, `doom_raycaster.v`).
- `vpu8/h264/` — Main Profile CAVLC Annex-B H.264 bitstream compiler (`I_PCM`, `P_L0_16x16`, `B_L0`/`B_L1`/`B_Bi_16x16`, `B_8x8`, `PredWeightTable`) and spec-exact Python reference decoder (`RefH264Decoder`).
- `vpu8/doom/` — 24-column parallel 3D dungeon raycaster (`map.py`, `core.py`: fish-eye-free rays, 3 wall materials, N/S vs. E/W shading, wall-sliding collision, live `I_PCM` WASD + Fire).
- `vpu8/riscv/` — Spec-exact 32-bit RISC-V `RV32E` assembler, disassembler, emulator, and demo programs (`isa.py`) + resonant bit-serial `640×480` H.264 silicon core compiler (`core.py`).
- `vpu8/verilog/` — Zero-dependency Verilog RTL → `NOT`/`NOR` gate compiler (`parser.py`, `netlist.py`), Yosys JSON importer (`yosys.py`), and 2-frame DPB H.264 compiler with live `I_PCM` input injection (`compiler.py`).
- `vpu8/nn/` — Quantized ternary `64→16→10` handwritten digit dataset (`dataset.py`), trainer (`train.py`), pre-trained weights (`weights.py`), and 16-frame native H.264 NPU compiler (`compiler.py`).
- `vpu8/cpu/` — 8-bit SUBLEQ assembler & demo programs (`subleq.py`), pure `NOT`/`NOR` CPU netlist (`netlist.py`), single-core compiler (`floorplan.py`), and multi-core tiled SIMD compiler (`cluster.py`).
- `vpu8/life/` — Conway's Game of Life H.264 compiler (`engine.py`, 16-frame loop) and patterns (`patterns.py`).
- `vpu8/wireworld/` — 4-state Wireworld H.264 compiler (`engine.py`, 48-frame loop) and circuits (`circuits.py`).
- `vpu8/runtime/` — Bare-metal Pi Zero host runner (`pi.py`, LZSS stream compression + `pty` UART capture) and CP2102N power-cycle helper (`power.py`).
- `pi/runtime/` — Bare-metal ARMv6 (`libpi`) VCHIQ + MMAL driver, H.264 decode engine (`h264_engine.{c,h}`), LZSS decoder (`lz.h`), and double-buffered 32-bpp HDMI framebuffer + 8×8 font/HUD library (`hdmi.{c,h}`).
- `pi/firmware/` — 9 standalone HDMI demos (`demo_doom_hdmi`, `demo_riscv_hdmi`, `demo_pong_hdmi`, `demo_nn_hdmi`, `demo_verilog_hdmi`, `demo_vpu8_hdmi`, `demo_cluster_hdmi`, `demo_life_hdmi`, `demo_wireworld_hdmi`) + `probe_vchiq`.
- `tools/` — Embedded firmware header generator (`gen_hdmi_demos.py`), standalone `.h264`/`.mp4` exporter (`export_video.py`), interactive bidirectional UART flasher/console (`pi_play.py`), and `pi_power.c`.
- `tests/` — Host C ABI & UBSan models (`mailbox_model.c`, `runtime_model.c`, `hdmi_model.c`, `check_wire_abi.py`), offline H.264 verification suites (`test_h264_gates.py`, `test_subleq_cpu.py`, `test_cluster.py`, `test_life.py`, `test_wireworld.py`, `test_verilog.py`, `test_nn.py`, `test_riscv.py`, `test_doom.py`), and real Pi Zero hardware tests (`test_hw.py`).

---

## Building & Testing

### Regenerate All Embedded H.264 Firmware Headers
```bash
python3 tools/gen_hdmi_demos.py
```

### Host C ABI & UBSan Models + All Bare-Metal ARM Firmware Builds
```bash
make -C tests
make -C pi/runtime RUN=0
for d in probe_vchiq demo_doom_hdmi demo_riscv_hdmi demo_pong_hdmi demo_nn_hdmi demo_verilog_hdmi demo_vpu8_hdmi demo_cluster_hdmi demo_life_hdmi demo_wireworld_hdmi; do
    make -C pi/firmware/$d RUN=0
done
```

### Offline H.264 Verification Suite (`RefH264Decoder` + `ffmpeg` / `PyAV`)
```bash
python3 -m unittest tests/test_nn.py -v
python3 tests/test_verilog.py
python3 tests/test_riscv.py
python3 tests/test_doom.py
.venv/bin/python -m pytest tests/test_h264_gates.py tests/test_wireworld.py tests/test_life.py tests/test_subleq_cpu.py tests/test_cluster.py tests/test_verilog.py tests/test_nn.py tests/test_riscv.py tests/test_doom.py -v
```

### Raspberry Pi Zero W Hardware Suite
Requires an attached Raspberry Pi Zero W on UART (`my-install`) and `CS240LX_2025_PATH`:
```bash
VPU8_HW=1 .venv/bin/python -m pytest tests/test_hw.py -v -s
```
