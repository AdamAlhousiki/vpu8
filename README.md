# VPU-8 — Turning Hardware H.264 Video Decoders Into Programmable Silicon (From `NOR` Gates to Real `DOOM1.WAD` `E1M1`)

**VPU-8** compiles cellular automata, synthesizable Verilog hardware, 8-bit and **32-bit RISC-V CPUs**, neural networks, live cross-vendor CPU teleportation, an autonomous AI playing 3D DOOM, and **real 1993 `DOOM1.WAD` `E1M1: Hangar` (`19,097` `NOT`/`NOR` gates)** into 100% standard **Main Profile Level 4.1 H.264 video bitstreams** that execute directly on fixed-function video-decoder silicon—the Raspberry Pi Zero’s **Broadcom VideoCore IV** (`ril.video_decode`) and Apple Silicon’s **VideoToolbox**.

No OpenGL. No GPU shaders. No ARM game logic, physics, AI, or CPU emulation.

> **Giving a 5-minute live demo?** Use the timed, minute-by-minute speaker playbook in **[PRESENTATION.md](PRESENTATION.md)**.

---

## 1. How Work Is Delegated (H.264 Decoder vs. ARM CPU vs. GPU)

On the Raspberry Pi Zero (BCM2835), work is strictly separated across three hardware blocks:

```mermaid
flowchart LR
    KBD["Keyboard (UART)<br/>W/S/A/D/F/E/R"] --> ARM_IN["ARM1176 CPU<br/>Patch live input pins into<br/>2 trailing I_PCM MBs of Frame 1<br/>(static demos skip this)"]
    ARM_IN -- "VCHIQ / MMAL<br/>Compressed H.264<br/>(16..48 frames/tick)" --> H264["Broadcom VideoCore IV<br/>H.264 Video Decoder<br/>(ril.video_decode)<br/>ALL Logic, CPUs, NNs,<br/>3D Raycasting, AI & Physics"]
    H264 -- "Shared DMA RAM<br/>Decoded Y Plane<br/>(0 or 127 luma pixels)" --> ARM_OUT["ARM1176 CPU<br/>Passively sample state bits<br/>& blit readable HDMI HUD /<br/>DOOM1.WAD textures"]
    ARM_OUT -- "Double-Buffered<br/>32-bpp Framebuffer" --> DISP["VideoCore IV Display<br/>(Passive 2D HDMI Scanout)<br/>0 Shaders / 0 OpenGL / 0 QPU"]
    DISP --> HDMI["640x480 HDMI Monitor"]
```

| Responsibility | H.264 Video Decoder (`ril.video_decode`) | ARM1176 CPU (`main.c`) | GPU / Display Hardware |
|---|:---:|:---:|:---:|
| **All Logic Gates, CPUs, Neural Nets, Raycasting, Doors, Enemy AI, Combat, HP & Ammo** | **100%** | **0%** | **0%** |
| **UART Key Capture & Frame-1 `I_PCM` Input Patching** (interactive demos only) | — | **100%** | — |
| **Feeding H.264 Frames & Sampling Decoded `Y`-Plane Bits** (VCHIQ/MMAL) | Decodes frames | **100%** | — |
| **Rendering Readable `640×480` Dashboards / Blitting `DOOM1.WAD` Textures & Sprites** | Computes all state, depths & texture UVs | **100%** *(passive 2D blitter)* | — |
| **3D GPU Shaders / OpenGL ES / QPU Compute** | **Not used** | **Not used** | **0% (Not used)** |
| **Scanning Out `640×480` Pixel Buffer to HDMI** | — | — | **100%** *(passive scanout)* |

> **Proof the ARM isn't faking anything:** Every single demo also exports as a standalone `.h264` / `.mp4` video file via `tools/export_video.py --verify` and runs bit-for-bit identically in stock **`ffmpeg`** or **Apple Silicon `VideoToolbox`** on your Mac—with zero ARM C code and zero Raspberry Pi involved.

---

## 2. How It Works From the Ground Up

An H.264 video decoder wasn't designed to compute—it was designed to copy blocks of pixels from previous video frames and fade/blend them together. We turn those two fixed-function video operations into a complete digital computer:

### Step 1 — Pixels Are Flip-Flops (Memory Bits)
Every bit of memory (RAM, CPU registers, enemy HP, ray coordinates) is stored as an **`8×8` pixel block** in the grayscale luma (`Y`) plane:
- **Logic `0`** = luma `0` (black)
- **Logic `1`** = luma `127` (mid-gray)

We disable the deblocking filter, emit zero DCT transform residuals, and use strictly integer motion vectors—so pixel values stay **100% exact (`0` or `127`) forever** with zero compression blur.

### Step 2 — Motion Vectors Are Wires
In H.264 `B_8x8` / `B_16x16` macroblocks, an integer **motion vector `(dx, dy)`** tells the decoder: *"copy the `8×8` block at `(x + dx, y + dy)` from the previous reference frame into `(x, y)` of this frame."*
- Arbitrary `(x, y)` routing acts as **physical copper wires** connecting any flip-flop to any gate input.
- Shifting a row of bits by 1 block via motion vectors gives us **zero-gate barrel shifters and register rotation** (used heavily in `04_vpu8` and `08_riscv`).

### Step 3 — Weighted Prediction + Clamping Are Universal Logic Gates & Hardware ReLU
H.264 Main Profile includes a `PredWeightTable` that scales and offsets predicted pixels and clamps the result to `[0, 255]` (`Clip1Y`):

- **Digital `NOT` gate (`PRED_L0`, `w = -2, o = 127`):**

```math
\mathrm{Clip1Y}(-2A + 127) = \begin{cases} 127 & \text{if } A = 0 \\ 0 & \text{if } A = 127 \end{cases} = \mathrm{NOT}(A)
```

- **Universal 2-Input `NOR` gate (`PRED_BI`, `w_0 = -2, w_1 = -2, o = 127`):**

```math
\mathrm{Clip1Y}\left(\frac{-2A - 2B + 1}{2} + 127\right) = \mathrm{Clip1Y}(127 - A - B) = \mathrm{NOR}(A, B)
```

  Because **`NOR` is functionally complete**, any combinational or sequential circuit—adders, multiplexers, CPUs, raycasters—compiles directly into H.264 B-frames.

- **Native Neural Network Math (`07_nn`):**
  - `PRED_BI` with `w_0 = 2, w_1 = 2` builds **binary adder trees**: $\mathrm{Clip1Y}(A + B)$.
  - `PRED_BI` with `w_0 = 2, w_1 = -2` executes **exact hardware ReLU** in a single video frame: $\mathrm{ReLU}(P - N) = \mathrm{Clip1Y}(P - N)$.

### Step 4 — Frame 0 vs. Frames `1..K` (The Hardware Clock Loop)
Every circuit compiles into a **2-part bitstream**:
1. **Frame 0 (`I_PCM` IDR keyframe):** Loads the initial state (program RAM, dungeon map, or input digit) into the top rows of the frame.
2. **Frames `1..K` (repeating B-frame loop = 1 clock tick):**
   - **Frames `1..K-1`** evaluate combinational `NOT`/`NOR` gate layers level-by-level across the frame. Normally HDMI only displays the clean final save-state Frame `K`, so you don't see intermediate flashing—unless you press **`[X]` Gate X-Ray Mode** to slow down and watch Frames `1..K-1` ripple live!
   - **Frame `K`** latches every computed next-state flip-flop back into the top state band, becoming the reference frame for the next clock tick. Repeating the exact same static `K`-frame loop clocks the silicon indefinitely.

### Step 5 — Live Keyboard Input (`I_PCM` Injection)
For interactive games (`06_pong`, `09_doom`, `11_doom_e1m1`), the compiler places **2 raw `I_PCM` macroblocks** at the very end of Frame 1. On each tick, the ARM patches only those 2 trailing macroblocks (`0x00` or `0x7F` for each keyboard pin), appends EBSP emulation-prevention bytes, and feeds the remaining **Frames `2..K` completely untouched from static memory**.

---

## 3. How Each Demo Built Into Real `DOOM1.WAD` `E1M1: Hangar`

Every demo lives in its own numbered folder under **`demos/`**, ordered so each stage unlocks the exact capability needed for the next—culminating in genuine `DOOM1.WAD` `E1M1: Hangar` running in 19,097 H.264 gates.

> **Interactive Pi Zero Controls:** Always flash and play with **`tools/pi_play.py`** (standard `my-install` is one-way Pi → Mac only). Press **`Ctrl-C`** to exit `pi_play.py` before launching the next demo or running live migration. Substitute `/usr/bin/python3` for `uv run` if not using `uv`.

---

### Stage 1 — Pixels, Wires & Logic Gates

#### `01` — Conway’s Game of Life ([demos/01_life](demos/01_life))
*Breakthrough: Proves pixels + motion vectors + weighted prediction can run parallel cellular rules inside a static 16-frame H.264 loop.*
- **Specs:** `320×192`, `16` B-frames/gen, `80×48` Gosper Glider Gun + Pulsar.
- **Run on Pi:** `uv run tools/pi_play.py demos/01_life/main.bin`
- **Keys:** `[SPACE]` pause · `[S]` step 1 generation · `[R]` reset

#### `02` — Wireworld Logic Showcase ([demos/02_wireworld](demos/02_wireworld))
*Breakthrough: Moves from cellular automata to literal wires, diodes, and a working XOR logic gate in video frames.*
- **Specs:** `256×128`, `48` B-frames/tick, Forward Diode (pass) + Reverse Diode (block) + Dual-Clock XOR (`1 ^ 1 = 0`).
- **Run on Pi:** `uv run tools/pi_play.py demos/02_wireworld/main.bin`
- **Keys:** `[SPACE]` pause · `[S]` step · `[R]` reset

#### `03` — Synthesizable Verilog → H.264 Silicon Compiler ([demos/03_verilog](demos/03_verilog))
*Breakthrough: Generalizes hand-built rules into a real Verilog RTL (and Yosys JSON) → `NOT`/`NOR` → H.264 compiler, plus self-rendered display pixels directly inside the raw video frame.*
- **Specs:** `320×240`, `16–32` f/tick — hot-swaps `[1]` [counter_7seg.v](examples/verilog/counter_7seg.v) (`115` gates, glowing 7-segment digit rendered directly by H.264 gates!) and `[2]` [simon_cipher.v](examples/verilog/simon_cipher.v) (`223` gates, 16-bit cryptographic Feistel cipher).
- **Run on Pi:** `uv run tools/pi_play.py demos/03_verilog/main.bin`
- **Keys:** `[1]` 7-seg counter · `[2]` Simon cipher · `[SPACE]` pause · `[S]` step · `[R]` reset

---

### Stage 2 — Programmable CPUs, Multi-Core & Live Input

#### `04` — VPU-8 8-Bit SUBLEQ CPU + Gate X-Ray ([demos/04_vpu8](demos/04_vpu8))
*Breakthrough: A true stored-program CPU using zero-gate motion-vector tape rotation—**the exact same static 48-frame loop** runs 3 completely different programs just by changing Frame 0!*
- **Specs:** `320×240`, `48` f/tick — `[1]` Decrypt `"DECODED BY H264!"`, `[2]` Fibonacci (`1..21`), `[3]` Counter (`0→42`), plus **`[X]` Gate X-Ray** showing Frames `1..47` rippling across Cyan RAM → Amber registers → Emerald `NOR` gates.
- **Run on Pi:** `uv run tools/pi_play.py demos/04_vpu8/main.bin`
- **Keys:** `[1]`/`[2]`/`[3]` switch program · **`[X]` Gate X-Ray** · `[SPACE]` pause · `[S]` step · `[R]` reset

#### `05` — 4-Core Parallel VPU-8 SIMD Cluster ([demos/05_cluster](demos/05_cluster))
*Breakthrough: Exploits video-decoder spatial parallelism—tiling 4 independent CPUs into one `640×480` stream runs 4 different programs simultaneously in the same 48-frame loop.*
- **Specs:** `640×480`, `48` f/tick — Core 0: `"CORE0: H264!"`, Core 1: Fibonacci, Core 2: `"CORE2: SIMD!"`, Core 3: Counter `0→99`.
- **Run on Pi:** `uv run tools/pi_play.py demos/05_cluster/main.bin`
- **Keys:** `[SPACE]` pause · `[S]` step · `[R]` reset

#### `06` — Playable Verilog Pong ([demos/06_pong](demos/06_pong))
*Breakthrough: Introduces **live Frame-1 `I_PCM` input patching**—proving real-time human interactivity (impossible to pre-record) compiled straight from [examples/verilog/pong.v](examples/verilog/pong.v).*
- **Specs:** `320×240`, `32` f/tick, `911` `NOT`/`NOR` gates, live `W/S` & `I/K` pins + on-silicon AI opponent + hardware 7-seg scoreboards.
- **Run on Pi:** `uv run tools/pi_play.py demos/06_pong/main.bin`
- **Keys:** **`W`/`S`** Player 1 (instant takeover!) · `I`/`K` Player 2 · `[A]` P2 AI · `[D]` P1 demo · `[R]` reset · `[SPACE]` pause

---

### Stage 3 — Native AI, 32-Bit RISC-V & Cross-Vendor Teleportation

#### `07` — 16-Frame Native Hardware Neural Network NPU ([demos/07_nn](demos/07_nn))
*Breakthrough: Uses H.264 weighted bi-prediction for native multi-bit arithmetic (adder trees + single-frame hardware `ReLU`) instead of binary gates.*
- **Specs:** `320×240`, **16 static B-frames/inference**, quantized `64 → 16 ReLU → 10` handwritten digit classifier (`100%` on 20 showcase digits, `97.6%` on 500 noisy shifted digits).
- **Run on Pi:** `uv run tools/pi_play.py demos/07_nn/main.bin`
- **Keys:** **`0`..`9`** pick digit · `[N]` next sample · `[SPACE]` toggle auto-cycle · `[R]` reset stats

#### `08` — Genuine 32-Bit RISC-V (`RV32E`) CPU + Live Cross-Vendor Migration ([demos/08_riscv](demos/08_riscv))
*Breakthrough: Scales our resonant bit-serial motion-vector architecture to a real industry-standard 32-bit ISA (`1,595` flip-flops = **200 bytes**!)—and proves hardware portability by freezing and teleporting a live running CPU between Broadcom VideoCore IV and Apple Silicon `VideoToolbox`.*
- **Specs:** `640×480`, `48` f/tick, `1,595` FFs (`1,457` rotated via zero-gate motion vectors!), `1,722` `NOT`/`NOR` gates, live built-in RISC-V disassembler & 16×32-bit register HUD (`[1]` 32-bit Decrypt `"RISC-V RV32E IN H.264!! "`, `[2]` Fibonacci `1..987`, `[3]` Primes `2..29`).
- **Run on Pi:** `uv run tools/pi_play.py demos/08_riscv/main.bin`
- **Keys:** `[1]`/`[2]`/`[3]` switch program · `[X]` Gate X-Ray · `[C]`/`[L]` UART checkpoint/restore · `[SPACE]` pause · `[S]` step · `[R]` reset
- **Live Cross-Vendor Teleportation (`Pi Zero VideoCore IV ↔ Apple Silicon VideoToolbox`):**
  ```bash
  # Build native Apple Silicon VideoToolbox decoder once:
  clang -O2 -Wall -Wextra -Werror -fobjc-arc tools/vt_decode.m \
    -framework VideoToolbox -framework CoreMedia -framework CoreVideo -framework Foundation \
    -o tools/vt_decode

  # On-Mac proof (FFmpeg -> Apple Silicon VideoToolbox @ ~4,500 fps, 100% pixel-exact):
  uv run tools/riscv_migrate.py --mode apple-vs-ffmpeg --program fib --split-tick 1800 --total-ticks 3900 --frame-hashes

  # Full physical round-trip: Pi Zero VideoCore IV -> Apple Silicon (+1,500 ticks) -> back to Pi Zero HDMI!
  # (Exit pi_play.py with Ctrl-C first so the serial port is free)
  uv run tools/riscv_migrate.py --mode roundtrip --flash demos/08_riscv/main.bin --select-prog 2 --warmup-s 3.0 --apple-ticks 1500 --verbose
  ```

---

### Stage 4 — 3D Graphics, Autonomous AI & The Final Real `DOOM1.WAD` `E1M1`

#### `09` — Playable 24-Column 3D DOOM Raycaster ([demos/09_doom](demos/09_doom))
*Breakthrough: Proves real-time parallel 3D raycasting + wall-sliding collision + plasma fire inside H.264 `NOT`/`NOR` gates using low-depth Shannon LUTs and live `I_PCM` WASD controls.*
- **Specs:** `480×320`, `32` f/step (`16` steps = 1 complete 3D view), `8,123` `NOT`/`NOR` gates, `749` FFs, 3 wall materials, N/S vs. E/W shading, `6` `I_PCM` pins (`W/S/A/D/Fire/Reset`).
- **Run on Pi:** `uv run tools/pi_play.py demos/09_doom/main.bin`
- **Keys:** **`W`/`S`** walk · **`A`/`D`** turn · **`F`/`SPACE`** fire · `[T]` Auto-Tour · **`[X]` Ray-March X-Ray** · `[R]` reset

#### `10` — Autonomous AI Playing 3D DOOM in ONE Static `.mp4` ([demos/10_ai_doom](demos/10_ai_doom))
*Breakthrough: Fuses Demo 07’s neural network (`17 → 8 → 4` recurrent ternary policy, `98.7%` accuracy) + Demo 09’s 24-ray 3D engine + a **self-rendered `24×8` 3D corridor directly in Frame-K pixels** into **ONE 100% static looping H.264 video (`0` inputs, `0` ARM AI)**.*
- **Specs:** `480×320`, `32` f/step, `8,665` `NOT`/`NOR` gates, `762` FFs, `0` `I_PCM` inputs (`107.0 KiB` LZSS).
- **Run on Pi:** `uv run tools/pi_play.py demos/10_ai_doom/main.bin`
- **Keys:** `[SPACE]` pause · `[S]` step 1 3D frame · `[X]` Ray-March X-Ray · `[R]` reset

#### `11` — Final Climax: Real 1993 `DOOM1.WAD` `E1M1: Hangar` in H.264 Silicon ([demos/11_doom_e1m1](demos/11_doom_e1m1))
*Culmination of every technique in the repo: real `DOOM1.WAD` geometry + real `DOOM1.WAD` textures/sprites/HUD + 19,097 H.264 `NOT`/`NOR` gates running a full 16×16 `E1M1` game engine with textured raycasting, opening doors, shootable enemies, combat, health, ammo, and victory.*

- **Specs:** **`640×432`**, `32` B-frames/step (`16` steps = `512` H.264 frames/3D view), **`19,097` `NOT`/`NOR` gates** (`3,121 NOT`, `15,976 NOR`), **`1,249` flip-flops**, `7` live `I_PCM` input pins (`W/S/A/D/F/E/R` in 2 trailing Frame-1 MBs), `223.7 KiB` stream LZSS + `26.74 KB` genuine `DOOM1.WAD` asset LZSS.
- **How `E1M1` runs inside the 16-tick H.264 pipeline:**
  - **Build-time WAD parsing ([vpu8/doom_wad/wad.py](vpu8/doom_wad/wad.py), [assets.py](vpu8/doom_wad/assets.py)):** Reads genuine 4.2 MB Shareware `DOOM1.WAD` (`1,264` lumps) to extract the `16×16` `E1M1: Hangar` map (`STARTAN3` Hangar + pillars → `BIGDOOR2` → Blue `COMPTILE` Computer Room → `BROWN1`/`BROWNGRN` Zigzag Nukage Room + Medkit → `BIGDOOR4` → Pre-Exit Room → `EXITDOOR` switch), `PLAYPAL`, 7 wall textures, Zombieman (`POSSA1/G1/L0`), Imp (`TROOA1/G1/M0`), Medkit (`MEDIA0`), Doomguy Pistol (`PISGA0/B0/FA0`), 5 Doomguy Faces (`STFST01/11/21`, `STFOUCH0`, `STFDEAD0`), `STBAR`, and `STTNUM0..9`.
  - **`step == 0` (Game Tick in H.264 Gates):** Wall-sliding player physics respecting live `door0_open` / `door1_open`; `[E]` door & exit switch triggers; Medkit `+25 HP` pickup; pistol ammo (`50`) & recoil (`fire_anim`); chase + standoff + staggered retaliation AI for all **3 door-gated enemies** (2 Zombiemen `-4 HP`, 1 Imp `-8 HP`) updating `player_hp` (`100 → 0`) and `hurt_flash`; launches all 24 rays.
  - **`step == 1..15` (24-Ray Parallel Textured Ray March + Pipelined Hitscan):** All 24 rays march simultaneously using 66-gate pure-NOR adders (`lean_add_u8_s5`) and a 188-gate quadrant-factored `16×16` `E1M1` map LUT, latching `out_dist`, `out_tex` (7 WAD textures), `out_shade`, and **exact texture U-coordinates `out_u = shade ? rx[0..3] : ry[0..3]` (just 12 gates/ray!)**. Simultaneously, a 2-stage pipelined hitscan unit checks enemy `(fwd, perp)` crosshair alignment and center-wall occlusion (`out_dist[12]`) so closed doors block bullets!
  - **`step == 15` (Double-Buffer Latch):** Latches all 24 columns and player pose cleanly so HDMI renders tear-free authentic 1993 `DOOM1.WAD` artwork while the bottom-right sidebar displays the live raw `640×432` H.264 silicon frame (Cyan `y < 128` flip-flops + Emerald 19K gates).
- **Run on Pi:**
  ```bash
  uv run tools/pi_play.py demos/11_doom_e1m1/main.bin
  ```
- **Keys:** **`W`/`S`** move · **`A`/`D`** turn · **`F`/`SPACE`** fire pistol · **`[E]`** open `BIGDOOR2` / `BIGDOOR4` / hit `EXITDOOR` · `[T]` Auto-Tour · **`[X]`** Ray-March X-Ray · `[R]` reset

---

## 4. Presentation Quick-Run Cheat Sheet

| # | Demo | Pi Zero Command (`Ctrl-C` between demos) | Killer Keypress |
|---|---|---|---|
| 1 | Game of Life | `uv run tools/pi_play.py demos/01_life/main.bin` | `[S]` step |
| 2 | Wireworld | `uv run tools/pi_play.py demos/02_wireworld/main.bin` | `[SPACE]` pause |
| 3 | Verilog (`7seg` + `Simon`) | `uv run tools/pi_play.py demos/03_verilog/main.bin` | `[1]` → `[2]` |
| 4 | VPU-8 SUBLEQ CPU | `uv run tools/pi_play.py demos/04_vpu8/main.bin` | `[1]` → `[2]` → **`[X]` X-Ray** |
| 5 | 4-Core SIMD Cluster | `uv run tools/pi_play.py demos/05_cluster/main.bin` | `[SPACE]` |
| 6 | Playable Verilog Pong | `uv run tools/pi_play.py demos/06_pong/main.bin` | **`W`/`S`** live play |
| 7 | Neural Network NPU | `uv run tools/pi_play.py demos/07_nn/main.bin` | **`0`..`9`** pick digit |
| 8 | 32-Bit RISC-V CPU | `uv run tools/pi_play.py demos/08_riscv/main.bin` | `[1]` → `[2]` → `[3]` → `[X]` |
| 8b | Live CPU Teleportation | `uv run tools/riscv_migrate.py --mode roundtrip --flash demos/08_riscv/main.bin --select-prog 2 --warmup-s 3.0 --apple-ticks 1500 --verbose` | Hands-free! |
| 9 | Playable 3D DOOM | `uv run tools/pi_play.py demos/09_doom/main.bin` | **`W/A/S/D`**, **`F`**, **`[X]`** |
| 10 | AI Plays 3D DOOM | `uv run tools/pi_play.py demos/10_ai_doom/main.bin` | Static `.mp4` in QuickTime! |
| 11 | **Real `DOOM1.WAD` `E1M1`** | `uv run tools/pi_play.py demos/11_doom_e1m1/main.bin` | **`W/A/S/D`**, **`F`**, **`[E]`** doors! |

---

## 5. Export Standalone `.mp4` Proof Videos (Play in QuickTime / VLC / FFmpeg)

```bash
uv run tools/export_video.py --demo life         --ticks 60   --out life.h264    --mp4 life.mp4    --verify
uv run tools/export_video.py --demo verilog-7seg --ticks 20   --out 7seg.h264    --mp4 7seg.mp4    --verify
uv run tools/export_video.py --demo riscv-fib    --ticks 3900 --out rv32.h264    --mp4 rv32.mp4    --verify
uv run tools/export_video.py --demo ai-doom      --ticks 480  --out ai_doom.h264 --mp4 ai_doom.mp4 --verify
uv run tools/export_video.py --demo e1m1         --ticks 240  --out e1m1.h264    --mp4 e1m1.mp4    --verify
```
All `--demo` choices: `life`, `wireworld`, `verilog-7seg`, `verilog-simon`, `vpu8-decrypt`, `vpu8-fib`, `vpu8-cluster`, `pong`, `nn`, `riscv-decrypt`, `riscv-fib`, `riscv-primes`, `doom`, `ai-doom`, `e1m1`.

---

## 6. Repository Layout & Build / Verification Commands

```
demos/           01_life/ .. 11_doom_e1m1/   (each demo's bare-metal main.c, Makefile & LZSS stream headers)
vpu8/            h264/ + silicon compilers   (life, wireworld, verilog, cpu, nn, riscv, doom, ai_doom, doom_wad, runtime)
examples/        Synthesizable Verilog RTL   (counter_7seg.v, simon_cipher.v, pong.v, riscv_rv32e.v, doom_raycaster.v)
pi/              Bare-metal ARMv6 runtime    (runtime/ VCHIQ+MMAL+HDMI+LZSS, firmware/probe_vchiq/, secureboot/)
tools/           pi_play.py, export_video.py, gen_hdmi_demos.py, riscv_migrate.py, vt_decode.m, pi_power.c
tests/           Host C UBSan ABI models + RefH264Decoder / FFmpeg / Apple VideoToolbox verification suites
docs/vc04_ref/   Linux vc04_services reference headers validated by tests/check_wire_abi.py
```

```bash
# Regenerate all embedded C H.264 stream headers (or pass --only <name>)
uv run tools/gen_hdmi_demos.py

# Regenerate real DOOM1.WAD visual assets header (demos/11_doom_e1m1/e1m1_assets.h)
uv run python -m vpu8.doom_wad.assets

# Build & run host C ABI + UBSan models, ARMv6 runtime, probe, and all 11 demos
make -C tests
make -C pi/runtime RUN=0
make -C pi/firmware/probe_vchiq RUN=0
for d in demos/*/; do make -C "$d" RUN=0 || exit 1; done

# Run Python + FFmpeg + Apple Silicon VideoToolbox verification suites
uv run python -m unittest tests/test_nn.py -v
uv run python tests/test_migrate.py
uv run python tests/test_doom.py
uv run python tests/test_ai_doom.py
uv run python tests/test_doom_e1m1.py
```
