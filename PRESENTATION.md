# 5-Minute Live Presentation Playbook

A timed, minute-by-minute speaker guide for presenting **VPU-8** in **5 minutes flat**—covering the core H.264 trick, how the videos are compiled, the bare-metal Pi Zero upload pipeline, what the audience sees on HDMI at every step, and the exact copy-pasteable commands.

---

## Pre-Flight Setup (Do 2 Minutes Before Presenting)

1. Plug the **Raspberry Pi Zero** into **mini-HDMI** (projector) and **USB-UART** (your Mac).
2. Make sure no stray terminal is holding the serial port (`lsof /dev/cu.usbserial*` should be empty).
3. Pre-export `ai_doom.mp4` once (for the 30-second QuickTime finale):
```bash
uv run tools/export_video.py --demo ai-doom --ticks 480 --out ai_doom.h264 --mp4 ai_doom.mp4 --fps 30 --verify
```
4. **Golden rule on stage:** Press **`Ctrl-C`** to exit `pi_play.py` before running the next command.

---

## The 5-Minute Timeline at a Glance

| Time | Segment | What Happens |
|---|---|---|
| **`0:00 – 0:50`** | **The Trick, Video Compiler & Pi Pipeline** | 3-sentence foundation + how `.h264` circuits are built & flashed |
| **`0:50 – 1:40`** | **Demo 1 — VPU-8 CPU + `[X]` Gate X-Ray** (`04_vpu8`) | Live decryption + swapping programs on 1 static loop + seeing the hidden gate frames flash! |
| **`1:40 – 2:20`** | **Demo 2 — Playable Verilog Pong** (`06_pong`) | Proves real-time live input (`W`/`S`) via 2 `I_PCM` macroblocks—impossible to pre-record |
| **`2:20 – 3:15`** | **Demo 3 — Genuine 32-Bit RISC-V (`RV32E`) CPU** (`08_riscv`) | Live 32-bit RISC-V disassembler, 16×32-bit regs, Decrypt / Fibonacci / Primes on 1 static loop! |
| **`3:15 – 4:15`** | **Demo 4 — Real `DOOM1.WAD` `E1M1: Hangar`** (`11_doom_e1m1`) | Playable 1993 E1M1 (`19,097` gates): walk, shoot Zombiemen, open `BIGDOOR2` (`[E]`), `[X]` Ray X-Ray! |
| **`4:15 – 5:00`** | **Demo 5 (Finale) — Autonomous AI Playing 3D DOOM** (`10_ai_doom`) | Live on Pi Zero HDMI + QuickTime `.mp4`: neural net (`17→8→4`) playing 3D DOOM in 1 static video (`0` inputs!) |

---

## `0:00 – 0:50` — Foundation: The Trick, How Videos Are Made, & The Upload Pipeline

### 1. The 3-Part Trick (20 seconds)
> *"Inside this $5 Raspberry Pi Zero is a fixed-function H.264 video decoder meant only for playing movies. We turned it into programmable digital silicon—running CPUs, neural nets, and 1993 DOOM—with zero ARM game logic and zero GPU shaders."*

1. **Pixels = Bits (Flip-Flops):** Each `8×8` grayscale block stores logic `0` (luma `0`, black) or logic `1` (luma `127`, gray). No DCT residuals, no sub-pel interpolation, deblocking off—so bits stay exact forever.
2. **Motion Vectors = Wires:** Integer `B_8x8` motion vectors copy any `(x, y)` block from the previous frame to any `(x', y')` in the next frame—literally wiring flip-flops to logic gates.
3. **Weighted Prediction + Clamping = Universal `NOR` Gates:** H.264 lets a B-frame scale/offset two motion-compensated blocks and clamp to `[0, 255]`. With `w0 = -2, w1 = -2, offset = 127`, every macroblock computes:
   - `Clip1Y(127 - A - B) = NOR(A, B)` (and `Clip1Y(-2A + 127) = NOT(A)`).
   - Because **`NOR` is functionally complete**, *any* digital computer can be built out of standard H.264 B-frames! *(And with `w0 = +2, w1 = -2`, one frame computes native hardware `ReLU(P - N)` for neural networks!)*

### 2. How the Videos Are Made (15 seconds)
```mermaid
flowchart LR
    A["Verilog / CPU / DOOM<br/>in Python"] --> B["NOT / NOR<br/>Gate Netlist"]
    B --> C["Pack Gate Levels into<br/>K H.264 B-Frames<br/>(Frame 0 = Boot State,<br/>Frames 1..K-1 = Gates,<br/>Frame K = Save-State)"]
    C --> D["LZSS Compress into<br/>*_stream.h C Header"]
```
- **Frame 0 (`I_PCM` IDR):** Loads the starting memory/registers/map once.
- **Frames `1..K` (Looping B-Frames = 1 Clock Tick):** Frames `1..K-1` ripple through logic levels; **Frame `K`** latches the updated state back into the top rows as the new reference frame. Looping the exact same static `K`-frame video clocks the circuit forever.

### 3. The Upload & Execution Pipeline (15 seconds)
```mermaid
flowchart LR
    MAC["Mac: tools/pi_play.py<br/>1. Flash main.bin over UART<br/>2. Forward live keystrokes"] --> ARM["Bare-Metal ARM1176<br/>1. Decompress LZSS stream<br/>2. Patch live keys into 2 I_PCM MBs<br/>3. Stream via VCHIQ / MMAL"]
    ARM --> VC4["VideoCore IV H.264 Decoder<br/>(ril.video_decode)<br/>Executes ALL gates & logic"]
    VC4 -- "Decoded Y Plane<br/>in Shared DMA RAM" --> ARM2["ARM1176 (Passive Readout)<br/>Reads 0/127 state pixels &<br/>blits 640x480 HDMI HUD"]
    ARM2 --> HDMI["HDMI Monitor<br/>(2D Scanout Only, 0 Shaders)"]
```
- The ARM **never executes game physics, CPU instructions, AI, or raycasting**—it only feeds compressed H.264 bytes to `ril.video_decode`, reads back the decoded grayscale pixels from DMA memory, and draws a human-readable dashboard on HDMI.

---

## `0:50 – 1:40` — Demo 1: VPU-8 CPU + `[X]` Gate X-Ray (`demos/04_vpu8`)

```bash
uv run tools/pi_play.py demos/04_vpu8/main.bin
```
*(Upload time: ~7s — start talking while it uploads!)*

- **What you see on HDMI:**
  - **Left panel (Raw H.264 Silicon Frame, `320×240`):** Three color-coded bands of the actual decoded video frame:
    - **Cyan (top):** Rotating 64-byte RAM tape (motion vectors shift it for zero gates!)
    - **Amber (middle):** CPU registers (`PC`, `A`, `B`, `TMP`)
    - **Emerald (bottom):** Combinational `NOT`/`NOR` gate fabric
  - **Right panel (Live Debugger):** Decrypted output banner, live `SUBLEQ` disassembly, and un-rotated 64-byte hex RAM dump.
- **Live actions (30 seconds):**
  1. Watch **`[1]`** decrypt **`"DECODED BY H264!"`** letter-by-letter inside the RAM dump.
  2. Press **`[2]`** to switch to **Fibonacci** — say: *"Frames 1 through 48 are literally the exact same static video loop; only Frame 0's starting RAM changed."*
  3. Press **`[X]` (Gate X-Ray Mode)** — say: *"Normally HDMI only shows the clean save-state Frame 48. X-Ray slows down to reveal Frames 1 through 47 actually computing inside the video decoder!"*
- Press **`Ctrl-C`** to exit.
- **Video preview on Mac (no Pi):**
  ```bash
  uv run tools/export_video.py --demo vpu8-decrypt --ticks 1200 --out vpu8.h264 --mp4 vpu8.mp4 --verify && open vpu8.mp4
  ```

*(Optional gentler opener if you have 30 extra seconds: `demos/01_life/main.bin` shows a 16-frame Gosper Glider Gun, or `demos/03_verilog/main.bin` shows a Verilog 7-segment counter literally drawing its own glowing digit in H.264 pixels!)*

---

## `1:40 – 2:20` — Demo 2: Playable Verilog Pong (`demos/06_pong`)

```bash
uv run tools/pi_play.py demos/06_pong/main.bin
```
*(Upload time: ~5s)*

- **What you see on HDMI:**
  - **Top:** Live Pong arcade court with ball, paddles, hardware-decoded 7-segment scores (`seg1`, `seg2` computed in H.264 gates!), and live input pin indicators.
  - **Bottom:** Raw `320×240` H.264 silicon (`911` `NOT`/`NOR` gates compiled straight from `examples/verilog/pong.v`).
- **Live actions (25 seconds):**
  1. Let the AI rally bounce for 5 seconds.
  2. Press **`W` / `S`** to immediately take over Player 1 live!
  3. Say: *"This proves it cannot be pre-recorded video. Every keystroke patches just 2 tiny raw `I_PCM` macroblocks at the end of Frame 1—Frames 2 through 32 stay 100% static—and the H.264 decoder computes ball physics, paddle collision, AI, and scoring."*
- Press **`Ctrl-C`** to exit.
- **Video preview on Mac (no Pi):**
  ```bash
  uv run tools/export_video.py --demo pong --ticks 120 --out pong.h264 --mp4 pong.mp4 --verify && open pong.mp4
  ```

---

## `2:20 – 3:15` — Demo 3: Genuine 32-Bit RISC-V (`RV32E`) Processor (`demos/08_riscv`)

```bash
uv run tools/pi_play.py demos/08_riscv/main.bin
```
*(Upload time: ~9s)*

- **What you see on HDMI:**
  - **Top/Left Debugger HUD (`640×480`):** Live **built-in 32-bit RISC-V disassembler** (`PC`, `IR`, mnemonics like `LW`, `XOR`, `ADD`, `BNE`, `SW`), all **16 × 32-bit registers (`x0..x15`)** highlighting amber on every write, an **un-rotated 32-word hex RAM dump**, and the live decoded output banner.
  - **Raw Silicon Panel:** Live `640×480` decoded H.264 frame (**Cyan** top = `1,595` flip-flops, **Green** bottom = `1,722` `NOT`/`NOR` gates).
- **Live actions (45 seconds):**
  1. Watch **`[1]`** execute real 32-bit RISC-V instructions decrypting **`"RISC-V RV32E IN H.264!! "`** 4 bytes at a time via `LW`/`XOR`/`SRLI`/`ADD`/`SW`.
  2. Press **`[2]`** to hot-swap into **32-Bit Fibonacci** (`1, 1, 2, 3, ..., 610, 987`), then press **`[3]`** for **32-Bit Primes** (`2, 3, 5, ..., 29`).
  3. Tap **`[X]`** briefly to flash Gate X-Ray mode.
- **Killer line:** *"Using a SERV-inspired 1-bit bit-serial ALU and zero-gate motion-vector register/RAM rotation, we fit a genuine 32-bit RISC-V processor into just `1,722` `NOT`/`NOR` gates—and all three RISC-V programs run on the exact same static 48-frame H.264 video loop."*
- Press **`Ctrl-C`** to exit.
- **Video preview on Mac (no Pi):**
  ```bash
  uv run tools/export_video.py --demo riscv-fib --ticks 3900 --out rv32_fib.h264 --mp4 rv32_fib.mp4 --verify && open rv32_fib.mp4
  ```

---

## `3:15 – 4:15` — Demo 4: Real 1993 `DOOM1.WAD` `E1M1: Hangar` (`demos/11_doom_e1m1`)

```bash
uv run tools/pi_play.py demos/11_doom_e1m1/main.bin
```
*(Upload time: ~25s — great moment to explain the 19,097-gate E1M1 architecture while the progress bar fills!)*

- **What you talk through during the 25s upload:**
  - *"We parsed the genuine 4.2 MB Shareware `DOOM1.WAD` (`E1M1: Hangar`) and compiled the entire game into **19,097 `NOT`/`NOR` gates** and **1,249 flip-flops** inside a `640×432`, 32-frame H.264 loop."*
  - *"All 24 parallel 3D rays, wall texture U-coordinates (`out_u`), wall-sliding collision, `[E]` opening doors, 3 shootable enemies with chase & firing AI, hitscan pistol combat, health, ammo, and victory run **100% inside the H.264 decoder**. The ARM only reads those decoded outputs and blits the genuine 1993 `DOOM1.WAD` textures, sprites, and status bar."*
- **What you see on HDMI:**
  - **Top-Left (`432×320`):** Real 1993 `DOOM1.WAD` `E1M1: Hangar`—`STARTAN3` tan pillars, `BIGDOOR2`, blue `COMPTILE` Computer Room, Zombiemen & Imp sprites, Doomguy’s pistol + muzzle flash.
  - **Bottom-Left:** Authentic 1993 **`STBAR` status bar** with reactive Doomguy face (`STFST`, `STFOUCH` when shot!) and red `STTNUM` digits for **AMMO**, **HEALTH**, and **KILLS**.
  - **Top-Right:** Live `16×16` `E1M1` automap with all **24 real-time H.264 ray beams**, doors, Medkit `+`, and live enemies (`Z`/`I`).
  - **Bottom-Right:** Live raw `640×432` H.264 silicon frame (Cyan `1,249` flip-flops on top, Emerald `19,097` gates below).
- **Live actions (35 seconds):**
  1. Let Auto-Tour shoot Zombieman #0 (`AMMO 50 → 48`, `KILLS 1/3`).
  2. Press **`W`/`A`/`S`/`D`** to take over, **`F`** to fire your pistol, and walk up to `BIGDOOR2` and press **`E`** to slide it open into the blue Computer Room!
  3. Tap **`[X]` (Ray-March X-Ray)** for 5 seconds so everyone sees all 24 H.264 rays marching step-by-step across the E1M1 automap!
- Press **`Ctrl-C`** to exit.
- **Video preview on Mac (no Pi):**
  ```bash
  uv run tools/export_video.py --demo e1m1 --ticks 240 --out e1m1.h264 --mp4 e1m1.mp4 --verify && open e1m1.mp4
  ```

---

## `4:15 – 5:00` — Demo 5 (Finale): Autonomous AI Playing 3D DOOM (`demos/10_ai_doom`)

```bash
uv run tools/pi_play.py demos/10_ai_doom/main.bin
```
*(Upload time: ~14s)*

- **What you see on HDMI:**
  - **Left (3D Viewport):** Live autonomous 24-column 3D dungeon exploration + plasma blaster combat—with **zero keyboard inputs and zero ARM AI**.
  - **On-Silicon Neural Network Brain Panel:** Live hidden neurons **`H0..H7`**, recurrent turn-memory neuron **`MEM`**, and **`[FWD] / [LEFT] / [RIGHT] / [FIRE]`** action pills—all read straight out of the decoded H.264 pixels!
  - **Right:** 2D ray minimap + raw `480×320` H.264 silicon frame—**point to the very bottom rows of the raw H.264 frame**, where H.264 gates self-render a glowing **`24×8` 3D corridor** directly inside the video pixels!
- **Live actions (30 seconds):**
  1. Watch the on-silicon neural network (`17 → 8 → 4`, `98.7%` policy accuracy) navigate corners, avoid walls, and fire automatically (`8,665` `NOT`/`NOR` gates, `0` `I_PCM` inputs!).
  2. Tap **`[X]`** (Ray-March X-Ray) or `[SPACE]` / `[S]` (single-step 1 3D frame) to show each AI decision happening inside the video loop.
  3. Press **`Ctrl-C`** to exit, then open the standalone `.mp4` in QuickTime for the final mic-drop:
- **Video preview on Mac (no Pi — the QuickTime mic-drop!):**
  ```bash
  open ai_doom.mp4
  # (Or generate + open on the spot:)
  uv run tools/export_video.py --demo ai-doom --ticks 480 --out ai_doom.h264 --mp4 ai_doom.mp4 --fps 30 --verify && open ai_doom.mp4
  ```
- **Closing line:** *"What you just saw on the Pi—and what's playing in QuickTime right now—is ONE 100% static looping H.264 video with zero inputs and zero CPU code. Decoding the video IS the 3D raycaster, the neural network deciding where to move and shoot, and the glowing 3D corridor rendering itself."*

---

## 30-Second Q&A Armor (Answers to the 4 Questions Judges Always Ask)

| Question | Crisp 1-Sentence Answer |
|---|---|
| **"Isn't the ARM CPU secretly running the game?"** | *"No—every demo exports to a raw `.h264` file (`tools/export_video.py --verify`) and produces the exact same CPU outputs, AI decisions, and 27,136-frame DOOM playthrough in stock `ffmpeg` on a laptop with zero ARM code."* |
| **"Aren't you using the Pi's GPU shaders?"** | *"Zero OpenGL, zero shaders, zero QPU compute—we only use the fixed-function H.264 video decoder (`ril.video_decode`) and passive 2D HDMI scanout."* |
| **"Could the HDMI demo be pre-recorded?"** | *"In Pong (`06_pong`) and `E1M1` DOOM (`11_doom_e1m1`), my live keystrokes (`W/A/S/D/F/E`) are patched into 2 `I_PCM` macroblocks of Frame 1—and in `08_riscv`, pressing `[1]`/`[2]`/`[3]` hot-swaps 3 different RISC-V programs onto the exact same static 48-frame loop."* |
| **"Why does the ARM draw the DOOM textures instead of H.264?"** | *"H.264 computes 100% of the game state, 3D ray depths, texture U-coordinates (`out_u`), doors, AI, and combat in 19,097 gates; the ARM acts as a passive 1993 VGA texture blitter so you see real `DOOM1.WAD` art instead of 1,249 grayscale bits (and `ai_doom.mp4` proves H.264 can self-render 3D pixels directly too)."* |

---

## Bonus Demos (If You Have Extra Time or Someone Asks)

- **`demos/01_life/main.bin`** — Conway's Game of Life (`16` f/gen, Gosper Glider Gun + Pulsar)
  - Mac preview: `uv run tools/export_video.py --demo life --ticks 60 --out life.h264 --mp4 life.mp4 --verify && open life.mp4`
- **`demos/02_wireworld/main.bin`** — Wireworld Forward/Reverse Diodes + Dual-Clock XOR Gate
  - Mac preview: `uv run tools/export_video.py --demo wireworld --ticks 60 --out ww.h264 --mp4 ww.mp4 --verify && open ww.mp4`
- **`demos/03_verilog/main.bin`** — Real Verilog `.v` compiler (`[1]` self-rendered 7-seg counter, `[2]` 16-bit Simon block cipher)
  - Mac preview: `uv run tools/export_video.py --demo verilog-7seg --ticks 20 --out 7seg.h264 --mp4 7seg.mp4 --verify && open 7seg.mp4`
- **`demos/05_cluster/main.bin`** — 4-Core Parallel VPU-8 SIMD Cluster (4 CPUs in 1 `640×480` video stream)
  - Mac preview: `uv run tools/export_video.py --demo vpu8-cluster --ticks 600 --out cluster.h264 --mp4 cluster.mp4 --verify && open cluster.mp4`
- **`demos/07_nn/main.bin`** — 16-Frame Native Neural Network NPU (press **`0`..`9`** to classify handwritten digits using single-frame hardware `ReLU`!)
  - Mac preview: `uv run tools/export_video.py --demo nn --digit all --out nn.h264 --mp4 nn.mp4 --verify && open nn.mp4`
- **`demos/09_doom/main.bin`** — Playable 24-Column 3D DOOM Raycaster (`8,123` gates)
  - Mac preview: `uv run tools/export_video.py --demo doom --ticks 96 --out doom.h264 --mp4 doom.mp4 --verify && open doom.mp4`
