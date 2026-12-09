# How VPU-8 Works: The Complete Ground-Up Guide

> **Who this guide is for:** You don’t need a background in computer science, video codecs, or chip design. If you roughly know what **memory** (storing numbers) and **registers** (a CPU’s tiny scratchpad slots) are, this guide explains **every single piece of this system**—from a single black-or-white square, to where live data physically lives inside the Raspberry Pi’s GPU memory, all the way up through all **6 levels of technical complexity** (Game of Life, Wireworld, a Neural Network, a Verilog-to-H.264 Compiler, Playable Pong, an 8-bit SUBLEQ CPU + 4-Core Cluster, and a real 32-bit RISC-V `RV32E` Processor).

---

## Table of Contents

1. [The Big Picture (And Why It Isn’t a Pre-Recorded Movie)](#1-the-big-picture-and-why-it-isnt-a-pre-recorded-movie)
2. [How Any Computer Works: Just Two Tiny Lego Bricks](#2-how-any-computer-works-just-two-tiny-lego-bricks)
3. [Hijacking H.264: Turning Movie Math into Wires & `NOR` Gates](#3-hijacking-h264-turning-movie-math-into-wires--nor-gates)
4. [Frame 0 vs. Frames 1..K — And Where Live Memory Physically Lives](#4-frame-0-vs-frames-1k--and-where-live-memory-physically-lives)
5. [Inside the Raspberry Pi Zero: Memory Map & Passive Data Extraction](#5-inside-the-raspberry-pi-zero-memory-map--passive-data-extraction)
6. [The 3 Operating Models Across All 8 Demos](#6-the-3-operating-models-across-all-8-demos)
7. [Progressive Technical Deep Dive (Levels 1 through 6)](#7-progressive-technical-deep-dive-levels-1-through-6)
   - [Level 1: Uniform Grid Silicon — Conway’s Game of Life & Wireworld](#level-1-uniform-grid-silicon--conways-game-of-life--wireworld)
   - [Level 2: Native Hardware Tensor Math — H.264 Neural Network NPU](#level-2-native-hardware-tensor-math--h264-neural-network-npu)
   - [Level 3: Custom `NOR`-Gate Circuits & The Verilog-to-H.264 Compiler](#level-3-custom-nor-gate-circuits--the-verilog-to-h264-compiler)
   - [Level 4: Live Interactive Hardware — Playable Pong with `I_PCM` Input Injection](#level-4-live-interactive-hardware--playable-pong-with-i_pcm-input-injection)
   - [Level 5: Programmable 8-Bit Computer (`VPU-8`) & 4-Core SIMD Cluster](#level-5-programmable-8-bit-computer-vpu-8--4-core-simd-cluster)
   - [Level 6: Genuine 32-Bit RISC-V (`RV32E`) Processor (`H264-RV32`)](#level-6-genuine-32-bit-risc-v-rv32e-processor-h264-rv32)
8. [Master Comparison Table of All 8 Demos](#8-master-comparison-table-of-all-8-demos)

---

## 1. The Big Picture (And Why It Isn’t a Pre-Recorded Movie)

Inside a $5 Raspberry Pi Zero, there are **two completely separate processors** on the same chip:
1. An **ARM CPU** (the general-purpose brain).
2. A **VideoCore IV H.264 hardware video decoder** (a fixed-function circuit built only to decode movies).

### First, Clear Up the #1 Misconception
A very common question when seeing this project is:
> *"Wait—did a Python script simulate RISC-V or Fibonacci on my Mac, record a movie of the answer, and load that movie onto the Pi?"*

**NO.** Here is why that is 100% NOT what happens:
- **Python never runs the program to generate the video.** Python only compiles the **empty physical CPU wiring** into a tiny static chunk of **48 H.264 frames** (`loop_buf`, ~34 KB).
- Those exact same 48 frames run **Decrypt**, **Fibonacci**, and **Primes** without changing a single byte. They contain **zero** Fibonacci numbers, **zero** primes, and **zero** decrypted text.
- **Frame 0** only contains the **un-executed starting RAM** (all output slots are `0, 0, 0, ...`, and Decrypt’s RAM holds only scrambled ciphertext—the plaintext string does not exist anywhere in Frame 0 or in the 48-frame loop!).
- **The actual computation happens live inside the Pi’s H.264 video decoder chip** (or inside QuickTime/VLC/FFmpeg when you export a `.mp4`).
- And in **Playable Pong (`demo_pong_hdmi`)**, you can literally press `W` and `S` live on your keyboard and watch the H.264 video chip move your paddle, bounce the ball, and update the score—which is impossible to pre-record!

*(Why are there software emulators like `rv32_run()` in the Python codebase? Strictly as an **answer key for automated unit tests**—just like Intel runs a software simulator to verify their physical CPU chip didn't make a math error. They are never used to generate the video or Pi firmware.)*

---

## 2. How Any Computer Works: Just Two Tiny Lego Bricks

Every computer on Earth represents all data (numbers, text, code, game positions) as **`0`s and `1`s** (**bits**). Eight bits make a **byte** (`0..255`), and 32 bits make a **32-bit word** (used by RISC-V).

To compute *anything* with bits, you only need **two building blocks**:

### Lego Brick 1: Wires
A wire copies a `0` or `1` from spot A to spot B.

### Lego Brick 2: One Tiny Decision Rule (`NOR`)
A **`NOR` gate** takes two inputs (`A` and `B`) and follows one rule:
- Output **`1`** *only* when **both** `A` and `B` are `0`.
- Otherwise, output **`0`**.

| Input A | Input B | `NOR(A, B)` |
| :---: | :---: | :---: |
| `0` | `0` | **`1`** |
| `1` | `0` | `0` |
| `0` | `1` | `0` |
| `1` | `1` | `0` |

**`NOR` is universal**—wiring `NOR` gates together creates every other circuit in a computer:
- **`NOT(A)`** (flip a bit): plug `A` into both inputs of a `NOR` gate.
- **`OR(A, B)`**: `NOT(NOR(A, B))`.
- **`AND(A, B)`**: `NOR(NOT(A), NOT(B))`.
- **`XOR(A, B)`**: `NOR(NOR(A, B), AND(A, B))`.
- **Mux (`if sel then X else Y`)**: 4 `NOR`/`NOT` gates.
- **Adders, Subtractors, Comparators, Shift Registers, State Machines**: combinations of the above.

### Add Memory + a Clock = A Computer
A computer simply loops:
1. Hold the current **state** (RAM + registers) in memory.
2. Push those bits through layers of wires and `NOR` gates to calculate the **next** state.
3. Save the next state back into memory.
4. Repeat—each pass is one **clock tick**.

---

## 3. Hijacking H.264: Turning Movie Math into Wires & `NOR` Gates

When a movie plays in H.264 (the format behind YouTube, Netflix, and `.mp4`), consecutive video frames look mostly alike. To compress movies, H.264 gives the video decoder chip **two built-in hardware operations**:

1. **Motion Vectors (Block Copy-Paste):**
   The video chops each frame into `8×8` or `16×16` pixel squares and says:
   > *"For square `(x, y)` in this frame, copy square `(x + dx, y + dy)` from a previous frame."*
2. **Explicit Weighted Prediction (Brightness Fades):**
   Designed for cross-fades between movie scenes, H.264 lets a frame say:
   > *"Take copied pixel `A` from one past frame and pixel `B` from another, multiply by weights `(w0, w1)`, add offsets `(o0, o1)`, and **clamp** the result to `0..255` (pure black to pure white)."*

### Turning Movie Math into Digital Logic

We represent bits as grayscale pixel brightness (luma `Y`) in `8×8` squares:
- Brightness **`0`** (black) = logic **`0`**
- Brightness **`127`** (medium gray) = logic **`1`**

Now our two Lego bricks appear directly in the video chip’s hardware:

1. **Wires = Motion Vectors**
   To wire a bit at `(x1, y1)` to a gate at `(x2, y2)`, we emit an `8×8` motion vector pointing `(x2, y2)` back to `(x1, y1)` in the previous frame.

2. **`NOR` & `NOT` Gates = Brightness Fade + Clamping**
   Linear math (`a·x + b·y + c`) alone can never build a computer because it has no "switch." **Clamping negative brightness to `0` (`Clip1Y`) is the nonlinear switch!**
   We set explicit H.264 weights `w = -2, o = 127` on every logic frame:
   - **Bi-directional (`PRED_BI`, 2 inputs `A` and `B`):** H.264 computes $\text{clip}_{0..255}\big(\lfloor(-2A - 2B + 1)/2\rfloor + 127\big) = \text{clip}_{0..255}(127 - A - B)$:

   | Square `A` | Square `B` | `127 - A - B` | Clamped to `0..255` | Logic Result |
   | :---: | :---: | :---: | :---: | :---: |
   | `0` (`0`) | `0` (`0`) | `127` | **`127`** | **`1`** |
   | `127` (`1`) | `0` (`0`) | `0` | **`0`** | **`0`** |
   | `0` (`0`) | `127` (`1`) | `0` | **`0`** | **`0`** |
   | `127` (`1`) | `127` (`1`) | `-127` | **`0`** | **`0`** |

   That is an exact **`NOR(A, B)` gate**.
   - **Single reference (`PRED_L0`, 1 input `A`):** H.264 computes $\text{clip}_{0..255}(-2A + 127)$:
     - `0` → `127` (`1`)
     - `127` → `-127` clamped to `0` (`0`)
     That is an exact **`NOT(A)` gate**.

### Why Doesn’t the Picture Ever Blur or Drift?
Three H.264 settings guarantee **100% bit-exact integer arithmetic**:
1. **Zero DCT residuals** (`coded_block_pattern = 0`) — no lossy frequency compression.
2. **Whole-pixel motion vectors** (strict multiples of 4 quarter-pels) — no fractional sub-pixel interpolation filter.
3. **Deblocking filter disabled** (`disable_deblocking_filter_idc = 1`) — no edge smoothing across block boundaries.

---

## 4. Frame 0 vs. Frames 1..K — And Where Live Memory Physically Lives

This is the core mechanism that makes everything click. **Different frames play completely different roles:**

- **Frame 0 (sent ONCE at boot)** = **THE PROGRAM / STARTING STATE** (your software sitting in RAM before it runs).
- **Frames 1 .. K (sent over and over)** = **THE CPU / CIRCUIT WIRING** (fixed hardware rules; contains *no* stored answers).

### Step-by-Step: What Happens Inside the Video Chip’s Memory (The DPB)

Every H.264 decoder contains an internal slice of real SDRAM called the **Decoded Picture Buffer (DPB)**, which holds the **last 2 (or 4) finished pictures** so upcoming B-frames can reference them.

**Frame 0 is NEVER looped.** Here is the exact timeline of what the ARM sends and what physically lives inside the GPU’s 2-slot DPB during a 48-frame-per-tick CPU (like VPU-8 or RISC-V):

```text
What the ARM sends to the H.264 chip:
  At boot (ONCE):     [ SPS + PPS + Frame 0 ]
  Loop #1 (Tick 1):   [ Frame 1, Frame 2, ..., Frame 48 ]
  Loop #2 (Tick 2):   [ Frame 1, Frame 2, ..., Frame 48 ]   <-- EXACT SAME bytes! NO Frame 0!
  Loop #3 (Tick 3):   [ Frame 1, Frame 2, ..., Frame 48 ]   <-- EXACT SAME bytes! NO Frame 0!
```

Now watch the **GPU’s 2-slot DPB** (the physical RAM slots inside the video chip):

1. **After Frame 0 arrives:**
   - DPB holds: `[ Picture #0 ]` (your un-run program in pixel RAM).
2. **Frame 1 of Loop #1 arrives:**
   - Frame 1 does *not* say "read Frame 0." It says **"read the picture from 1 frame ago"** (`age = 1`), apply Gate Layer 1 (`NOT`/`NOR`), and draw `Picture #1`.
   - DPB holds: `[ Picture #0, Picture #1 ]`.
3. **Frame 2 of Loop #1 arrives:**
   - Frame 2 reads `Picture #1` (`age = 1`) and `Picture #0` (`age = 2`), computes Gate Layer 2, and writes `Picture #2`.
   - Because the DPB only keeps the **newest 2 pictures**, **`Picture #0` is overwritten and gone forever!** Its information now lives transformed inside `Picture #1` and `Picture #2`.
   - DPB holds: `[ Picture #1, Picture #2 ]`.
4. **Frames 3 .. 47 (The 2-Frame Ping-Pong Invariant):**
   - Because *every* frame inverts pixels (`w = -2, o = 127`), any wire or state bit that needs to survive across multiple frames simply `NOT`s itself every frame (`val → ~val → val → ~val`).
   - Because the DPB always keeps the **last 2 frames**, **both** `val` and `~val` are *always* reachable (one at `age = 1`, the other at `age = 2`)!
5. **Frame 48 of Loop #1 finishes (End of Tick 1):**
   - Frame 48 latches every next-state bit (updated RAM & registers) back into the top rows of `Picture #48`.
   - DPB holds: `[ Picture #47, Picture #48 ]`.
6. **Loop #2 begins — the ARM sends the EXACT SAME `Frame 1 .. 48` bytes again:**
   - Frame 1 says *"read the picture from 1 frame ago."* Right now, 1 frame ago is **`Picture #48`** (Tick 1’s updated RAM!), NOT Frame 0!
   - So Frame 1 reads `Picture #48` and writes `Picture #49`. By Frame 48 of Loop #2, the GPU produces **`Picture #96`** (Tick 2’s updated RAM!).
7. **Why doesn’t the H.264 decoder complain that `frame_num` went back to `1`?**
   - H.264 tracks `frame_num` and `poc_lsb` **modulo 16** (`0..15`, wrapping `15 → 0 → 1`).
   - Because every loop length `K` is padded to a **multiple of 16** (`16`, `32`, or `48`), `Picture #48` has `frame_num = 0`. When Loop #2 sends `Frame 1` (`frame_num = 1`), the video chip sees `0 → 1` and treats it as a seamless infinite movie!

**The Punchline:**
> The computer’s live RAM and registers do **not** live in Frame 0 (deleted after Frame 2!), do **not** live in `loop_buf` (read-only wiring!), and do **not** live in ARM variables. **They live physically as pixels inside the GPU’s internal 2-slot (or 4-slot) DPB SDRAM, continuously transforming from Slot A → Slot B → Slot A on every decoded video frame.**

---

## 5. Inside the Raspberry Pi Zero: Memory Map & Passive Data Extraction

On bare-metal Raspberry Pi Zero (no Linux, no OS, no libc, no interrupts), the ARM CPU and VideoCore IV GPU share the board’s 512 MB of SDRAM in three distinct zones:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    Raspberry Pi Zero 512 MB SDRAM                       │
├─────────────────────────────────────────────────────────────────────────┤
│ 1. ARM Private Heap (~16 MB)                                            │
│    • init_buf    : Decompressed Frame 0 (sent ONCE at boot / reset)     │
│    • loop_buf    : Decompressed static B-frame circuit (read-only!)     │
│    • last_y_copy : Snapshot for redrawing while paused                  │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. Shared DMA Buffers (Allocated via Mailbox — both chips see these)    │
│    • in_mbox[0..3]  : ARM copies chunks of init_buf/loop_buf here ->    │
│                       GPU pulls compressed H.264 bytes via DMA          │
│    • out_mbox[0..1] : GPU DMAs finished grayscale Y pixels here ->      │
│                       ARM reads pixels passively (NEVER writes back!)   │
│    • HDMI FB (2x)   : Double-buffered 640x480 RGB screen scanned to TV  │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. VideoCore IV Private GPU RAM (inside start.elf — ARM never writes!)  │
│    • H.264 DPB (2 or 4 picture slots) = LIVE RAM & REGISTERS OF CPU!    │
└─────────────────────────────────────────────────────────────────────────┘
```

### How the ARM Extracts Data Passively (Like a Logic Analyzer)
1. The ARM talks to `ril.video_decode` over our custom bare-metal **VCHIQ + MMAL driver** ([pi/runtime/vchiq.c](file:///Users/joe/Documents/github/vpu8/pi/runtime/vchiq.c), [mmal.c](file:///Users/joe/Documents/github/vpu8/pi/runtime/mmal.c), [h264_engine.c](file:///Users/joe/Documents/github/vpu8/pi/runtime/h264_engine.c)).
2. Whenever the H.264 hardware finishes a frame, it DMAs the uncompressed `I420` picture into `out_mbox` and triggers our callback `on_frame(const uint8_t *y, uint32_t stride, ...)`.
3. At the end of every tick (`frame_idx % K == 0`), the ARM reads pixel brightness at known `(px, py)` cell centers (`gx*8 + 4, gy*8 + 4`):
   - `y[py * stride + px] >= 64` → bit **`1`**; `< 64` → bit **`0`**.
4. For rotating memories (VPU-8 and RISC-V), the ARM reads the rotation counter `T` and un-rotates each word/byte/bit to its logical address for display, renders the human-readable HUD onto the back buffer of the HDMI framebuffer ([hdmi.c](file:///Users/joe/Documents/github/vpu8/pi/runtime/hdmi.c)), flips pages, and recycles `out_mbox` back to the GPU.

### Save States vs. Flashing Gate Frames (Normal HDMI vs. Gate X-Ray vs. Exported `.mp4`)

A natural question is: *"On the HDMI monitor, am I only seeing the finished save state—why don’t I see Frames `1..47` flashing as the logic runs?"*

- **Normal HDMI mode (Clean Save States):** By default, `on_frame()` skips drawing Frames `1..K-1` (`if (sub != 0) return;`) and only updates the HDMI monitor on **Frame `0, K, 2K, 3K, ...`** (the clean end-of-tick state). We do that for two reasons:
  1. **Readability:** Because every intermediate frame inverts pixels (`val → ~val → val`), displaying all 48 frames at full speed looks like rapid strobe flickering.
  2. **Speed:** Skipping intermediate HUD redraws lets the hardware H.264 decoder run at maximum throughput.
- **Gate X-Ray Mode (`[X]` in `demo_riscv_hdmi` and `demo_vpu8_hdmi`):** Press **`X`** over UART (`python3 tools/pi_play.py ...`) to stop skipping Frames `1..47`. The Pi slows down (~20–30 ms/frame) and draws **every single intermediate H.264 frame** (`SUB 01/48 → 02/48 → ... → 48/48`) live on HDMI so you can literally watch signals invert and ripple layer-by-layer through the green `NOR`/`NOT` gate scratchpad until Frame `48` latches the next state into the top rows!
- **What `tools/export_video.py` Does (Standalone `.h264` / `.mp4` Proof Videos):**
  - Because a video file on disk has no C `for (;;)` loop, [export_video.py](file:///Users/joe/Documents/github/vpu8/tools/export_video.py) simply unrolls the loop by writing **Frame 0 once** (`init_bytes`), followed by **`ticks` identical copies of `loop_bytes`** (`Frames 1..K`) back-to-back—doing **zero simulation** in Python.
  - `--mp4` wraps those exact unmodified bytes with `ffmpeg -c:v copy` (zero re-encoding).
  - When you open the `.mp4` in **QuickTime or VLC**, the player does not skip Frames `1..K-1`, so you see **every intermediate gate/neighbor frame flashing in between each clean tick** as QuickTime’s own built-in video decoder physically computes the result!
  - `--verify` runs the exported `.h264` through `ffmpeg`, reads the pixel squares from the very last decoded frame (identical to the Pi’s logic-analyzer readout), and prints the decoded answer.

### Interactive UART Keyboard Controls (`tools/pi_play.py`)
Standard CS140E/CS240LX `my-install` is **one-way** (`Pi → Mac` output only) and never forwards your Mac keyboard to the Pi’s UART RX pin. Use **[tools/pi_play.py](file:///Users/joe/Documents/github/vpu8/tools/pi_play.py)** to flash any `.bin` and immediately open a live raw-mode bidirectional UART keyboard bridge (no Enter key needed; `Ctrl-C` or `Ctrl-]` to quit):

```bash
python3 tools/pi_play.py pi/firmware/demo_riscv_hdmi/main.bin
```

---

## 6. The 3 Operating Models Across All 8 Demos

Every demo in this repository follows one of **three lifecycles**:

### Model A — Infinite Autonomous Loop
*Used by: **RISC-V**, **VPU-8**, **4-Core Cluster**, **Verilog Showcase**, **Game of Life**, **Wireworld**.*
- **Boot:** Send `[SPS, PPS, IDR Frame 0]` once.
- **Run:** Feed the exact same read-only `loop_buf` forever.
- **Reset / Switch Program (`[1]`/`[2]`/`[3]`/`[R]`):** Send a fresh **IDR Frame 0** (in H.264, an IDR keyframe flushes the GPU’s DPB cleanly and loads the new initial state), then keep feeding the **exact same `loop_buf`**.

### Model B — Live Interactive Loop (Real-Time Input Injection)
*Used by: **Playable Pong (`demo_pong_hdmi`)**.*
- **Boot:** Send `[SPS, PPS, IDR Frame 0]` once (centers ball and paddles, zeros score).
- **Run:** Never re-send Frame 0! Live game state stays permanently in the GPU’s 2-slot DPB. On **every tick**, before sending Frame 1, the ARM reads your live UART keypresses (`W`/`S`, `I`/`K`, `A`, `R`) and patches **only the last 2 raw `I_PCM` macroblocks of Frame 1** (~800 bytes) with your 6 controller bits, followed by the 100% static `Frames 2..32`.

### Model C — Stateless One-Shot Accelerator
*Used by: **Neural Network Digit Classifier (`demo_nn_hdmi`)**.*
- **Per-Image Inference:** A digit classifier does not carry state from one digit to the next. For **each** handwritten digit (`0..9`):
  1. The ARM patches that `8×8` digit into a fresh **IDR Frame 0** (flushing the 4-slot DPB and loading the new image).
  2. The ARM immediately feeds the **exact same 16-frame static neural network (`nn_net_buf`, 10.5 KiB)**.
  3. On Frame 16, the ARM reads the 16 hidden activations and 10 class logits (`0..9`), draws the confidence bars, and then repeats for the next digit.

---

## 7. Progressive Technical Deep Dive (Levels 1 through 6)

Below is how every machine in this repo works, ordered from the simplest H.264 trick to the most complex 32-bit processor architecture.

---

### Level 1: Uniform Grid Silicon — Conway’s Game of Life & Wireworld
*Files: [vpu8/life/](file:///Users/joe/Documents/github/vpu8/vpu8/life/), [vpu8/wireworld/](file:///Users/joe/Documents/github/vpu8/vpu8/wireworld/), [demo_life_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_life_hdmi/main.c), [demo_wireworld_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_wireworld_hdmi/main.c)*

**Key idea:** No `NOR` gates and no custom per-cell wiring! Because every cell on a 2D cellular-automaton grid follows the **exact same rule**, every `16×16` macroblock in a frame uses the **exact same motion vector** (`B_L0_16x16` / `B_Bi_16x16`)—making the entire looping bitstream tiny (~324 to 516 bytes compressed!).

- **Why a 4-slot DPB?** There is no "scratchpad area" on the screen—the *entire* picture is the live board `S`. Having 4 DPB slots lets the video chip keep the untouched board `S` in one DPB slot while using the other 3 DPB slots as temporary whole-screen math registers.
- **How Conway’s Game of Life computes `B3/S23` in just 16 frames (`320×192`, `80×48` grid):**
  1. Dead = `0`, Alive = `128`. Frame 1 scales `H = S >> 3` (`0` or `16`).
  2. Frames 2–8 shift `H` in all 8 compass directions (`N, S, E, W, NE, NW, SE, SW`) and sum them with `B_Bi_16x16` (`w0=2, w1=2` → `Clip1Y(A + B)`), producing `A = 16 × neighbor_count` (`0..128`).
  3. Add half-self (`H >> 1 = 8 × alive`) to get `M = 16 × count + 8 × alive`.
  4. Check all `(alive, count)` cases: Life’s rule `(count == 3) OR (alive AND count == 2)` collapses to **one single range check: `40 ≤ M ≤ 56`**!
  5. Three weighted-prediction clamping frames evaluate `40 ≤ M ≤ 56` → outputs `128` (Alive) or `0` (Dead) for all 3,840 cells simultaneously, then pads to frame 16.
  - On HDMI: a **Gosper Glider Gun** continuously launches gliders across the screen next to a period-3 **Pulsar**.
- **How Wireworld computes 4-state digital electronics in 48 frames (`256×128`, `64×32` grid):**
  - States are `0` (Empty), `64` (Copper), `128` (Tail), `192` (Head).
  - Extracts `H = 16` iff `S == 192`, sums 8 shifted neighbors (`A = 16 × head_neighbors`), checks `count ∈ {1, 2}` (`C12`), advances `Head → Tail → Copper`, and turns `Copper → Head` when `C12` fires.
  - On HDMI: 3 labeled lanes show a **Forward Diode** (pulses pass), a **Reverse Diode** (pulses blocked), and two out-of-phase clocks feeding a leak-free **Wireworld XOR Gate** (`1^0 = 1` passes, `1^1 = 0` cancels).

---

### Level 2: Native Hardware Tensor Math — H.264 Neural Network NPU
*Files: [vpu8/nn/](file:///Users/joe/Documents/github/vpu8/vpu8/nn/), [demo_nn_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_nn_hdmi/main.c)*

**Key idea:** Instead of building neural network math out of slow `NOR` gates, use H.264’s native weighted prediction directly as a **hardware Multiply-Accumulate + ReLU accelerator**!

- **Architecture:** A trained ternary-weight 2-layer MLP (**`64 → 16 ReLU → 10`**, `W1, W2 ∈ {-1, 0, +1}`, integer biases `b1, b2`) trained on 30 realistic `8×8` handwritten digit prototypes plus shifted/noisy augmentations (**100% (20/20)** on curated showcase digits, **97.6%** on 500 noisy shifted digits).
- **Exact Non-Saturation Proof:** Input pixels are encoded as `0` (empty) or `8` (ink). Because fan-in is bounded (`P1_worst = 187`, `N1_worst = 197`, `P2_worst = 140`, `N2_worst = 211`, all strictly `<= 255`), **not a single summation can ever overflow `Clip1Y` across all $2^{64}$ possible binary `8×8` images.**
- **Exact 16-Frame H.264 Inference Schedule (`320×240`, 4-slot DPB, `10.5 KiB` LZSS):**
  - **Frames 1–5 (Layer 1 Sums):** Binary adder tree (`B_Bi`, `w0=2, w1=2` → `Clip1Y(A + B)`). Motion vectors wire each neuron’s `P1` tree to its `+1` inputs and `N1` tree to its `-1` inputs. Any pass-through copy simply computes `B_Bi(X, ZERO)` using a dedicated `ZERO = 0` anchor cell!
  - **Frame 6 (Hardware ReLU):** One single B-frame with `w0=2, w1=-2, o=0` computes **`Clip1Y(P1 - N1)`**—exact `ReLU(P1 - N1)` for all 16 hidden neurons simultaneously!
  - **Frame 7 (Rescale):** `wd=3`: `B_L0` (`w0=1`) shifts hidden activations `>> 3` while `B_L1` (`w1=8`) copies everything else untouched.
  - **Frames 8–11 (Layer 2 Sums):** 4-level binary adder tree summing `16 → 10` (`P2` and `N2`).
  - **Frame 12 (Output Class Logits):** `w0=2, w1=-2, o=120` computes `Clip1Y(P2 - N2 + 120)` for all 10 digit classes `0..9`.
  - **Frames 13–16:** Clean final assembly + modulo-16 wrap.
- **On HDMI:** Live `8×8` handwritten digit, 16 vertical Layer-1 ReLU bars, 10 horizontal `0..9` confidence meters, giant predicted digit, running accuracy, and Frame-16 silicon minimap.

---

### Level 3: Custom `NOR`-Gate Circuits & The Verilog-to-H.264 Compiler
*Files: [vpu8/verilog/](file:///Users/joe/Documents/github/vpu8/vpu8/verilog/), [examples/verilog/](file:///Users/joe/Documents/github/vpu8/examples/verilog/), [demo_verilog_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_verilog_hdmi/main.c)*

**Key idea:** Stop hand-wiring gates in Python—treat the H.264 video decoder like an **FPGA** and compile **standard synthesizable Verilog RTL (`.v`)** (or **Yosys** `write_json` netlists) straight into H.264 bitstreams!

- **Compilation Pipeline:**
  1. **Verilog Parser & Elaborator (`parser.py`):** Parses `module`, `input`/`output`/`reg`/`wire`, `localparam`, `assign`, `always @(posedge clk)`, `always @(*)`, `if/else`, balanced 1-hot `case` LUTs, adders/subtractors/comparators, shifts, slices, and concatenations.
  2. **Gate Lowering & Optimization (`netlist.py`):** Lowers every operator to pure `NOT` and `NOR` gates using Kogge-Stone adders, balanced comparison trees, constant folding, double-`NOT` elimination, common-subexpression elimination (CSE), and dead-code pruning. A persistent `__const1__` flip-flop (initialized to `1`) provides always-available `const1`/`const0` in the 2-frame DPB.
  3. **2-Frame DPB Floorplanner (`compiler.py`):** Assigns every flip-flop to top-row `8×8` cells, schedules every gate by ASAP level, auto-inserts `NOT`-toggle ping-pong buffers for wires spanning `>2` frames, and encodes Frames `1..K` as `B_8x8` slices with `w = -2, o = 127`.
- **Example Verilog Designs Included:**
  - **`counter_7seg.v`** (`115` gates, `32` frames/tick): Counts `0..9` and decodes a 7-segment display (`seg[6:0]`). Frame 32 mirrors `seg[6:0]` into giant visual 7-segment pixel bars directly inside the H.264 frame—so even playing the raw `.mp4` in QuickTime shows a glowing counting digit!
  - **`simon_cipher.v`** (`223` gates, `16` frames/tick): A real 16-bit Simon-style Feistel block cipher executing one full cryptographic round (`(rol1(L) & rol2(L)) ^ rol3(L) ^ R ^ K`) every 16 video frames.

---

### Level 4: Live Interactive Hardware — Playable Pong with `I_PCM` Input Injection
*Files: [examples/verilog/pong.v](file:///Users/joe/Documents/github/vpu8/examples/verilog/pong.v), [demo_pong_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_pong_hdmi/main.c)*

**Key idea:** Real hardware needs live inputs (buttons/keyboards). How do you send live keypresses into a running H.264 circuit without resetting Frame 0?

- **The `I_PCM` Tail-Macroblock Trick:**
  - H.264 Main Profile allows placing raw uncompressed `I_PCM` macroblocks (`mb_type = 48`) inside a normal `SLICE_B`!
  - `examples/verilog/pong.v` has **6 live input pins** (`p1_up, p1_dn, p2_up, p2_dn, ai_en, rst`), which require `2` `16×16` macroblocks (`4` `8×8` quadrants per MB = 8 input slots).
  - Our compiler places those 2 `I_PCM` macroblocks at the **very end of Frame 1’s single `SLICE_B`**. Because `I_PCM` calls `align_zero()`, everything in Frame 1 *before* those 2 MBs is a **100% static byte-aligned prefix** (`1,335` bytes), and the header between consecutive `I_PCM` MBs is the exact 2-byte constant `0x83, 0x10` (`ue(0) + ue(48) + 4 align bits`)!
  - Every tick on the Pi Zero, the ARM copies the 1,335-byte prefix, stamps your 6 live button bits (`0x00` or `0x7F`) into the 2 raw MBs, runs a 12-line H.264 emulation-prevention (`0x00 0x00 → 0x00 0x00 0x03`) pass in <20 microseconds, and sends Frame 1 + the static `Frames 2..32`.
- **Inside `pong.v` (`911` `NOT`/`NOR` gates, `32` frames/tick, `320×240`):**
  - Stores 28 flip-flops: ball `(bx, by)`, velocity `(vx, vy)`, paddles `(p1_y, p2_y)`, scores `(s1, s2)` plus two combinational 7-segment score decoders (`seg1`, `seg2`).
  - Handles wall bounces, left/right paddle collision detection, scoring `0..9`, synchronous reset, and a **built-in Verilog AI opponent** (`ai_en = 1`) that tracks the ball inside H.264 silicon!

---

### Level 5: Programmable 8-Bit Computer (`VPU-8`) & 4-Core SIMD Cluster
*Files: [vpu8/cpu/](file:///Users/joe/Documents/github/vpu8/vpu8/cpu/), [demo_vpu8_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_vpu8_hdmi/main.c), [demo_cluster_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_cluster_hdmi/main.c)*

**Key idea:** Separate **hardware** (fixed 48-frame B-slice loop) from **software** (arbitrary 64-byte program loaded into Frame 0 RAM).

- **1-Instruction ISA (`SUBLEQ`):** Every instruction is 3 bytes `(A, B, C)`: compute `mem[B] -= mem[A]`; if signed `mem[B] <= 0`, jump to `PC = C`, else `PC += 3`. Turing-complete with minimal decode gates.
- **Conveyor-Belt RAM (`tape_rotate_override`):** Random-access RAM muxes would cost thousands of `NOR` gates. Instead, all 64 bytes (`512` bits) sit in a circular shift register across the top 12 rows. On Frame 1, **free motion vectors** shift every byte left by 1 slot (`TAPE[w] ← TAPE[w+1]`) at **zero `NOR`-gate cost**! A 6-bit register `T` tracks which logical address is currently under slot `TAPE_0`. When `T == target_addr`, the 5-stage FSM (`FETCH_A → FETCH_B → FETCH_C → READ_A → EXEC_WRITE`) reads or writes `TAPE_0`.
- **3 Programs on 1 Shared Loop:** Press `[1]` **Live Decryption** (`"DECODED BY H264!"`), `[2]` **Fibonacci** (`1..21`), or `[3]` **Counter** (`0..42`), or `[X]` **Gate X-Ray** to watch all 48 intermediate B-frames animate in slow motion.
- **4-Core Parallel SIMD Cluster (`cluster.py`, `demo_cluster_hdmi`):** Stamps 4 completely independent `320×240` VPU-8 cores into the 4 quadrants of a single `640×480` H.264 stream. Because H.264 decodes all macroblocks in parallel, **4 CPUs execute 4 different programs simultaneously in the exact same 48 frames/tick**.

---

### Level 6: Genuine 32-Bit RISC-V (`RV32E`) Processor (`H264-RV32`)
*Files: [vpu8/riscv/](file:///Users/joe/Documents/github/vpu8/vpu8/riscv/), [examples/verilog/riscv_rv32e.v](file:///Users/joe/Documents/github/vpu8/examples/verilog/riscv_rv32e.v), [demo_riscv_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_riscv_hdmi/main.c)*

**Key idea:** Execute real, official **32-bit RISC-V (`RV32E`)** machine code (`x0..x15`, 32-bit registers, 32-bit instructions, all 32 RV32E opcodes!) inside a single `640×480` H.264 video stream at `48` frames/tick—**~5–10× faster than 8-bit VPU-8 SUBLEQ**.

- **Why a Normal Parallel 32-Bit RISC-V Won’t Fit:** Two 16×32-bit register read ports, a 32-bit parallel ALU, and a 32-bit barrel shifter would need ~6,000+ `NOR` gates and >60 logic layers.
- **The Breakthrough — Resonant Period-32 Bit-Serial Architecture (Inspired by SERV):**
  - A free-running 5-bit counter **`T` (`0..31`)** increments `+1 mod 32` every single tick unconditionally.
  - **Both** the **32 × 32-bit unified RAM words (`1,024` bits)** AND all **15 × 32-bit RISC-V registers `x1..x15` (`480` bits)** rotate by 1 step every tick via **zero-gate Frame-48 motion vectors (`1,457` free shift wires!)**:
    - At tick `T`, `RAM[0]` is ALWAYS word `T` of RAM, and `X[r][0]` is ALWAYS bit `T` of register `xr`!
    - Only the 15 MSB wraparound bits (`X[1..15][31]`) need a 1-bit writeback mux, and only `RAM[31]` needs a 32-bit `SW` write mux!
  - **1-Bit Serial 32-Bit ALU:** During `S_EXEC` (`T = 0..31`), a single 1-bit full adder + carry flip-flop computes full 32-bit `ADD`, `SUB`, `ADDI`, `LUI`, `AUIPC`, `JAL`, `JALR`, and `LW`/`SW` effective addresses!
  - **4-Gate Exact Signed & Unsigned 32-Bit Comparison (`SLT`/`SLTU`/All 6 Branches):** Accumulates `EQ` across `T = 0..31`, and at `T = 31` evaluates `ltu = ~cout` and `lt = (rs1_msb ^ b_msb) ? rs1_msb : ~cout`.
  - **5-Bit Parallel Word PC (`PC_W`):** Since 32 words = 128 bytes, `PC = {25'b0, PC_W, 2'b00}`. Updating `PC_W` in parallel at `T = 31` means `BEQ`/`BNE`/`BLT`/`BGE`/`BLTU`/`BGEU`/`JAL`/`JALR` take zero extra branch-delay passes!
  - **2-Stage Bit-Serial Shifter (`SLL`/`SRL`/`SRA`):** Captures `rs1` into `MEM_BUF` and `shamt` into `AUX5`, shifts `MEM_BUF` 1 bit/tick for `shamt` ticks, then reuses the `S_WB` writeback path shared with `LW` and `SLT`.
- **Total Silicon Footprint:** `1,595` flip-flops (`1,457` free-rotated), `1,722` `NOT`/`NOR` gates, `2,010 / 4,800` peak cells in `640×480` (`41.9%` utilization), `48` frames/tick, **`33.9 KiB` LZSS-compressed**!
- **3 Real 32-Bit RISC-V Programs Verified Bit-Exact in `ffmpeg` & Built into `demo_riscv_hdmi/main.bin`:**
  1. **`[1]` 32-Bit Stream-Cipher Decrypt:** Uses `LW`, `XOR`, `SRLI`, `ADD`, `SW`, `BNE`, `EBREAK` to decrypt `"RISC-V RV32E IN H.264!! "` (`212,688` H.264 frames).
  2. **`[2]` 32-Bit Fibonacci:** Computes `[1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]` (`184,848` H.264 frames).
  3. **`[3]` 32-Bit Trial-Division Primes:** Discovers `[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]` (`1,291,296` H.264 frames).
- **On HDMI:** Live built-in C 32-bit RISC-V disassembler (`PC`, `IR`, mnemonics), all 16 × 32-bit hex registers (`x0..x15`), 32-word un-rotated RAM dump, live output banner, raw `640×480` silicon view, and Gate X-Ray mode.

### Level 7: Playable Parallel 3D Raycaster — "H.264 DOOM" (`vpu8/doom/`, `demo_doom_hdmi`)
*Files: [vpu8/doom/map.py](file:///Users/joe/Documents/github/vpu8/vpu8/doom/map.py), [vpu8/doom/core.py](file:///Users/joe/Documents/github/vpu8/vpu8/doom/core.py), [examples/verilog/doom_raycaster.v](file:///Users/joe/Documents/github/vpu8/examples/verilog/doom_raycaster.v), [demo_doom_hdmi](file:///Users/joe/Documents/github/vpu8/pi/firmware/demo_doom_hdmi/main.c)*

**Key idea:** Instead of casting 3D rays one-by-one on a serial CPU, exploit H.264’s massive spatial parallelism to **march all 24 3D screen columns simultaneously in lockstep inside one video frame**!

- **Operating Model:** Live Interactive Loop (Model B) — `Frame 0` loads the dungeon spawn `(1.5, 1.5, 22.5°)`; every tick, the ARM patches your 6 live `W/A/S/D/Fire/Reset` bits into 2 trailing `I_PCM` macroblocks of `Frame 1` and feeds the static `Frames 2..32`.
- **Inside the `8,123` `NOT`/`NOR` Gates (`480×320`, `749` flip-flops, `32` B-frames/step):**
  - **On `step == 0`:** Reads live `W/A/S/D/Fire/Reset`, turns `ang` (`6`-bit, 64 compass directions), updates fixed-point `Q3.4` player position `(px, py)` with **separate X/Y + 45°-corner-safe wall-sliding collision**, steps the `fire_anim` muzzle-flash counter, and launches **24 parallel rays** with fish-eye-free camera-plane step vectors (sharing 90° `cos`/`sin` rotational symmetry across all 24 columns in one 706-gate Shannon LUT!).
  - **On `step == 1..15`:** All 24 rays simultaneously advance `(rx[c], ry[c]) += (dx[c], dy[c])` via lean 58-gate pure-NOR adders while probing the 8×8 3-material dungeon (`1`=Crimson Brick, `2`=Cyan Tech Pillar, `3`=Glowing Emerald Portal) and recording exact N/S vs. E/W directional shading (`rx[4] ^ prev_tx0`) on first wall hit.
  - **On `step == 15`:** Double-buffers all 24 columns’ `(out_dist, out_mat, out_shade)` + player pose so the 3D display is always flicker-free (and pressing **`[X]`** enables Ray-March X-Ray Mode to watch all 24 rays march outward step-by-step on the 2D minimap!).

---

## 8. Master Comparison Table of All 9 Demos

| Demo Binary (`pi/firmware/*/main.bin`) | Level | Operating Model | Frame Size | DPB Slots | Frames / Tick | H.264 Math Used | What Lives in GPU DPB |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| `demo_doom_hdmi` (`148 KB`) | 7 | **Live `I_PCM` Input** | `480×320` | 2 | 32 (16 steps/3D) | Pure `NOT`/`NOR` + 2 `I_PCM` MBs | Player pose, 24 parallel rays, double-buffered 3D columns (`8,123` gates) |
| `demo_life_hdmi` (`36 KB`) | 1 | Autonomous Loop | `320×192` | 4 | 16 | Native `A+B` & clamp | Full `80×48` Life grid + 3 temp planes |
| `demo_wireworld_hdmi` (`36 KB`) | 1 | Autonomous Loop | `256×128` | 4 | 48 | Native `A+B` & clamp | Full `64×32` Wireworld circuit + 3 temp planes |
| `demo_nn_hdmi` (`53 KB`) | 2 | Stateless One-Shot | `320×240` | 4 | 16 / digit | Native `A+B`, `>>3`, `ReLU(P-N)` | `8×8` digit, 16 hidden neurons, 10 logits |
| `demo_verilog_hdmi` (`54 KB`) | 3 | Autonomous Loop | `320×240` | 2 | 32 / 16 | Pure `NOT`/`NOR` (`w=-2,o=127`) | Verilog `reg`s + `NOR` scratch (+ visual 7-seg) |
| `demo_pong_hdmi` (`54 KB`) | 4 | **Live `I_PCM` Input** | `320×240` | 2 | 32 | Pure `NOT`/`NOR` + 2 `I_PCM` MBs | 28 Pong FFs + 6 live buttons + 911 gates |
| `demo_vpu8_hdmi` (`77 KB`) | 5 | Autonomous Loop | `320×240` | 2 | 48 | Pure `NOT`/`NOR` (`w=-2,o=127`) | 64B rotating RAM + 8-bit regs + gates |
| `demo_cluster_hdmi` (`95 KB`) | 5 | Autonomous Loop | `640×480` | 2 | 48 | Pure `NOT`/`NOR` (`w=-2,o=127`) | 4 isolated VPU-8 CPUs in 4 quadrants |
| `demo_riscv_hdmi` (`152 KB`) | 6 | Autonomous Loop | `640×480` | 2 | 48 | Pure `NOT`/`NOR` (`w=-2,o=127`) | 32×32b RAM + 15×32b regs + 1,722 RV32E gates |
