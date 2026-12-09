# How VPU-8 Works: From Black-and-White Pixels to a Working Computer Inside a Video Chip

> **Who this guide is for:** You don’t need a background in computer science, video codecs, or chip design. If you roughly know what **memory** (storing numbers) and **registers** (a CPU's tiny scratchpad slots) are, this guide will walk you all the way from a single black-or-white square to a programmable CPU, a 4-core parallel cluster, Conway’s Game of Life, Wireworld, a Verilog hardware compiler, playable Pong, and a neural network—all running **inside a Raspberry Pi Zero’s video decoder chip**.

---

## The Big Idea in One Paragraph

Inside a $5 Raspberry Pi Zero, there are two completely separate processors on the same tiny silicon chip:
1. An **ARM CPU** (the general-purpose brain).
2. An **H.264 hardware video decoder** (a specialized circuit built only to play movies smoothly).

Normally, you send movie bytes to the video decoder and it draws pictures of people and explosions. In **VPU-8**, we craft a special **fake video** where the video decoder’s built-in movie math—copying moving blocks and fading brightness—accidentally performs **digital logic gates**. The video pixels *become* the computer’s memory and wires, the video frames *become* the computer’s clock ticks, and the ARM CPU does **zero** of the program’s math—it just turns the crank, feeding the same loop of video frames into the video chip over and over and reading the resulting pixels onto an HDMI monitor.

---

## Chapter 1: How *Any* Computer Works (Just Two Tiny Lego Bricks)

Before touching video at all, it helps to demystify what a computer actually is at the bottom level.

Every computer—a supercomputer, an iPhone, or a 1970s calculator—represents everything (numbers, text, code, game positions) as **`0`s and `1`s** (called **bits**). Eight bits grouped together make a **byte** (a number from `0` to `255`, or one keyboard letter like `'A'`).

To actually *compute* anything with `0`s and `1`s, you only need **two building blocks**:

### Lego Brick 1: Wires
A wire simply takes a `0` or `1` from spot A and copies it to spot B.

### Lego Brick 2: One Tiny Decision Rule (`NOR`)
A **`NOR` gate** takes **two inputs** (`A` and `B`) and follows one brutally simple rule:
- Output **`1`** *only* if **both** `A` and `B` are `0`.
- Otherwise, output **`0`**.

| Input A | Input B | `NOR(A, B)` |
| :---: | :---: | :---: |
| `0` | `0` | **`1`** |
| `1` | `0` | `0` |
| `0` | `1` | `0` |
| `1` | `1` | `0` |

Why is `NOR` famous in engineering? Because **`NOR` is universal**—you can build *every other computer operation* just by wiring `NOR` gates together:
- **`NOT(A)`** (flip `0` to `1` and `1` to `0`): plug `A` into *both* inputs of a `NOR` gate.
- **`OR(A, B)`** (`1` if *either* input is `1`): put a `NOT` after a `NOR`.
- **`AND(A, B)`** (`1` only if *both* inputs are `1`): `NOR(NOT(A), NOT(B))`.
- **Adders & Subtractors:** wire ~30 `NOR` gates together and you can add or subtract two 8-bit numbers.
- **If-statements (`MUX`):** wire 4 `NOR` gates together to pick between value `X` or value `Y` depending on a condition bit.

### Add a Clock and You Have a Computer
A computer is just a loop:
1. Hold the current **memory + registers** (a big collection of `0`s and `1`s).
2. Feed those bits through layers of wires and `NOR` gates to compute the **next** values of memory and registers.
3. Save those new values back into memory and registers.
4. Repeat millions of times (each repeat is one **clock tick**).

If we can convince a **video chip** to store `0`s and `1`s, act as **wires**, and compute **`NOR` gates**, then the video chip *is* a computer.

---

## Chapter 2: How a Video Decoder Works (And How We Hijack It)

How does an H.264 video file (the format used by YouTube, Netflix, and `.mp4` files) shrink a movie down so it doesn’t fill your hard drive?

If a movie has 30 frames per second, two frames in a row are almost identical—maybe a car moved slightly to the left, or the scene faded slightly darker. So instead of storing a full photo for every frame, H.264 uses **two tricks**:

1. **Motion Vectors (Copy-Paste Blocks):**
   The video file chops each frame into tiny squares (`8×8` or `16×16` pixels) and says:
   > *"For square `(x, y)` in Frame 2, don’t draw it from scratch—just copy square `(x + 16, y - 8)` from Frame 1."*
2. **Weighted Prediction (Brightness Fades):**
   When a movie fades to black or cross-fades between two scenes, H.264 lets the video file say:
   > *"Take the copied pixels from Frame A and Frame B, multiply each by a weight, add an offset, and clamp the final brightness between `0` (pure black) and `255` (pure white)."*

### Turning Movie Math into Computer Silicon

Now watch what happens when we lie to the video chip. Instead of a movie, we feed it a grid of **black and gray `8×8` squares**:
- Brightness **`0`** (black) = logic **`0`**
- Brightness **`127`** (medium gray) = logic **`1`**

Now look at our two Lego bricks:

1. **Wires = Motion Vectors**
   Want to connect a bit at `(x1, y1)` to a logic gate at `(x2, y2)`? Just put a motion vector in the video file telling square `(x2, y2)` to copy from `(x1, y1)` in the previous frame!

2. **`NOR` Gates = Brightness Fade + Clamping**
   Every pixel brightness in H.264 is **clamped to `0..255`**—a pixel can never have negative brightness (if the math gives `-127`, the video chip clips it to `0`).
   We tell the video chip to blend two squares `A` and `B` using weights `w = -2` and offset `o = 127`. The H.264 formula simplifies to:

   $$\text{Output} = \text{clamp}_{0..255}(127 - A - B)$$

   Plug in every possible combination of `0` and `127`:

   | Square A | Square B | Video Chip Math (`127 - A - B`) | After Clamping (`0..255`) | Logic Meaning |
   | :---: | :---: | :---: | :---: | :---: |
   | `0` (logic 0) | `0` (logic 0) | `127 - 0 - 0 = 127` | **`127`** | **`1`** |
   | `127` (logic 1) | `0` (logic 0) | `127 - 127 - 0 = 0` | **`0`** | **`0`** |
   | `0` (logic 0) | `127` (logic 1) | `127 - 0 - 127 = 0` | **`0`** | **`0`** |
   | `127` (logic 1) | `127` (logic 1) | `127 - 127 - 127 = -127` | **`0`** | **`0`** |

   **That table is an exact `NOR` gate!**
   And if a square only looks at *one* previous square `A`, the same weight computes $\text{clamp}(-2A + 127)$:
   - `0` → `127` (logic `1`)
   - `127` → `-127` clamped to `0` (logic `0`)
   That’s an exact **`NOT` gate**!

### Why Doesn’t the Image Turn Blurry?
Normal compressed video gets blurry because of lossy compression (DCT rounding), sub-pixel smoothing, and a deblocking filter that blurs block edges. In our crafted H.264 files, we turn **all three off**:
- Zero DCT residual data (every frame is pure motion-copy + fade math).
- Motion vectors are strictly whole-pixel jumps (no fractional pixel blending).
- Deblocking filter explicitly disabled (`disable_deblocking_filter_idc = 1`).

Because of those three settings, the H.264 specification guarantees **100% bit-exact integer math** on every H.264 decoder on Earth—from a $5 Raspberry Pi Zero to QuickTime on a Mac.

---

## Chapter 3: Turning Video Frames into a Running Clock

A real circuit has **depth**: the output of Gate 1 feeds into Gate 2, which feeds into Gate 3, and so on—maybe 20 to 40 layers deep for a full CPU step.

Since each video frame can compute **one layer** of `NOR`/`NOT` gates across the entire picture at once:

```
Frame 0 (I_PCM)  : Raw starting picture of RAM & registers (your "software")
Frame 1 (B-frame): Computes Gate Layer 1 from Frame 0
Frame 2 (B-frame): Computes Gate Layer 2 from Frame 0 & Frame 1
   ...
Frame 48(B-frame): Writes the UPDATED RAM & registers back to the top of the frame!
```

### How Does It Keep Running Forever?
Here are two clever tricks that make the whole thing loop forever without ever changing the video bytes:

1. **The 2-Frame Ping-Pong Trick:**
   Because *every* B-frame uses `w = -2, o = 127` (inverting everything), a bit that just needs to wait around for a few frames simply `NOT`s itself every frame: `value → ~value → value → ~value`. Because the H.264 decoder keeps the **last 2 frames** in its internal reference buffer, **both** the true value (`value`) and its inverted copy (`~value`) are *always* available—one in `frame - 1` and one in `frame - 2`!

2. **Modulo-16 Wrapping (Zero Patching):**
   H.264 numbers frames modulo 16 (`0, 1, 2, ..., 15, 0, 1, ...`). Because we pad each tick to a multiple of 16 frames (`16` frames for Game of Life, `32` for Pong, `48` for VPU-8 and Wireworld), the last frame of a tick always finishes with `frame_num = 0`—identical to Frame 0!
   That means the **48-frame loop is completely static**. You feed **Frame 0** once to boot a program, and then hand the video chip the **exact same 48-frame byte array over and over forever**.

Think of it like a **player piano**:
- **Frame 0** = the song (your software/RAM).
- **The looping B-frames** = the piano’s internal mechanism (the CPU hardware).
- **The Pi’s ARM CPU** = your hand turning the crank.

---

## Chapter 4: Inside VPU-8 — Building a Real CPU Out of Pixels

Now let’s see how **VPU-8** (`vpu8/cpu/`) actually works as a programmable 8-bit computer.

### 1. Why a 1-Instruction Computer (`SUBLEQ`)?
Real CPUs like x86 or ARM have hundreds of instructions (`ADD`, `MUL`, `CMP`, `JMP`, etc.), which takes tens of thousands of logic gates to decode. To fit a complete CPU cleanly inside a small `320×240` video frame, VPU-8 uses a famous minimalist architecture called **SUBLEQ** (*Subtract and Branch if Less-than-or-Equal to Zero*).

It has **literally one instruction**, made of 3 memory addresses `A, B, C`:
```
Memory[B] = Memory[B] - Memory[A]
if Memory[B] <= 0:
    jump to address C
else:
    move to next instruction (PC = PC + 3)
```
Surprisingly, that one instruction is **Turing-complete**! You can build addition (`subtract a negative`), copying, loops, arrays, Fibonacci, and decryption purely out of `SUBLEQ`.

### 2. Why Does the RAM Scroll Sideways? ("Conveyor-Belt Memory")
Look at a normal CPU: to read byte #37 out of 64 bytes of RAM, it uses a giant tree of address decoders and multiplexers—thousands of `NOR` gates.

Instead, VPU-8 stores its **64 bytes of RAM (512 bits)** as a **circular conveyor belt** across the top rows of the video frame:
- Every single tick, H.264 motion vectors shift all 64 bytes **left by 1 byte** (and wrap byte 0 around to byte 63). That costs **zero extra `NOR` gates**—it’s just a sideways motion vector!
- A tiny 6-bit register **`T`** (`0..63`) remembers which memory address is currently sitting at slot 0 (the top-left corner).
- Whenever the CPU needs to read or write address `X`, it just waits for the conveyor belt to spin until `T == X`, reads or edits slot 0, and moves on to the next step of its 5-stage cycle (`FETCH_A → FETCH_B → FETCH_C → READ_A → EXEC_WRITE`).

That’s why, when you look at the raw cyan pixels on the HDMI screen, you see them marching smoothly across the top rows!

### 3. Example Program: Live Decryption Inside H.264
When you boot `demo_vpu8_hdmi`, **Mode `[1]`** loads a tiny 18-byte `SUBLEQ` program into Frame 0 along with 16 scrambled bytes of ciphertext (`cipher[i] = plaintext[i] + key[i]`):
1. Subtract `key` from the current ciphertext byte in-place (`*ptr -= key`).
2. Advance `key += 29`.
3. Self-modify the instruction pointer (`ptr += 1`) to point to the next letter!
4. Decrement remaining count; if `0`, halt; otherwise loop.

Every few ticks, the video chip finishes another character, and you watch scrambled bytes transform letter-by-letter into **`DECODED BY H264!`**—computed 100% by H.264 fade-and-copy math.

### 4. The 4-Core Parallel Cluster (`demo_cluster_hdmi`)
Because an H.264 decoder processes an entire video frame in parallel, tiling **4 separate `320×240` VPU-8 CPUs** into one `640×480` frame gives you **4 independent computers executing 4 totally different programs simultaneously** in the exact same 48-frame loop:
- Core 0 decrypts `"CORE0: H264!"`
- Core 1 computes Fibonacci (`1, 1, 2, 3, 5, 8, 13, 21`)
- Core 2 decrypts `"CORE2: SIMD!"`
- Core 3 counts from `0` to `99`

---

## Chapter 5: How the Raspberry Pi Zero Runs It (And How Data Comes Out)

On a Raspberry Pi Zero running **bare metal** (no Linux, no OS, no FFmpeg), the ARM CPU has to talk directly to the VideoCore IV GPU chip on the same silicon die.

```
┌───────────────────────────┐            Shared Physical RAM             ┌──────────────────────────────┐
│         ARM CPU           │                                            │  VideoCore IV GPU Firmware   │
│                           │  1. Send static H.264 B-frame loop bytes   │      (ril.video_decode)      │
│  • Feeds loop_buf forever ├───────────────── VCHIQ / MMAL ────────────►│                              │
│  • NEVER runs the program │                                            │  • Motion compensation       │
│  • Reads decoded pixels   │  2. DMA decoded grayscale Y pixels back    │  • Weighted prediction (NOR) │
│  • Draws readable HDMI    │◄──────────── Shared DMA Buffer ────────────┤  • Keeps internal DPB frames │
└─────────────┬─────────────┘                                            └──────────────────────────────┘
              │
              ▼
        HDMI Monitor
```

### Exactly How Data Is Extracted While Code Runs
1. **Shared Memory Allocation:** At startup, the ARM asks the GPU for two shared RAM buffers (`out_mbox[0..1]`). Both chips can see the same physical memory.
2. **Video Chip Writes Pixels:** Every time the H.264 hardware finishes a frame, it writes the raw decoded grayscale image (1 byte `0..255` per pixel) into that shared buffer and signals the ARM.
3. **ARM Reads Pixels Like a Logic Analyzer:** Every 48th frame (the end of one clock tick), the ARM checks the brightness at the exact center pixel `(px, py)` of each `8×8` square:
   - Brightness `>= 64` → bit is **`1`**
   - Brightness `< 64` → bit is **`0`**
4. **Un-spinning & Displaying:** The ARM packs groups of 8 pixel-bits back into bytes, un-rotates the 64-byte conveyor belt using `T` (`real_address = (T + slot) % 64`), and draws the readable text, register values, and hex dump onto the HDMI framebuffer.
5. **100% Passive:** The ARM **never writes back** into the video decoder’s reference frames. The decoder keeps its own internal reference frames inside VideoCore memory to drive the next tick.

### The Ultimate Proof That the ARM Isn’t Faking It
You can run `tools/export_video.py` on your Mac to save the exact same H.264 bytes to a `.mp4` file and open it in **QuickTime or VLC**. With zero Raspberry Pi, zero C code, and zero Python running, QuickTime’s own built-in video decoder executes the exact same simulation just by playing the movie!

---

## Chapter 6: Cellular Automata in Video Silicon (Game of Life & Wireworld)

Not everything inside an H.264 chip needs a CPU. Two-dimensional grid simulations fit video hardware even better because **every single pixel updates in parallel**:

### Conway’s Game of Life (`demo_life_hdmi` — 16 Frames/Generation)
Every cell on an `80×48` grid is either Dead (`0`) or Alive (`128`). On each generation:
1. A cell becomes Alive if it has **3** living neighbors, OR if it is already Alive and has **2** living neighbors.
2. How does H.264 count 8 neighbors for all 3,840 cells at once?
   - Divide every cell by 8 (`128 → 16`).
   - Use **8 shifted motion vectors** (North, South, East, West, NE, NW, SE, SW) and H.264 bi-directional addition (`Clip1Y(A + B)`) to add all 8 neighbors together (`A = 16 × neighbor_count`).
   - Add `8` if the cell itself is alive (`M = 16 × count + 8 × alive`). Notice that the Game of Life survival/birth rule is simply **`40 ≤ M ≤ 56`**!
   - Two weighted-prediction threshold frames check `40 ≤ M ≤ 56` for every pixel at once.
3. Total cost: just **16 H.264 B-frames per generation**! On screen you see a **Gosper Glider Gun** continuously firing diagonal spaceships across the screen next to a pulsing **Pulsar**.

### Wireworld (`demo_wireworld_hdmi` — 48 Frames/Tick)
Wireworld is a 4-state cellular automaton that behaves like a flat electronic circuit board:
- **Empty (`0`, dark slate):** Insulator.
- **Copper (`64`, amber):** Wire. Turns into an **Electron Head** if 1 or 2 of its 8 neighbors are Electron Heads.
- **Electron Head (`192`, cyan):** Always turns into an **Electron Tail** next tick.
- **Electron Tail (`128`, red):** Always turns back into **Copper** next tick.

On screen, three horizontal lanes demonstrate real digital electronics built purely from H.264 motion vectors:
- **Top lane:** A clock ring fires pulses through a **forward diode** (one-way valve—pulses pass).
- **Middle lane:** A clock ring hits a **reverse diode** (pulses are blocked).
- **Bottom lane:** Two different-speed clocks meet at an **XOR gate** (single pulses pass through; simultaneous pulses cancel each other out).

---

## Chapter 7: Beyond a Single CPU — Verilog Compiler, Playable Pong, and a Neural Network

Once you have universal `NOR` gates, live pixel input injection, and native H.264 weighted addition/clamping, the video decoder stops being a one-trick pony and becomes a general-purpose computing platform:

### 1. Verilog → H.264 Silicon Compiler (`vpu8/verilog/`)
**Verilog** is the real hardware description language chip engineers use to design CPUs and FPGAs. Our compiler reads real `.v` Verilog source files (like `counter_7seg.v`, `simon_cipher.v`, and `pong.v` in `examples/verilog/`), synthesizes all `if/else`, adders, comparators, and flip-flops down to pure `NOT`/`NOR` gates, schedules them into a 2-frame DPB H.264 bitstream, and emits a playable video! (It also imports standard **Yosys** JSON netlists.)

### 2. Playable Interactive Pong Inside the Video Decoder (`examples/verilog/pong.v` + `demo_pong_hdmi`)
How do you send **live keyboard/button presses** into a running H.264 circuit?
- H.264 allows mixing raw uncompressed macroblocks (`I_PCM`) inside a normal B-frame!
- We place **2 tiny `I_PCM` macroblocks at the very end of Frame 1** carrying live button bits (`p1_up`, `p1_dn`, `p2_up`, `p2_dn`, `ai_en`, `rst`).
- Every tick, the ARM reads your keys over UART, stamps those 6 bits into the last 800 bytes of Frame 1 (taking microseconds), and feeds the B-frames to the video chip.
- **The H.264 video decoder itself runs the entire Pong game**—compiled straight from `examples/verilog/pong.v`—computing ball movement, wall bounces, paddle collisions, an optional built-in AI opponent, and 7-segment scorekeeping!

### 3. Hardware Neural Network Digit Classifier — "Video-Codec NPU" (`vpu8/nn/` + `demo_nn_hdmi`)
Here we don’t even need `NOR` gates! Look back at H.264’s weighted prediction formula:
$$\text{Output} = \text{clamp}_{0..255}(w_0 \cdot A + w_1 \cdot B + o)$$
In machine learning, a neural network layer is literally:
1. Multiply inputs by weights and **add them up**.
2. Apply **ReLU** (set negative numbers to `0`).

H.264 does **both natively in hardware**:
- **Frame 0 (`I_PCM`):** Holds an `8×8` handwritten digit (`0..9`) as pixels (`0` = empty, `8` = ink).
- **Binary Addition Trees (`w0 = 2, w1 = 2`):** Each neuron sums its positive-weight inputs (`P`) and negative-weight inputs (`N`) in parallel using motion vectors pointing to the input pixels.
- **Hardware ReLU (`w0 = 2, w1 = -2`):** One single B-frame computes $\text{clamp}_{0..255}(P - N)$—literally **exact `ReLU(P - N)` in one video frame**!
- Repeat for Layer 2 (`16 hidden neurons → 10 output scores`), and after just a handful of video frames, the 10 output pixels hold the live **confidence scores for digits `0` through `9`**!

---

## Chapter 8: Quick Visual Guide to What You See on HDMI

| Firmware Binary | What’s Running Inside H.264 | What You See on Screen |
| :--- | :--- | :--- |
| `demo_vpu8_hdmi/main.bin` | 8-bit SUBLEQ CPU (3 selectable programs) | **Left:** Raw H.264 pixels (Cyan = rotating RAM, Amber = registers, Green = `NOR` gates). **Right:** Live decrypted text (`DECODED BY H264!`), Fibonacci, Counter, registers, and stationary hex RAM dump. |
| `demo_cluster_hdmi/main.bin` | 4 independent VPU-8 CPUs in 1 stream | 4 quadrants running 4 different programs in parallel inside one `640×480` video stream. |
| `demo_life_hdmi/main.bin` | Conway’s Game of Life (16 frames/gen) | Crisp 2× cyan grid showing a Gosper Glider Gun shooting gliders + pulsing Pulsar + live generation/cell count. |
| `demo_wireworld_hdmi/main.bin` | Wireworld logic showcase (48 frames/tick) | Amber copper circuits with cyan/red electron pulses passing a forward diode, blocked by a reverse diode, and colliding in an XOR gate. |
| `demo_pong_hdmi/main.bin` | Verilog-compiled Pong (`pong.v`) | Live playable Pong court + scores + raw H.264 silicon view, controlled live over UART (`W`/`S`, `I`/`K`, `A` for AI). |
| `demo_nn_hdmi/main.bin` | 2-layer Neural Network (`64→16→10`) | Input `8×8` handwritten digit, live hidden layer activations from the H.264 frame, `0..9` confidence bars, and predicted digit. |
| `demo_verilog_hdmi/main.bin` | Verilog-compiled `counter_7seg.v` / `simon_cipher.v` | Raw H.264 silicon frame with glowing hardware 7-segment display + live decoded Verilog registers. |
