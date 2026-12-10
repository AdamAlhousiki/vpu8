# Final Presentation Demo Guide (Ordered Playbook)

Run these demos **in order from top to bottom**.
- **Act 1 (Demos 1–3)** builds intuition: how pixels become state, motion vectors become wires, and Verilog compiles into video frames.
- **Act 2 (Demos 4–6)** proves real programmable CPUs, multi-core parallelism, and live interactive input (not pre-recorded!).
- **Act 3 (Demos 7–11)** escalates through a native H.264 Neural Network, a 32-bit RISC-V CPU, playable 3D DOOM, an AI playing 3D DOOM inside a static `.mp4`, and **live cross-vendor CPU teleportation** between a Raspberry Pi Zero and Apple Silicon.

---

## Pre-Flight Setup (Run Once Before Presenting)

1. Connect the **Raspberry Pi Zero** via mini-HDMI (to projector/monitor) and USB-UART cable (to your Mac).
2. Ensure the native Apple Silicon `VideoToolbox` decoder binary is built (for Demo 11):
```bash
clang -O2 -Wall -Wextra -Werror -fobjc-arc tools/vt_decode.m \
  -framework VideoToolbox -framework CoreMedia -framework CoreVideo -framework Foundation \
  -o tools/vt_decode
```
3. *(Optional, recommended)* Pre-generate 3 short standalone `.mp4` proof videos so you can open them instantly in QuickTime / VLC during the talk:
```bash
mkdir -p demo_videos
uv run tools/export_video.py --demo life         --ticks 60  --out demo_videos/life.h264    --mp4 demo_videos/life.mp4    --fps 30 --verify
uv run tools/export_video.py --demo verilog-7seg --ticks 20  --out demo_videos/7seg.h264    --mp4 demo_videos/7seg.mp4    --fps 15 --verify
uv run tools/export_video.py --demo ai-doom      --ticks 480 --out demo_videos/ai_doom.h264 --mp4 demo_videos/ai_doom.mp4 --fps 30 --verify
```

> **Workflow rule between demos:** Always press **`Ctrl-C`** in your terminal to exit `pi_play.py` before running the next demo command (especially before Demo 11 so no process holds the USB-UART port).
> If you don't use `uv`, substitute `/usr/bin/python3` for `uv run` in any command below.

---

## Act 1 — Understanding the Trick (Pixels = Logic & State)

### Demo 1: Conway’s Game of Life (`demo_life_hdmi`)
*Goal: Make the core idea click in 10 seconds with a pattern everyone instantly recognizes.*

```bash
uv run tools/pi_play.py pi/firmware/demo_life_hdmi/main.bin
```
- **Keys:** `[SPACE]` pause/resume · `[S]` single-step 1 generation · `[R]` reset
- **Optional QuickTime proof:** `open demo_videos/life.mp4`
- **Talking point:** Every generation of the Gosper Glider Gun and Pulsar is computed by feeding the **exact same 16 static H.264 B-frames** over and over into the Pi’s video decoder. Zero ARM game logic — motion vectors look up the 8 neighbors and weighted prediction counts them.

---

### Demo 2: Wireworld Logic Showcase (`demo_wireworld_hdmi`)
*Goal: Bridge cellular automata to real digital circuits — visible electrons, diodes, and logic gates.*

```bash
uv run tools/pi_play.py pi/firmware/demo_wireworld_hdmi/main.bin
```
- **Keys:** `[SPACE]` pause/resume · `[S]` step · `[R]` reset
- **Talking point:** Point at the three labeled lanes on HDMI: a **Forward Diode** (passes pulses), a **Reverse Diode** (blocks pulses), and a **Dual-Clock XOR Gate (`1 ^ 1 = 0`)**. Electricity and logic gates are now literally running inside a looping 48-frame H.264 video.

---

### Demo 3: Real Verilog Compiled to H.264 Silicon (`demo_verilog_hdmi`)
*Goal: Prove we can compile standard `.v` hardware designs into H.264 `NOT`/`NOR` gates—and render pixels with zero ARM code.*

```bash
uv run tools/pi_play.py pi/firmware/demo_verilog_hdmi/main.bin
```
- **Keys:** `[1]` `counter_7seg.v` (default) · `[2]` `simon_cipher.v` (16-bit Feistel block cipher) · `[SPACE]` pause · `[S]` step · `[R]` reset
- **Optional QuickTime proof:** `open demo_videos/7seg.mp4`
- **Talking point:**
  1. On **`[1]`**, point to the **glowing 7-segment digit** inside the raw H.264 frame: that digit is drawn *directly by H.264 `NOR` gates*, not by C code on the ARM.
  2. Press **`[2]`** to hot-swap into a real **16-bit cryptographic Feistel block cipher** (`simon_cipher.v`) executing 1 full encryption round per H.264 loop.

---

## Act 2 — Programmable CPUs, Parallelism & Live Input

### Demo 4: VPU-8 8-Bit SUBLEQ CPU + Gate X-Ray (`demo_vpu8_hdmi`)
*Goal: Show a true stored-program CPU—same static 48-frame H.264 loop, 3 completely different programs—and reveal the hidden intermediate gate frames.*

```bash
uv run tools/pi_play.py pi/firmware/demo_vpu8_hdmi/main.bin
```
- **Keys:** `[1]` Decrypt `"DECODED BY H264!"` · `[2]` Fibonacci · `[3]` Counter `0→42` · **`[X]` Gate X-Ray Mode** · `[SPACE]` pause · `[S]` step · `[R]` reset
- **Stage sequence:**
  1. Let **`[1]`** decrypt `"DECODED BY H264!"` live in-place in the 64-byte hex RAM dump.
  2. Press **`[2]`** to load Fibonacci — emphasize that **Frames 1..48 did not change at all**; only Frame 0 (initial RAM) changed.
  3. Press **`[X]`** to turn on **Gate X-Ray Mode**: normally HDMI only shows the clean save-state Frame 48, but X-Ray slows down to reveal Frames `1..47` flashing live through Cyan RAM → Amber registers → Emerald `NOR` gates!

---

### Demo 5: 4-Core Parallel SIMD Cluster (`demo_cluster_hdmi`)
*Goal: Show why video-decoder silicon is naturally massively parallel.*

```bash
uv run tools/pi_play.py pi/firmware/demo_cluster_hdmi/main.bin
```
- **Keys:** `[SPACE]` pause · `[S]` step · `[R]` reset
- **Talking point:** Four completely independent VPU-8 CPUs tiled into a single `640×480` H.264 frame executing 4 different programs simultaneously (**Core 0:** `"CORE0: H264!"`, **Core 1:** Fibonacci, **Core 2:** `"CORE2: SIMD!"`, **Core 3:** Counter `0→99`) in the same 48-frame loop.

---

### Demo 6: Playable Verilog Pong (`demo_pong_hdmi`)
*Goal: Kill any doubt that this could be pre-recorded video—take over the game live with your keyboard.*

```bash
uv run tools/pi_play.py pi/firmware/demo_pong_hdmi/main.bin
```
- **Keys:** **`W`/`S`** Player 1 paddle (instant human takeover!) · `I`/`K` Player 2 paddle · `[A]` toggle on-silicon Verilog AI · `[D]` toggle P1 auto-demo · `[R]` reset · `[SPACE]` pause
- **Talking point:** Compiled straight from `examples/verilog/pong.v` (`911` `NOT`/`NOR` gates). When you press `W` or `S`, the Pi patches just 2 tiny `I_PCM` macroblocks in Frame 1; ball physics, paddle collision, opponent AI, and 7-segment scoreboards all execute inside the H.264 decoder.

---

## Act 3 — Pushing the Absolute Limits

### Demo 7: 16-Frame Video-Codec Neural Network NPU (`demo_nn_hdmi`)
*Goal: Show that H.264 weighted prediction isn't limited to binary gates—it natively performs neural-network math and hardware ReLU.*

```bash
uv run tools/pi_play.py pi/firmware/demo_nn_hdmi/main.bin
```
- **Keys:** **`0`..`9`** jump to any handwritten digit · `[N]` next sample · `[SPACE]` toggle auto-cycle · `[R]` reset stats
- **Talking point:** A trained quantized `64 → 16 ReLU → 10` neural network running in **16 static H.264 B-frames** (`100%` showcase / `97.6%` noisy accuracy). H.264 bi-prediction forms binary adder trees (`w0=2, w1=2`) and executes **exact hardware `ReLU(P - N)` in a single frame** via `Clip1Y`. Press digits `0..9` on request from the audience.

---

### Demo 8: Genuine 32-Bit RISC-V (`RV32E`) Processor (`demo_riscv_hdmi`)
*Goal: Execute real industry-standard 32-bit RISC-V machine code inside a `640×480` H.264 stream.*

```bash
uv run tools/pi_play.py pi/firmware/demo_riscv_hdmi/main.bin
```
- **Keys:** `[1]` 32-bit Decrypt `"RISC-V RV32E IN H.264!! "` · `[2]` 32-bit Fibonacci (`1..987`) · `[3]` 32-bit Primes (`2..29`) · `[X]` Gate X-Ray · `[SPACE]` pause · `[S]` step · `[R]` reset · `[C]`/`[L]` checkpoint/restore (used in Demo 11)
- **Stage sequence:** Show the live **built-in 32-bit RISC-V disassembler** (`LW`, `XOR`, `ADD`, `BNE`, `SW`) and all 16 × 32-bit registers (`x0..x15`) updating in amber. Switch `[1] → [2] → [3]`, and flash `[X]` briefly.
- **Talking point:** `1,595` flip-flops (`1,457` rotated for free with zero-gate motion vectors!) + `1,722` `NOT`/`NOR` gates executing real 32-bit RISC-V instructions.

---

### Demo 9: Playable 24-Column 3D DOOM Raycaster (`demo_doom_hdmi`)
*Goal: Real-time interactive 3D graphics computed inside H.264 video silicon.*

```bash
uv run tools/pi_play.py pi/firmware/demo_doom_hdmi/main.bin
```
- **Keys:** **`W`/`S`** walk forward/back · **`A`/`D`** turn left/right · **`F`/`SPACE`** fire plasma blaster · `[T]` toggle Auto-Tour · **`[X]` Ray-March X-Ray** · `[R]` reset
- **Stage sequence:**
  1. Let Auto-Tour glide through the crimson brick, cyan steel, and emerald portal dungeon for 5 seconds.
  2. Press **`W/A/S/D`** and **`F`** to take over live and fire the plasma blaster.
  3. Press **`[X]` (Ray-March X-Ray)** so the audience sees all **24 parallel H.264 rays** marching step-by-step across the 2D minimap (`8,123` `NOT`/`NOR` gates, `749` FFs).

---

### Demo 9b: Real 1993 `DOOM1.WAD` `E1M1: Hangar` in H.264 Silicon (`demo_e1m1_hdmi`)
*Goal: Authentic `DOOM1.WAD` `E1M1` — real WAD textures, opening doors, shootable Zombiemen & Imp, health, ammo, and Doomguy HUD — 100% computed inside 19,097 H.264 `NOT`/`NOR` gates.*

```bash
uv run tools/pi_play.py pi/firmware/demo_e1m1_hdmi/main.bin
```
- **Keys:** **`W`/`S`** move · **`A`/`D`** turn · **`F`/`SPACE`** fire pistol · **`[E]`** open `BIGDOOR2` / `BIGDOOR4` / hit `EXITDOOR` · `[T]` toggle Auto-Tour · **`[X]`** Ray-March X-Ray · `[R]` reset
- **Stage sequence:**
  1. Watch Auto-Tour walk down the Hangar between the `STARTAN3` pillars, shoot Zombieman #0 (`AMMO 50 → 48`, `KILLS 1/3`), and slide open `BIGDOOR2` into the blue `COMPTILE` Computer Room.
  2. Press **`W`/`A`/`S`/`D`/`F`/`E`** to take over live: blast enemies (watch Doomguy’s face wince `STFOUCH` if hit!), grab the Medkit (`+25 HP`), open `BIGDOOR4`, fight the Imp, and press **`[E]`** at `EXITDOOR` to clear `E1M1: Hangar`!
  3. Emphasize: `19,097` `NOT`/`NOR` gates (`640×432`, `32` f/step, `1,249` FFs) handle ALL raycasting, texture U-coords (`out_u`), doors, enemy AI, hitscan combat, HP, and ammo — zero ARM game logic!

---

### Demo 10: AI Neural Network Playing 3D DOOM — 100% Static `.mp4` (`demo_ai_doom_hdmi`)
*Goal: Fuse the 3D raycaster + a trained neural network + a self-rendered 3D display into ONE completely static video loop with ZERO inputs.*

```bash
uv run tools/pi_play.py pi/firmware/demo_ai_doom_hdmi/main.bin
```
- **Keys:** `[SPACE]` pause · `[S]` step 1 3D frame · `[X]` Ray-March X-Ray · `[R]` reset
- **QuickTime / VLC Mic-Drop:**
```bash
open demo_videos/ai_doom.mp4
```
- **Talking point:** **Zero** keyboard inputs. **Zero** ARM AI code. One `480×320` static H.264 loop (`8,665` gates) runs the 24-ray 3D engine, feeds distances into an on-silicon recurrent neural network (`17 → 8 → 4`, live `H0..H7` and `[FWD]/[LEFT]/[RIGHT]/[FIRE]` neurons shown on HUD), moves the player, **and renders a glowing 24×8 3D corridor directly inside the bottom of the raw H.264 video frame**—visible right in QuickTime!

---

### Demo 11 (Grand Finale): Live Cross-Vendor 32-Bit RISC-V CPU Teleportation
*Goal: Freeze a running 32-bit RISC-V CPU mid-instruction into **200 bytes** and teleport it live across completely different GPU vendors’ hardware H.264 decoders.*

> **Make sure `pi_play.py` is closed (`Ctrl-C`) before running these commands!**

#### Part A — MacBook Live Migration Proof (`FFmpeg → Apple Silicon Hardware VideoToolbox`)
Run this first (also works offline with no Pi plugged in!):
```bash
uv run tools/riscv_migrate.py \
  --mode apple-vs-ffmpeg \
  --program fib \
  --split-tick 1800 \
  --total-ticks 3900 \
  --frame-hashes
```
- **What happens:** Runs 32-bit RISC-V Fibonacci to tick `1800` in FFmpeg, freezes all `1,595` flip-flops into **200 bytes**, resumes on your MacBook’s **real Apple Silicon hardware `VideoToolbox` H.264 silicon** (`~4,600 fps`), finishes computing `[1, 1, 2, 3, ..., 610, 987]`, and proves **100% pixel-for-pixel equality** across backends.

#### Part B — Full Physical Round-Trip Teleportation (`Pi Zero VideoCore IV → Apple Silicon → Pi Zero HDMI`)
```bash
uv run tools/riscv_migrate.py \
  --mode roundtrip \
  --flash pi/firmware/demo_riscv_hdmi/main.bin \
  --select-prog 2 \
  --warmup-s 3.0 \
  --apple-ticks 1500 \
  --verbose
```
- **What happens live in front of the audience:**
  1. Boots the 32-bit RISC-V CPU on the **Raspberry Pi Zero’s Broadcom VideoCore IV** and starts computing Fibonacci live on HDMI.
  2. Sends `[C]` over UART to **freeze the running CPU mid-instruction** into a 200-byte CRC32-verified checkpoint.
  3. **Teleports** those 200 bytes to your MacBook’s **Apple Silicon hardware `VideoToolbox`** decoder and bursts **`+1,500` RISC-V ticks** at thousands of FPS.
  4. Sends `[L]` over UART to **beam the evolved 200-byte CPU state back into the Pi Zero**—watch the HDMI monitor instantly jump ahead and keep computing seamlessly from the migrated state!

*(Alternative one-way Pi → Apple finish, leaving the result printed in your terminal:)*
```bash
uv run tools/riscv_migrate.py \
  --mode pi-to-apple \
  --flash pi/firmware/demo_riscv_hdmi/main.bin \
  --select-prog 2 \
  --warmup-s 3.0 \
  --ticks 2500 \
  --verbose
```

---

## Quick Presentation Cheat Sheet

| Order | Demo | Command | Killer Keypress |
|---|---|---|---|
| 1 | Game of Life | `uv run tools/pi_play.py pi/firmware/demo_life_hdmi/main.bin` | `[S]` step |
| 2 | Wireworld | `uv run tools/pi_play.py pi/firmware/demo_wireworld_hdmi/main.bin` | `[SPACE]` pause |
| 3 | Verilog (`7seg` + `Simon`) | `uv run tools/pi_play.py pi/firmware/demo_verilog_hdmi/main.bin` | `[1]` → `[2]` |
| 4 | VPU-8 SUBLEQ CPU | `uv run tools/pi_play.py pi/firmware/demo_vpu8_hdmi/main.bin` | `[1]` → `[2]` → **`[X]` X-Ray** |
| 5 | 4-Core SIMD Cluster | `uv run tools/pi_play.py pi/firmware/demo_cluster_hdmi/main.bin` | `[SPACE]` |
| 6 | Playable Pong | `uv run tools/pi_play.py pi/firmware/demo_pong_hdmi/main.bin` | **`W`/`S`** live play |
| 7 | Neural Network NPU | `uv run tools/pi_play.py pi/firmware/demo_nn_hdmi/main.bin` | **`0`..`9`** pick digit |
| 8 | 32-Bit RISC-V CPU | `uv run tools/pi_play.py pi/firmware/demo_riscv_hdmi/main.bin` | `[1]` → `[2]` → `[3]` → `[X]` |
| 9 | Playable 3D DOOM | `uv run tools/pi_play.py pi/firmware/demo_doom_hdmi/main.bin` | **`W/A/S/D`**, **`F`**, **`[X]`** |
| 9b | Real `DOOM1.WAD` `E1M1` | `uv run tools/pi_play.py pi/firmware/demo_e1m1_hdmi/main.bin` | **`W/A/S/D`**, **`F`**, **`[E]`** doors! |
| 10 | AI Plays 3D DOOM | `uv run tools/pi_play.py pi/firmware/demo_ai_doom_hdmi/main.bin` | `open demo_videos/ai_doom.mp4` |
| 11 | Cross-Vendor Teleport | `uv run tools/riscv_migrate.py --mode roundtrip --flash pi/firmware/demo_riscv_hdmi/main.bin --select-prog 2 --warmup-s 3.0 --apple-ticks 1500 --verbose` | Hands-free! |

---

## Troubleshooting on Stage

- **`Serial port /dev/cu.usbserial-... is already open`:** Another terminal still has `pi_play.py` or `my-install` running. Press `Ctrl-C` there (or run `lsof /dev/cu.usbserial*`) and retry.
- **Keys don't register on Pi:** Make sure you launched with `uv run tools/pi_play.py ...` (not `my-install`, which is one-way).
- **Pi stuck / didn't auto-reset:** Unplug and replug the Pi USB cable (or run `tools/pi_power`) and re-run `pi_play.py`.
- **No Pi / HDMI projector issue:** Every demo works offline on your Mac via `tools/export_video.py --demo <name> --mp4 out.mp4 --verify` and Demo 11 Part A runs 100% natively on Apple Silicon `VideoToolbox`.
