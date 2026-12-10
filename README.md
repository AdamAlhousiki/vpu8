# VPU-8 — Computing Inside Hardware H.264 Video Decoders

**VPU-8** compiles cellular automata, synthesizable Verilog circuits, playable arcade games, neural networks, a **32-bit RISC-V CPU**, a **24-column 3D DOOM raycaster**, and an **autonomous AI playing 3D DOOM** into 100% standard **Main Profile Level 4.1 H.264 video bitstreams** that execute directly on fixed-function video-decoder silicon—the Raspberry Pi Zero’s **Broadcom VideoCore IV** (`ril.video_decode`) and Apple Silicon’s **VideoToolbox**—with bare-metal `640×480` HDMI dashboards.

The ARM CPU runs **zero** program logic, game physics, neural-network math, or raycasting. It only feeds compressed H.264 frames to the decoder and passively reads back the decoded grayscale `Y` plane from DMA memory to draw HUDs.

- **Presentation Playbook & Ordered Demo Commands:** [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)
- **From-First-Principles Technical Guide:** [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)
- **DOOM1.WAD E1M1 Architecture & CPU/GPU/Decoder Split:** [docs/DOOM_E1M1_ARCHITECTURE.md](docs/DOOM_E1M1_ARCHITECTURE.md)

---

## How It Works (in 4 Lines)

1. **Pixels = State:** Each `8×8` (or `4×4`) luma block holds a logic bit (`0` / `127`) or quantized neural activation (`0..255`). Frame 0 (`I_PCM`) loads initial RAM/registers/inputs.
2. **Motion Vectors = Wires:** Integer `B_8x8` / `B_16x16` motion vectors route signals between arbitrary `(x, y)` cells across reference frames with zero blur (no DCT residuals, no sub-pel interpolation, deblocking off).
3. **Weighted Prediction + Clamping = `NOR` Gates & Hardware ReLU:**
   - `PRED_L0` (`w=-2, o=127`) computes $\operatorname{clip}(-2A+127) = \text{NOT}(A)$; `PRED_BI` computes $\operatorname{clip}(127-A-B) = \text{NOR}(A, B)$ — functionally complete for any digital circuit.
   - `PRED_BI` (`w0=2, w1=2`) builds binary adder trees $\operatorname{clip}(A+B)$, and `w0=2, w1=-2` executes hardware $\operatorname{ReLU}(P - N) = \operatorname{clip}(P - N)$ in one frame.
4. **Looping + Live I/O:** Repeating the exact same static sequence of `K` B-frames clocks the circuit one tick per loop. Interactive demos patch live keyboard inputs into 2 trailing `I_PCM` macroblocks of Frame 1; everything else is a static video loop.

---

## What We Built (Progression from Foundations → Limits)

| # | Demo / Target | Resolution & Speed | What Runs Inside H.264 Silicon |
|---|---|---|---|
| 1 | **Conway’s Game of Life** (`demo_life_hdmi`) | `320×192`, 16 f/gen | `80×48` Gosper Glider Gun + Pulsar cellular automaton |
| 2 | **Wireworld GPU** (`demo_wireworld_hdmi`) | `256×128`, 48 f/tick | Forward Diode, Reverse Diode, and Dual-Clock XOR gate in video frames |
| 3 | **Verilog → H.264 Compiler** (`demo_verilog_hdmi`) | `320×240`, 16–32 f/tick | Real `.v` RTL (`counter_7seg.v` with self-rendered 7-seg pixels + 16-bit `simon_cipher.v`) + Yosys JSON import |
| 4 | **VPU-8 SUBLEQ CPU** (`demo_vpu8_hdmi`) | `320×240`, 48 f/tick | Programmable 8-bit CPU (Decrypt `"DECODED BY H264!"`, Fibonacci, Counter) + `[X]` Gate X-Ray mode |
| 5 | **4-Core SIMD Cluster** (`demo_cluster_hdmi`) | `640×480`, 48 f/tick | 4 independent VPU-8 CPUs tiled in 1 video stream executing 4 different programs in parallel |
| 6 | **Playable Verilog Pong** (`demo_pong_hdmi`) | `320×240`, 32 f/tick | `pong.v` (`911` gates) with live `W/S` & `I/K` inputs injected via `I_PCM` macroblocks + on-silicon AI |
| 7 | **Video-Codec Neural Network NPU** (`demo_nn_hdmi`) | `320×240`, 16 f/infer | Trained `64 → 16 ReLU → 10` handwritten digit classifier (`100%` showcase / `97.6%` noisy) |
| 8 | **32-Bit RISC-V (`RV32E`) CPU** (`demo_riscv_hdmi`) | `640×480`, 48 f/tick | Genuine 32-bit RISC-V (`1,595` FFs, `1,722` gates): 32-bit Decrypt, Fibonacci (`1..987`), Primes (`2..29`) |
| 9 | **Playable 3D DOOM Raycaster** (`demo_doom_hdmi`) | `480×320`, 32 f/step | 24-column parallel 3D raycaster (`8,123` gates, `749` FFs), 3 wall materials, wall-sliding collision, live `W/A/S/D` + Fire |
| 10 | **Real `DOOM1.WAD` `E1M1: Hangar`** (`demo_e1m1_hdmi`) | `640×432`, 32 f/step | Genuine `DOOM1.WAD` `E1M1` (`19,097` gates, `1,249` FFs): textured 24-ray engine (`out_u`), opening `BIGDOOR2`/`BIGDOOR4` (`[E]`), 3 shootable Zombiemen/Imp with AI, HP/Ammo/Medkit, real WAD textures & `STBAR` HUD |
| 11 | **AI Plays 3D DOOM** (`demo_ai_doom_hdmi`) | `480×320`, 32 f/step | 24-col 3D DOOM + trained recurrent NN (`17 → 8 → 4`) + self-rendered `24×8` 3D corridor in **ONE 100% static video loop** (`8,665` gates, `0` inputs) |
| 12 | **Live Cross-Vendor CPU Migration** (`tools/riscv_migrate.py`) | `640×480` → `200 B` ckpt | Freezes a running 32-bit RISC-V CPU mid-instruction into **200 bytes** and teleports it live between **Pi Zero VideoCore IV ↔ Apple Silicon `VideoToolbox` (`4,622 fps`) ↔ FFmpeg** (100% bit-exact) |

---

## Quick Start

> Use `uv run` (or `/usr/bin/python3`) for Python tools. Standard `my-install` is one-way (`Pi → Mac`), so always use **`tools/pi_play.py`** for interactive keyboard controls (`Ctrl-C` to exit).

### 1. Run Any Bare-Metal Demo on Raspberry Pi Zero (HDMI + Interactive UART)
```bash
uv run tools/pi_play.py pi/firmware/demo_doom_hdmi/main.bin
```
See **[docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)** for the full ordered presentation sequence, exact commands, and keyboard controls for all 11 demos.

### 2. Export Standalone `.mp4` Proof Videos (Play in QuickTime / VLC / FFmpeg)
Every demo compiles into a normal `.h264` / `.mp4` file that executes purely inside any H.264 decoder with zero Pi or C code:
```bash
uv run tools/export_video.py --demo ai-doom --ticks 480 --out ai_doom.h264 --mp4 ai_doom.mp4 --verify
uv run tools/export_video.py --demo riscv-fib --ticks 3900 --out rv32_fib.h264 --mp4 rv32_fib.mp4 --verify
```

### 3. Live Cross-Vendor 32-Bit RISC-V Migration (Pi Zero ↔ Apple Silicon)
```bash
# Build native macOS Apple Silicon VideoToolbox decoder once:
clang -O2 -Wall -Wextra -Werror -fobjc-arc tools/vt_decode.m \
  -framework VideoToolbox -framework CoreMedia -framework CoreVideo -framework Foundation \
  -o tools/vt_decode

# Live migration on Mac (FFmpeg -> Apple Silicon Hardware VideoToolbox, 100% pixel-exact):
uv run tools/riscv_migrate.py --mode apple-vs-ffmpeg --program fib --split-tick 1800 --total-ticks 3900 --frame-hashes

# Full round-trip teleportation: Pi Zero VideoCore IV -> Apple Silicon (+1500 ticks) -> back to Pi Zero HDMI:
uv run tools/riscv_migrate.py --mode roundtrip --flash pi/firmware/demo_riscv_hdmi/main.bin --warmup-s 3.0 --apple-ticks 1500 --verbose
```

---

## Repository Layout

| Path | Description |
|---|---|
| `docs/DEMO_GUIDE.md` | Ordered final presentation demo script, commands, and keypresses |
| `docs/HOW_IT_WORKS.md` | Ground-up explanation from `NOR` gates to RISC-V & 3D raycasting |
| `vpu8/h264/` | Main Profile Level 4.1 CAVLC Annex-B encoder + spec-exact Python reference decoder |
| `vpu8/{life,wireworld,cpu,verilog,nn,riscv,doom,doom_wad,ai_doom}/` | H.264 silicon compilers for every architecture + `DOOM1.WAD` parser + `vpu8/riscv/migrate.py` |
| `examples/verilog/` | Synthesizable Verilog sources (`counter_7seg.v`, `simon_cipher.v`, `pong.v`, `riscv_rv32e.v`, `doom_raycaster.v`) |
| `pi/runtime/` | Bare-metal ARMv6 (`libpi`) VCHIQ/MMAL H.264 driver, LZSS decoder, 32-bpp HDMI HUD library |
| `pi/firmware/` | 10 standalone HDMI demo binaries (`demo_*_hdmi`) + `probe_vchiq` |
| `tools/` | `pi_play.py`, `export_video.py`, `gen_hdmi_demos.py`, `riscv_migrate.py`, `vt_decode.m` |
| `tests/` | Host C UBSan ABI models (`make -C tests`) + H.264 & Apple Silicon verification suites |

---

## Building & Verification

```bash
# Regenerate all embedded C H.264 stream headers (or pass --only <name>)
uv run tools/gen_hdmi_demos.py

# Host C ABI & UBSan tests + bare-metal ARMv6 runtime & all 10 HDMI firmwares
make -C tests
make -C pi/runtime RUN=0
for d in probe_vchiq demo_life_hdmi demo_wireworld_hdmi demo_verilog_hdmi \
         demo_vpu8_hdmi demo_cluster_hdmi demo_pong_hdmi demo_nn_hdmi \
         demo_riscv_hdmi demo_doom_hdmi demo_e1m1_hdmi demo_ai_doom_hdmi; do
    make -C pi/firmware/$d RUN=0
done

# Python + FFmpeg + Apple Silicon VideoToolbox verification suites
uv run python -m unittest tests/test_nn.py -v
uv run python tests/test_migrate.py
uv run python tests/test_doom.py
uv run python tests/test_doom_e1m1.py
uv run python tests/test_ai_doom.py
```
