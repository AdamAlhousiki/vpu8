# How `DOOM1.WAD` `E1M1: Hangar` Runs Inside the H.264 Video Decoder

This document explains **exactly** how our playable `DOOM1.WAD` `E1M1: Hangar` demo (`demo_e1m1_hdmi`) works under the hood, and gives a completely transparent breakdown of how work is delegated between the **H.264 Video Decoder**, the **ARM1176 CPU**, and the **GPU / Display Hardware** on the Raspberry Pi Zero.

---

## 1. The Short Answer: Who Does What?

On the Raspberry Pi Zero's BCM2835 SoC, there are three completely separate hardware subsystems involved:

```mermaid
flowchart LR
    KBD["Mac Keyboard (UART)\nW/S/A/D/F/E/R"] --> ARM_IN["ARM1176 CPU\nPatch 7 bits into\n2 trailing I_PCM MBs\nof H.264 Frame 1"]
    ARM_IN -- "VCHIQ / MMAL\nCompressed H.264\n(32 frames/step)" --> H264["Broadcom VideoCore IV\nH.264 Video Decoder\n(ril.video_decode)\n19,097 NOT/NOR Gates\n1,249 Flip-Flops"]
    H264 -- "Shared DMA RAM\nDecoded 640x432 Y Plane\n(0 or 127 luma pixels)" --> ARM_OUT["ARM1176 CPU\nRead state bits &\nBlit DOOM1.WAD textures,\nsprites, STBAR & HUD"]
    ARM_OUT -- "Double-Buffered\n32-bpp ARGB Framebuffer" --> DISP["VideoCore IV Display\n(HDMI Scanout Only)\n0 Shaders / 0 OpenGL"]
    DISP --> HDMI["640x480 HDMI Monitor"]
```

### Exact Division of Labor (Zero Ambiguity)

| Subsystem / Responsibility | H.264 Video Decoder (`ril.video_decode`) | ARM1176 CPU (`main.c`) | GPU / Display Hardware |
|---|:---:|:---:|:---:|
| **Player Movement & Wall-Sliding Collision** (`16×16` E1M1 map) | **100% HERE** | 0% | 0% |
| **24-Column Parallel 3D Raycasting** (`out_dist`, `out_tex`, `out_shade`) | **100% HERE** | 0% | 0% |
| **Wall Texture U-Coordinates** (`out_u[0..23]` horizontal strip index) | **100% HERE** | 0% | 0% |
| **Interactive Doors** (`[E]` opening `BIGDOOR2` & `BIGDOOR4`, ray pass-through) | **100% HERE** | 0% | 0% |
| **Pistol Hitscan Combat** (crosshair cone, wall occlusion, ammo, kills) | **100% HERE** | 0% | 0% |
| **3 Enemies' AI & Retaliation** (2 Zombiemen + 1 Imp chase, standoff, firing) | **100% HERE** | 0% | 0% |
| **Player HP, Damage Flash, Medkit (`+25 HP`), Death & `EXITDOOR` Victory** | **100% HERE** | 0% | 0% |
| **UART Key Capture & Frame-1 `I_PCM` Input Patching** (7 bits) | — | **100% HERE** | — |
| **Sending H.264 Frames & Sampling Decoded `Y` Plane** (VCHIQ/MMAL) | Decodes frames | **100% HERE** | — |
| **Drawing Authentic `DOOM1.WAD` Wall Strips, Sprites, Pistol & `STBAR`** | Computes all coords/depths/UVs | **100% HERE** *(passive 2D blitter)* | — |
| **3D GPU Shaders / OpenGL / VideoCore QPU Compute** | **NOT USED** | **NOT USED** | **0% (NOT USED)** |
| **Scanning Out Final `640×480` Framebuffer to HDMI** | — | — | **100% HERE** *(passive scanout)* |

> **What about the "GPU"?**
> We do **zero** 3D GPU programming — no OpenGL ES, no fragment shaders, no VideoCore IV QPU compute shaders. The VideoCore IV chip is used in **only two fixed-function ways**:
> 1. Its **H.264 hardware video decoder block (`ril.video_decode`)**, which executes the entire 19,097-gate DOOM game engine by decoding standard Main Profile Level 4.1 video frames.
> 2. Its **2D HDMI display scanout controller** (via the BCM2835 framebuffer mailbox), which passively outputs the 2D `640×480` pixel buffer to your monitor.

---

## 2. Why Does the ARM Draw Textures & Sprites Instead of the H.264 Decoder?

This is the most important honest architectural distinction to explain clearly:

- **The H.264 video decoder IS the entire console CPU + game engine + 3D raycaster.** Every single game rule — where you can walk, whether `BIGDOOR2` is open or blocking your shots, how far away every wall column is, which of the 7 `DOOM1.WAD` textures (`STARTAN3`, `COMPTILE`, `BIGDOOR2`, etc.) each ray hit, which exact horizontal texture column `out_u` (`0..15`) was hit, where all 3 enemies move, whether your pistol shot hit a Zombieman or struck a closed door, how much HP and ammo remain, and whether you won or died — is computed **exclusively inside H.264 `NOT`/`NOR` gates** with **zero ARM game logic**.
- **The ARM CPU acts strictly as a passive 1993 VGA / PPU texture blitter.** The raw output of the H.264 decoder is a `640×432` grayscale image of binary `0` and `127` blocks representing the 1,249 hardware flip-flops (you can literally watch this live in the bottom-right sidebar of HDMI!). Rather than making the audience squint at 1,249 raw binary dots, the ARM reads those exact H.264-computed outputs (`out_dist[24]`, `out_tex[24]`, `out_u[24]`, `out_shade[24]`, `ex/ey/ehp/ehurt/efire`, `player_hp/ammo/kills`) from DMA memory and paints the matching `DOOM1.WAD` textures, sprites, pistol, and `STBAR` status bar onto HDMI.
- **Could H.264 draw 3D pixels directly without any ARM blitter?** Yes — our companion demo [`demo_ai_doom_hdmi`](../vpu8/ai_doom/core.py) proves this by rendering a glowing 24×8 3D corridor directly inside the raw H.264 video frame itself (`ai_doom.mp4` playable in QuickTime). For `demo_e1m1_hdmi`, delegating 24-bit WAD texture blitting to the ARM lets us devote all 19,097 H.264 gates to a much richer 16×16 `E1M1` world with doors, combat, AI, and texture U-coordinates while displaying authentic 1993 `DOOM1.WAD` artwork.

---

## 3. How `DOOM1.WAD` Compiles Into 19,097 H.264 `NOT`/`NOR` Gates

### Step A: Real `DOOM1.WAD` Extraction (`vpu8/doom_wad/wad.py` & `assets.py`)
At build time (never at runtime on the Pi), Python parses your real 4.2 MB Shareware `DOOM1.WAD` (`1,264` lumps):
1. **Geometry & Entities (`E1M1`):** Reads `VERTEXES`, `LINEDEFS`, `SIDEDEFS`, `SECTORS`, and `THINGS` to construct the playable `16×16` `E1M1: Hangar` grid (Hangar start room with `STARTAN3` pillars → `BIGDOOR2` → Blue `COMPTILE` Computer Room → `BROWN1`/`BROWNGRN` Zigzag Nukage Room + Medkit → `BIGDOOR4` → Pre-Exit Room → `EXITDOOR` switch) and places the 3 iconic enemies (2 Zombiemen + 1 Imp).
2. **Visual Assets (`e1m1_assets.h`, `26.74 KB` LZSS):** Decodes genuine `PLAYPAL` (normal + 62%-dark shaded), 7 `TEXTURE1` wall textures (`32×32`, column-major), Pistol (`PISGA0/B0/FA0`), Zombieman (`POSSA1/G1/L0`), Imp (`TROOA1/G1/M0`), Medkit (`MEDIA0`), 5 Doomguy Faces (`STFST01/11/21`, `STFOUCH0`, `STFDEAD0`), `STBAR`, and `STTNUM0..9` into one LZSS-compressed header for the ARM blitter.

### Step B: Compiling the Game Into Pure `NOT`/`NOR` Silicon (`vpu8/doom_wad/core.py`)
Every game mechanic is synthesized into a pure combinational + sequential **`NOT`/`NOR` gate netlist**:
- **Total Gates:** **`19,097`** (`3,121 NOT` + `15,976 NOR`)
- **State Flip-Flops:** **`1,249` bits**
- **Max Combinational Depth:** **`30` levels** → fits in **`32` H.264 B-frames per clock tick**
- **Frame Size:** **`640×432`** (`80×54 = 4,320` `8×8` cells; peak usage `3,820 / 4,320` = `88.4%`)
- **Compressed Bitstream:** **`223.7 KiB` LZSS** (`e1m1_stream.h`)

How the H.264 video decoder physically executes those gates:
- **Flip-Flops & Wires = `8×8` Luma Cells + Motion Vectors:** Every bit (`0` = luma `0`, `1` = luma `127`) lives in an `8×8` pixel block. Integer motion vectors (`B_8x8` / `B_16x16`, deblocking disabled, zero DCT residuals) route any cell `(x, y)` to any gate input with zero blur.
- **Logic Gates = Weighted Prediction + Hardware Clamping:**
  - `PRED_L0` with `w = -2, o = 127` computes $\operatorname{clip}(-2A + 127) = \text{NOT}(A)$.
  - `PRED_BI` with `w_0 = -2, w_1 = -2, o = 127` computes $\operatorname{clip}(127 - A - B) = \text{NOR}(A, B)$.
- **Level 1..30:** Each H.264 B-frame evaluates one logic level of the circuit across the entire `640×432` frame simultaneously; Frame 32 latches all 1,249 next-state flip-flops back into the top `128px` state band (`y < 128`) as the new reference frame.

### Step C: The 16-Tick 3D Frame Pipeline (`512` H.264 Frames = 1 Complete 3D Frame)
A 4-bit hardware counter `step` (`0..15`) orchestrates each 3D frame entirely inside the H.264 decoder:

| `step` | What Executes Inside H.264 Gates |
|---|---|
| **`step == 0`** | **Game Tick & Ray Launch:** Updates player `(px, py, ang)` with wall-sliding collision (`nbr9` map lookup respecting `door0_open` / `door1_open`), handles `[E]` door opening & `EXITDOOR` victory, checks Medkit pickup (`+25 HP`), fires pistol (`ammo -= 1`, `fire_anim = 3`), runs chase + staggered firing AI for all 3 enemies (`player_hp -= 4` or `-8`), and initializes all 24 rays at `(px, py)`. |
| **`step == 1..15`** | **24-Column Parallel Textured Ray March + Pipelined Hitscan:** All 24 fish-eye-free rays advance simultaneously using 66-gate pure-NOR adders (`lean_add_u8_s5`) and a 188-gate quadrant-factored `16×16` `E1M1` map LUT. On first wall hit, each ray latches `dist` (4b), `tex` (3b), `shade` (1b), and **`u` (4b = `shade ? rx[0..3] : ry[0..3]` — just 12 gates per ray!)**. Simultaneously, a 2-stage pipelined hitscan unit checks enemy `(fwd, perp)` projection against the crosshair cone and center wall `out_dist[12]` so closed doors block bullets! |
| **`step == 15`** | **Double-Buffer Output Latch:** Copies all 24 finished columns (`out_dist`, `out_tex`, `out_u`, `out_shade`) and `(out_px, out_py, out_ang)` into stable output flip-flops so the HDMI screen displays a crisp, tear-free 3D frame. |

---

## 4. How Live Keyboard Inputs Enter a Static H.264 Video Loop

A normal H.264 loop is static, so how can you walk around, shoot enemies, and open doors live?

Every H.264 tick (`32` frames) is split into two pieces in `main.c`:
1. **Frame 1 (Dynamically Patched `I_PCM` Tail):**
   - The first `99%` of Frame 1 (`e1m1_f1_prefix`, `2.8 KB` LZSS) is a static pre-compiled bitstream prefix.
   - The **final 2 macroblocks** of Frame 1 are raw uncompressed **`I_PCM`** macroblocks whose 7 quadrants correspond directly to the 7 hardware input pins (`in_fwd`, `in_back`, `in_left`, `in_right`, `in_fire`, `in_use`, `in_rst`).
   - On each tick, the ARM writes `0x00` (`0`) or `0x7F` (`1`) into those 7 quadrants, applies standard H.264 `0x00 0x00 0x03` EBSP emulation-prevention bytes, and feeds Frame 1 to VideoCore IV.
2. **Frames `2..32` (100% Static Pre-Compiled Tail):**
   - Sent straight from static memory (`e1m1_tail`, `207.9 KiB` LZSS) completely untouched.

---

## 5. How to Prove the ARM Isn't Faking Any Game Logic

You can run the **exact same compressed H.264 bitstream** on your Mac using **stock `ffmpeg` — with zero ARM C code and zero Raspberry Pi**:

```bash
# Exhaustively verifies all 128/128 Frame-1 I_PCM input masks +
# decodes a full 53-frame (27,136 H.264 frames!) E1M1 playthrough in stock ffmpeg:
uv run python tests/test_doom_e1m1.py
```

In that test, stock `ffmpeg` decodes 27,136 H.264 frames and — purely from the decoded grayscale pixels — reproduces:
- Walking down the `E1M1` Hangar (`STARTAN3` + `BROWN1` walls with varying `out_u` texture coordinates)
- Taking retaliation damage from Zombieman #0 (`HP: 100 → 96`) and killing him with 2 pistol shots (`AMMO: 50 → 48`, `KILLS: 0 → 1`, `e0_hp: 2 → 0`)
- Being physically blocked (and having bullets blocked!) by closed `BIGDOOR2` (`tex[12] = 5`, `dist[12] = 2`)
- Pressing `[E]` to open `BIGDOOR2` (`door0_open = 1`), immediately revealing the blue `COMPTILE` Computer Room behind it (`tex[12] = 3`, `dist[12] = 8`) and walking right through the doorway
- Hardware reset `[R]` returning all 1,249 flip-flops back to initial `E1M1` spawn state

Every bit of `demo_e1m1_hdmi` is **real digital hardware executing inside standard H.264 video decoding** — the ARM CPU is purely your keyboard cable and texture monitor.
