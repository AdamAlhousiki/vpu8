"""End-to-end verification of H264-AI-DOOM: Autonomous Neural Network playing 24-col 3D DOOM in H.264.

Verifies:
1. Trained 2-layer recurrent ternary Neural Network (`17 -> 8 -> 4`) deterministically reproduces
   saved weights and explores >= 4 distinct dungeon tiles across 60 closed-loop frames using all
   4 actions (FWD, LEFT, RIGHT, FIRE) with zero wall clipping.
2. First 2 full ticks (65 H.264 frames) are 100% pixel-for-pixel identical between `RefH264Decoder`
   and real `/opt/homebrew/bin/ffmpeg`, with 0 external inputs (`0` I_PCM MBs = 100% static loop!).
3. Full 30-frame Autonomous AI-Plays-DOOM run (480 ticks = 15,360 H.264 frames of ONE 100% static
   `loop_bytes`!) decoded by real `/opt/homebrew/bin/ffmpeg`:
     - 100% bit-exact match vs `ai_doom_step_ref()` on player pose, all 24 ray columns, all 8
       neural hidden activations `ai_h[0..7]`, all 4 action outputs `ai_act`, recurrent `ai_mem`,
       `fire_anim`, `rx`, `ry`, `step`, AND all 24x8 = 192 self-rendered 3D corridor 8x8 pixel
       blocks in Frame K!
     - Proves genuine autonomous dungeon exploration (>= 3 distinct tiles visited, executed FWD,
       turned LEFT/RIGHT, fired plasma blaster `fire_anim > 0`, zero wall clipping).
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vpu8.ai_doom import (
    ACTION_NAMES,
    AIDoomProgram,
    ai_doom_step_ref,
    compile_ai_doom_to_h264,
    compute_v3d_grid,
    get_trained_policy,
    make_ai_doom_initial_state,
    render_v3d_ascii,
    simulate_policy_closed_loop,
)
from vpu8.doom.map import (
    DEFAULT_NUM_COLS,
    is_wall,
    render_ascii_3d,
    render_minimap_ascii,
    unpack_col_field,
)
from vpu8.h264 import RefH264Decoder
from vpu8.runtime.pi import _lz_encode

FFMPEG_BIN = (
    "/opt/homebrew/bin/ffmpeg"
    if os.path.exists("/opt/homebrew/bin/ffmpeg")
    else shutil.which("ffmpeg")
)


def _get_prog() -> AIDoomProgram:
    if not hasattr(_get_prog, "_cache"):
        _get_prog._cache = compile_ai_doom_to_h264(width=480, height=320)  # type: ignore[attr-defined]
    return _get_prog._cache  # type: ignore[attr-defined]


def _decode_ffmpeg_all_y(stream: bytes, width: int, height: int) -> list[np.ndarray]:
    """Decode every frame of a short H.264 stream with real ffmpeg and return all Y planes."""
    assert FFMPEG_BIN is not None, "ffmpeg binary not found"
    proc = subprocess.run(
        [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        input=stream,
        capture_output=True,
        check=True,
    )
    y_bytes = width * height
    frame_bytes = y_bytes * 3 // 2
    raw = proc.stdout
    assert len(raw) % frame_bytes == 0, f"Unexpected ffmpeg output size {len(raw)}"
    n_frames = len(raw) // frame_bytes
    return [
        np.frombuffer(raw, dtype=np.uint8, count=y_bytes, offset=i * frame_bytes)
        .reshape(height, width)
        .copy()
        for i in range(n_frames)
    ]


def _decode_ffmpeg_selected_y(
    stream: bytes, width: int, height: int, frame_indices: list[int]
) -> list[np.ndarray]:
    """Decode an H.264 stream with real ffmpeg, selecting only `frame_indices` via `-vf select`."""
    assert FFMPEG_BIN is not None, "ffmpeg binary not found"
    expr = "+".join(f"eq(n\\,{idx})" for idx in frame_indices)
    proc = subprocess.run(
        [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vf",
            f"select='{expr}'",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        input=stream,
        capture_output=True,
        check=True,
    )
    y_bytes = width * height
    frame_bytes = y_bytes * 3 // 2
    raw = proc.stdout
    assert len(raw) == len(frame_indices) * frame_bytes, (
        f"Expected {len(frame_indices) * frame_bytes} bytes from ffmpeg, got {len(raw)}"
    )
    return [
        np.frombuffer(raw, dtype=np.uint8, count=y_bytes, offset=i * frame_bytes)
        .reshape(height, width)
        .copy()
        for i in range(len(frame_indices))
    ]


def _assert_v3d_pixels_exact(y_plane: np.ndarray, prog: AIDoomProgram, expected_grid: list[list[int]]) -> None:
    """Assert every single pixel of all 24x8 = 192 self-rendered 8x8 corridor blocks is exact 127 or 0."""
    x0, y0 = prog.v3d_origin
    for r in range(8):
        gy = y0 + r
        for col in range(prog.num_cols):
            gx = x0 + col
            exp_val = 127 if expected_grid[r][col] else 0
            block = y_plane[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8]
            assert np.all(block == exp_val), (
                f"Self-rendered 3D pixel mismatch at cell ({col}, {r}) -> grid ({gx}, {gy}): "
                f"expected uniform {exp_val}, got min={int(block.min())} max={int(block.max())}"
            )


def test_trained_policy_60_frames() -> None:
    """Verify the trained 2-layer ternary neural network explores >= 4 tiles and uses all 4 actions."""
    pol = get_trained_policy()
    assert len(pol.W1) == 8 and all(len(r) == 17 for r in pol.W1)
    assert len(pol.b1) == 8
    assert len(pol.W2) == 4 and all(len(r) == 8 for r in pol.W2)
    assert len(pol.b2) == 4
    assert all(w in (-1, 0, 1) for row in pol.W1 for w in row)
    assert all(w in (-1, 0, 1) for row in pol.W2 for w in row)

    sim = simulate_policy_closed_loop(pol, n_frames=60)
    assert sim["num_tiles"] >= 4, f"Expected >= 4 distinct tiles in 60f, got {sim['num_tiles']}"
    assert sim["action_counts"]["FWD"] > 0
    assert sim["action_counts"]["LEFT"] > 0
    assert sim["action_counts"]["RIGHT"] > 0
    assert sim["action_counts"]["FIRE"] > 0
    assert sim["wall_clips"] == 0

    print(
        f"[PASS] Trained NN policy (17->8->4, acc={pol.train_bit_acc * 100:.2f}%): "
        f"60-frame rollout visited {sim['num_tiles']} distinct tiles {sim['tiles']}, "
        f"actions={sim['action_counts']}, 0 wall clips!"
    )


def test_ref_decoder_vs_ffmpeg_first_2_ticks() -> None:
    """Verify 100% static bitstream (0 I_PCM MBs) and pixel-for-pixel RefH264Decoder vs ffmpeg match."""
    prog = _get_prog()
    assert prog.num_in_mbs == 0
    assert prog.netlist.num_inputs == 0
    assert prog.loop_frames == 32
    assert prog.width == 480 and prog.height == 320

    ticks = 2
    stream = prog.full_stream(ticks=ticks)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = _decode_ffmpeg_all_y(stream, prog.width, prog.height)

    expected_frames = 1 + ticks * prog.loop_frames
    assert len(ref_frames) == expected_frames == 65
    assert len(ff_frames) == expected_frames == 65

    for idx in range(expected_frames):
        assert np.array_equal(ref_frames[idx], ff_frames[idx]), (
            f"RefH264Decoder vs ffmpeg pixel mismatch at H.264 frame {idx}"
        )

    # Cross-check complete register state + 24x8 v3d pixels on ticks 0, 1, 2
    ref_st = make_ai_doom_initial_state(DEFAULT_NUM_COLS)
    assert prog.read_raw_state_from_y(ff_frames[0]) == ref_st
    for t in range(1, ticks + 1):
        ref_st = ai_doom_step_ref(ref_st, policy=prog.policy, num_cols=DEFAULT_NUM_COLS)
        y_t = ff_frames[t * prog.loop_frames]
        assert prog.read_raw_state_from_y(y_t) == ref_st, f"State mismatch at tick {t}"
        exp_grid = compute_v3d_grid(
            unpack_col_field(ref_st["out_dist"], DEFAULT_NUM_COLS, 4),
            unpack_col_field(ref_st["out_mat"], DEFAULT_NUM_COLS, 2),
        )
        _assert_v3d_pixels_exact(y_t, prog, exp_grid)

    print(
        f"[PASS] RefH264Decoder vs ffmpeg 100% pixel-for-pixel identical across "
        f"{expected_frames} frames ({ticks} full ticks, 0 I_PCM MBs)!"
    )


def test_autonomous_30_frame_ai_plays_doom_ffmpeg() -> None:
    """Run a 30-frame (480 ticks = 15,360 H.264 frames!) 100% static autonomous AI-DOOM stream in ffmpeg."""
    prog = _get_prog()
    num_frames_3d = 30
    ticks_per_3d = 16
    total_ticks = num_frames_3d * ticks_per_3d  # 480 ticks = 15,360 H.264 frames!

    # Advance bit-accurate reference simulator for all 480 ticks
    ref_st = make_ai_doom_initial_state(DEFAULT_NUM_COLS)
    ref_at_3d: list[dict[str, int]] = []
    for _ in range(num_frames_3d):
        for _ in range(ticks_per_3d):
            ref_st = ai_doom_step_ref(ref_st, policy=prog.policy, num_cols=DEFAULT_NUM_COLS)
        ref_at_3d.append(dict(ref_st))

    t0 = time.time()
    stream = prog.full_stream(ticks=total_ticks)
    sample_indices = [(f + 1) * ticks_per_3d * prog.loop_frames for f in range(num_frames_3d)]
    ff_y_planes = _decode_ffmpeg_selected_y(stream, prog.width, prog.height, sample_indices)
    dt = time.time() - t0

    visited_tiles: set[tuple[int, int]] = set()
    act_totals = [0, 0, 0, 0]
    max_fire_anim = 0
    decoded_states = []
    decoded_v3ds = []

    for f_idx, (y_plane, ref_s) in enumerate(zip(ff_y_planes, ref_at_3d)):
        # 1. Exact unpack of all 13 fields via AIDoomProgram.read_state_from_y(y)
        (
            out_px,
            out_py,
            out_ang,
            out_dist,
            out_mat,
            out_shade,
            fire_anim,
            ai_h,
            ai_act,
            ai_mem,
            rx,
            ry,
            step,
        ) = prog.read_state_from_y(y_plane)

        assert prog.read_raw_state_from_y(y_plane) == ref_s, f"Frame {f_idx + 1}: raw state mismatch"
        assert out_px == ref_s["out_px"]
        assert out_py == ref_s["out_py"]
        assert out_ang == ref_s["out_ang"]
        assert out_dist == unpack_col_field(ref_s["out_dist"], DEFAULT_NUM_COLS, 4)
        assert out_mat == unpack_col_field(ref_s["out_mat"], DEFAULT_NUM_COLS, 2)
        assert out_shade == unpack_col_field(ref_s["out_shade"], DEFAULT_NUM_COLS, 1)
        assert fire_anim == ref_s["fire_anim"]
        assert ai_h == [(ref_s["ai_h"] >> j) & 1 for j in range(8)]
        assert ai_act == [(ref_s["ai_act"] >> k) & 1 for k in range(4)]
        assert ai_mem == (ref_s["ai_mem"] & 1)
        assert rx == unpack_col_field(ref_s["rx"], DEFAULT_NUM_COLS, 7)
        assert ry == unpack_col_field(ref_s["ry"], DEFAULT_NUM_COLS, 7)
        assert step == ref_s["step"] == 0

        # 2. Exact pixel-level verification of all 24x8 = 192 self-rendered 3D corridor cells!
        exp_grid = compute_v3d_grid(out_dist, out_mat)
        dec_grid = prog.read_v3d_from_y(y_plane)
        assert dec_grid == exp_grid, f"Frame {f_idx + 1}: v3d grid mismatch"
        _assert_v3d_pixels_exact(y_plane, prog, exp_grid)

        # 3. No wall clipping!
        tx, ty = out_px >> 4, out_py >> 4
        assert is_wall(tx, ty) == 0, f"Frame {f_idx + 1}: AI clipped into wall at ({out_px}, {out_py})!"
        visited_tiles.add((tx, ty))
        for k in range(4):
            act_totals[k] += ai_act[k]
        max_fire_anim = max(max_fire_anim, fire_anim)
        decoded_states.append(prog.read_state_from_y(y_plane))
        decoded_v3ds.append(dec_grid)

    # Behavioral assertions on real ffmpeg-decoded autonomous AI trajectory
    assert len(visited_tiles) >= 3, f"Expected >= 3 distinct tiles, got {visited_tiles}"
    assert act_totals[0] > 0, "Expected AI to execute FWD"
    assert (act_totals[1] > 0 or act_totals[2] > 0), "Expected AI to turn LEFT/RIGHT"
    assert act_totals[1] > 0 and act_totals[2] > 0, f"Expected both LEFT and RIGHT turns, got {act_totals}"
    assert act_totals[3] > 0 and max_fire_anim > 0, "Expected AI to fire plasma blaster (fire_anim > 0)"

    act_summary = {name: act_totals[i] for i, name in enumerate(ACTION_NAMES)}
    print(
        f"[PASS] Full 30-frame Autonomous AI-DOOM ({total_ticks} ticks = "
        f"{total_ticks * prog.loop_frames:,} H.264 frames in {dt:.2f}s) 100% BIT-EXACT in real ffmpeg!"
    )
    print(
        f"  Explored {len(visited_tiles)} distinct tiles {sorted(visited_tiles)}, "
        f"actions={act_summary}, max_fire_anim={max_fire_anim}, 0 wall clips!"
    )

    # Print sample ASCII 3D views + self-rendered 24x8 pixel viewports + AI brain states from ffmpeg!
    for f_num in (1, 10, 17, 29):
        st = decoded_states[f_num - 1]
        v3d = decoded_v3ds[f_num - 1]
        active_acts = [ACTION_NAMES[k] for k in range(4) if st.ai_act[k]]
        h_str = "".join(str(b) for b in st.ai_h)
        print(
            f"\n--- Frame {f_num:02d} Decoded Directly from ffmpeg (100% Static H.264 Stream) ---\n"
            f"  pose=({st.out_px},{st.out_py}) tile=({st.out_px >> 4},{st.out_py >> 4}) ang={st.out_ang} "
            f"fire_anim={st.fire_anim} | NN: h=[{h_str}] act={active_acts} mem={st.ai_mem}"
        )
        print("  24-Col Raycaster 3D View:")
        print(render_ascii_3d(st.out_dist, st.out_mat, st.out_shade, height=10, fire_anim=st.fire_anim))
        print("  Self-Rendered 24x8 Frame-K Pixel Corridor (read directly from H.264 Y-plane):")
        print(render_v3d_ascii(v3d))

    final_st = decoded_states[-1]
    print(f"\nMinimap after 30 autonomous H.264 frames (tile=({final_st.out_px >> 4},{final_st.out_py >> 4})):")
    print(render_minimap_ascii(final_st.out_px, final_st.out_py, final_st.out_ang))


if __name__ == "__main__":
    prog = _get_prog()
    nl = prog.netlist
    boot_b = prog.boot_frame()
    loop_b = prog.loop_bytes
    boot_lz = len(_lz_encode(boot_b))
    loop_lz = len(_lz_encode(loop_b))
    tot_lz = len(prog.sps_pps_bytes) + boot_lz + loop_lz
    total_cells = (prog.width // 8) * (prog.height // 8)
    print(
        f"H264-AI-DOOM: Fused 24-Col 3D Raycaster + 2-Layer NN + Self-Rendered 24x8 Viewport "
        f"({prog.width}x{prog.height}):\n"
        f"  gates={nl.num_gates} ({nl.gate_counts()}), state={nl.num_state_bits}b, "
        f"inputs={nl.num_inputs}b ({prog.num_in_mbs} I_PCM MBs -> 100% STATIC!)\n"
        f"  max_comb_level={prog.max_comb_level}, loop_frames={prog.loop_frames}, "
        f"peak_cells={prog.peak_cells_used}/{total_cells} ({100.0 * prog.peak_cells_used / total_cells:.1f}%)\n"
        f"  v3d_viewport=24x8 @ cell {prog.v3d_origin}\n"
        f"  LZSS: sps+pps={len(prog.sps_pps_bytes)}B, boot={boot_lz}B, loop_bytes={loop_lz}B "
        f"-> TOTAL={tot_lz}B ({tot_lz / 1024:.1f} KiB)\n"
    )
    test_trained_policy_60_frames()
    test_ref_decoder_vs_ffmpeg_first_2_ticks()
    test_autonomous_30_frame_ai_plays_doom_ffmpeg()
    print("\nALL H264-AI-DOOM VERIFICATION TESTS PASSED 100%!!")
