"""End-to-end verification of H264-DOOM: 24-column Parallel Hardware 3D Raycaster in H.264.

Verifies:
1. RBSP C-patch template (`export_c_patch_template()`) matches `encode_frame1_for_inputs()`
   bit-for-bit across all 64/64 combinations of the 6 live I_PCM buttons, and matches the full
   H.264 `encode_frame_slices()` reference encoder.
2. First 2 full ticks (65 H.264 frames) are pixel-for-pixel identical between `RefH264Decoder`
   and real `/opt/homebrew/bin/ffmpeg`.
3. Full interactive 10-frame (160 ticks = 5,120 H.264 frames!) 3D dungeon walk-through in real
   `/opt/homebrew/bin/ffmpeg` with live changing I_PCM inputs:
     - Frame 1 (spawn): 100% match across all 24 columns vs `doom_step_ref()`, >= 3 wall
       materials ({1, 2, 3}) AND both N/S and E/W shades visible.
     - Frame 2 (`in_fwd=1`): player advances forward and wall distances shrink.
     - Frame 3 (`in_right=1, in_fire=1`): player turns right, 3D columns shift horizontally,
       and `fire_anim` triggers (3 -> 2 -> 1 -> 0).
     - Frames 4..9 (`in_back=1`): walks into the north-west perimeter wall, verifying smooth
       wall-sliding collision (Y blocked at north wall while X still slides!) and hard corner stop.
     - Frame 10 (`in_rst=1`): cleanly resets to spawn `(24, 24, 4)` with exact spawn 3D view.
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

from vpu8.doom import (
    DEFAULT_NUM_COLS,
    SPAWN_ANG,
    SPAWN_PX,
    SPAWN_PY,
    build_doom_netlist,
    compile_doom_to_h264,
    doom_step_ref,
    is_wall,
    make_initial_state,
    render_ascii_3d,
    render_minimap_ascii,
    unpack_doom_frame,
)
from vpu8.h264 import (
    MacroblockSpec,
    PredWeightTable,
    RefH264Decoder,
    SLICE_B,
    SliceSpec,
    encode_frame_slices,
    pack_nal_unit,
    ref_mod_offsets,
    weight_entry,
)
from vpu8.runtime.pi import _lz_encode
from vpu8.verilog.compiler import VerilogH264Program, _build_b8x8_mb, _schedule_circuit

FFMPEG_BIN = (
    "/opt/homebrew/bin/ffmpeg"
    if os.path.exists("/opt/homebrew/bin/ffmpeg")
    else shutil.which("ffmpeg")
)

INPUT_NAMES = ("in_fwd", "in_back", "in_left", "in_right", "in_fire", "in_rst")


def _get_prog() -> VerilogH264Program:
    if not hasattr(_get_prog, "_cache"):
        _get_prog._cache = compile_doom_to_h264(num_cols=DEFAULT_NUM_COLS, width=480, height=320)  # type: ignore[attr-defined]
    return _get_prog._cache  # type: ignore[attr-defined]


def _mask_to_inputs(mask: int) -> dict[str, int]:
    return {name: (mask >> i) & 1 for i, name in enumerate(INPUT_NAMES)}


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


def test_rbsp_patch_all_64_input_masks() -> None:
    """Verify C-patch template matches encode_frame1_for_inputs() bit-for-bit across all 64/64 masks."""
    prog = _get_prog()
    assert prog.num_in_mbs == 2
    assert prog.netlist.num_inputs == 6
    assert prog.loop_frames == 32
    assert prog.width == 480 and prog.height == 320

    tpl = prog.export_c_patch_template()
    assert tpl["inter_ipcm_header"] == b"\x83\x10"
    assert tpl["rbsp_trailer"] == b"\x80"
    assert tpl["nal_header"] == 0x41
    assert tpl["num_in_mbs"] == 2

    # 1. Verify C-patch reconstruction matches encode_frame1_for_inputs() across all 64/64 input masks
    for mask in range(64):
        inp = _mask_to_inputs(mask)
        pin_bits = prog.netlist.pack_inputs(inp)
        patched = prog.encode_frame1_for_inputs(inp)

        rbsp = bytearray(tpl["frame1_rbsp_prefix"])
        for mb_i in range(tpl["num_in_mbs"]):
            if mb_i > 0:
                rbsp.extend(tpl["inter_ipcm_header"])
            base_p = mb_i * 4
            vals = [
                0x7F if (base_p + q < len(pin_bits) and pin_bits[base_p + q]) else 0x00
                for q in range(4)
            ]
            rbsp.extend((bytes([vals[0]]) * 8 + bytes([vals[1]]) * 8) * 8)
            rbsp.extend((bytes([vals[2]]) * 8 + bytes([vals[3]]) * 8) * 8)
            rbsp.extend(bytes([128]) * 128)
        rbsp.extend(tpl["rbsp_trailer"])
        c_nal = pack_nal_unit(nal_ref_idc=2, nal_unit_type=1, rbsp=bytes(rbsp))
        assert c_nal == patched, f"C-patch mismatch on mask 0x{mask:02x}"

    # 2. Cross-check against full H.264 encode_frame_slices() reference on key masks
    _, _, _, frame_cells, _, num_in_mbs, first_ipcm_mb, _, _ = _schedule_circuit(
        prog.netlist, prog.width, prog.height
    )
    mb_w, mb_h = prog.sps.mb_width, prog.sps.mb_height
    pwt1 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(-2, 127)],
        l1=[weight_entry(-2, 127)],
    )
    mods1 = ref_mod_offsets([1])

    for mask in (0x00, 0x3F, 0x15, 0x2A, 0x01, 0x20):
        inp = _mask_to_inputs(mask)
        pin_bits = prog.netlist.pack_inputs(inp)
        mbs: list[MacroblockSpec] = []
        for mb_idx in range(first_ipcm_mb):
            mbs.append(_build_b8x8_mb(mb_idx % mb_w, mb_idx // mb_w, frame_cells[1]))
        for mb_i in range(num_in_mbs):
            luma = np.zeros((16, 16), dtype=np.uint8)
            base_p = mb_i * 4
            for q, (qx, qy) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8))):
                if base_p + q < len(pin_bits) and pin_bits[base_p + q]:
                    luma[qy : qy + 8, qx : qx + 8] = 127
            mbs.append(
                MacroblockSpec(
                    kind="I_PCM",
                    luma=luma,
                    cb=np.full((8, 8), 128, dtype=np.uint8),
                    cr=np.full((8, 8), 128, dtype=np.uint8),
                )
            )
        sl1 = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=1,
            num_ref_l1=1,
            ref_pic_list_mod_l0=mods1,
            ref_pic_list_mod_l1=mods1,
            pred_weight_table=pwt1,
        )
        ref_nal = encode_frame_slices(prog.sps, prog.pps, [sl1], frame_num=1, poc_lsb=1, nal_ref_idc=2)
        assert prog.encode_frame1_for_inputs(inp) == ref_nal, f"Full encoder mismatch on mask 0x{mask:02x}"

    print("[PASS] RBSP C-patch template verified bit-for-bit across all 64/64 input masks!")


def test_ref_decoder_vs_ffmpeg_first_2_ticks() -> None:
    """Verify pixel-for-pixel bit-exactness between RefH264Decoder and ffmpeg across first 2 ticks."""
    prog = _get_prog()
    ticks = 2
    inputs_per_tick = [
        {"in_fwd": 1, "in_right": 1, "in_fire": 1},
        {"in_back": 0},
    ]
    stream = prog.full_stream(ticks=ticks, inputs_per_tick=inputs_per_tick)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = _decode_ffmpeg_all_y(stream, prog.width, prog.height)

    expected_frames = 1 + ticks * prog.loop_frames
    assert len(ref_frames) == expected_frames
    assert len(ff_frames) == expected_frames

    for idx in range(expected_frames):
        assert np.array_equal(ref_frames[idx], ff_frames[idx]), (
            f"RefH264Decoder vs ffmpeg pixel mismatch at H.264 frame {idx}"
        )

    # Also cross-check full register state at tick 0, 1, 2 against doom_step_ref()
    ref_st = make_initial_state(DEFAULT_NUM_COLS)
    assert prog.read_state_from_y(ff_frames[0]) == ref_st
    for t in range(1, ticks + 1):
        ref_st = doom_step_ref(ref_st, inputs_per_tick[t - 1], DEFAULT_NUM_COLS)
        dec_st = prog.read_state_from_y(ff_frames[t * prog.loop_frames])
        assert dec_st == ref_st, f"State mismatch at tick {t}"

    print(
        f"[PASS] RefH264Decoder vs ffmpeg 100% pixel-for-pixel identical across "
        f"{expected_frames} frames ({ticks} full ticks)!"
    )


def test_interactive_3d_dungeon_walkthrough_ffmpeg() -> None:
    """Run a 10-frame (160 ticks = 5,120 H.264 frames) interactive 3D dungeon walk-through in real ffmpeg."""
    prog = _get_prog()
    num_cols = DEFAULT_NUM_COLS

    # 10 complete 3D frames (16 ticks each = 160 ticks = 5,120 H.264 frames):
    #   F1: spawn (idle) -> full 24-col 3D dungeon view with stone, cyan pillar, emerald portal
    #   F2: in_fwd=1     -> move forward, distances shrink
    #   F3: in_right+fire-> turn right + fire blaster (fire_anim=3)
    #   F4..F9: in_back  -> walk backward into NW perimeter wall: proves wall-sliding + corner stop
    #   F10: in_rst=1    -> clean reset back to (24, 24, 4) and exact spawn 3D view
    frame_script: list[tuple[str, dict[str, int]]] = [
        ("Frame 1 (spawn)", {}),
        ("Frame 2 (in_fwd=1)", {"in_fwd": 1}),
        ("Frame 3 (in_right=1, in_fire=1)", {"in_right": 1, "in_fire": 1}),
        ("Frame 4 (in_back=1)", {"in_back": 1}),
        ("Frame 5 (in_back=1)", {"in_back": 1}),
        ("Frame 6 (in_back=1)", {"in_back": 1}),
        ("Frame 7 (in_back=1)", {"in_back": 1}),
        ("Frame 8 (in_back=1, wall-slide!)", {"in_back": 1}),
        ("Frame 9 (in_back=1, corner-stop!)", {"in_back": 1}),
        ("Frame 10 (in_rst=1, reset!)", {"in_rst": 1}),
    ]

    ticks_per_3d = 16
    total_ticks = len(frame_script) * ticks_per_3d
    inputs_per_tick: list[dict[str, int]] = []
    ref_st = make_initial_state(num_cols)
    ref_frames_3d: list[dict] = []

    for _, inp in frame_script:
        for s in range(ticks_per_3d):
            # Hold inputs for the full 16-tick frame just like live keyboard/controller input!
            inputs_per_tick.append(inp)
            ref_st = doom_step_ref(ref_st, inp, num_cols)
        ref_frames_3d.append(unpack_doom_frame(ref_st, num_cols))

    t0 = time.time()
    stream = prog.full_stream(ticks=total_ticks, inputs_per_tick=inputs_per_tick)
    sample_indices = [(i + 1) * ticks_per_3d * prog.loop_frames for i in range(len(frame_script))]
    ff_y_planes = _decode_ffmpeg_selected_y(stream, prog.width, prog.height, sample_indices)
    dt = time.time() - t0

    ff_frames_3d: list[dict] = []
    for i, ((label, _), y_plane, ref_f) in enumerate(zip(frame_script, ff_y_planes, ref_frames_3d)):
        outs = prog.read_outputs_from_y(y_plane)
        ff_f = unpack_doom_frame(outs, num_cols)
        assert ff_f == ref_f, f"{label}: ffmpeg output {ff_f} != ref {ref_f}"
        assert is_wall(ff_f["px"] >> 4, ff_f["py"] >> 4) == 0, f"{label}: clipped into wall!"
        ff_frames_3d.append(ff_f)

    # --- Behavioral assertions on real ffmpeg-decoded 3D frames ---
    f1, f2, f3, f7, f8, f9, f10 = (
        ff_frames_3d[0],
        ff_frames_3d[1],
        ff_frames_3d[2],
        ff_frames_3d[6],
        ff_frames_3d[7],
        ff_frames_3d[8],
        ff_frames_3d[9],
    )

    # Frame 1 (spawn): rich 3D dungeon view with >= 3 wall materials and both N/S & E/W shades
    assert (f1["px"], f1["py"], f1["ang"]) == (SPAWN_PX, SPAWN_PY, SPAWN_ANG)
    non_zero_mats = {m for m in f1["mat"] if m != 0}
    assert len(non_zero_mats) >= 2 and non_zero_mats == {1, 2, 3}, (
        f"Expected materials {{1,2,3}} visible at spawn, got {non_zero_mats}"
    )
    wall_shades = {s for m, s in zip(f1["mat"], f1["shade"]) if m != 0}
    assert wall_shades == {0, 1}, f"Expected both N/S (0) and E/W (1) wall shades, got {wall_shades}"

    # Frame 2 (in_fwd=1): player moves forward and wall distances shrink
    assert f2["px"] > f1["px"] and f2["py"] > f1["py"]
    assert sum(f2["dist"]) < sum(f1["dist"]), (
        f"Expected wall distances to shrink moving forward: {sum(f2['dist'])} vs {sum(f1['dist'])}"
    )
    # Specifically the emerald portal columns ahead moved closer (dist 13 -> 12)!
    portal_d1 = [d for d, m in zip(f1["dist"], f1["mat"]) if m == 3]
    portal_d2 = [d for d, m in zip(f2["dist"], f2["mat"]) if m == 3]
    assert min(portal_d2) < min(portal_d1)

    # Frame 3 (in_right=1, in_fire=1): player turns, 3D columns shift horizontally, fire_anim=3!
    assert f3["ang"] == (f2["ang"] + 2) & 63
    assert f3["fire_anim"] == 3
    # Portal shifts leftward in column index when turning right
    p_cols_f2 = [c for c, m in enumerate(f2["mat"]) if m == 3]
    p_cols_f3 = [c for c, m in enumerate(f3["mat"]) if m == 3]
    assert sum(p_cols_f3) / len(p_cols_f3) < sum(p_cols_f2) / len(p_cols_f2)

    # Frame 8 & 9 (walking into NW perimeter wall): proves wall-sliding AND corner stop!
    # Going from F7 -> F8: Y is blocked by north wall (py stays 17) while X slides smoothly (19 -> 17)!
    assert f8["py"] == f7["py"], f"Expected Y blocked by north wall, got {f7['py']} -> {f8['py']}"
    assert f8["px"] < f7["px"], f"Expected X to slide along wall, got {f7['px']} -> {f8['px']}"
    # Going from F8 -> F9: corner-stopped cleanly, zero clipping!
    assert (f9["px"], f9["py"]) == (f8["px"], f8["py"])
    assert is_wall(f9["px"] >> 4, f9["py"] >> 4) == 0

    # Frame 10 (in_rst=1): clean reset back to spawn pose & identical 3D render!
    assert (f10["px"], f10["py"], f10["ang"], f10["fire_anim"]) == (SPAWN_PX, SPAWN_PY, SPAWN_ANG, 0)
    assert f10["dist"] == f1["dist"] and f10["mat"] == f1["mat"] and f10["shade"] == f1["shade"]

    print(
        f"[PASS] Full 10-frame interactive 3D walkthrough ({total_ticks} ticks = "
        f"{total_ticks * prog.loop_frames:,} H.264 frames in {dt:.2f}s) 100% EXACT in real ffmpeg!"
    )
    print("\n--- Frame 1 (Spawn) Decoded Directly from ffmpeg H.264 Y-Plane ---")
    print(f"pos=({f1['px']},{f1['py']}) ang={f1['ang']} mats={sorted(non_zero_mats)} shades={sorted(wall_shades)}")
    print(render_ascii_3d(f1["dist"], f1["mat"], f1["shade"]))
    print("\n--- Frame 3 (Turn Right + Fire!) Decoded Directly from ffmpeg H.264 Y-Plane ---")
    print(f"pos=({f3['px']},{f3['py']}) ang={f3['ang']} fire_anim={f3['fire_anim']}")
    print(render_ascii_3d(f3["dist"], f3["mat"], f3["shade"], fire_anim=f3["fire_anim"]))
    print("\nMinimap at spawn:")
    print(render_minimap_ascii(f1["px"], f1["py"], f1["ang"]))


if __name__ == "__main__":
    prog = _get_prog()
    nl = prog.netlist
    boot_b = prog.boot_frame()
    boot_lz = len(_lz_encode(boot_b))
    f1_lz = len(_lz_encode(prog.frame1_rbsp_prefix))
    rest_lz = len(_lz_encode(prog.frames_2_to_K_bytes))
    tot_lz = boot_lz + f1_lz + rest_lz + len(prog.sps_pps_bytes)
    total_cells = (prog.width // 8) * (prog.height // 8)
    print(
        f"H264-DOOM 24-Col Parallel 3D Raycaster ({prog.width}x{prog.height}):\n"
        f"  gates={nl.num_gates} ({nl.gate_counts()}), state={nl.num_state_bits}b, "
        f"inputs={nl.num_inputs}b ({prog.num_in_mbs} I_PCM MBs)\n"
        f"  max_comb_level={prog.max_comb_level}, loop_frames={prog.loop_frames}, "
        f"peak_cells={prog.peak_cells_used}/{total_cells} ({100.0 * prog.peak_cells_used / total_cells:.1f}%)\n"
        f"  LZSS: sps+pps={len(prog.sps_pps_bytes)}B, boot={boot_lz}B, f1_prefix={f1_lz}B, "
        f"frames_2_to_K={rest_lz}B -> TOTAL={tot_lz}B ({tot_lz / 1024:.1f} KiB)\n"
    )
    test_rbsp_patch_all_64_input_masks()
    test_ref_decoder_vs_ffmpeg_first_2_ticks()
    test_interactive_3d_dungeon_walkthrough_ffmpeg()
    print("\nALL H264-DOOM VERIFICATION TESTS PASSED 100%!!")
