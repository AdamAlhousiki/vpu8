"""End-to-end verification of the Verilog / Yosys -> NOR/NOT -> H.264 Silicon Compiler.

Verifies counter_7seg.v, simon_cipher.v, pong.v (live I_PCM input injection),
RBSP C-patch bit-exactness, and Yosys JSON import against RefH264Decoder AND ffmpeg.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np

# Allow running directly via `/usr/bin/python3 tests/test_verilog.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from vpu8.verilog import (
    compile_verilog_to_h264,
    compile_yosys_json,
    make_7seg_visual_layout,
    parse_verilog_to_netlist,
)
from vpu8.verilog.compiler import _build_b8x8_mb, _schedule_circuit

FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"
EXAMPLES_DIR = REPO_ROOT / "examples" / "verilog"

SEG7_LUT = {
    0: 0b0111111,
    1: 0b0000110,
    2: 0b1011011,
    3: 0b1001111,
    4: 0b1100110,
    5: 0b1101101,
    6: 0b1111101,
    7: 0b0000111,
    8: 0b1111111,
    9: 0b1101111,
}


def decode_ffmpeg_y(stream: bytes, width: int, height: int) -> list[np.ndarray]:
    """Decode raw Annex-B H.264 bytes via ffmpeg (native yuv420p, no swscale) and return Y planes."""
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
    out: list[np.ndarray] = []
    for i in range(n_frames):
        off = i * frame_bytes
        y = np.frombuffer(raw, dtype=np.uint8, count=y_bytes, offset=off).reshape(height, width)
        out.append(y.copy())
    return out


def test_rbsp_patch_matches_full_encoder() -> None:
    """Verify fast RBSP prefix+tail I_PCM patching is bit-for-bit identical to encode_frame_slices."""
    src = (EXAMPLES_DIR / "pong.v").read_text(encoding="utf-8")
    nl = parse_verilog_to_netlist(src)
    prog = compile_verilog_to_h264(nl, width=320, height=240)
    assert prog.num_in_mbs == 2

    # Schedule directly so we can build a full Frame 1 via encode_frame_slices for comparison
    _, _, _, frame_cells, _, num_in_mbs, first_ipcm_mb, _, _ = _schedule_circuit(nl, 320, 240)
    mb_w, mb_h = prog.sps.mb_width, prog.sps.mb_height
    pwt1 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(-2, 127)],
        l1=[weight_entry(-2, 127)],
    )
    mods1 = ref_mod_offsets([1])

    tpl = prog.export_c_patch_template()
    assert tpl["inter_ipcm_header"] == b"\x83\x10"
    assert tpl["rbsp_trailer"] == b"\x80"
    assert tpl["nal_header"] == 0x41

    test_vectors = [
        {"p1_up": 0, "p1_dn": 0, "p2_up": 0, "p2_dn": 0, "ai_en": 0, "rst": 0},
        {"p1_up": 1, "p1_dn": 1, "p2_up": 1, "p2_dn": 1, "ai_en": 1, "rst": 1},
        {"p1_up": 1, "p1_dn": 0, "p2_up": 0, "p2_dn": 1, "ai_en": 1, "rst": 0},
        {"p1_up": 0, "p1_dn": 1, "p2_up": 1, "p2_dn": 0, "ai_en": 0, "rst": 1},
    ]

    for inp in test_vectors:
        pin_bits = nl.pack_inputs(inp)

        # 1. Full H.264 macroblock encoder reference
        mbs: list[MacroblockSpec] = []
        for mb_idx in range(first_ipcm_mb):
            mbs.append(_build_b8x8_mb(mb_idx % mb_w, mb_idx // mb_w, frame_cells[1]))
        for mb_i in range(num_in_mbs):
            luma = np.zeros((16, 16), dtype=np.uint8)
            base_p = mb_i * 4
            for q, (qx, qy) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8))):
                if base_p + q < len(pin_bits) and pin_bits[base_p + q]:
                    luma[qy : qy + 8, qx : qx + 8] = 127
            cb = np.full((8, 8), 128, dtype=np.uint8)
            cr = np.full((8, 8), 128, dtype=np.uint8)
            mbs.append(MacroblockSpec(kind="I_PCM", luma=luma, cb=cb, cr=cr))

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

        # 2. Fast patched Frame 1 from VerilogH264Program
        patched_nal = prog.encode_frame1_for_inputs(inp)
        assert patched_nal == ref_nal, f"RBSP patch mismatch for inputs {inp}"

        # 3. C template reconstruction check
        rbsp = bytearray(tpl["frame1_rbsp_prefix"])
        for mb_i in range(tpl["num_in_mbs"]):
            if mb_i > 0:
                rbsp.extend(tpl["inter_ipcm_header"])
            base_p = mb_i * 4
            vals = [0x7F if (base_p + q < len(pin_bits) and pin_bits[base_p + q]) else 0x00 for q in range(4)]
            rbsp.extend((bytes([vals[0]]) * 8 + bytes([vals[1]]) * 8) * 8)
            rbsp.extend((bytes([vals[2]]) * 8 + bytes([vals[3]]) * 8) * 8)
            rbsp.extend(bytes([128]) * 128)
        rbsp.extend(tpl["rbsp_trailer"])
        c_nal = pack_nal_unit(nal_ref_idc=2, nal_unit_type=1, rbsp=bytes(rbsp))
        assert c_nal == ref_nal


def test_counter_7seg_ref_and_ffmpeg() -> None:
    """Verify counter_7seg.v for 12 ticks (0..9, 0, 1, 2) in RefH264Decoder AND ffmpeg."""
    src = (EXAMPLES_DIR / "counter_7seg.v").read_text(encoding="utf-8")
    vis = make_7seg_visual_layout(320, 240, "seg")
    prog = compile_verilog_to_h264(src, width=320, height=240, visual_output_cells=vis)

    ticks = 12
    stream = prog.full_stream(ticks=ticks)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = decode_ffmpeg_y(stream, prog.width, prog.height)

    expected_frames = 1 + ticks * prog.loop_frames
    assert len(ref_frames) == expected_frames
    assert len(ff_frames) == expected_frames

    # Check Frame 0 initial state (count = 0, seg = SEG7[0])
    assert np.array_equal(ref_frames[0], ff_frames[0])
    out0 = prog.read_outputs_from_y(ff_frames[0])
    assert out0 == {"count": 0, "seg": SEG7_LUT[0]}

    # Check all 12 ticks against Python gate sim, RefH264Decoder, and ffmpeg
    st = list(prog.netlist.init_bits)
    for t in range(1, ticks + 1):
        st, sim_out = prog.netlist.eval_tick(st, [])
        exp_count = t % 10
        exp_seg = SEG7_LUT[exp_count]
        assert sim_out == {"count": exp_count, "seg": exp_seg}

        f_idx = t * prog.loop_frames
        assert np.array_equal(ref_frames[f_idx], ff_frames[f_idx]), f"Ref vs ffmpeg pixel mismatch at tick {t}"
        ff_out = prog.read_outputs_from_y(ff_frames[f_idx])
        assert ff_out == {"count": exp_count, "seg": exp_seg}, f"Tick {t}: got {ff_out}"

        # Verify every visual 7-segment display cell renders the exact segment bit!
        y = ff_frames[f_idx]
        for seg_bit, cells in enumerate(vis["seg"]):
            want_px = 127 if ((exp_seg >> seg_bit) & 1) else 0
            for gx, gy in cells:
                assert int(y[gy * 8 + 4, gx * 8 + 4]) == want_px


def _simon_ref_step(left: int, right: int, rkey: int, rnd: int) -> tuple[int, int, int, int]:
    rol1 = ((left << 1) | (left >> 7)) & 0xFF
    rol2 = ((left << 2) | (left >> 6)) & 0xFF
    rol3 = ((left << 3) | (left >> 5)) & 0xFF
    f_out = (rol1 & rol2) ^ rol3
    k_ror3 = ((rkey >> 3) | (rkey << 5)) & 0xFF
    k_ror1 = ((k_ror3 >> 1) | (k_ror3 << 7)) & 0xFF
    k_next = (rkey ^ k_ror3 ^ k_ror1 ^ (rnd & 0xF) ^ 0x5A) & 0xFF
    return (right ^ f_out ^ rkey) & 0xFF, left & 0xFF, k_next, (rnd + 1) & 0xF


def test_simon_cipher_ref_and_ffmpeg() -> None:
    """Verify simon_cipher.v for 16 rounds in RefH264Decoder AND ffmpeg."""
    src = (EXAMPLES_DIR / "simon_cipher.v").read_text(encoding="utf-8")
    prog = compile_verilog_to_h264(src, width=320, height=240)
    assert prog.loop_frames == 16

    ticks = 16
    stream = prog.full_stream(ticks=ticks)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = decode_ffmpeg_y(stream, prog.width, prog.height)
    assert len(ref_frames) == len(ff_frames) == 1 + ticks * prog.loop_frames

    left, right, rkey, rnd = 0xA5, 0x3C, 0x6B, 0
    assert prog.read_outputs_from_y(ff_frames[0]) == {
        "left": left,
        "right": right,
        "round_key": rkey,
        "round": rnd,
    }

    st = list(prog.netlist.init_bits)
    for t in range(1, ticks + 1):
        left, right, rkey, rnd = _simon_ref_step(left, right, rkey, rnd)
        exp = {"left": left, "right": right, "round_key": rkey, "round": rnd}
        st, sim_out = prog.netlist.eval_tick(st, [])
        assert sim_out == exp

        f_idx = t * prog.loop_frames
        assert np.array_equal(ref_frames[f_idx], ff_frames[f_idx])
        assert prog.read_outputs_from_y(ff_frames[f_idx]) == exp


def _pong_ref_step(state: dict[str, int], inp: dict[str, int]) -> dict[str, int]:
    bx = state["bx"]
    by = state["by"]
    vx = state["vx"]
    vy = state["vy"]
    p1_y = state["p1_y"]
    p2_y = state["p2_y"]
    s1 = state["s1"]
    s2 = state["s2"]

    p1_up = inp.get("p1_up", 0)
    p1_dn = inp.get("p1_dn", 0)
    p2_up = inp.get("p2_up", 0)
    p2_dn = inp.get("p2_dn", 0)
    ai_en = inp.get("ai_en", 0)
    rst = inp.get("rst", 0)

    if rst:
        bx, by, vx, vy, p1_y, p2_y, s1, s2 = 16, 7, 0, 0, 6, 6, 0, 0
    else:
        p1_hit = (by >= p1_y) and (by <= p1_y + 3)
        p2_hit = (by >= p2_y) and (by <= p2_y + 3)
        p2_want_up = (by < p2_y + 1) if ai_en else bool(p2_up)
        p2_want_dn = (by > p2_y + 2) if ai_en else bool(p2_dn)

        if p1_up and not p1_dn and p1_y > 0:
            p1_y -= 1
        elif p1_dn and not p1_up and p1_y < 12:
            p1_y += 1

        if p2_want_up and not p2_want_dn and p2_y > 0:
            p2_y -= 1
        elif p2_want_dn and not p2_want_up and p2_y < 12:
            p2_y += 1

        if bx == 0:
            s2 = 0 if s2 == 9 else s2 + 1
            bx, by, vx = 16, 7, 0
        elif bx == 31:
            s1 = 0 if s1 == 9 else s1 + 1
            bx, by, vx = 15, 7, 1
        else:
            if by == 0 and vy == 1:
                vy, by = 0, 1
            elif by == 15 and vy == 0:
                vy, by = 1, 14
            else:
                by = (by - 1) if vy else (by + 1)

            if bx == 1 and vx == 1 and p1_hit:
                vx, bx = 0, 2
            elif bx == 30 and vx == 0 and p2_hit:
                vx, bx = 1, 29
            else:
                bx = (bx - 1) if vx else (bx + 1)

    return {
        "bx": bx,
        "by": by,
        "vx": vx,
        "vy": vy,
        "p1_y": p1_y,
        "p2_y": p2_y,
        "s1": s1,
        "s2": s2,
        "seg1": SEG7_LUT[s1],
        "seg2": SEG7_LUT[s2],
    }


def test_pong_interactive_ref_and_ffmpeg() -> None:
    """Interactive Pong test with live I_PCM input patching in RefH264Decoder AND ffmpeg."""
    src = (EXAMPLES_DIR / "pong.v").read_text(encoding="utf-8")
    prog = compile_verilog_to_h264(src, width=320, height=240)
    assert prog.width == 320 and prog.height == 240
    assert prog.loop_frames <= 48

    # Construct an interactive script exercising:
    # 1) Manual P1 movement (up x3, down x2)
    # 2) Bottom wall bounce (by 15 -> 14, vy 0 -> 1)
    # 3) AI tracking & right-paddle bounce (bx 30 -> 29, vx 0 -> 1)
    # 4) Top wall bounce & P1 left-paddle bounce (bx 1 -> 2, vx 1 -> 0)
    # 5) Manual P2 moving out of the way -> P1 scores (s1: 0 -> 1, seg1: 0x3F -> 0x06)
    # 6) Live rst=1 -> full reset back to initial state
    inputs: list[dict[str, int]] = []
    # Ticks 1..3: P1 moves up 6->3, AI off
    for _ in range(3):
        inputs.append({"p1_up": 1, "ai_en": 0})
    # Ticks 4..5: P1 moves down 3->5, AI off
    for _ in range(2):
        inputs.append({"p1_dn": 1, "ai_en": 0})
    # Ticks 6..16: AI enabled -> P2 tracks ball and bounces it left at tick 15!
    for _ in range(11):
        inputs.append({"ai_en": 1})
    # Ticks 17..45: ball flies left to P1 (hits top wall around tick 23, reaches bx=1 at tick 44 with by~10)
    # Steer P1 down so it intercepts & bounces at bx=1!
    for t_off in range(29):
        if t_off < 4:
            inputs.append({"p1_dn": 1, "ai_en": 0})  # p1_y: 5 -> 9 (covers 9..12)
        else:
            inputs.append({"ai_en": 0})
    # Ticks 46..78: ball flies right again after P1 bounce! Move P2 all the way up so P2 misses -> P1 scores!
    for _ in range(33):
        inputs.append({"p2_up": 1, "ai_en": 0})
    # Tick 79: Live rst=1 resets entire console!
    inputs.append({"rst": 1})

    ticks = len(inputs)
    stream = prog.full_stream(ticks=ticks, inputs_per_tick=inputs)
    ff_frames = decode_ffmpeg_y(stream, prog.width, prog.height)
    assert len(ff_frames) == 1 + ticks * prog.loop_frames

    # Also verify first 16 ticks (P1 up/dn, wall bounce, AI tracking, P2 bounce) + live rst=1 in RefH264Decoder
    ref_prefix_ticks = 16
    ref_stream = prog.full_stream(ticks=ref_prefix_ticks, inputs_per_tick=inputs[:ref_prefix_ticks])
    ref_frames = RefH264Decoder().decode_stream(ref_stream)
    assert len(ref_frames) == 1 + ref_prefix_ticks * prog.loop_frames
    for t in range(ref_prefix_ticks + 1):
        f_idx = t * prog.loop_frames
        assert np.array_equal(ref_frames[f_idx], ff_frames[f_idx]), f"Ref vs ffmpeg mismatch at tick {t}"

    # Verify live rst=1 reset tick in RefH264Decoder as well
    ref_rst_stream = prog.full_stream(ticks=3, inputs_per_tick=[{"p1_up": 1}, {"p1_up": 1}, {"rst": 1}])
    ref_rst_frames = RefH264Decoder().decode_stream(ref_rst_stream)
    assert prog.read_outputs_from_y(ref_rst_frames[2 * prog.loop_frames])["p1_y"] == 4
    assert prog.read_outputs_from_y(ref_rst_frames[3 * prog.loop_frames])["p1_y"] == 6
    assert prog.read_outputs_from_y(ref_rst_frames[3 * prog.loop_frames])["bx"] == 16

    ref_state = {
        "bx": 16,
        "by": 7,
        "vx": 0,
        "vy": 0,
        "p1_y": 6,
        "p2_y": 6,
        "s1": 0,
        "s2": 0,
        "seg1": SEG7_LUT[0],
        "seg2": SEG7_LUT[0],
    }
    assert prog.read_outputs_from_y(ff_frames[0]) == ref_state

    # Track observed gameplay milestones
    saw_p1_move_up = False
    saw_p1_move_dn = False
    saw_wall_bounce = False
    saw_ai_move = False
    saw_p2_bounce = False
    saw_p1_bounce = False
    saw_score = False

    st = list(prog.netlist.init_bits)
    for t, inp in enumerate(inputs, start=1):
        prev = dict(ref_state)
        ref_state = _pong_ref_step(ref_state, inp)
        st, sim_out = prog.netlist.eval_tick(st, inp)
        assert sim_out == ref_state, f"Netlist sim mismatch at tick {t}: {sim_out} != {ref_state}"

        f_idx = t * prog.loop_frames
        ff_out = prog.read_outputs_from_y(ff_frames[f_idx])
        assert ff_out == ref_state, f"H.264 ffmpeg mismatch at tick {t}: {ff_out} != {ref_state}"

        if inp.get("p1_up") and ff_out["p1_y"] < prev["p1_y"]:
            saw_p1_move_up = True
        if inp.get("p1_dn") and ff_out["p1_y"] > prev["p1_y"]:
            saw_p1_move_dn = True
        if inp.get("ai_en") and ff_out["p2_y"] != prev["p2_y"]:
            saw_ai_move = True
        if not inp.get("rst") and prev["bx"] not in (0, 31) and ff_out["vy"] != prev["vy"]:
            saw_wall_bounce = True
        if prev["bx"] == 30 and prev["vx"] == 0 and ff_out["vx"] == 1 and ff_out["bx"] == 29:
            saw_p2_bounce = True
        if prev["bx"] == 1 and prev["vx"] == 1 and ff_out["vx"] == 0 and ff_out["bx"] == 2:
            saw_p1_bounce = True
        if ff_out["s1"] == 1 and prev["s1"] == 0:
            saw_score = True

    assert saw_p1_move_up, "Did not observe P1 paddle moving up"
    assert saw_p1_move_dn, "Did not observe P1 paddle moving down"
    assert saw_wall_bounce, "Did not observe wall bounce"
    assert saw_ai_move, "Did not observe AI paddle tracking"
    assert saw_p2_bounce, "Did not observe P2 paddle bounce"
    assert saw_p1_bounce, "Did not observe P1 paddle bounce"
    assert saw_score, "Did not observe P1 scoring"

    # Final tick was rst=1 -> verify full reset
    final_out = prog.read_outputs_from_y(ff_frames[-1])
    assert final_out == {
        "bx": 16,
        "by": 7,
        "vx": 0,
        "vy": 0,
        "p1_y": 6,
        "p2_y": 6,
        "s1": 0,
        "s2": 0,
        "seg1": SEG7_LUT[0],
        "seg2": SEG7_LUT[0],
    }


def test_yosys_json_counter_ref_and_ffmpeg() -> None:
    """Import a realistic Yosys write_json 4-bit counter with sync reset and verify in Ref + ffmpeg."""
    # 4-bit synchronous counter with active-high sync reset (rst) and combinational parity output:
    # Wires: 2=clk, 3=rst, 4..7=q[0..3], 8=d0(~q0), 9=d1(q1^q0), 10=c1(q1&q0),
    #        11=d2(q2^c1), 12=c2(q2&c1), 13=d3(q3^c2),
    #        14=p01(q0^q1), 15=p23(q2^q3), 16=even_parity(~(p01^p23) via $_XNOR_)
    yosys_doc = {
        "creator": "Yosys 0.40 (test fixture)",
        "modules": {
            "counter4_yosys": {
                "attributes": {"top": "00000000000000000000000000000001"},
                "ports": {
                    "clk": {"direction": "input", "bits": [2]},
                    "rst": {"direction": "input", "bits": [3]},
                    "q": {"direction": "output", "bits": [4, 5, 6, 7]},
                    "even_parity": {"direction": "output", "bits": [16]},
                },
                "cells": {
                    "$not0": {"type": "$_NOT_", "connections": {"A": [4], "Y": [8]}},
                    "$xor1": {"type": "$_XOR_", "connections": {"A": [5], "B": [4], "Y": [9]}},
                    "$and1": {"type": "$_AND_", "connections": {"A": [5], "B": [4], "Y": [10]}},
                    "$xor2": {"type": "$_XOR_", "connections": {"A": [6], "B": [10], "Y": [11]}},
                    "$and2": {"type": "$_AND_", "connections": {"A": [6], "B": [10], "Y": [12]}},
                    "$xor3": {"type": "$_XOR_", "connections": {"A": [7], "B": [12], "Y": [13]}},
                    "$p01": {"type": "$_XOR_", "connections": {"A": [4], "B": [5], "Y": [14]}},
                    "$p23": {"type": "$_XOR_", "connections": {"A": [6], "B": [7], "Y": [15]}},
                    "$peven": {"type": "$_XNOR_", "connections": {"A": [14], "B": [15], "Y": [16]}},
                    "$dff0": {"type": "$_SDFF_PP0_", "connections": {"C": [2], "R": [3], "D": [8], "Q": [4]}},
                    "$dff1": {"type": "$_SDFF_PP0_", "connections": {"C": [2], "R": [3], "D": [9], "Q": [5]}},
                    "$dff2": {"type": "$_SDFF_PP0_", "connections": {"C": [2], "R": [3], "D": [11], "Q": [6]}},
                    "$dff3": {"type": "$_SDFF_PP0_", "connections": {"C": [2], "R": [3], "D": [13], "Q": [7]}},
                },
                "netnames": {
                    "q": {"bits": [4, 5, 6, 7], "attributes": {"init": "0000"}},
                },
            }
        },
    }

    nl = compile_yosys_json(yosys_doc)
    prog = compile_verilog_to_h264(nl, width=320, height=240)
    assert prog.loop_frames <= 32

    # Run 12 ticks, asserting rst=1 on tick 7 to verify synchronous reset via I_PCM!
    inputs = [{"rst": 1 if t == 7 else 0} for t in range(1, 13)]
    stream = prog.full_stream(ticks=12, inputs_per_tick=inputs)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = decode_ffmpeg_y(stream, prog.width, prog.height)

    assert prog.read_outputs_from_y(ff_frames[0]) == {"q": 0, "even_parity": 1}

    q = 0
    st = list(nl.init_bits)
    for t, inp in enumerate(inputs, start=1):
        q = 0 if inp["rst"] else ((q + 1) & 0xF)
        even_p = 1 - (bin(q).count("1") & 1)
        st, sim_out = nl.eval_tick(st, inp)
        assert sim_out == {"q": q, "even_parity": even_p}

        f_idx = t * prog.loop_frames
        assert np.array_equal(ref_frames[f_idx], ff_frames[f_idx])
        assert prog.read_outputs_from_y(ff_frames[f_idx]) == {"q": q, "even_parity": even_p}


def test_verilog_parser_misc_features() -> None:
    """Test non-ANSI ports, localparam, initial block, bit-indexed reg<=, replication, shifts, unary ops."""
    src = """
    /* Multi-line
       block comment */
    module misc_test (clk, en, d, q, flag);
        localparam W = 4;
        input clk;
        input en;
        input [W-1:0] d;
        output reg [W-1:0] q;
        output flag;

        initial begin
            q = 4'b0101;
        end

        wire [W-1:0] mask = {4{en}};
        assign flag = (q == 4'hF) || !(|q);

        always @(posedge clk) begin
            if (en) begin
                q <= (q << 1) ^ (d & mask);
                q[0] <= ~d[3];
            end
        end
    endmodule
    """
    nl = parse_verilog_to_netlist(src)
    prog = compile_verilog_to_h264(nl, width=320, height=240)
    inputs = [
        {"en": 1, "d": 0b1010},
        {"en": 0, "d": 0b1111},
        {"en": 1, "d": 0b0110},
    ]
    stream = prog.full_stream(ticks=3, inputs_per_tick=inputs)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = decode_ffmpeg_y(stream, prog.width, prog.height)

    q = 0b0101
    for t, inp in enumerate(inputs, start=1):
        if inp["en"]:
            q = ((q << 1) & 0xF) ^ (inp["d"] & 0xF)
            q = (q & ~1) | (1 - ((inp["d"] >> 3) & 1))
        flag = int(q == 0xF or q == 0)
        f_idx = t * prog.loop_frames
        assert np.array_equal(ref_frames[f_idx], ff_frames[f_idx])
        assert prog.read_outputs_from_y(ff_frames[f_idx]) == {"q": q, "flag": flag}


if __name__ == "__main__":
    tests = [
        test_rbsp_patch_matches_full_encoder,
        test_counter_7seg_ref_and_ffmpeg,
        test_simon_cipher_ref_and_ffmpeg,
        test_pong_interactive_ref_and_ffmpeg,
        test_yosys_json_counter_ref_and_ffmpeg,
        test_verilog_parser_misc_features,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} Verilog-to-H.264 tests PASSED!")
