"""Real Raspberry Pi Zero W hardware verification tests (gated on VPU8_HW=1)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from vpu8.cpu import (
    build_vpu8_netlist,
    compile_vpu8_program,
    make_counter_program,
    make_fibonacci_program,
    make_mini_fib_program,
    run_subleq,
)
from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
    PRED_BI,
    PRED_L0,
    PredWeightTable,
    RefH264Decoder,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    Sub8x8Pred,
    build_stream,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    encode_pps_nal,
    encode_sps_nal,
    ref_mod_prev,
    weight_entry,
)
from vpu8.runtime.pi import PiH264Runner, pi_available
from vpu8.wireworld import build_wireworld_program, demo_circuit, wireworld_step_ref

pytestmark = pytest.mark.skipif(
    os.environ.get("VPU8_HW") != "1" or not pi_available(),
    reason="Hardware tests require VPU8_HW=1 and attached Raspberry Pi Zero",
)


def _fnv1a(arr: np.ndarray) -> int:
    h = 2166136261
    for b in arr.tobytes():
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def test_hw_ipcm_roundtrip() -> None:
    sps = SPSConfig(width=64, height=48, max_num_ref_frames=2)
    pps = PPSConfig()
    rng = np.random.default_rng(42)
    y = rng.choice(np.array([0, 64, 127, 192, 0, 0, 0], dtype=np.uint8), size=(48, 64))
    y[:16, :16] = 0
    y[16:32, 16:32] = 127
    init_stream = build_stream(sps, pps, [encode_idr_ipcm_frame(sps, y)])
    res = PiH264Runner().run(64, 48, init_stream)
    assert res.frames_out == 1
    assert res.y_plane is not None
    assert np.array_equal(res.y_plane, y)


def test_hw_b_gates_and_8x8_mv() -> None:
    sps = SPSConfig(width=64, height=32, max_num_ref_frames=2)
    pps = PPSConfig()
    y0 = np.zeros((32, 64), dtype=np.uint8)
    for col, (a, b) in enumerate([(0, 0), (0, 127), (127, 0), (127, 127)]):
        y0[0:8, col * 8 : (col + 1) * 8] = a
        y0[8:16, col * 8 : (col + 1) * 8] = b
    f0 = encode_idr_ipcm_frame(sps, y0, frame_num=0, poc_lsb=0)

    def run_hw_gate(w0: int, o0: int, w1: int, o1: int, mode: int = PRED_BI) -> list[int]:
        mbs = []
        for _my in range(2):
            for _mx in range(4):
                parts = []
                for py in range(2):
                    for _px in range(2):
                        parts.append(
                            Sub8x8Pred(
                                mode=mode,
                                ref_l0=0,
                                mv_l0=(0, (-py * 8) * 4),
                                ref_l1=0,
                                mv_l1=(0, ((1 - py) * 8) * 4),
                            )
                        )
                mbs.append(MacroblockSpec(kind="B_8x8", parts=tuple(parts)))  # type: ignore[arg-type]
        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            ref_pic_list_mod_l0=ref_mod_prev(1),
            ref_pic_list_mod_l1=ref_mod_prev(1),
            pred_weight_table=PredWeightTable(l0=[weight_entry(w0, o0)], l1=[weight_entry(w1, o1)]),
        )
        f1 = encode_frame_slices(sps, pps, [sl], frame_num=1, poc_lsb=1, nal_ref_idc=2)
        res = PiH264Runner().run(64, 32, build_stream(sps, pps, [f0]), loop_bytes=f1, loop_repeats=1)
        assert res.frames_out == 2 and res.y_plane is not None
        return [int(res.y_plane[0, c * 8]) for c in range(4)]

    assert run_hw_gate(-2, 127, -2, 127) == [127, 0, 0, 0]       # NOR
    assert run_hw_gate(2, -127, 2, -127) == [0, 0, 0, 127]       # AND
    assert run_hw_gate(2, 0, -2, 0) == [0, 0, 127, 0]            # ANDN
    assert run_hw_gate(-1, 127, 0, 0, mode=PRED_L0) == [127, 127, 0, 0]  # NOT
    assert run_hw_gate(1, 0, 0, 0, mode=PRED_L0) == [0, 0, 127, 127]     # COPY


def test_hw_100_pass_static_16_frame_loop() -> None:
    sps = SPSConfig(width=64, height=16, max_num_ref_frames=2)
    pps = PPSConfig()
    bits0 = [127, 0, 0, 127, 0, 127, 127, 0]
    y0 = np.zeros((16, 64), dtype=np.uint8)
    for c, v in enumerate(bits0):
        y0[0:8, c * 8 : (c + 1) * 8] = v
    f0 = encode_idr_ipcm_frame(sps, y0, frame_num=0, poc_lsb=0)

    loop_frames = []
    for k in range(16):
        fn = (k + 1) % 16
        mb0 = MacroblockSpec(
            kind="B_8x8",
            parts=(
                Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(56 * 4, 0)),
                Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(-8 * 4, 0)),
                Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)),
                Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)),
            ),
        )
        sl0 = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=[mb0],
            ref_pic_list_mod_l0=ref_mod_prev(1),
            ref_pic_list_mod_l1=ref_mod_prev(1),
            pred_weight_table=PredWeightTable(l0=[weight_entry(-2, 127)], l1=[weight_entry(0, 0)]),
        )
        others = [
            MacroblockSpec(
                kind="B_8x8",
                parts=(
                    Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(-8 * 4, 0)),
                    Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(-8 * 4, 0)),
                    Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)),
                    Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)),
                ),
            )
            for _ in range(3)
        ]
        sl1 = SliceSpec(
            first_mb=1,
            slice_type=SLICE_B,
            mbs=others,
            ref_pic_list_mod_l0=ref_mod_prev(1),
            ref_pic_list_mod_l1=ref_mod_prev(1),
            pred_weight_table=PredWeightTable(l0=[weight_entry(1, 0)], l1=[weight_entry(0, 0)]),
        )
        loop_frames.append(encode_frame_slices(sps, pps, [sl0, sl1], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    static_loop = b"".join(loop_frames)
    repeats = 100
    res = PiH264Runner(timeout=120.0).run(
        64, 16, build_stream(sps, pps, [f0]), loop_bytes=static_loop, loop_repeats=repeats,
        target_frame=repeats * 16,
    )
    assert res.frames_out == 1 + repeats * 16
    assert res.y_plane is not None
    state = list(bits0)
    for _ in range(repeats * 16):
        state = [127 - state[7], 127 - state[0], state[1], state[2], state[3], state[4], state[5], state[6]]
    assert [int(res.y_plane[0, c * 8]) for c in range(8)] == state


def test_hw_1080p_decode() -> None:
    sps = SPSConfig(width=1920, height=1080, max_num_ref_frames=2)
    pps = PPSConfig()
    y0 = np.zeros((1080, 1920), dtype=np.uint8)
    y0[:8, :8] = 127
    f0 = encode_idr_ipcm_frame(sps, y0, frame_num=0, poc_lsb=0)
    b1080 = [MacroblockSpec(kind="B_Bi_16x16", mv_l0=(0, 0), mv_l1=(0, 0)) for _ in range(120 * 68)]
    f1 = encode_frame_slices(
        sps,
        pps,
        [
            SliceSpec(
                first_mb=0,
                slice_type=SLICE_B,
                mbs=b1080,
                ref_pic_list_mod_l0=ref_mod_prev(1),
                ref_pic_list_mod_l1=ref_mod_prev(1),
                pred_weight_table=PredWeightTable(l0=[weight_entry(-2, 127)], l1=[weight_entry(-2, 127)]),
            )
        ],
        frame_num=1,
        poc_lsb=1,
        nal_ref_idc=2,
    )
    res = PiH264Runner().run(
        1920,
        1080,
        build_stream(sps, pps, [f0]),
        loop_bytes=f1,
        loop_repeats=1,
        sample_coords=[(4, 4), (12, 4)],
        dump_full=False,
    )
    assert res.frames_out == 2
    assert res.width == 1920 and res.height == 1080
    assert res.sampled_bits == [0, 1]


def test_hw_wireworld_30_ticks() -> None:
    grid_w, grid_h, cell = 32, 16, 4
    prog = build_wireworld_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
    grid0 = demo_circuit(grid_w, grid_h)
    init_stream = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
    ticks = 30
    res = PiH264Runner(timeout=120.0).run(
        grid_w * cell,
        grid_h * cell,
        init_stream,
        loop_bytes=prog.loop_bytes,
        loop_repeats=ticks,
        target_frame=ticks * prog.loop_frames,
    )
    assert res.frames_out == 1 + ticks * prog.loop_frames
    assert res.y_plane is not None
    cur = grid0.copy()
    for _ in range(ticks):
        cur = wireworld_step_ref(cur)
    expected_y = np.repeat(np.repeat(cur, cell, axis=0), cell, axis=1)
    assert np.array_equal(res.y_plane, expected_y)


def _sample_coords(nl, prog) -> list[tuple[int, int]]:
    num_state = sum(len(v) for v in nl.state_layout.values())
    return [(prog.state_coords[i][0] * 8 + 4, prog.state_coords[i][1] * 8 + 4) for i in range(num_state)]


def _reconstruct_vpu8_state(nl, bits: list[int]) -> tuple[list[int], dict[str, int]]:
    regs: dict[str, int] = {}
    for name, s_list in nl.state_layout.items():
        if name.startswith("TAPE_"):
            continue
        v = 0
        for b, s_idx in enumerate(s_list):
            v |= bits[s_idx] << b
        regs[name] = v
    t = regs["T"]
    n = nl.mem_size
    mem = [0] * n
    for w in range(n):
        v = 0
        for b, s_idx in enumerate(nl.state_layout[f"TAPE_{w}"]):
            v |= bits[s_idx] << b
        mem[(t + w) % n] = v
    return mem, regs


def test_hw_vpu8_counter() -> None:
    nl = build_vpu8_netlist(32)
    prog = compile_vpu8_program(nl, width=640, height=480)
    img, out_addr = make_counter_program(32, target=2)
    ticks = 32 * 8
    init_stream = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
    coords = _sample_coords(nl, prog)

    res = PiH264Runner(timeout=180.0).run(
        640,
        480,
        init_stream,
        loop_bytes=prog.loop_bytes,
        loop_repeats=ticks,
        sample_coords=coords,
        dump_full=False,
        target_frame=ticks * prog.loop_frames,
    )
    assert res.frames_out == 1 + ticks * prog.loop_frames
    assert res.sampled_bits is not None
    fps = res.frames_out / max(res.elapsed_us / 1e6, 1e-6)
    print(f"[hw vpu8_counter 640x480] frames={res.frames_out} elapsed={res.elapsed_us/1e6:.2f}s fps={fps:.1f}")
    mem, regs = _reconstruct_vpu8_state(nl, res.sampled_bits)
    assert mem[out_addr] == 2
    assert regs["PC"] == 9


def test_hw_vpu8_fibonacci() -> None:
    nl = build_vpu8_netlist(64)
    prog = compile_vpu8_program(nl, width=320, height=240)
    img, out_addr = make_mini_fib_program(64, count=4)
    ticks = 2420
    init_stream = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
    coords = _sample_coords(nl, prog)

    res = PiH264Runner(timeout=300.0).run(
        320,
        240,
        init_stream,
        loop_bytes=prog.loop_bytes,
        loop_repeats=ticks,
        sample_coords=coords,
        dump_full=False,
        target_frame=ticks * prog.loop_frames,
    )
    assert res.frames_out == 1 + ticks * prog.loop_frames
    assert res.sampled_bits is not None
    fps = res.frames_out / max(res.elapsed_us / 1e6, 1e-6)
    print(f"[hw vpu8_fibonacci 320x240] frames={res.frames_out} elapsed={res.elapsed_us/1e6:.2f}s fps={fps:.1f}")
    mem, regs = _reconstruct_vpu8_state(nl, res.sampled_bits)
    assert mem[out_addr : out_addr + 4] == [1, 1, 2, 3]
    assert regs["PC"] == 42


def test_hw_vpu8_1080p_ticks() -> None:
    nl = build_vpu8_netlist(128)
    prog = compile_vpu8_program(nl, width=1920, height=1080)
    img, _out_addr = make_fibonacci_program(128, count=10)
    ticks = 8
    init_stream = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
    coords = _sample_coords(nl, prog)

    res = PiH264Runner(timeout=120.0).run(
        1920,
        1080,
        init_stream,
        loop_bytes=prog.loop_bytes,
        loop_repeats=ticks,
        sample_coords=coords,
        dump_full=False,
        target_frame=ticks * prog.loop_frames,
    )
    assert res.frames_out == 1 + ticks * prog.loop_frames
    assert res.width == 1920 and res.height == 1080
    assert res.sampled_bits is not None
    fps = res.frames_out / max(res.elapsed_us / 1e6, 1e-6)
    print(f"[hw vpu8_1080p] frames={res.frames_out} elapsed={res.elapsed_us/1e6:.2f}s fps={fps:.1f}")
    mem, regs = _reconstruct_vpu8_state(nl, res.sampled_bits)
    assert regs["T"] == 8
    assert mem == img
