"""Offline verification of Wireworld H.264 GPU compiler against RefH264Decoder and PyAV."""
from __future__ import annotations

import io

import av
import numpy as np

from vpu8.h264 import RefH264Decoder
from vpu8.wireworld import (
    WW_COPPER,
    WW_EMPTY,
    WW_HEAD,
    WW_TAIL,
    add_clock_loop,
    add_diode,
    add_xor_gate,
    blank_grid,
    build_wireworld_program,
    demo_circuit,
    draw_wire_h,
    make_showcase_circuit,
    wireworld_step_ref,
)


def decode_pyav(stream: bytes) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(io.BytesIO(stream), format="h264") as container:
        for frame in container.decode(video=0):
            planes = frame.to_ndarray(format="yuv420p")
            frames.append(planes[: frame.height, : frame.width].copy())
    return frames


def test_wireworld_all_local_configs_and_demo_30_ticks() -> None:
    """Verify Wireworld H.264 loop matches pure Python reference bit-exact across 30 ticks."""
    grid_w, grid_h, cell = 32, 16, 4
    prog = build_wireworld_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
    assert prog.loop_frames % 16 == 0 and prog.loop_frames <= 48  # multiple of 16 static loop

    grid0 = demo_circuit(grid_w, grid_h)
    ticks = 30
    stream = prog.full_stream(grid0, ticks=ticks)

    ref_frames = RefH264Decoder().decode_stream(prog.full_stream(grid0, ticks=2))
    av_frames = decode_pyav(stream)
    assert len(ref_frames) == 1 + 2 * prog.loop_frames
    assert len(av_frames) == 1 + ticks * prog.loop_frames

    cur = grid0.copy()
    for t in range(ticks + 1):
        f_idx = t * prog.loop_frames
        expected_y = np.repeat(np.repeat(cur, cell, axis=0), cell, axis=1)
        if t <= 2:
            assert np.array_equal(ref_frames[f_idx], expected_y), f"RefDecoder mismatch at tick {t}"
        assert np.array_equal(av_frames[f_idx], expected_y), f"PyAV mismatch at tick {t}"
        cur = wireworld_step_ref(cur)

    # Confirm forward diode passed signal onto x >= 18, while reverse diode blocked signal at x >= 18
    assert np.any(cur[2, 18:-1] == WW_HEAD) or np.any(cur[2, 18:-1] == WW_TAIL)
    assert np.all(cur[7, 18:-1] == WW_COPPER)


def test_wireworld_exhaustive_neighbor_counts() -> None:
    """Test 0..8 neighbor head counts around a copper cell directly via PyAV."""
    prog = build_wireworld_program(grid_w=16, grid_h=16, cell_size=4)
    offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    for count in range(9):
        g = blank_grid(16, 16)
        g[4, 4] = WW_COPPER
        for dx, dy in offsets[:count]:
            g[4 + dy, 4 + dx] = WW_HEAD
        stream = prog.full_stream(g, ticks=1)
        av_frames = decode_pyav(stream)
        got = int(av_frames[-1][4 * 4, 4 * 4])
        expected = WW_HEAD if count in (1, 2) else WW_COPPER
        assert got == expected, f"count={count}: got {got} expected {expected}"


def test_wireworld_showcase_xor_and_diodes() -> None:
    """Verify leak-free Wireworld XOR gate (1^0=1, 0^1=1, 1^1=0) and 3-lane showcase circuit."""
    # Direct isolated truth-table check of add_xor_gate
    for mode in ("top", "bot", "both"):
        g = blank_grid(30, 16)
        draw_wire_h(g, 1, 5, 5)
        draw_wire_h(g, 1, 5, 11)
        add_xor_gate(g, 6, 8)
        draw_wire_h(g, 13, 27, 8)
        if mode in ("top", "both"):
            g[5, 2], g[5, 3] = WW_TAIL, WW_HEAD
        if mode in ("bot", "both"):
            g[11, 2], g[11, 3] = WW_TAIL, WW_HEAD
        out_fired = False
        leaked = False
        for _ in range(35):
            g = wireworld_step_ref(g)
            if np.any(g[8, 15:27] == WW_HEAD):
                out_fired = True
            if mode == "top" and np.any(g[11, 1:5] == WW_HEAD):
                leaked = True
            if mode == "bot" and np.any(g[5, 1:5] == WW_HEAD):
                leaked = True
        assert not leaked, f"XOR back-leak on mode={mode}"
        assert out_fired == (mode != "both"), f"XOR wrong output on mode={mode}"

    # Verify full 3-lane showcase circuit over 60 ticks in PyAV
    grid0 = make_showcase_circuit(64, 32)
    prog = build_wireworld_program(grid_w=64, grid_h=32, cell_size=4)
    ticks = 60
    av_frames = decode_pyav(prog.full_stream(grid0, ticks=ticks))
    assert len(av_frames) == 1 + ticks * prog.loop_frames

    cur = grid0.copy()
    in_a, in_b, out_xor, top_out, mid_out = [], [], [], [], []
    for t in range(ticks + 1):
        expected_y = np.repeat(np.repeat(cur, 4, axis=0), 4, axis=1)
        assert np.array_equal(av_frames[t * prog.loop_frames], expected_y), f"Showcase mismatch at tick {t}"
        if t > 0:
            if cur[19, 21] == WW_HEAD:
                in_a.append(t)
            if cur[25, 21] == WW_HEAD:
                in_b.append(t)
            if cur[22, 31] == WW_HEAD:
                out_xor.append(t)
            if cur[4, 31] == WW_HEAD:
                top_out.append(t)
            if cur[11, 31] == WW_HEAD:
                mid_out.append(t)
        cur = wireworld_step_ref(cur)

    assert len(top_out) >= 3
    assert mid_out == []
    # Simultaneous arrival at t=17 cancels (no output at 27); single pulses at 29, 35, 41 pass (39, 45, 51)
    assert 17 in in_a and 17 in in_b and 27 not in out_xor
    assert 29 in in_a and 29 not in in_b and 39 in out_xor
    assert 35 in in_b and 35 not in in_a and 45 in out_xor
    assert 41 in in_a and 41 not in in_b and 51 in out_xor
