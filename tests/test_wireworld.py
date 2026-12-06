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
    blank_grid,
    build_wireworld_program,
    demo_circuit,
    draw_wire_h,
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
