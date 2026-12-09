"""Offline verification of Conway's Game of Life H.264 engine against life_step_ref, RefH264Decoder, and PyAV/ffmpeg."""
from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np

from vpu8.h264 import RefH264Decoder
from vpu8.life import (
    LIFE_ALIVE,
    LIFE_DEAD,
    add_glider,
    add_lwss,
    add_pulsar,
    blank_grid,
    build_life_program,
    life_step_ref,
    make_hdmi_life_world,
)

try:
    import av  # type: ignore[import-not-found]
except ImportError:
    av = None


def _decode_y_every(stream: bytes, width: int, height: int, step: int) -> list[np.ndarray]:
    if av is not None:
        frames: list[np.ndarray] = []
        with av.open(io.BytesIO(stream), format="h264") as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx % step == 0:
                    planes = frame.to_ndarray(format="yuv420p")
                    frames.append(planes[: frame.height, : frame.width].copy())
        return frames

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vf",
            f"select=not(mod(n\\,{step}))",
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
    frame_bytes = width * height * 3 // 2
    assert len(proc.stdout) % frame_bytes == 0
    count = len(proc.stdout) // frame_bytes
    return [
        np.frombuffer(proc.stdout[i * frame_bytes : i * frame_bytes + width * height], dtype=np.uint8)
        .reshape(height, width)
        .copy()
        for i in range(count)
    ]


def test_life_exhaustive_all_18_transitions() -> None:
    """Verify every (alive in {0, 1}) x (neighbors in 0..8) transition in RefH264Decoder and PyAV/ffmpeg."""
    prog = build_life_program(grid_w=16, grid_h=16, cell_size=4)
    assert prog.loop_frames == 16
    assert prog.sps.max_num_ref_frames == 4
    assert prog.sps.level_idc == 41

    offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    for alive in (0, 1):
        for count in range(9):
            g = blank_grid(16, 16)
            g[4, 4] = LIFE_ALIVE if alive else LIFE_DEAD
            for dx, dy in offsets[:count]:
                g[4 + dy, 4 + dx] = LIFE_ALIVE

            stream = prog.full_stream(g, ticks=1)
            ref_y = RefH264Decoder().decode_stream(stream)[-1]
            dec_y = _decode_y_every(stream, 64, 64, prog.loop_frames)[-1]
            assert np.array_equal(ref_y, dec_y), f"RefDecoder vs decoder mismatch for alive={alive}, count={count}"

            got = int(dec_y[4 * 4, 4 * 4])
            expected = LIFE_ALIVE if ((count == 3) or (alive == 1 and count == 2)) else LIFE_DEAD
            assert got == expected, f"alive={alive}, count={count}: got {got}, expected {expected}"


def test_life_patterns_glider_lwss_pulsar() -> None:
    """Verify canonical Game of Life periods and displacements for glider, LWSS, and pulsar."""
    # Glider shifts (+1, +1) every 4 generations
    g = blank_grid(16, 16)
    add_glider(g, 2, 2)
    cur = g.copy()
    for _ in range(4):
        cur = life_step_ref(cur)
    exp = blank_grid(16, 16)
    add_glider(exp, 3, 3)
    assert np.array_equal(cur, exp)

    # LWSS shifts (+2, 0) every 4 generations
    g = blank_grid(20, 16)
    add_lwss(g, 2, 5)
    cur = g.copy()
    for _ in range(4):
        cur = life_step_ref(cur)
    exp = blank_grid(20, 16)
    add_lwss(exp, 4, 5)
    assert np.array_equal(cur, exp)

    # Pulsar returns identically after 3 generations
    g = blank_grid(20, 20)
    add_pulsar(g, 3, 3)
    cur = g.copy()
    for _ in range(3):
        cur = life_step_ref(cur)
    assert np.array_equal(cur, g)


def test_life_hdmi_world_64_generations() -> None:
    """Verify make_hdmi_life_world(80, 48) bit-exact over 64 generations in H.264 decoder + RefH264Decoder."""
    grid0 = make_hdmi_life_world(80, 48)
    prog = build_life_program(grid_w=80, grid_h=48, cell_size=4)
    ticks = 64

    ref_frames = RefH264Decoder().decode_stream(prog.full_stream(grid0, ticks=2))
    dec_frames = _decode_y_every(prog.full_stream(grid0, ticks=ticks), 320, 192, prog.loop_frames)
    assert len(dec_frames) == ticks + 1

    cur = grid0.copy()
    for t in range(ticks + 1):
        expected_y = np.repeat(np.repeat(cur, 4, axis=0), 4, axis=1)
        assert np.array_equal(dec_frames[t], expected_y), f"Decoder mismatch at generation {t}"
        if t <= 2:
            assert np.array_equal(ref_frames[t * prog.loop_frames], expected_y), f"RefDecoder mismatch at gen {t}"
        # Active cells stay strictly inside 1-cell dead border
        assert not np.any(cur[0, :] == LIFE_ALIVE)
        assert not np.any(cur[-1, :] == LIFE_ALIVE)
        assert not np.any(cur[:, 0] == LIFE_ALIVE)
        assert not np.any(cur[:, -1] == LIFE_ALIVE)
        if t in (30, 60):
            # Gosper Glider Gun (period 30) and Pulsar (period 3) return to exact initial state
            assert np.array_equal(cur[2:11, 2:38], grid0[2:11, 2:38])
            assert np.array_equal(cur[4:17, 62:75], grid0[4:17, 62:75])
        if t == 60:
            # 2 emitted gliders (10 cells) travelling down-right below gun (y >= 11, x < 55)
            assert int(np.sum(cur[11:, :55] == LIFE_ALIVE)) == 10
        cur = life_step_ref(cur)
