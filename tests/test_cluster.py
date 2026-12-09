"""Offline verification of Multi-Core Parallel VPU-8 SIMD Cluster H.264 bitstream."""
from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np

from vpu8.cpu import (
    compile_vpu8_cluster,
    make_counter_program,
    make_decrypt_program,
    make_mini_fib_program,
)
from vpu8.h264 import RefH264Decoder

try:
    import av  # type: ignore[import-not-found]
except ImportError:
    av = None


def _decode_y_at(stream: bytes, width: int, height: int, frame_idx: int) -> np.ndarray:
    if av is not None:
        with av.open(io.BytesIO(stream), format="h264") as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx == frame_idx:
                    planes = frame.to_ndarray(format="yuv420p")
                    return planes[: frame.height, : frame.width].copy()
        raise AssertionError(f"Frame index {frame_idx} not found in stream")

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
            f"select=eq(n\\,{frame_idx})",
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
    assert len(proc.stdout) == frame_bytes, f"Expected {frame_bytes} bytes, got {len(proc.stdout)}"
    return np.frombuffer(proc.stdout[: width * height], dtype=np.uint8).reshape(height, width).copy()


def _sim_core_gate(nl, img: list[int], ticks: int) -> tuple[list[int], dict[str, int]]:
    bits = [0] * sum(len(v) for v in nl.state_layout.values())
    for w, val in enumerate(img):
        for b, s_idx in enumerate(nl.state_layout[f"TAPE_{w}"]):
            bits[s_idx] = (val >> b) & 1
    bits[nl.state_layout["S"][0]] = 1
    for _ in range(ticks):
        bits = nl.eval_tick(bits)
    regs: dict[str, int] = {}
    for name, s_list in nl.state_layout.items():
        if name.startswith("TAPE_"):
            continue
        regs[name] = sum(bits[s_idx] << b for b, s_idx in enumerate(s_list))
    t = regs["T"]
    n = nl.mem_size
    mem = [0] * n
    for w in range(n):
        mem[(t + w) % n] = sum(bits[s_idx] << b for b, s_idx in enumerate(nl.state_layout[f"TAPE_{w}"]))
    return mem, regs


def test_cluster_geometry_and_ref_decoder_bit_exact() -> None:
    """Verify 2x2 VPU-8 cluster geometry, non-overlapping coords, and bit-exact RefH264Decoder match."""
    cluster = compile_vpu8_cluster(mem_size=64, cols=2, rows=2, core_width=320, core_height=240)
    assert (cluster.width, cluster.height) == (640, 480)
    assert cluster.num_cores == 4
    assert cluster.loop_frames == 48
    assert cluster.sps.max_num_ref_frames == 2
    assert cluster.sps.level_idc == 41

    # All 4 cores occupy disjoint 8x8 cell coordinates
    seen: set[tuple[int, int]] = set()
    for core_idx in range(4):
        coords = cluster.core_state_coords(core_idx)
        for xy in coords.values():
            assert xy not in seen
            seen.add(xy)

    img_c0, _, _ = make_decrypt_program(64, "CORE0:H264")
    img_c1, _ = make_mini_fib_program(64, count=4)
    img_c2, _, _ = make_decrypt_program(64, "CORE2:SIMD")
    img_c3, _ = make_counter_program(64, target=7)
    progs = [img_c0, img_c1, img_c2, img_c3]

    stream_2 = cluster.full_stream(progs, ticks=2)
    ref_frames = RefH264Decoder().decode_stream(stream_2)
    dec_last = _decode_y_at(stream_2, 640, 480, 2 * cluster.loop_frames)
    assert len(ref_frames) == 1 + 2 * cluster.loop_frames
    assert np.array_equal(ref_frames[-1], dec_last)

    for c in range(4):
        mem_c, regs_c = cluster.read_core_state_from_y(dec_last, c)
        assert regs_c["T"] == 2
        assert mem_c == progs[c]


def test_cluster_4_cores_parallel_execution() -> None:
    """Run 4 different SUBLEQ programs simultaneously across 2x2 cores for 1600 ticks and verify all 4."""
    cluster = compile_vpu8_cluster(mem_size=64, cols=2, rows=2, core_width=320, core_height=240)
    img_c0, buf_c0, len_c0 = make_decrypt_program(64, "CORE0:H264")
    img_c1, buf_c1 = make_mini_fib_program(64, count=4)
    img_c2, buf_c2, len_c2 = make_decrypt_program(64, "CORE2:SIMD")
    img_c3, out_c3 = make_counter_program(64, target=7)
    progs = [img_c0, img_c1, img_c2, img_c3]

    ticks = 1750
    last_y = _decode_y_at(cluster.full_stream(progs, ticks=ticks), 640, 480, ticks * cluster.loop_frames)

    for c in range(4):
        mem_got, regs_got = cluster.read_core_state_from_y(last_y, c)
        mem_exp, regs_exp = _sim_core_gate(cluster.netlist, progs[c], ticks)
        assert mem_got == mem_exp, f"Core {c} memory diverged from gate simulation"
        assert regs_got == regs_exp, f"Core {c} registers diverged from gate simulation"

    mem0, _ = cluster.read_core_state_from_y(last_y, 0)
    mem1, _ = cluster.read_core_state_from_y(last_y, 1)
    mem2, _ = cluster.read_core_state_from_y(last_y, 2)
    mem3, regs3 = cluster.read_core_state_from_y(last_y, 3)

    # Core 0 & Core 2 have decrypted leading plaintext characters in parallel
    assert bytes(mem0[buf_c0 : buf_c0 + 5]) == b"CORE0"
    assert bytes(mem2[buf_c2 : buf_c2 + 5]) == b"CORE2"
    assert len_c0 == 10 and len_c2 == 10
    # Core 1 has produced leading Fibonacci values
    assert mem1[buf_c1 : buf_c1 + 2] == [1, 1]
    # Core 3 has finished counting to 7 and entered halt loop (PC in 9..12)
    assert mem3[out_c3] == 7
    assert regs3["PC"] in (9, 10, 11, 12)
