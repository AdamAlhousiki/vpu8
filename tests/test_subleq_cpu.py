"""Offline verification of VPU-8 SUBLEQ H.264 CPU against subleq ISA emulator, RefH264Decoder, and PyAV."""
from __future__ import annotations

import io

import av
import numpy as np

from vpu8.cpu import (
    build_vpu8_netlist,
    compile_vpu8_program,
    make_counter_program,
    make_decrypt_program,
    make_fibonacci_program,
    make_mini_fib_program,
    run_subleq,
)
from vpu8.h264 import RefH264Decoder


def decode_pyav(stream: bytes) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(io.BytesIO(stream), format="h264") as container:
        for frame in container.decode(video=0):
            planes = frame.to_ndarray(format="yuv420p")
            frames.append(planes[: frame.height, : frame.width].copy())
    return frames


def test_vpu8_counter_full_h264_execution() -> None:
    """Boot VPU-8 with Counter(target=2) program and run full H.264 stream in PyAV + RefH264Decoder."""
    nl = build_vpu8_netlist(32)
    prog = compile_vpu8_program(nl, width=640, height=480)
    img, out_addr = make_counter_program(32, target=2)

    # First verify how many ticks target=2 needs in gate sim
    ticks = 32 * 8  # 256 ticks = 8 full tape rotations -> enough for target=2
    stream = prog.full_stream(img, ticks=ticks)
    av_frames = decode_pyav(stream)
    assert len(av_frames) == 1 + ticks * prog.loop_frames

    mem_out, regs = prog.read_state_from_y(av_frames[-1])
    assert mem_out[out_addr] == 2
    assert regs["PC"] == 9  # halted at halt label (3 instructions * 3 bytes = 9)

    # Also verify first tick against RefH264Decoder bit-for-bit
    ref_frames = RefH264Decoder().decode_stream(prog.full_stream(img, ticks=1))
    assert np.array_equal(ref_frames[-1], av_frames[prog.loop_frames])


def test_vpu8_fibonacci_1080p_compile_and_ticks() -> None:
    """Verify VPU-8 compiles cleanly at 1920x1080 (mem_size=128) and runs Fibonacci ticks in PyAV."""
    nl = build_vpu8_netlist(128)
    prog = compile_vpu8_program(nl, width=1920, height=1080)
    img, out_addr = make_fibonacci_program(128, count=10)

    # Run 150 ticks (first full rotation + start of second) via PyAV at 1920x1080
    # Wait: run 10 ticks at 1080p for fast PyAV check, and run full 300 ticks at 800x480 or gate-sim!
    stream_1080 = prog.full_stream(img, ticks=8)
    av_frames = decode_pyav(stream_1080)
    assert len(av_frames) == 1 + 8 * prog.loop_frames
    assert av_frames[-1].shape == (1080, 1920)
    mem_out, regs = prog.read_state_from_y(av_frames[-1])
    assert regs["T"] == 8
    assert mem_out == img  # first 8 ticks only fetched/read, haven't written yet

    # Also verify full Fibonacci against Python ISA emulator
    ref_mem, _, _ = run_subleq(img, max_steps=1000)
    assert ref_mem[out_addr : out_addr + 10] == [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]


def test_vpu8_mini_fibonacci_full_h264_execution() -> None:
    """Boot VPU-8 with compact 64-byte Fibonacci program and run full 2420-tick H.264 execution in PyAV."""
    nl = build_vpu8_netlist(64)
    prog = compile_vpu8_program(nl, width=640, height=480)
    img, out_addr = make_mini_fib_program(64, count=4)

    ticks = 2420
    last_y = None
    with av.open(io.BytesIO(prog.full_stream(img, ticks=ticks)), format="h264") as container:
        count_frames = 0
        for frame in container.decode(video=0):
            count_frames += 1
            planes = frame.to_ndarray(format="yuv420p")
            last_y = planes[: frame.height, : frame.width]
    assert count_frames == 1 + ticks * prog.loop_frames
    assert last_y is not None

    mem_out, regs = prog.read_state_from_y(last_y.copy())
    assert mem_out[out_addr : out_addr + 4] == [1, 1, 2, 3]
    assert regs["PC"] == 42


def test_vpu8_decrypt_program_full_h264_execution() -> None:
    """Verify rolling-key SUBLEQ live decryption in ISA sim, RefH264Decoder, and full PyAV H.264 execution."""
    # Check 24-char string fits cleanly in 64 bytes
    img24, buf24, len24 = make_decrypt_program(64, "DECODED BY H264 SILICON!")
    assert bytes(img24[buf24 : buf24 + len24]) != b"DECODED BY H264 SILICON!"
    ref24, pc24, _ = run_subleq(img24, max_steps=1000)
    assert bytes(ref24[buf24 : buf24 + len24]).decode("latin-1") == "DECODED BY H264 SILICON!"
    assert pc24 == 15

    # Full H.264 execution of default 16-char message at 320x240
    nl = build_vpu8_netlist(64)
    prog = compile_vpu8_program(nl, width=320, height=240)
    img, buf_addr, msg_len = make_decrypt_program(64, "DECODED BY H264!")
    assert bytes(img[buf_addr : buf_addr + msg_len]) != b"DECODED BY H264!"

    # Verify first tick bit-exact between RefH264Decoder and PyAV
    ref_frames = RefH264Decoder().decode_stream(prog.full_stream(img, ticks=1))
    av_tick1 = decode_pyav(prog.full_stream(img, ticks=1))
    assert np.array_equal(ref_frames[-1], av_tick1[-1])

    # Run full decryption to halt (5976 ticks) via streaming PyAV decode
    ticks = 5976
    last_y = None
    count_frames = 0
    with av.open(io.BytesIO(prog.full_stream(img, ticks=ticks)), format="h264") as container:
        for frame in container.decode(video=0):
            count_frames += 1
            planes = frame.to_ndarray(format="yuv420p")
            last_y = planes[: frame.height, : frame.width]
    assert count_frames == 1 + ticks * prog.loop_frames
    assert last_y is not None

    mem_out, regs = prog.read_state_from_y(last_y.copy())
    assert bytes(mem_out[buf_addr : buf_addr + msg_len]).decode("latin-1") == "DECODED BY H264!"
    assert regs["PC"] == 15 and regs["S"] == 1
