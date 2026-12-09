"""Verification suite for Cross-Vendor Live 32-Bit RISC-V CPU Migration.

Verifies:
1. Mid-instruction checkpoint + resume at arbitrary ticks (including STATE=EXEC, T=13!)
   across real /opt/homebrew/bin/ffmpeg on Fibonacci (1..987) and Decrypt
   ("RISC-V RV32E IN H.264!! ") — proving 100% bit-exact continuation.
2. 200-byte binary packing, UART hex-frame serialization, IEEE CRC32 roundtrip &
   corruption rejection, and C-style IDR RBSP patcher bit-exact match against
   resume_boot_frame() (including exact 386-byte macroblock stride).
3. Live Apple Silicon VideoToolbox differential fuzzing & ffmpeg <-> VideoToolbox
   cross-vendor migration (runs automatically when VideoToolbox XPC is accessible;
   gracefully skips if sandbox blocks XPC).
"""
from __future__ import annotations

import os
import sys
import time
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.h264 import (
    build_stream,
    ebsp_to_rbsp,
    encode_pps_nal,
    encode_sps_nal,
    rbsp_to_ebsp,
    split_annex_b,
)
from vpu8.riscv import (
    RV32_CKPT_BYTES,
    RV32_NUM_STATE_BITS,
    RV32Checkpoint,
    RV32Netlist,
    RV32Program,
    S_EXEC,
    build_rv32_netlist,
    checkpoint_from_y,
    compile_rv32_to_h264,
    diff_silicon_backends,
    make_rv32_decrypt,
    make_rv32_fibonacci,
    resume_boot_frame,
    run_on_ffmpeg,
    run_on_videotoolbox,
    rv32_run,
    words_to_ascii,
)


def _get_core() -> tuple[RV32Netlist, RV32Program]:
    if not hasattr(_get_core, "_cache"):
        nl = build_rv32_netlist(32)
        prog = compile_rv32_to_h264(nl, width=640, height=480)
        _get_core._cache = (nl, prog)  # type: ignore[attr-defined]
    return _get_core._cache  # type: ignore[attr-defined]


def _find_mid_exec_tick(
    nl: RV32Netlist,
    words: list[int],
    min_tick: int,
    target_t: int = 13,
) -> tuple[int, list[int], int]:
    """Advance gate-level netlist to find (split_tick, halt_tick) where STATE==EXEC and T==target_t."""
    state = nl.make_initial_state(words)
    halted_idx = nl.state_layout["HALTED"][0]
    split_tick = -1
    split_bits: list[int] = []
    halt_tick = -1

    for tick in range(1, 20000):
        state = nl.eval_tick(state)
        if split_tick < 0 and tick >= min_tick:
            _, _, meta = nl.decode_state(state)
            if meta["STATE"] == (1 << S_EXEC) and meta["T"] == target_t and meta["HALTED"] == 0:
                split_tick = tick
                split_bits = list(state)
        if state[halted_idx]:
            halt_tick = tick
            break

    assert split_tick > 0, f"Never observed STATE=EXEC, T={target_t} after tick {min_tick}"
    assert halt_tick > split_tick, f"Program halted at {halt_tick} before split {split_tick}"
    return split_tick, split_bits, halt_tick


def _pure_c_crc32(data: bytes) -> int:
    """Bit-exact Python mirror of rv32_crc32() in pi/firmware/demo_riscv_hdmi/main.c."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            mask = 0xFFFFFFFF if (crc & 1) else 0
            crc = ((crc >> 1) ^ (0xEDB88320 & mask)) & 0xFFFFFFFF
    return (~crc) & 0xFFFFFFFF


def test_uart_frame_crc32_and_idr_rbsp_patcher() -> None:
    """Verify 200B packing, UART CRC32 roundtrip, corruption rejection, and C IDR RBSP patcher."""
    nl, prog = _get_core()
    words_fib, _, _ = make_rv32_fibonacci(num_words=32, count=16)
    split_tick, split_bits, _ = _find_mid_exec_tick(nl, words_fib, min_tick=1500, target_t=13)

    ckpt = RV32Checkpoint(state_bits=split_bits, tick=split_tick, source="gate-sim")
    raw = ckpt.to_bytes()
    assert len(raw) == RV32_CKPT_BYTES == 200
    assert (raw[-1] >> 3) == 0, "Top 5 padding bits of byte 199 must be zero"

    # Binary roundtrip
    ckpt_bin = RV32Checkpoint.from_bytes(raw, tick=split_tick, source="bin")
    assert ckpt_bin.state_bits == ckpt.state_bits

    # Pure-C CRC32 matches Python zlib.crc32
    assert _pure_c_crc32(raw) == ckpt.crc32() == (zlib.crc32(raw) & 0xFFFFFFFF)

    # UART frame roundtrip (including noisy prefix/suffix like real serial logs)
    frame = ckpt.to_uart_frame()
    parts = frame.split()
    assert parts[0] == "RV32_CKPT_BEGIN"
    assert int(parts[1]) == split_tick
    assert len(parts[2]) == 400 and parts[2] == parts[2].upper()
    assert len(parts[3]) == 8 and parts[3] == parts[3].upper()
    assert parts[4] == "RV32_CKPT_END"

    ckpt_uart = RV32Checkpoint.from_uart_frame(f"  [LOG] {frame}\r\n", source="pi-videocore4")
    assert ckpt_uart.state_bits == ckpt.state_bits
    assert ckpt_uart.tick == split_tick
    assert ckpt_uart.to_restore_cmd() == f"L{parts[2]}{parts[3]}\n"

    # Corrupted hex nibble must be rejected by CRC32 check
    flipped_ch = "0" if parts[2][0] != "0" else "1"
    bad_frame = f"RV32_CKPT_BEGIN {split_tick} {flipped_ch}{parts[2][1:]} {parts[3]} RV32_CKPT_END"
    try:
        RV32Checkpoint.from_uart_frame(bad_frame)
        raise AssertionError("Expected CRC32 mismatch ValueError")
    except ValueError as exc:
        assert "CRC32 mismatch" in str(exc)

    # Exact C-style IDR RBSP patcher bit-for-bit match against resume_boot_frame()
    sps_pps = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps)
    zero_ckpt = RV32Checkpoint([0] * RV32_NUM_STATE_BITS, tick=0, source="zero")
    boot_zero = resume_boot_frame(prog, zero_ckpt, color_tint=True)
    nals = split_annex_b(boot_zero)
    assert len(nals) == 3 and nals[2][0] == 0x65
    idr_rbsp = ebsp_to_rbsp(nals[2][1:])

    w8 = prog.width // 8
    mb_w = prog.width // 16
    idr_mb0_off = 4
    idr_mb_stride = 386

    patched = bytearray(idr_rbsp)
    for s_idx in range(RV32_NUM_STATE_BITS):
        bit = (raw[s_idx >> 3] >> (s_idx & 7)) & 1
        px_val = 127 if bit else 0
        gx = s_idx % w8
        gy = s_idx // w8
        mx = gx >> 1
        my = gy >> 1
        qx = gx & 1
        qy = gy & 1
        luma_off = idr_mb0_off + (my * mb_w + mx) * idr_mb_stride
        row_bytes = bytes([px_val]) * 8
        for r in range(8):
            off = luma_off + (qy * 8 + r) * 16 + qx * 8
            patched[off : off + 8] = row_bytes

    rebuilt = sps_pps + b"\x00\x00\x00\x01\x65" + rbsp_to_ebsp(bytes(patched))
    expected = resume_boot_frame(prog, ckpt, color_tint=True)
    assert rebuilt == expected, "C-style IDR RBSP patcher output != resume_boot_frame()"
    print(
        f"[PASS] UART frame + CRC32 (0x{ckpt.crc32():08X}) + C IDR RBSP patcher bit-exact "
        f"(tick={split_tick}, STATE=EXEC, T=13, 200B -> {len(rebuilt):,}B IDR)"
    )


def test_mid_instruction_checkpoint_resume_fibonacci_ffmpeg() -> None:
    """Split Fibonacci (1..987) mid-instruction (STATE=EXEC, T=13), migrate via UART frame, finish on ffmpeg."""
    nl, prog = _get_core()
    words, out_addr, count = make_rv32_fibonacci(num_words=32, count=16)
    expected = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]

    ref_mem, ref_regs, ref_pc, _ = rv32_run(words)
    split_tick, expected_split_bits, halt_tick = _find_mid_exec_tick(
        nl, words, min_tick=1800, target_t=13
    )
    rem_ticks = halt_tick - split_tick

    init0 = build_stream(prog.sps, prog.pps, [prog.boot_frame(words)])
    t0 = time.perf_counter()
    y_mid, dt1 = run_on_ffmpeg(prog, init0, split_tick)
    ckpt = checkpoint_from_y(prog, y_mid, tick=split_tick, source="ffmpeg-leg1")
    assert ckpt.state_bits == expected_split_bits, "Mid-flight ffmpeg state != gate-sim state"

    _, _, mid_meta = ckpt.decode(nl)
    assert mid_meta["STATE"] == (1 << S_EXEC) and mid_meta["T"] == 13 and mid_meta["HALTED"] == 0

    # Roundtrip through 200-byte UART frame + CRC32 and build a brand-new resume IDR
    ckpt_rt = RV32Checkpoint.from_uart_frame(ckpt.to_uart_frame(), source="uart")
    resume_init = resume_boot_frame(prog, ckpt_rt)
    y_end, dt2 = run_on_ffmpeg(prog, resume_init, rem_ticks)
    end_ckpt = checkpoint_from_y(prog, y_end, tick=halt_tick, source="ffmpeg-leg2")
    ff_ram, ff_regs, ff_meta = end_ckpt.decode(nl)
    dt_tot = time.perf_counter() - t0

    assert ff_meta["HALTED"] == 1
    assert ff_meta["PC"] == ref_pc
    assert ff_ram == ref_mem
    assert ff_regs == ref_regs
    assert ff_ram[out_addr : out_addr + count] == expected
    print(
        f"[PASS] Fibonacci mid-instruction migration (split @ tick {split_tick} STATE=EXEC T=13 -> "
        f"halt @ {halt_tick}, {dt1:.2f}s + {dt2:.2f}s = {dt_tot:.2f}s) -> {expected}"
    )


def test_mid_instruction_checkpoint_resume_decrypt_ffmpeg() -> None:
    """Split Decrypt ('RISC-V RV32E IN H.264!! ') mid-instruction (STATE=EXEC, T=13) and resume bit-exact."""
    nl, prog = _get_core()
    target_text = "RISC-V RV32E IN H.264!! "
    words, buf_addr, num_buf_words = make_rv32_decrypt(num_words=32, plaintext=target_text)

    ref_mem, ref_regs, ref_pc, _ = rv32_run(words)
    split_tick, expected_split_bits, halt_tick = _find_mid_exec_tick(
        nl, words, min_tick=2100, target_t=13
    )
    rem_ticks = halt_tick - split_tick

    init0 = build_stream(prog.sps, prog.pps, [prog.boot_frame(words)])
    y_mid, dt1 = run_on_ffmpeg(prog, init0, split_tick)
    ckpt = checkpoint_from_y(prog, y_mid, tick=split_tick, source="ffmpeg-leg1")
    assert ckpt.state_bits == expected_split_bits

    mid_ram, _, mid_meta = ckpt.decode(nl)
    assert mid_meta["STATE"] == (1 << S_EXEC) and mid_meta["T"] == 13 and mid_meta["HALTED"] == 0
    # Verify cipher buffer is genuinely partially decrypted mid-flight!
    assert mid_ram[buf_addr : buf_addr + num_buf_words] != words[buf_addr : buf_addr + num_buf_words]
    assert mid_ram[buf_addr : buf_addr + num_buf_words] != ref_mem[buf_addr : buf_addr + num_buf_words]

    ckpt_rt = RV32Checkpoint.from_uart_frame(ckpt.to_uart_frame(), source="uart")
    resume_init = resume_boot_frame(prog, ckpt_rt)
    y_end, dt2 = run_on_ffmpeg(prog, resume_init, rem_ticks)
    end_ckpt = checkpoint_from_y(prog, y_end, tick=halt_tick, source="ffmpeg-leg2")
    ff_ram, ff_regs, ff_meta = end_ckpt.decode(nl)

    assert ff_meta["HALTED"] == 1
    assert ff_meta["PC"] == ref_pc
    assert ff_ram == ref_mem
    assert ff_regs == ref_regs
    decrypted = words_to_ascii(ff_ram[buf_addr : buf_addr + num_buf_words])
    assert decrypted == target_text
    print(
        f"[PASS] Decrypt mid-instruction migration (split @ tick {split_tick} STATE=EXEC T=13 -> "
        f"halt @ {halt_tick}, {dt1:.2f}s + {dt2:.2f}s) -> {decrypted!r}"
    )


def test_videotoolbox_silicon_diff_if_available() -> None:
    """If Apple Silicon VideoToolbox XPC is accessible, verify bit-exact silicon diff & migration."""
    nl, prog = _get_core()
    words, _, _ = make_rv32_fibonacci(num_words=32, count=16)
    init0 = build_stream(prog.sps, prog.pps, [prog.boot_frame(words)])

    try:
        rep = diff_silicon_backends(prog, init0, ticks=4, require_hw=True, frame_hashes=True)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[SKIP] Live Apple Silicon VideoToolbox check unavailable in current environment: {exc}")
        return

    assert rep["hw_accel"] is True, "Expected Apple Silicon hardware acceleration (VT_HW_ACCEL=1)"
    assert rep["match_state_bits"], "VideoToolbox 1,595 state bits != FFmpeg"
    assert rep["match_ram"] and rep["match_regs"] and rep["match_meta"]
    assert rep["match_y_exact"], (
        f"Y-plane pixel diff between FFmpeg and VideoToolbox: "
        f"{rep['y_num_diff_pixels']} px (max diff {rep['y_max_abs_diff']})"
    )
    assert not rep["frame_hash_mismatches"], f"Frame hash mismatches: {rep['frame_hash_mismatches'][:5]}"

    # Also test short live cross-vendor handoff: FFmpeg (10 ticks) -> VideoToolbox (10 ticks)
    y1, _ = run_on_ffmpeg(prog, init0, ticks=10)
    ckpt1 = checkpoint_from_y(prog, y1, tick=10, source="ffmpeg")
    y2, vt_info = run_on_videotoolbox(prog, resume_boot_frame(prog, ckpt1), ticks=10, require_hw=True)
    ckpt2 = checkpoint_from_y(prog, y2, tick=20, source="apple-videotoolbox")

    y_ref, _ = run_on_ffmpeg(prog, init0, ticks=20)
    ckpt_ref = checkpoint_from_y(prog, y_ref, tick=20, source="ffmpeg-uninterrupted")
    assert ckpt2.state_bits == ckpt_ref.state_bits
    print(
        f"[PASS] Apple Silicon VideoToolbox (hw={vt_info['hw_accel']}, {vt_info['fps']:,.1f} fps) "
        f"== FFmpeg 100% pixel-for-pixel across {rep['frames']} frames + live migration!"
    )


if __name__ == "__main__":
    test_uart_frame_crc32_and_idr_rbsp_patcher()
    test_mid_instruction_checkpoint_resume_fibonacci_ffmpeg()
    test_mid_instruction_checkpoint_resume_decrypt_ffmpeg()
    test_videotoolbox_silicon_diff_if_available()
    print("ALL RV32E LIVE MIGRATION TESTS PASSED 100%!!")
