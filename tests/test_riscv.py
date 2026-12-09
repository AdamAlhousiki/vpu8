"""Comprehensive verification of the 32-Bit RISC-V (RV32E) H.264 Video Bitstream Processor.

Verifies:
1. Full RV32E ISA coverage (every instruction class) across rv32_run(), gate-level
   netlist simulation, and real /opt/homebrew/bin/ffmpeg H.264 decoding.
2. Full 32-bit RISC-V Fibonacci (1..987) executed in real ffmpeg H.264 decoding.
3. Full 32-bit RISC-V in-place stream-cipher decryption ("RISC-V RV32E IN H.264!! ")
   executed in real ffmpeg H.264 decoding.
4. Full 32-bit RISC-V prime finder (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
   executed in real ffmpeg H.264 decoding.
5. Pixel-for-pixel bit-exactness between RefH264Decoder and ffmpeg across the
   first 4 ticks (193 frames, covering Fetch + Wait + Exec!).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.h264 import RefH264Decoder, build_stream
from vpu8.riscv import (
    RV32Asm,
    RV32Netlist,
    RV32Program,
    build_rv32_netlist,
    compile_rv32_to_h264,
    make_rv32_decrypt,
    make_rv32_fibonacci,
    make_rv32_primes,
    rv32_disasm,
    rv32_run,
    words_to_ascii,
)
from vpu8.runtime.pi import _lz_encode

FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else shutil.which("ffmpeg")


def _get_core() -> tuple[RV32Netlist, RV32Program]:
    if not hasattr(_get_core, "_cache"):
        nl = build_rv32_netlist(32)
        prog = compile_rv32_to_h264(nl, width=640, height=480)
        _get_core._cache = (nl, prog)  # type: ignore[attr-defined]
    return _get_core._cache  # type: ignore[attr-defined]


def _run_gate_until_halt(nl: RV32Netlist, words: list[int], max_ticks: int = 100000) -> tuple[list[int], list[int], dict[str, int], int]:
    state = nl.make_initial_state(words)
    halted_idx = nl.state_layout["HALTED"][0]
    for tick in range(1, max_ticks + 1):
        state = nl.eval_tick(state)
        if state[halted_idx]:
            ram, regs, meta = nl.decode_state(state)
            return ram, regs, meta, tick
    raise RuntimeError(f"Program did not halt within {max_ticks} ticks")


def _run_ffmpeg_final_y(prog: RV32Program, words: list[int], ticks: int) -> np.ndarray:
    """Stream a complete H.264 bitstream through real ffmpeg and return the final decoded Y plane."""
    assert FFMPEG_BIN is not None, "ffmpeg binary not found"
    last_frame = ticks * prog.loop_frames
    proc = subprocess.Popen(
        [
            FFMPEG_BIN,
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vf",
            f"select=eq(n\\,{last_frame})",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    proc.stdin.write(build_stream(prog.sps, prog.pps, [prog.boot_frame(words)]))
    chunk_ticks = 64
    chunk = prog.loop_bytes * chunk_ticks
    full_chunks, rem = divmod(ticks, chunk_ticks)
    for _ in range(full_chunks):
        proc.stdin.write(chunk)
    if rem:
        proc.stdin.write(prog.loop_bytes * rem)
    proc.stdin.close()
    out = proc.stdout.read()
    err = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {err.decode('utf-8', errors='replace')}")
    expected_y = prog.width * prog.height
    assert len(out) >= expected_y, f"Expected >= {expected_y} bytes from ffmpeg, got {len(out)}"
    return np.frombuffer(out, dtype=np.uint8, count=expected_y).reshape(prog.height, prog.width).copy()


def _run_ffmpeg_all_y(prog: RV32Program, words: list[int], ticks: int) -> list[np.ndarray]:
    """Decode every frame of a short H.264 stream with real ffmpeg and return all Y planes."""
    assert FFMPEG_BIN is not None, "ffmpeg binary not found"
    stream = prog.full_stream(words, ticks=ticks)
    proc = subprocess.run(
        [
            FFMPEG_BIN,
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
    y_bytes = prog.width * prog.height
    frame_bytes = y_bytes * 3 // 2
    n_frames = len(proc.stdout) // frame_bytes
    assert n_frames == 1 + ticks * prog.loop_frames
    return [
        np.frombuffer(proc.stdout, dtype=np.uint8, count=y_bytes, offset=i * frame_bytes)
        .reshape(prog.height, prog.width)
        .copy()
        for i in range(n_frames)
    ]


# ---------------------------------------------------------------------------
# Comprehensive RV32E ISA Unit Test Programs (covering ALL 32 instructions)
# ---------------------------------------------------------------------------

def _make_isa_alu_shift_mem_test() -> list[int]:
    """Exercises LUI, AUIPC, ADDI, ADD, SUB, AND, OR, XOR, ANDI, ORI, XORI,
    SLT, SLTU, SLTI, SLTIU, SLLI, SRLI, SRAI, SLL, SRL, SRA, SW, LW, x0, EBREAK."""
    asm = RV32Asm()
    asm.lui(1, 0x80001)       # x1 = 0x80001000
    asm.addi(1, 1, -1)        # x1 = 0x80000FFF (negative 32-bit)
    asm.auipc(2, 0x00012)     # PC=8 -> x2 = 0x00012008
    asm.addi(3, 0, 5)         # x3 = 5
    asm.addi(4, 0, -3)        # x4 = 0xFFFFFFFD (-3)
    asm.add(5, 3, 4)          # x5 = 2
    asm.sub(6, 4, 3)          # x6 = -8 (0xFFFFFFF8)
    asm.and_(7, 1, 4)         # x7 = 0x80000FFD
    asm.or_(8, 3, 6)          # x8 = 0xFFFFFFFD
    asm.xor(9, 1, 2)          # x9 = 0x80012FF7
    asm.andi(10, 1, 0xFF)     # x10 = 0xFF
    asm.ori(11, 3, 0x10)      # x11 = 0x15
    asm.xori(12, 10, -1)      # x12 = 0xFFFFFF00
    asm.slt(13, 4, 3)         # -3 < 5 signed -> 1
    asm.sltu(14, 4, 3)        # 0xFFFFFFFD < 5 unsigned -> 0
    asm.slti(15, 4, -2)       # -3 < -2 signed -> 1
    asm.sltiu(5, 4, -2)       # 0xFFFFFFFD < 0xFFFFFFFE unsigned -> 1
    asm.slli(6, 3, 4)         # 5 << 4 = 80
    asm.srli(7, 1, 4)         # 0x80000FFF >>> 4 = 0x080000FF
    asm.srai(8, 1, 4)         # 0x80000FFF >> 4 = 0xF80000FF
    asm.sll(9, 3, 3)          # 5 << 5 = 160
    asm.srl(10, 1, 3)         # 0x80000FFF >>> 5 = 0x0400007F
    asm.sra(11, 1, 3)         # 0x80000FFF >> 5 = 0xFC00007F
    asm.slli(12, 12, 0)       # shamt == 0 edge case -> unchanged 0xFFFFFF00
    asm.addi(0, 3, 99)        # x0 must remain hardwired 0
    asm.sw(9, 0, 124)         # RAM[31] = 160
    asm.lw(14, 0, 124)        # x14 = RAM[31] = 160
    asm.ebreak()
    return asm.assemble(32)


def _make_isa_branch_jump_test() -> list[int]:
    """Exercises BEQ, BNE, BLT, BGE, BLTU, BGEU (both taken and not-taken),
    JAL (link + jump), JALR (link + return), and EBREAK."""
    asm = RV32Asm()
    asm.addi(1, 0, 5)          # x1 = 5
    asm.addi(2, 0, -3)         # x2 = -3 (0xFFFFFFFD)
    asm.addi(3, 0, 5)          # x3 = 5
    asm.addi(10, 0, 0)         # x10 = pass bitmask

    asm.beq(1, 2, "fail")      # not taken
    asm.beq(1, 3, "t_beq")     # taken -> skips poison
    asm.ori(10, 10, 1)         # poison bit 0
    asm.label("t_beq")

    asm.bne(1, 3, "fail")      # not taken
    asm.bne(1, 2, "t_bne")     # taken -> skips poison
    asm.ori(10, 10, 2)         # poison bit 1
    asm.label("t_bne")

    asm.blt(1, 2, "fail")      # 5 < -3 signed -> not taken
    asm.blt(2, 1, "t_blt")     # -3 < 5 signed -> taken -> skips poison
    asm.ori(10, 10, 4)         # poison bit 2
    asm.label("t_blt")

    asm.bge(2, 1, "fail")      # -3 >= 5 signed -> not taken
    asm.bge(1, 3, "t_bge")     # 5 >= 5 signed -> taken -> skips poison
    asm.ori(10, 10, 8)         # poison bit 3
    asm.label("t_bge")

    asm.bltu(2, 1, "fail")     # 0xFFFFFFFD < 5 unsigned -> not taken
    asm.bltu(1, 2, "t_bltu")   # 5 < 0xFFFFFFFD unsigned -> taken -> skips poison
    asm.ori(10, 10, 16)        # poison bit 4
    asm.label("t_bltu")

    asm.bgeu(1, 2, "fail")     # 5 >= 0xFFFFFFFD unsigned -> not taken
    asm.bgeu(2, 1, "t_bgeu")   # 0xFFFFFFFD >= 5 unsigned -> taken -> skips poison
    asm.ori(10, 10, 32)        # poison bit 5
    asm.label("t_bgeu")

    asm.jal(5, "sub_fn")       # x5 = PC+4, jump to sub_fn
    asm.ori(10, 10, 64)        # reached after jalr returns
    asm.ebreak()

    asm.label("fail")
    asm.addi(10, 0, -1)
    asm.ebreak()

    asm.label("sub_fn")
    asm.ori(10, 10, 128)
    asm.jalr(6, 5, 0)          # x6 = sub_fn+8, return to caller
    return asm.assemble(32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_rv32_disasm_roundtrip_and_isa_suite() -> None:
    """Verify every RV32E instruction class matches across rv32_run(), gate-sim, and real ffmpeg."""
    nl, prog = _get_core()
    assert prog.loop_frames <= 48, f"Expected loop_frames <= 48, got {prog.loop_frames}"
    assert prog.width == 640 and prog.height == 480

    # Verify disassembler produces clean assembly strings
    for w in _make_isa_alu_shift_mem_test():
        if w:
            s = rv32_disasm(w)
            assert not s.startswith(".word"), f"Failed to disassemble 0x{w:08x}: {s}"

    for name, words in [
        ("isa_alu_shift_mem", _make_isa_alu_shift_mem_test()),
        ("isa_branch_jump", _make_isa_branch_jump_test()),
    ]:
        ref_mem, ref_regs, ref_pc, ref_steps = rv32_run(words)
        gate_ram, gate_regs, gate_meta, ticks = _run_gate_until_halt(nl, words)
        assert gate_meta["HALTED"] == 1
        assert gate_meta["PC"] == ref_pc
        assert gate_ram == ref_mem, f"{name}: gate RAM != ref RAM"
        assert gate_regs == ref_regs, f"{name}: gate regs != ref regs"

        if name == "isa_branch_jump":
            assert ref_regs[10] == 0xC0, f"Expected clean branch/jump mask (0xC0), got 0x{ref_regs[10]:x}"
        else:
            assert ref_regs[0] == 0
            assert ref_regs[14] == 160 and ref_mem[31] == 160

        t0 = time.time()
        y_final = _run_ffmpeg_final_y(prog, words, ticks)
        ff_ram, ff_regs, ff_meta = prog.read_state_from_y(y_final)
        dt = time.time() - t0
        assert ff_meta["HALTED"] == 1
        assert ff_meta["PC"] == ref_pc
        assert ff_ram == ref_mem, f"{name}: ffmpeg RAM != ref RAM"
        assert ff_regs == ref_regs, f"{name}: ffmpeg regs != ref regs"
        print(f"[PASS] {name}: {ref_steps} insns, {ticks} ticks ({ticks * prog.loop_frames:,} frames in {dt:.2f}s)")


def test_rv32_ref_decoder_bit_exact_first_4_ticks() -> None:
    """Verify first 4 ticks (193 frames, Fetch + Wait + Exec) pixel-for-pixel identical between RefH264Decoder and ffmpeg."""
    nl, prog = _get_core()
    words, _, _ = make_rv32_fibonacci()

    ticks = 4
    stream = prog.full_stream(words, ticks=ticks)
    ref_frames = RefH264Decoder().decode_stream(stream)
    ff_frames = _run_ffmpeg_all_y(prog, words, ticks=ticks)

    assert len(ref_frames) == len(ff_frames) == 1 + ticks * prog.loop_frames
    for i, (ry, fy) in enumerate(zip(ref_frames, ff_frames)):
        assert np.array_equal(ry, fy), f"Pixel mismatch between RefH264Decoder and ffmpeg at frame {i}"

    # Also verify every tick state matches gate-level simulation
    state = nl.make_initial_state(words)
    for tick in range(ticks + 1):
        g_ram, g_regs, g_meta = nl.decode_state(state)
        f_ram, f_regs, f_meta = prog.read_state_from_y(ff_frames[tick * prog.loop_frames])
        assert f_ram == g_ram and f_regs == g_regs and f_meta == g_meta
        state = nl.eval_tick(state)
    print(f"[PASS] RefH264Decoder == ffmpeg pixel-for-pixel across all {len(ref_frames)} frames (ticks 0..{ticks})")


def test_rv32_fibonacci_full_ffmpeg() -> None:
    """Execute real 32-bit RISC-V Fibonacci (1..987) completely inside ffmpeg H.264 decoding."""
    nl, prog = _get_core()
    words, out_addr, count = make_rv32_fibonacci(num_words=32, count=16)
    expected = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]

    ref_mem, ref_regs, ref_pc, ref_steps = rv32_run(words)
    assert ref_mem[out_addr : out_addr + count] == expected

    gate_ram, gate_regs, gate_meta, ticks = _run_gate_until_halt(nl, words)
    assert gate_ram == ref_mem and gate_regs == ref_regs and gate_meta["PC"] == ref_pc

    t0 = time.time()
    y_final = _run_ffmpeg_final_y(prog, words, ticks)
    ff_ram, ff_regs, ff_meta = prog.read_state_from_y(y_final)
    dt = time.time() - t0
    assert ff_meta["HALTED"] == 1
    assert ff_meta["PC"] == ref_pc
    assert ff_ram == ref_mem
    assert ff_regs == ref_regs
    assert ff_ram[out_addr : out_addr + count] == expected
    print(f"[PASS] Fibonacci: {ref_steps} insns, {ticks} ticks ({ticks * prog.loop_frames:,} frames in {dt:.2f}s) -> {expected}")


def test_rv32_decrypt_full_ffmpeg() -> None:
    """Execute real 32-bit RISC-V rolling-keystream decryption inside ffmpeg H.264 decoding."""
    nl, prog = _get_core()
    target_text = "RISC-V RV32E IN H.264!! "
    words, buf_addr, num_buf_words = make_rv32_decrypt(num_words=32, plaintext=target_text)
    assert words[buf_addr : buf_addr + num_buf_words] != [
        int.from_bytes(target_text.encode("ascii")[i : i + 4], "little")
        for i in range(0, len(target_text), 4)
    ]

    ref_mem, ref_regs, ref_pc, ref_steps = rv32_run(words)
    assert words_to_ascii(ref_mem[buf_addr : buf_addr + num_buf_words]) == target_text

    gate_ram, gate_regs, gate_meta, ticks = _run_gate_until_halt(nl, words)
    assert gate_ram == ref_mem and gate_regs == ref_regs and gate_meta["PC"] == ref_pc

    t0 = time.time()
    y_final = _run_ffmpeg_final_y(prog, words, ticks)
    ff_ram, ff_regs, ff_meta = prog.read_state_from_y(y_final)
    dt = time.time() - t0
    assert ff_meta["HALTED"] == 1
    assert ff_meta["PC"] == ref_pc
    assert ff_ram == ref_mem
    assert ff_regs == ref_regs
    decrypted = words_to_ascii(ff_ram[buf_addr : buf_addr + num_buf_words])
    assert decrypted == target_text
    print(f"[PASS] Decrypt: {ref_steps} insns, {ticks} ticks ({ticks * prog.loop_frames:,} frames in {dt:.2f}s) -> {decrypted!r}")


def test_rv32_primes_full_ffmpeg() -> None:
    """Execute real 32-bit RISC-V trial-division prime finder inside ffmpeg H.264 decoding."""
    nl, prog = _get_core()
    words, out_addr, count = make_rv32_primes(num_words=32, count=10)
    expected = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]

    ref_mem, ref_regs, ref_pc, ref_steps = rv32_run(words)
    assert ref_mem[out_addr : out_addr + count] == expected

    gate_ram, gate_regs, gate_meta, ticks = _run_gate_until_halt(nl, words)
    assert gate_ram == ref_mem and gate_regs == ref_regs and gate_meta["PC"] == ref_pc

    t0 = time.time()
    y_final = _run_ffmpeg_final_y(prog, words, ticks)
    ff_ram, ff_regs, ff_meta = prog.read_state_from_y(y_final)
    dt = time.time() - t0
    assert ff_meta["HALTED"] == 1
    assert ff_meta["PC"] == ref_pc
    assert ff_ram == ref_mem
    assert ff_regs == ref_regs
    assert ff_ram[out_addr : out_addr + count] == expected
    print(f"[PASS] Primes: {ref_steps} insns, {ticks} ticks ({ticks * prog.loop_frames:,} frames in {dt:.2f}s) -> {expected}")


if __name__ == "__main__":
    nl, prog = _get_core()
    lz = _lz_encode(prog.loop_bytes)
    print(
        f"RV32E H.264 Core ({prog.width}x{prog.height}): "
        f"state={nl.num_state_bits}b (free-rot={len(nl.rotate_override)}b), "
        f"comb_gates={nl.num_comb_gates}, max_level={prog.max_comb_level}, "
        f"loop_frames={prog.loop_frames}, "
        f"cells={prog.peak_cells}/{prog.total_cells} ({100.0 * prog.peak_cells / prog.total_cells:.1f}%), "
        f"loop_raw={len(prog.loop_bytes):,}B, loop_lzss={len(lz):,}B"
    )
    test_rv32_ref_decoder_bit_exact_first_4_ticks()
    test_rv32_disasm_roundtrip_and_isa_suite()
    test_rv32_fibonacci_full_ffmpeg()
    test_rv32_decrypt_full_ffmpeg()
    test_rv32_primes_full_ffmpeg()
    print("ALL RV32E H.264 VERIFICATION TESTS PASSED 100%!!")
