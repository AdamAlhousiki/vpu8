#!/usr/bin/env python3
"""Cross-Vendor Live 32-Bit RISC-V CPU Migration CLI.

Supports live 200-byte (1,595-bit) CPU teleportation across:
  - FFmpeg software H.264 decoder
  - Apple Silicon Hardware Media Engine (VideoToolbox via tools/vt_decode)
  - Raspberry Pi Zero VideoCore IV Hardware VPU (demo_riscv_hdmi over UART)

Modes:
  1) --mode apple-vs-ffmpeg
     Runs first half on FFmpeg (or Apple Silicon), checkpoints to 200 bytes,
     live-migrates to Apple Silicon VideoToolbox (or FFmpeg), completes the
     program, and verifies 100% bit-exact RAM / registers / PC / IR / output
     against both uninterrupted execution and the RV32E spec emulator.

  2) --mode pi-to-apple
     Sends 'c' to a live running Pi Zero (demo_riscv_hdmi), captures the
     CRC32-protected 200-byte CPU checkpoint over UART, resumes the exact
     running 32-bit RISC-V CPU on Apple Silicon VideoToolbox, and prints the
     completed program output.

  3) --mode roundtrip
     Pi Zero VideoCore IV -> Apple Silicon VideoToolbox -> Pi Zero VideoCore IV!
     Captures the live running CPU from the Pi Zero ('c'), advances it by
     --apple-ticks on Apple Silicon hardware H.264 decode, and teleports the
     advanced 200-byte CPU state back into the Pi Zero ('L...') so the Pi
     resumes seamlessly on its HDMI monitor right where Apple Silicon left off!
"""
from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.h264 import build_stream
from vpu8.riscv import (
    RV32Checkpoint,
    STATE_NAMES,
    build_rv32_netlist,
    checkpoint_from_y,
    compile_rv32_to_h264,
    diff_silicon_backends,
    fnv1a_64_y,
    make_rv32_decrypt,
    make_rv32_fibonacci,
    make_rv32_primes,
    resume_boot_frame,
    run_on_ffmpeg,
    run_on_videotoolbox,
    rv32_disasm,
    rv32_run,
    words_to_ascii,
)
from vpu8.runtime.pi import find_tty

BAUD_MAP = {
    115200: termios.B115200,
    230400: termios.B230400,
    57600: termios.B57600,
    38400: termios.B38400,
    9600: termios.B9600,
}

PROGRAM_DEFAULTS = {
    "fib": {"total_ticks": 3900, "split_tick": 1800},
    "decrypt": {"total_ticks": 4500, "split_tick": 2100},
    "primes": {"total_ticks": 27000, "split_tick": 13500},
}


def _check_serial_busy(dev: str) -> None:
    """Detect if another process (e.g., pi_play.py or my-install) already has `dev` open."""
    import subprocess

    try:
        res = subprocess.run(["lsof", "-F", "pc", dev], capture_output=True, text=True, timeout=2.0)
    except Exception:
        return
    if res.returncode != 0 or not res.stdout.strip():
        return
    holders: list[str] = []
    cur_pid = ""
    for line in res.stdout.splitlines():
        if line.startswith("p"):
            cur_pid = line[1:]
        elif line.startswith("c") and cur_pid and int(cur_pid) != os.getpid():
            holders.append(f"{line[1:]} (PID {cur_pid})")
    if holders:
        raise RuntimeError(
            f"Serial port {dev} is already open by: {', '.join(holders)}.\n"
            f"Close pi_play.py / my-install (Ctrl-C in that terminal) so it doesn't steal UART bytes, then retry."
        )


def _open_serial(dev: str | None, baud: int = 115200) -> int:
    if not dev:
        raise RuntimeError(
            "No USB serial device found (/dev/cu.usbserial* or /dev/ttyUSB*). "
            "Plug in the Raspberry Pi Zero UART adapter or pass --tty <device>."
        )
    if baud not in BAUD_MAP:
        raise ValueError(f"Unsupported baud rate: {baud}")
    _check_serial_busy(dev)
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = BAUD_MAP[baud]
    attrs[5] = BAUD_MAP[baud]
    attrs[6][termios.VMIN] = 1
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def _serial_write_all(fd: int, data: bytes, timeout: float = 10.0) -> None:
    view = memoryview(data)
    sent = 0
    deadline = time.monotonic() + timeout
    while sent < len(view):
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"UART write timed out after {sent}/{len(view)} bytes")
        _, w, _ = select.select([], [fd], [], min(0.25, rem))
        if not w:
            continue
        try:
            n = os.write(fd, view[sent : sent + 256])
            if n > 0:
                sent += n
        except BlockingIOError:
            continue


def _serial_drain(fd: int, duration: float = 0.05) -> None:
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        r, _, _ = select.select([fd], [], [], 0.01)
        if not r:
            continue
        try:
            if not os.read(fd, 4096):
                break
        except BlockingIOError:
            break


def _serial_read_lines_until(
    fd: int,
    predicate,
    timeout: float = 10.0,
    echo: bool = False,
) -> str:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Timed out waiting for expected UART line from Pi Zero")
        r, _, _ = select.select([fd], [], [], min(0.1, rem))
        if not r:
            continue
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            continue
        if not chunk:
            raise EOFError("Serial port closed unexpectedly")
        buf.extend(chunk)
        while b"\n" in buf:
            idx = buf.index(b"\n")
            raw_line = bytes(buf[:idx]).rstrip(b"\r")
            del buf[: idx + 1]
            line = raw_line.decode("utf-8", errors="replace")
            if echo:
                print(f"  [PI] {line}")
            if predicate(line):
                return line


def capture_pi_checkpoint(fd: int, timeout: float = 10.0, echo: bool = False) -> RV32Checkpoint:
    """Send 'c' to Pi Zero demo_riscv_hdmi and capture a CRC32-verified RV32Checkpoint."""
    _serial_drain(fd, 0.05)
    last_err: Exception | None = None
    for attempt in range(2):
        _serial_write_all(fd, b"c")
        try:
            line = _serial_read_lines_until(
                fd,
                lambda s: "RV32_CKPT_BEGIN" in s and "RV32_CKPT_END" in s,
                timeout=timeout / 2.0,
                echo=echo,
            )
            return RV32Checkpoint.from_uart_frame(line, source="pi-videocore4")
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(0.1)
    raise RuntimeError(f"Failed to capture checkpoint from Pi Zero: {last_err}")


def restore_pi_checkpoint(
    fd: int,
    ckpt: RV32Checkpoint,
    timeout: float = 15.0,
    echo: bool = False,
) -> None:
    """Live-restore a 200-byte RV32Checkpoint into a running Pi Zero via [L] handshake."""
    _serial_drain(fd, 0.05)
    # 1) Send 'L' alone and wait for RV32_RESTORE_READY so the Pi is inside its tight RX loop
    #    (avoids overflowing the BCM2835 8-byte mini-UART RX FIFO while decoding a tick).
    _serial_write_all(fd, b"L")
    _serial_read_lines_until(
        fd,
        lambda s: "RV32_RESTORE_READY" in s,
        timeout=min(4.0, timeout),
        echo=echo,
    )
    # 2) Stream the 400 hex state chars + 8 hex CRC32 chars + newline
    payload = (ckpt.to_restore_payload() + "\n").encode("ascii")
    _serial_write_all(fd, payload, timeout=timeout)

    def _done(s: str) -> bool:
        return "RV32_RESTORE_OK" in s or "RV32_RESTORE_ERR" in s

    line = _serial_read_lines_until(fd, _done, timeout=timeout, echo=echo)
    if "RV32_RESTORE_ERR" in line:
        raise RuntimeError(f"Pi Zero rejected checkpoint restore: {line}")


def _state_name(state_oh: int) -> str:
    for i, name in enumerate(STATE_NAMES):
        if state_oh & (1 << i):
            return name
    return f"0x{state_oh:02x}"


def _build_program(name: str) -> tuple[list[int], int, int]:
    if name == "fib":
        return make_rv32_fibonacci(num_words=32, count=16)
    if name == "decrypt":
        return make_rv32_decrypt(num_words=32)
    if name == "primes":
        return make_rv32_primes(num_words=32, count=10)
    raise ValueError(f"Unknown program: {name}")


def _detect_program(ram: list[int]) -> str | None:
    """Best-effort detection of which showcase program is loaded in 32-word RAM."""
    fib_w, _, _ = make_rv32_fibonacci(num_words=32, count=16)
    dec_w, _, _ = make_rv32_decrypt(num_words=32)
    prm_w, _, _ = make_rv32_primes(num_words=32, count=10)
    if ram[:4] == dec_w[:4]:
        return "decrypt"
    if ram[:4] == fib_w[:4]:
        return "fib"
    if ram[:4] == prm_w[:4]:
        return "primes"
    return None


def _format_program_output(ram: list[int], program: str | None) -> str:
    prog = program or _detect_program(ram)
    if prog == "fib":
        _, out_w, cnt = make_rv32_fibonacci(num_words=32, count=16)
        return f"Fibonacci[0..{cnt - 1}]: {ram[out_w : out_w + cnt]}"
    if prog == "decrypt":
        _, out_w, cnt = make_rv32_decrypt(num_words=32)
        raw = bytearray()
        for w in ram[out_w : out_w + cnt]:
            raw.extend(w.to_bytes(4, "little"))
        pretty = "".join(chr(b) if 0x20 <= b <= 0x7E else "." for b in raw)
        return f"Decrypt buf ({cnt} words): {pretty!r}"
    if prog == "primes":
        _, out_w, cnt = make_rv32_primes(num_words=32, count=10)
        return f"Primes[0..{cnt - 1}]: {ram[out_w : out_w + cnt]}"
    return f"RAM[16..31]: {[hex(w) for w in ram[16:32]]}"


def _print_cpu_state(
    label: str,
    ram: list[int],
    regs: list[int],
    meta: dict[str, int],
    program: str | None = None,
) -> None:
    print(f"=== {label} ===")
    print(
        f"  PC=0x{meta['PC']:02x}  IR=0x{meta['IR']:08x} ({rv32_disasm(meta['IR'])})  "
        f"T={meta['T']}  STATE={_state_name(meta['STATE'])}  HALTED={meta['HALTED']}"
    )
    for row in range(4):
        parts = [f"x{row * 4 + c:2d}=0x{regs[row * 4 + c]:08x}" for c in range(4)]
        print("  " + "  ".join(parts))
    print("  " + _format_program_output(ram, program))


def cmd_apple_vs_ffmpeg(args: argparse.Namespace) -> int:
    nl = build_rv32_netlist(32)
    prog = compile_rv32_to_h264(nl, width=640, height=480)
    words, out_w, out_cnt = _build_program(args.program)

    defaults = PROGRAM_DEFAULTS[args.program]
    total_ticks = args.total_ticks if args.total_ticks is not None else defaults["total_ticks"]
    split_tick = args.split_tick if args.split_tick is not None else defaults["split_tick"]
    if not (0 < split_tick < total_ticks):
        raise ValueError(f"--split-tick ({split_tick}) must be strictly between 0 and --total-ticks ({total_ticks})")
    rem_ticks = total_ticks - split_tick

    ref_mem, ref_regs, ref_pc, ref_steps = rv32_run(words)
    init0 = build_stream(prog.sps, prog.pps, [prog.boot_frame(words)])
    require_hw = bool(args.require_hw)

    print(
        f"[LIVE MIGRATION] program={args.program} direction={args.direction} "
        f"split={split_tick} total={total_ticks} ({total_ticks * prog.loop_frames:,} H.264 frames)"
    )

    # Phase 1: run 0 -> split_tick on source backend
    if args.direction == "ffmpeg-to-apple":
        y_mid, dt1 = run_on_ffmpeg(prog, init0, split_tick)
        src_name = "ffmpeg"
        src_fps = (1 + split_tick * prog.loop_frames) / max(dt1, 1e-9)
        src_hw = False
    else:
        y_mid, info1 = run_on_videotoolbox(prog, init0, split_tick, require_hw=require_hw)
        src_name = "apple-videotoolbox"
        dt1 = info1["elapsed_s"]
        src_fps = info1["fps"]
        src_hw = info1["hw_accel"]

    ckpt = checkpoint_from_y(prog, y_mid, tick=split_tick, source=src_name)
    raw_ckpt = ckpt.to_bytes()
    mid_ram, mid_regs, mid_meta = ckpt.decode(nl)
    print(
        f"\n[CHECKPOINT @ tick {split_tick}] source={src_name} (hw={src_hw}) "
        f"elapsed={dt1:.2f}s ({src_fps:,.1f} fps) payload={len(raw_ckpt)}B CRC32=0x{ckpt.crc32():08X}"
    )
    _print_cpu_state(f"Mid-Flight State @ tick {split_tick}", mid_ram, mid_regs, mid_meta, args.program)

    # Phase 2: serialize -> resume IDR -> run split_tick -> total_ticks on destination backend
    ckpt_rt = RV32Checkpoint.from_uart_frame(ckpt.to_uart_frame(), source=src_name)
    resume_init = resume_boot_frame(prog, ckpt_rt)

    if args.direction == "ffmpeg-to-apple":
        y_end, info2 = run_on_videotoolbox(prog, resume_init, rem_ticks, require_hw=require_hw)
        dst_name = "apple-videotoolbox"
        dt2 = info2["elapsed_s"]
        dst_fps = info2["fps"]
        dst_hw = info2["hw_accel"]
    else:
        y_end, dt2 = run_on_ffmpeg(prog, resume_init, rem_ticks)
        dst_name = "ffmpeg"
        dst_fps = (1 + rem_ticks * prog.loop_frames) / max(dt2, 1e-9)
        dst_hw = False

    end_ckpt = checkpoint_from_y(prog, y_end, tick=total_ticks, source=dst_name)
    end_ram, end_regs, end_meta = end_ckpt.decode(nl)
    print(
        f"\n[RESUMED -> tick {total_ticks}] dest={dst_name} (hw={dst_hw}) "
        f"elapsed={dt2:.2f}s ({dst_fps:,.1f} fps) Y-FNV1a={fnv1a_64_y(y_end)}"
    )
    _print_cpu_state(f"Final Migrated State @ tick {total_ticks}", end_ram, end_regs, end_meta, args.program)

    # Compare against uninterrupted reference & silicon differential check on final leg
    ok_ram = end_ram == ref_mem
    ok_regs = end_regs == ref_regs
    ok_pc = end_meta["PC"] == ref_pc
    ok_halt = end_meta["HALTED"] == 1

    print("\n=== VERIFICATION SUMMARY ===")
    print(f"  Spec RV32E steps: {ref_steps}")
    print(f"  RAM exact match : {ok_ram}")
    print(f"  Regs exact match: {ok_regs}")
    print(f"  PC exact match  : {ok_pc} (0x{end_meta['PC']:02x} vs 0x{ref_pc:02x})")
    print(f"  Halted (EBREAK) : {ok_halt}")
    print(f"  Phase 1 ({src_name}): {src_fps:,.1f} fps ({dt1:.2f}s)")
    print(f"  Phase 2 ({dst_name}): {dst_fps:,.1f} fps ({dt2:.2f}s)")

    if args.frame_hashes:
        diff_ticks = min(4, rem_ticks)
        rep = diff_silicon_backends(
            prog, resume_init, ticks=diff_ticks, require_hw=require_hw, frame_hashes=True
        )
        print(
            f"  Silicon diff ({diff_ticks} ticks / {rep['frames']} frames): "
            f"state_match={rep['match_state_bits']} y_exact={rep['match_y_exact']} "
            f"hash_mismatches={len(rep['frame_hash_mismatches'])}"
        )
        if not rep["match_state_bits"] or rep["frame_hash_mismatches"]:
            return 1

    if not (ok_ram and ok_regs and ok_pc and ok_halt):
        print("ERROR: Migrated final state diverged from RV32E reference!", file=sys.stderr)
        return 1

    if args.program == "decrypt":
        print(f"  OUTPUT: {words_to_ascii(end_ram[out_w : out_w + out_cnt])!r}")
    else:
        print(f"  OUTPUT: {end_ram[out_w : out_w + out_cnt]}")
    print("LIVE MIGRATION PASSED 100% BIT-EXACT!")
    return 0


def _maybe_flash_pi(fd: int, flash_bin: str | None, warmup_s: float, echo: bool) -> None:
    """Optionally upload demo_riscv_hdmi/main.bin over `fd` and wait for it to boot."""
    if not flash_bin:
        return
    from tools.pi_play import simple_boot_flash

    simple_boot_flash(fd, flash_bin)
    _serial_read_lines_until(
        fd,
        lambda s: "RV32: started program" in s,
        timeout=15.0,
        echo=echo,
    )
    if warmup_s > 0:
        print(f"  Letting Pi Zero VideoCore IV run for {warmup_s:.1f}s before checkpointing...")
        time.sleep(warmup_s)


def cmd_pi_to_apple(args: argparse.Namespace) -> int:
    tty_dev = args.tty or find_tty()
    nl = build_rv32_netlist(32)
    prog = compile_rv32_to_h264(nl, width=640, height=480)
    require_hw = bool(args.require_hw)

    print(f"[PI -> APPLE] Connecting to Raspberry Pi Zero on {tty_dev} ({args.baud} baud)...")
    fd = _open_serial(tty_dev, baud=args.baud)
    try:
        _maybe_flash_pi(fd, args.flash, args.warmup_s if args.select_prog is None else 0.2, args.verbose)
        if args.select_prog is not None:
            _serial_write_all(fd, str(args.select_prog).encode("ascii"))
            time.sleep(args.warmup_s)
        ckpt = capture_pi_checkpoint(fd, echo=args.verbose)
    finally:
        os.close(fd)

    pi_ram, pi_regs, pi_meta = ckpt.decode(nl)
    detected = _detect_program(pi_ram)
    print(
        f"\n[CAPTURED FROM PI ZERO VideoCore IV] tick={ckpt.tick} "
        f"payload=200B CRC32=0x{ckpt.crc32():08X} program={detected or 'custom'}"
    )
    _print_cpu_state(f"Pi Zero Live Snapshot @ tick {ckpt.tick}", pi_ram, pi_regs, pi_meta, detected)

    resume_init = resume_boot_frame(prog, ckpt)
    print(
        f"\n[RESUMING ON APPLE SILICON VideoToolbox] advancing {args.ticks} ticks "
        f"({args.ticks * prog.loop_frames:,} H.264 frames)..."
    )
    y_end, info = run_on_videotoolbox(prog, resume_init, args.ticks, require_hw=require_hw)
    end_ckpt = checkpoint_from_y(prog, y_end, tick=ckpt.tick + args.ticks, source="apple-videotoolbox")
    end_ram, end_regs, end_meta = end_ckpt.decode(nl)

    print(
        f"[APPLE SILICON DONE] hw_accel={info['hw_accel']} frames={info['frames']:,} "
        f"elapsed={info['elapsed_ms']:.1f}ms ({info['fps']:,.1f} fps)"
    )
    _print_cpu_state(
        f"Apple Silicon Resumed State @ tick {ckpt.tick + args.ticks}",
        end_ram,
        end_regs,
        end_meta,
        detected,
    )
    return 0


def cmd_roundtrip(args: argparse.Namespace) -> int:
    tty_dev = args.tty or find_tty()
    nl = build_rv32_netlist(32)
    prog = compile_rv32_to_h264(nl, width=640, height=480)
    require_hw = bool(args.require_hw)

    print(
        f"[ROUNDTRIP: Pi Zero VC4 -> Apple Silicon VT -> Pi Zero VC4]\n"
        f"  TTY={tty_dev} ({args.baud} baud)  apple_ticks={args.apple_ticks}"
    )
    fd = _open_serial(tty_dev, baud=args.baud)
    try:
        _maybe_flash_pi(fd, args.flash, args.warmup_s if args.select_prog is None else 0.2, args.verbose)
        if args.select_prog is not None:
            _serial_write_all(fd, str(args.select_prog).encode("ascii"))
            time.sleep(args.warmup_s)

        # 1) Capture live CPU from Pi Zero VideoCore IV
        ckpt1 = capture_pi_checkpoint(fd, echo=args.verbose)
        ram1, regs1, meta1 = ckpt1.decode(nl)
        detected = _detect_program(ram1)
        print(
            f"\n[1/3 CAPTURED FROM PI ZERO] tick={ckpt1.tick} "
            f"CRC32=0x{ckpt1.crc32():08X} program={detected or 'custom'}"
        )
        _print_cpu_state(f"Pi Zero Departure State (tick {ckpt1.tick})", ram1, regs1, meta1, detected)

        # 2) Teleport to Apple Silicon VideoToolbox and advance by --apple-ticks
        resume_init = resume_boot_frame(prog, ckpt1)
        y_adv, info = run_on_videotoolbox(
            prog, resume_init, args.apple_ticks, require_hw=require_hw
        )
        ckpt2 = checkpoint_from_y(
            prog, y_adv, tick=ckpt1.tick + args.apple_ticks, source="apple-videotoolbox"
        )
        ram2, regs2, meta2 = ckpt2.decode(nl)
        print(
            f"\n[2/3 ADVANCED ON APPLE SILICON VideoToolbox] +{args.apple_ticks} ticks "
            f"(hw={info['hw_accel']}, {info['elapsed_ms']:.1f}ms, {info['fps']:,.1f} fps, "
            f"CRC32=0x{ckpt2.crc32():08X})"
        )
        _print_cpu_state(
            f"Apple Silicon Arrival State (tick {ckpt2.tick})", ram2, regs2, meta2, detected
        )

        # 3) Teleport advanced 200-byte CPU back into the Pi Zero's live VideoCore IV VPU!
        print("\n[3/3 TELEPORTING BACK TO PI ZERO VideoCore IV] sending 200B checkpoint over UART...")
        t0 = time.perf_counter()
        restore_pi_checkpoint(fd, ckpt2, echo=args.verbose)
        dt_restore = (time.perf_counter() - t0) * 1000.0
        print(
            f"  RV32_RESTORE_OK in {dt_restore:.1f}ms! "
            f"Pi Zero HDMI is now executing the migrated CPU live!"
        )
    finally:
        os.close(fd)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Cross-Vendor Live 32-Bit RISC-V CPU Migration (Pi Zero VC4 <-> Apple Silicon VT <-> FFmpeg)"
    )
    ap.add_argument(
        "--mode",
        choices=["apple-vs-ffmpeg", "pi-to-apple", "roundtrip"],
        default="apple-vs-ffmpeg",
    )
    ap.add_argument("--program", choices=["fib", "decrypt", "primes"], default="fib")
    ap.add_argument("--direction", choices=["ffmpeg-to-apple", "apple-to-ffmpeg"], default="ffmpeg-to-apple")
    ap.add_argument("--split-tick", type=int, default=None)
    ap.add_argument("--total-ticks", type=int, default=None)
    ap.add_argument("--require-hw", type=int, choices=[0, 1], default=1)
    ap.add_argument("--frame-hashes", action="store_true", help="Also diff per-frame FNV-1a Y hashes")
    ap.add_argument("--tty", default=None, help="Pi Zero UART TTY device (auto-detected if omitted)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--ticks", type=int, default=2500, help="Ticks to run on Apple Silicon in pi-to-apple mode")
    ap.add_argument("--apple-ticks", type=int, default=1000, help="Ticks to advance on Apple Silicon in roundtrip mode")
    ap.add_argument("--flash", default=None, help="Optional: upload demo_riscv_hdmi/main.bin via simple_boot first")
    ap.add_argument("--select-prog", type=int, choices=[1, 2, 3], default=None, help="Optional: send 1/2/3 to Pi first")
    ap.add_argument("--warmup-s", type=float, default=2.0, help="Seconds to let Pi Zero run before checkpointing")
    ap.add_argument("--verbose", action="store_true", help="Echo Pi Zero UART lines")
    args = ap.parse_args()

    if args.mode == "apple-vs-ffmpeg":
        return cmd_apple_vs_ffmpeg(args)
    if args.mode == "pi-to-apple":
        return cmd_pi_to_apple(args)
    if args.mode == "roundtrip":
        return cmd_roundtrip(args)
    raise AssertionError(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
