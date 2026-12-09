#!/usr/bin/env python3
"""Interactive bidirectional UART console & optional simple_boot flasher for Pi Zero H.264 demos.

Why this exists:
  CS140E/CS240LX `my-install` is one-way after booting (Pi -> Mac echo only) and never
  forwards your Mac keyboard to the Pi's UART RX pin.

Usage:
  # 1) Flash a demo binary AND immediately enter bidirectional raw keyboard mode:
  python3 tools/pi_play.py pi/firmware/demo_pong_hdmi/main.bin
  python3 tools/pi_play.py pi/firmware/demo_riscv_hdmi/main.bin

  # 2) Attach directly to an already-running Pi (e.g. after Ctrl-C'ing my-install):
  python3 tools/pi_play.py

  # Exit cleanly at any time with Ctrl-C or Ctrl-].
"""
from __future__ import annotations

import argparse
import os
import select
import struct
import sys
import termios
import time
import tty
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.runtime import power
from vpu8.runtime.pi import find_tty

# Standard CS140E / CS240LX / CS340LX simple_boot protocol opcodes (little-endian u32)
GET_PROG_INFO = 0x11112222
PUT_PROG_INFO = 0x33334444
GET_CODE      = 0x55556666
PUT_CODE      = 0x77778888
BOOT_SUCCESS  = 0x9999AAAA
BOOT_ERROR    = 0xBBBBCCCC
PRINT_STRING  = 0xDDDDEEEE
ARMBASE       = 0x00008000

BAUD_MAP = {
    115200: termios.B115200,
    230400: termios.B230400,
    57600: termios.B57600,
    38400: termios.B38400,
    9600: termios.B9600,
}


def open_serial(dev: str, baud: int = 115200) -> int:
    """Open serial TTY in raw 8N1 mode without controlling-terminal theft."""
    if baud not in BAUD_MAP:
        raise ValueError(f"Unsupported baud rate: {baud}")
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0                                      # iflag: no break/cr/parity/xon-xoff
    attrs[1] = 0                                      # oflag: raw output
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # cflag: 8N1, receiver enabled, ignore modem
    attrs[3] = 0                                      # lflag: raw (no echo, no canonical, no signals)
    attrs[4] = BAUD_MAP[baud]                         # ispeed
    attrs[5] = BAUD_MAP[baud]                         # ospeed
    attrs[6][termios.VMIN] = 1
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def _write_all(fd: int, data: bytes, timeout: float = 30.0) -> None:
    view = memoryview(data)
    sent = 0
    deadline = time.monotonic() + timeout
    while sent < len(view):
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Serial write timed out after {sent}/{len(view)} bytes")
        _, writable, _ = select.select([], [fd], [], min(0.5, rem))
        if not writable:
            continue
        try:
            n = os.write(fd, view[sent : sent + 4096])
            if n > 0:
                sent += n
        except BlockingIOError:
            continue


def _read_exact(fd: int, n: int, timeout: float = 10.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < n:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Serial read timed out ({len(buf)}/{n} bytes)")
        ready, _, _ = select.select([fd], [], [], min(0.25, rem))
        if not ready:
            continue
        try:
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise EOFError("Serial port closed")
            buf.extend(chunk)
        except BlockingIOError:
            continue
    return bytes(buf)


def _get_u32(fd: int, timeout: float = 10.0) -> int:
    return struct.unpack("<I", _read_exact(fd, 4, timeout=timeout))[0]


def _put_u32(fd: int, val: int) -> None:
    _write_all(fd, struct.pack("<I", val & 0xFFFFFFFF))


def _wait_for_get_prog_info(fd: int, timeout: float = 15.0) -> None:
    """Scan incoming UART bytes until GET_PROG_INFO (0x11112222 LE) is aligned."""
    target = struct.pack("<I", GET_PROG_INFO)
    window = bytearray()
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(
                "Timed out waiting for Pi bootloader (GET_PROG_INFO). "
                "Power-cycle the Pi or check the serial port."
            )
        ready, _, _ = select.select([fd], [], [], min(0.25, rem))
        if not ready:
            continue
        try:
            chunk = os.read(fd, 1)
        except BlockingIOError:
            continue
        if not chunk:
            continue
        window.extend(chunk)
        if len(window) > 4:
            del window[:-4]
        if bytes(window) == target:
            return


def _drain_extra_get_prog_info(fd: int) -> int:
    """Read next u32, skipping any duplicate GET_PROG_INFO beacons and handling PRINT_STRING."""
    while True:
        op = _get_u32(fd, timeout=10.0)
        if op == GET_PROG_INFO:
            continue
        if op == PRINT_STRING:
            n = _get_u32(fd, timeout=5.0)
            msg = _read_exact(fd, n, timeout=5.0).decode("utf-8", errors="replace")
            sys.stderr.write(f"[PI BOOT] {msg}\n")
            sys.stderr.flush()
            continue
        return op


def simple_boot_flash(fd: int, bin_path: str) -> None:
    """Upload `bin_path` over an already-open serial fd using CS140E/CS240LX simple_boot."""
    with open(bin_path, "rb") as f:
        code = f.read()
    nbytes = len(code)
    crc = zlib.crc32(code) & 0xFFFFFFFF
    sys.stderr.write(f"[pi_play] Waiting for Pi bootloader to upload {bin_path} ({nbytes} bytes, crc=0x{crc:08x})...\n")
    sys.stderr.flush()

    _wait_for_get_prog_info(fd, timeout=15.0)
    # Drain any queued stale beacons before sending PUT_PROG_INFO
    termios.tcflush(fd, termios.TCIFLUSH)

    _put_u32(fd, PUT_PROG_INFO)
    _put_u32(fd, ARMBASE)
    _put_u32(fd, nbytes)
    _put_u32(fd, crc)

    op = _drain_extra_get_prog_info(fd)
    if op != GET_CODE:
        raise RuntimeError(f"Expected GET_CODE (0x{GET_CODE:08x}), got 0x{op:08x}")
    pi_crc = _get_u32(fd, timeout=5.0)
    if pi_crc != crc:
        raise RuntimeError(f"CRC mismatch from Pi: got 0x{pi_crc:08x}, expected 0x{crc:08x}")

    sys.stderr.write(f"[pi_play] Sending {nbytes} bytes...")
    sys.stderr.flush()
    t0 = time.monotonic()
    _put_u32(fd, PUT_CODE)
    _write_all(fd, code, timeout=max(30.0, nbytes / 4000.0))

    op = _drain_extra_get_prog_info(fd)
    if op != BOOT_SUCCESS:
        raise RuntimeError(f"Expected BOOT_SUCCESS (0x{BOOT_SUCCESS:08x}), got 0x{op:08x}")
    dt = time.monotonic() - t0
    sys.stderr.write(f" done ({dt:.2f}s)! Entering live interactive UART mode.\n")
    sys.stderr.flush()


def interactive_console(fd: int, echo_keys: bool = False) -> None:
    """Bidirectional raw-mode keyboard <-> Pi UART bridge. Exit on Ctrl-C or Ctrl-]."""
    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    is_tty = os.isatty(stdin_fd)
    old_attrs = termios.tcgetattr(stdin_fd) if is_tty else None

    sys.stderr.write(
        "[pi_play] Live UART keyboard ACTIVE (no Enter needed; arrow Up/Down -> W/S; Ctrl-C or Ctrl-] to quit)\r\n"
    )
    sys.stderr.flush()

    esc_buf = bytearray()
    try:
        if is_tty:
            tty.setraw(stdin_fd)
        while True:
            rlist = [fd, stdin_fd]
            ready, _, _ = select.select(rlist, [], [], 0.1)

            if fd in ready:
                try:
                    data = os.read(fd, 4096)
                except BlockingIOError:
                    data = b""
                if data:
                    # Normalize lone LF -> CRLF when stdout is in raw terminal mode
                    if is_tty:
                        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                    os.write(stdout_fd, data)

            if stdin_fd in ready:
                try:
                    kdata = os.read(stdin_fd, 64)
                except BlockingIOError:
                    kdata = b""
                if not kdata:
                    break
                for b in kdata:
                    # Ctrl-C (0x03) or Ctrl-] (0x1D) exits cleanly
                    if b in (0x03, 0x1D):
                        return
                    # Handle ANSI arrow escape sequences (\x1b[A -> 'w', \x1b[B -> 's')
                    if esc_buf:
                        esc_buf.append(b)
                        if len(esc_buf) == 2 and b != ord("["):
                            _write_all(fd, bytes(esc_buf), timeout=2.0)
                            esc_buf.clear()
                        elif len(esc_buf) == 3:
                            if b == ord("A"):
                                out = b"w"
                            elif b == ord("B"):
                                out = b"s"
                            elif b == ord("C"):
                                out = b"k"
                            elif b == ord("D"):
                                out = b"i"
                            else:
                                out = bytes(esc_buf)
                            _write_all(fd, out, timeout=2.0)
                            if echo_keys:
                                os.write(stdout_fd, f"[KEY->{out!r}]\r\n".encode("ascii"))
                            esc_buf.clear()
                        continue
                    if b == 0x1B:
                        esc_buf.append(b)
                        continue
                    out = bytes([b])
                    _write_all(fd, out, timeout=2.0)
                    if echo_keys:
                        os.write(stdout_fd, f"[KEY->{out!r}]\r\n".encode("ascii"))
    finally:
        if old_attrs is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_attrs)
        sys.stderr.write("\n[pi_play] Exited interactive console.\n")
        sys.stderr.flush()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Flash (optional) and open a live bidirectional raw-mode UART terminal for Pi Zero H.264 demos."
    )
    ap.add_argument("binary", nargs="?", help="Optional bare-metal .bin to upload via simple_boot before attaching")
    ap.add_argument("--tty", help="Serial device path (auto-detected if omitted)")
    ap.add_argument("--baud", type=int, default=115200, help="UART baud rate (default: 115200)")
    ap.add_argument("--no-power-cycle", action="store_true", help="Do not auto power-cycle Pi before flashing")
    ap.add_argument("--echo-keys", action="store_true", help="Print sent keystrokes locally for debugging")
    args = ap.parse_args()

    dev = args.tty or find_tty()
    if not dev:
        sys.stderr.write("[pi_play] ERROR: No USB serial device found (/dev/cu.usbserial* or /dev/ttyUSB*).\n")
        return 1

    if args.binary:
        if not os.path.exists(args.binary):
            sys.stderr.write(f"[pi_play] ERROR: Binary not found: {args.binary}\n")
            return 1
        if not args.no_power_cycle:
            if not power.ensure_ready(dev):
                sys.stderr.write(
                    f"[pi_play] Bootloader not yet heard on {dev}; power-cycle the Pi now if it is already running...\n"
                )
                sys.stderr.flush()

    fd = open_serial(dev, baud=args.baud)
    try:
        if args.binary:
            simple_boot_flash(fd, args.binary)
        else:
            sys.stderr.write(f"[pi_play] Attached to {dev} at {args.baud} baud.\n")
            sys.stderr.flush()
        interactive_console(fd, echo_keys=args.echo_keys)
    finally:
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
