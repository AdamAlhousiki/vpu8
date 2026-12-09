"""Universal Cross-Vendor Live Migration for 32-Bit RISC-V (RV32E) in H.264.

Supports bit-exact checkpointing, serialization (200-byte binary & CRC32 UART frames),
and live resumption across:
  - FFmpeg software H.264 decoder
  - Apple Silicon Hardware Media Engine (VideoToolbox via tools/vt_decode)
  - Raspberry Pi Zero VideoCore IV Hardware VPU (MMAL ril.video_decode)
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from vpu8.h264 import encode_idr_ipcm_frame, encode_pps_nal, encode_sps_nal

from .core import RV32Netlist, RV32Program

RV32_NUM_STATE_BITS = 1595
RV32_CKPT_BYTES = (RV32_NUM_STATE_BITS + 7) // 8  # 200 bytes

FFMPEG_BIN = (
    "/opt/homebrew/bin/ffmpeg"
    if os.path.exists("/opt/homebrew/bin/ffmpeg")
    else shutil.which("ffmpeg")
)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_VT_BIN = os.path.join(_REPO_ROOT, "tools", "vt_decode")

_UART_FRAME_RE = re.compile(
    r"RV32_CKPT_BEGIN\s+(\d+)\s+([0-9A-Fa-f]{400})\s+([0-9A-Fa-f]{8})\s+RV32_CKPT_END"
)
_VT_HW_RE = re.compile(r"VT_HW_ACCEL=([01])")
_VT_DONE_RE = re.compile(
    r"VT_DONE:\s+frames=(\d+)\s+hw_accel=([01])\s+width=(\d+)\s+height=(\d+)\s+"
    r"elapsed_ms=([0-9.]+)\s+fps=([0-9.]+)"
)


def fnv1a_64_bytes(data: bytes | memoryview) -> int:
    """Compute 64-bit FNV-1a hash matching tools/vt_decode.m."""
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    prime = 0x100000001B3
    for b in data:
        h ^= b
        h = (h * prime) & mask
    return h


def fnv1a_64_y(y_plane: np.ndarray) -> str:
    """Compute 16-hex-char 64-bit FNV-1a digest of a 2D uint8 Y plane."""
    arr = np.ascontiguousarray(y_plane, dtype=np.uint8)
    return f"{fnv1a_64_bytes(arr.tobytes()):016x}"


@dataclass
class RV32Checkpoint:
    """Complete architectural + microarchitectural 1,595-bit RV32E CPU snapshot."""

    state_bits: list[int]
    tick: int = 0
    source: str = "unknown"

    def __post_init__(self) -> None:
        if len(self.state_bits) != RV32_NUM_STATE_BITS:
            raise ValueError(
                f"Expected {RV32_NUM_STATE_BITS} state bits, got {len(self.state_bits)}"
            )
        self.state_bits = [1 if b else 0 for b in self.state_bits]
        self.tick = int(self.tick)

    def to_bytes(self) -> bytes:
        """Pack all 1,595 state bits LSB-first into exactly 200 bytes."""
        buf = bytearray(RV32_CKPT_BYTES)
        for s_idx, bit in enumerate(self.state_bits):
            if bit:
                buf[s_idx >> 3] |= 1 << (s_idx & 7)
        return bytes(buf)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        tick: int = 0,
        source: str = "unknown",
    ) -> RV32Checkpoint:
        """Unpack 200 LSB-first bytes into a 1,595-bit RV32Checkpoint."""
        if len(data) != RV32_CKPT_BYTES:
            raise ValueError(
                f"Expected {RV32_CKPT_BYTES} checkpoint bytes, got {len(data)}"
            )
        bits = [
            (data[s_idx >> 3] >> (s_idx & 7)) & 1
            for s_idx in range(RV32_NUM_STATE_BITS)
        ]
        return cls(state_bits=bits, tick=tick, source=source)

    def crc32(self) -> int:
        """Compute standard IEEE 802.3 CRC-32 of the 200-byte packed checkpoint."""
        return zlib.crc32(self.to_bytes()) & 0xFFFFFFFF

    def to_uart_frame(self) -> str:
        """Format checkpoint as an ASCII UART transfer frame with IEEE CRC32."""
        raw = self.to_bytes()
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        return f"RV32_CKPT_BEGIN {self.tick} {raw.hex().upper()} {crc:08X} RV32_CKPT_END"

    @classmethod
    def from_uart_frame(
        cls,
        line: str,
        source: str = "pi-videocore4",
    ) -> RV32Checkpoint:
        """Parse and CRC32-verify an RV32_CKPT_BEGIN ... RV32_CKPT_END UART line."""
        m = _UART_FRAME_RE.search(line)
        if not m:
            raise ValueError(f"Malformed RV32 checkpoint UART frame: {line[:80]!r}")
        tick = int(m.group(1))
        raw = bytes.fromhex(m.group(2))
        expected_crc = int(m.group(3), 16)
        actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"RV32 checkpoint CRC32 mismatch: got 0x{actual_crc:08X}, "
                f"expected 0x{expected_crc:08X}"
            )
        return cls.from_bytes(raw, tick=tick, source=source)

    def to_restore_payload(self) -> str:
        """Return the 408-char hex payload (400-char state + 8-char CRC32) for Pi [L] restore."""
        raw = self.to_bytes()
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        return f"{raw.hex().upper()}{crc:08X}"

    def to_restore_cmd(self) -> str:
        """Return full UART restore command string: L<400-hex><8-hex-crc>\\n."""
        return f"L{self.to_restore_payload()}\n"

    def decode(self, netlist: RV32Netlist) -> tuple[list[int], list[int], dict[str, int]]:
        """Decode un-rotated 32-word RAM, 16 RV32E registers, and control metadata."""
        return netlist.decode_state(self.state_bits)


def checkpoint_from_y(
    prog: RV32Program,
    y_plane: np.ndarray,
    tick: int = 0,
    source: str = "unknown",
) -> RV32Checkpoint:
    """Sample all 1,595 raw flip-flop bits from a decoded 640x480 Y plane."""
    num_state = prog.netlist.num_state_bits
    bits = [0] * num_state
    for s_idx in range(num_state):
        gx, gy = prog.state_coords[s_idx]
        if int(y_plane[gy * 8 + 4, gx * 8 + 4]) >= 64:
            bits[s_idx] = 1
    return RV32Checkpoint(state_bits=bits, tick=tick, source=source)


def render_checkpoint_planes(
    prog: RV32Program,
    ckpt: RV32Checkpoint,
    color_tint: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Render all 1,595 checkpoint state bits into Y (and optional tinted Cb/Cr) planes."""
    y = np.zeros((prog.height, prog.width), dtype=np.uint8)
    for s_idx, bit in enumerate(ckpt.state_bits):
        gx, gy = prog.state_coords[s_idx]
        y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = 127 if bit else 0

    cb = None
    cr = None
    if color_tint:
        cb = np.full((prog.height // 2, prog.width // 2), 128, dtype=np.uint8)
        cr = np.full((prog.height // 2, prog.width // 2), 128, dtype=np.uint8)
        for name, s_list in prog.netlist.state_layout.items():
            if name.startswith("RAM_"):
                c_cb, c_cr = (146, 112)
            elif name.startswith("X"):
                c_cb, c_cr = (106, 148)
            else:
                c_cb, c_cr = (118, 114)
            for s_idx in s_list:
                gx, gy = prog.state_coords[s_idx]
                cb[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cb
                cr[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cr
    return y, cb, cr


def resume_boot_frame(
    prog: RV32Program,
    ckpt: RV32Checkpoint,
    color_tint: bool = True,
) -> bytes:
    """Render an arbitrary mid-execution RV32Checkpoint into SPS + PPS + IDR Frame 0 I_PCM."""
    y, cb, cr = render_checkpoint_planes(prog, ckpt, color_tint=color_tint)
    idr = encode_idr_ipcm_frame(
        prog.sps,
        y,
        cb_plane=cb,
        cr_plane=cr,
        frame_num=0,
        poc_lsb=0,
        pps=prog.pps,
    )
    return encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + idr


def run_on_ffmpeg(
    prog: RV32Program,
    init_bytes: bytes,
    ticks: int,
) -> tuple[np.ndarray, float]:
    """Execute `ticks` clock cycles from `init_bytes` on FFmpeg and return (final_y, elapsed_s)."""
    if FFMPEG_BIN is None:
        raise FileNotFoundError("ffmpeg binary not found")
    if ticks < 0:
        raise ValueError(f"ticks must be >= 0, got {ticks}")

    last_frame = ticks * prog.loop_frames
    t0 = time.perf_counter()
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
    try:
        proc.stdin.write(init_bytes)
        if ticks > 0:
            chunk_ticks = 64
            chunk = prog.loop_bytes * chunk_ticks
            full_chunks, rem = divmod(ticks, chunk_ticks)
            for _ in range(full_chunks):
                proc.stdin.write(chunk)
            if rem:
                proc.stdin.write(prog.loop_bytes * rem)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    out = proc.stdout.read()
    err = proc.stderr.read()
    rc = proc.wait()
    elapsed = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(
            f"ffmpeg failed (rc={rc}): {err.decode('utf-8', errors='replace')}"
        )
    expected_y = prog.width * prog.height
    if len(out) < expected_y:
        raise RuntimeError(
            f"Expected >= {expected_y} bytes from ffmpeg, got {len(out)}"
        )
    y = np.frombuffer(out, dtype=np.uint8, count=expected_y).reshape(
        prog.height, prog.width
    ).copy()
    return y, elapsed


def run_on_ffmpeg_with_hashes(
    prog: RV32Program,
    init_bytes: bytes,
    ticks: int,
) -> tuple[np.ndarray, list[tuple[int, str]], float]:
    """Decode all frames on FFmpeg, computing per-frame FNV-1a 64-bit hashes of every Y plane."""
    if FFMPEG_BIN is None:
        raise FileNotFoundError("ffmpeg binary not found")
    if ticks < 0:
        raise ValueError(f"ticks must be >= 0, got {ticks}")

    total_frames = 1 + ticks * prog.loop_frames
    y_bytes = prog.width * prog.height
    frame_bytes = y_bytes * 3 // 2

    t0 = time.perf_counter()
    proc = subprocess.Popen(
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
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    with tempfile.TemporaryFile() as tmp_in:
        tmp_in.write(init_bytes)
        if ticks > 0:
            chunk_ticks = 64
            chunk = prog.loop_bytes * chunk_ticks
            full_chunks, rem = divmod(ticks, chunk_ticks)
            for _ in range(full_chunks):
                tmp_in.write(chunk)
            if rem:
                tmp_in.write(prog.loop_bytes * rem)
        tmp_in.flush()
        stream_size = tmp_in.tell()
        tmp_in.seek(0)
        stream_data = tmp_in.read(stream_size)

    out, err = proc.communicate(input=stream_data)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (rc={proc.returncode}): {err.decode('utf-8', errors='replace')}"
        )

    n_frames = len(out) // frame_bytes
    if n_frames != total_frames:
        raise RuntimeError(
            f"Expected {total_frames} frames from ffmpeg, got {n_frames}"
        )

    hashes: list[tuple[int, str]] = []
    mv = memoryview(out)
    for i in range(n_frames):
        off = i * frame_bytes
        digest = fnv1a_64_bytes(mv[off : off + y_bytes])
        hashes.append((i, f"{digest:016x}"))

    last_off = (n_frames - 1) * frame_bytes
    final_y = np.frombuffer(
        out, dtype=np.uint8, count=y_bytes, offset=last_off
    ).reshape(prog.height, prog.width).copy()
    return final_y, hashes, elapsed


def run_on_videotoolbox(
    prog: RV32Program,
    init_bytes: bytes,
    ticks: int,
    require_hw: bool = True,
    collect_hashes: bool = False,
    vt_bin: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute `ticks` clock cycles from `init_bytes` on Apple Silicon VideoToolbox."""
    if ticks < 0:
        raise ValueError(f"ticks must be >= 0, got {ticks}")

    bin_path = vt_bin or DEFAULT_VT_BIN
    if not os.path.exists(bin_path):
        raise FileNotFoundError(
            f"VideoToolbox decoder binary not found at {bin_path}. "
            "Build it with: clang -O2 -Wall -Wextra -Werror -fobjc-arc tools/vt_decode.m "
            "-framework VideoToolbox -framework CoreMedia -framework CoreVideo "
            "-framework Foundation -o tools/vt_decode"
        )

    with tempfile.TemporaryDirectory(prefix="rv32_vt_") as tmpdir:
        stream_path = os.path.join(tmpdir, "stream.h264")
        out_y_path = os.path.join(tmpdir, "final_y.bin")
        hashes_path = os.path.join(tmpdir, "hashes.txt")

        with open(stream_path, "wb") as f:
            f.write(init_bytes)
            if ticks > 0:
                chunk_ticks = 64
                chunk = prog.loop_bytes * chunk_ticks
                full_chunks, rem = divmod(ticks, chunk_ticks)
                for _ in range(full_chunks):
                    f.write(chunk)
                if rem:
                    f.write(prog.loop_bytes * rem)

        cmd = [
            bin_path,
            "--in",
            stream_path,
            "--out-y",
            out_y_path,
            "--require-hw",
            "1" if require_hw else "0",
        ]
        if collect_hashes:
            cmd.extend(["--hashes", hashes_path])

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"vt_decode failed (rc={proc.returncode}):\n"
                f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
            )

        hw_m = _VT_HW_RE.search(proc.stdout)
        done_m = _VT_DONE_RE.search(proc.stdout)
        if not done_m:
            raise RuntimeError(
                f"Unexpected vt_decode output:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
            )

        frames = int(done_m.group(1))
        hw_accel = int(done_m.group(2))
        width = int(done_m.group(3))
        height = int(done_m.group(4))
        elapsed_ms = float(done_m.group(5))
        fps = float(done_m.group(6))

        expected_frames = 1 + ticks * prog.loop_frames
        if frames != expected_frames:
            raise RuntimeError(
                f"vt_decode frame count mismatch: got {frames}, expected {expected_frames}"
            )
        if width != prog.width or height != prog.height:
            raise RuntimeError(
                f"vt_decode dimensions {width}x{height} != expected {prog.width}x{prog.height}"
            )

        with open(out_y_path, "rb") as yf:
            raw_y = yf.read()
        expected_y = prog.width * prog.height
        if len(raw_y) != expected_y:
            raise RuntimeError(
                f"vt_decode final_y size {len(raw_y)} != expected {expected_y}"
            )
        y = np.frombuffer(raw_y, dtype=np.uint8, count=expected_y).reshape(
            prog.height, prog.width
        ).copy()

        hashes: list[tuple[int, str]] | None = None
        if collect_hashes:
            hashes = []
            with open(hashes_path) as hf:
                for line in hf:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        hashes.append((int(parts[0]), parts[1].lower()))

        info: dict[str, Any] = {
            "frames": frames,
            "hw_accel": bool(hw_accel),
            "hw_accel_reported": bool(int(hw_m.group(1))) if hw_m else bool(hw_accel),
            "width": width,
            "height": height,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": elapsed_ms / 1000.0,
            "wall_s": wall_s,
            "fps": fps,
            "hashes": hashes,
        }
        return y, info


def diff_silicon_backends(
    prog: RV32Program,
    init_bytes: bytes,
    ticks: int,
    require_hw: bool = True,
    frame_hashes: bool = False,
    vt_bin: str | None = None,
) -> dict[str, Any]:
    """Run the identical H.264 RISC-V stream on FFmpeg & Apple Silicon VideoToolbox and diff every bit."""
    total_frames = 1 + ticks * prog.loop_frames

    if frame_hashes:
        ff_y, ff_hashes, ff_s = run_on_ffmpeg_with_hashes(prog, init_bytes, ticks)
    else:
        ff_y, ff_s = run_on_ffmpeg(prog, init_bytes, ticks)
        ff_hashes = None

    vt_y, vt_info = run_on_videotoolbox(
        prog,
        init_bytes,
        ticks,
        require_hw=require_hw,
        collect_hashes=frame_hashes,
        vt_bin=vt_bin,
    )

    ff_ckpt = checkpoint_from_y(prog, ff_y, tick=ticks, source="ffmpeg")
    vt_ckpt = checkpoint_from_y(prog, vt_y, tick=ticks, source="apple-videotoolbox")

    ff_ram, ff_regs, ff_meta = ff_ckpt.decode(prog.netlist)
    vt_ram, vt_regs, vt_meta = vt_ckpt.decode(prog.netlist)

    y_diff = np.abs(ff_y.astype(np.int16) - vt_y.astype(np.int16))
    y_num_diff = int(np.count_nonzero(y_diff))
    y_max_diff = int(y_diff.max()) if y_diff.size else 0

    ff_final_hash = fnv1a_64_y(ff_y)
    vt_final_hash = fnv1a_64_y(vt_y)

    hash_mismatches: list[tuple[int, str, str]] = []
    if frame_hashes and ff_hashes is not None and vt_info["hashes"] is not None:
        vt_hashes = vt_info["hashes"]
        for (fi, fh), (vi, vh) in zip(ff_hashes, vt_hashes):
            if fi != vi or fh != vh:
                hash_mismatches.append((fi, fh, vh))

    return {
        "ticks": ticks,
        "frames": total_frames,
        "hw_accel": vt_info["hw_accel"],
        "ff_elapsed_s": ff_s,
        "ff_fps": total_frames / max(ff_s, 1e-9),
        "vt_elapsed_s": vt_info["elapsed_s"],
        "vt_fps": vt_info["fps"],
        "match_ram": ff_ram == vt_ram,
        "match_regs": ff_regs == vt_regs,
        "match_meta": ff_meta == vt_meta,
        "match_state_bits": ff_ckpt.state_bits == vt_ckpt.state_bits,
        "match_y_exact": y_num_diff == 0,
        "y_num_diff_pixels": y_num_diff,
        "y_max_abs_diff": y_max_diff,
        "ff_final_hash": ff_final_hash,
        "vt_final_hash": vt_final_hash,
        "frame_hash_mismatches": hash_mismatches,
        "ff_ram": ff_ram,
        "vt_ram": vt_ram,
        "ff_regs": ff_regs,
        "vt_regs": vt_regs,
        "ff_meta": ff_meta,
        "vt_meta": vt_meta,
        "ff_ckpt": ff_ckpt,
        "vt_ckpt": vt_ckpt,
    }
