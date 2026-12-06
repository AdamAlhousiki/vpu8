"""Run H.264 silicon programs on the real Raspberry Pi Zero W (bare metal)."""
from __future__ import annotations

import glob
import os
import pty
import re
import select
import shutil
import subprocess
import tempfile
import termios
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import power

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNTIME_DIR = os.path.join(ROOT_DIR, "pi", "runtime")


class PiError(Exception):
    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


def find_tty() -> Optional[str]:
    env = os.environ.get("VPU8_TTY") or os.environ.get("PITON_TTY")
    if env:
        return env
    devs = sorted(glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/ttyUSB*"))
    return devs[0] if devs else None


def find_bootloader() -> Optional[str]:
    for name in (os.environ.get("VPU8_BOOTLOADER"), "my-install", "pi-install"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def libpi_root() -> Optional[str]:
    for var in ("CS240LX_2025_PATH", "CS340LX_2026_PATH", "CS140E_2025_PATH"):
        path = os.environ.get(var)
        if path and os.path.exists(os.path.join(path, "libpi", "mk", "Makefile.robust-v2")):
            return path.rstrip("/")
    default = "/Users/adamalhusaiki/Desktop/CS240LX/cs240lx-25spr"
    if os.path.exists(os.path.join(default, "libpi", "mk", "Makefile.robust-v2")):
        return default
    return None


def pi_available() -> bool:
    return find_tty() is not None and find_bootloader() is not None and libpi_root() is not None


def _lz_encode(data: bytes) -> bytes:
    """Compact LZSS encoder with 0xA5 escape (literal 0xA5 -> A5 00; match -> A5 (len-3) dist_lo dist_hi)."""
    ESC = 0xA5
    n = len(data)
    out = bytearray()
    head: dict[bytes, int] = {}
    i = 0
    while i < n:
        if i + 5 <= n:
            key4 = data[i : i + 4]
            prev = head.get(key4, -1)
            head[key4] = i
            if prev >= 0 and i - prev <= 65535 and data[prev + 4] == data[i + 4]:
                dist = i - prev
                mlen = 5
                max_len = min(258, n - i)
                while mlen < max_len and data[prev + (mlen % dist)] == data[i + mlen]:
                    mlen += 1
                out.append(ESC)
                out.append(mlen - 3)
                out.append(dist & 0xFF)
                out.append((dist >> 8) & 0xFF)
                for j in range(i + 1, min(i + mlen, n - 3), 4):
                    head[data[j : j + 4]] = j
                i += mlen
                continue
        b = data[i]
        if b == ESC:
            out.append(ESC)
            out.append(0)
        else:
            out.append(b)
        i += 1
    return bytes(out)


def _c_bytes(name: str, data: bytes) -> str:
    lines = []
    for i in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in data[i : i + 16]) + ",")
    return f"static const uint8_t {name}[{max(len(data), 1)}] = {{\n" + "\n".join(lines or ["    0"]) + "\n};\n"


@dataclass
class PiH264Result:
    width: int
    height: int
    stride: int
    slice_h: int
    frames_out: int
    elapsed_us: int
    fnv1a: int
    y_plane: Optional[np.ndarray] = None
    sampled_bits: Optional[list[int]] = None
    log: str = ""


class PiH264Runner:
    def __init__(self, tty: Optional[str] = None, timeout: float = 90.0, keep: bool = False) -> None:
        self.tty = tty or find_tty()
        self.bootloader = find_bootloader()
        self.root = libpi_root()
        self.timeout = timeout
        self.keep = keep
        if not (self.tty and self.bootloader and self.root):
            raise PiError("Raspberry Pi setup missing (need USB serial, my-install, and CS240LX_2025_PATH)")

    def _run_bootloader(self, binary: str) -> tuple[str, bool]:
        """Run `my-install` under a pty so buffered UART output arrives live even on panic/timeout."""
        assert self.bootloader and self.tty
        master_fd, slave_fd = pty.openpty()
        proc: Optional[subprocess.Popen[bytes]] = None
        chunks: list[bytes] = []
        timed_out = False
        try:
            try:
                attrs = termios.tcgetattr(slave_fd)
                attrs[1] &= ~termios.OPOST
                attrs[3] &= ~(termios.ECHO | termios.ICANON)
                termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
            except termios.error:
                pass
            proc = subprocess.Popen(
                [self.bootloader, self.tty, binary],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                close_fds=True,
            )
            os.close(slave_fd)
            slave_fd = -1
            tail = b""
            start = time.monotonic()
            while True:
                remaining = self.timeout - (time.monotonic() - start)
                if remaining <= 0:
                    timed_out = True
                    break
                ready, _, _ = select.select([master_fd], [], [], min(1.0, remaining))
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                try:
                    chunk = os.read(master_fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                chunks.append(chunk)
                markers = tail + chunk
                if any(
                    m in markers
                    for m in (b"VPU8_DONE", b"PANIC", b"Expected GET_CODE", b"pi exited")
                ):
                    time.sleep(0.05)
                    while True:
                        r2, _, _ = select.select([master_fd], [], [], 0.0)
                        if not r2:
                            break
                        try:
                            extra = os.read(master_fd, 65536)
                        except OSError:
                            break
                        if not extra:
                            break
                        chunks.append(extra)
                    break
                tail = markers[-32:]
        finally:
            if slave_fd >= 0:
                try:
                    os.close(slave_fd)
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            try:
                os.close(master_fd)
            except OSError:
                pass
        log = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
        return log, timed_out

    def run(
        self,
        width: int,
        height: int,
        init_bytes: bytes,
        loop_bytes: bytes = b"",
        loop_repeats: int = 0,
        sample_coords: Optional[list[tuple[int, int]]] = None,
        dump_full: bool = True,
        target_frame: int = -1,
    ) -> PiH264Result:
        """Boot Frame 0 (`init_bytes`) and loop `loop_bytes` `loop_repeats` times on Pi Zero H.264 silicon."""
        init_rle = _lz_encode(init_bytes)
        loop_rle = _lz_encode(loop_bytes) if loop_bytes else b""

        coords_c = ""
        num_coords = 0
        if sample_coords is not None:
            num_coords = len(sample_coords)
            pairs = ", ".join(f"{{{x}, {y}}}" for x, y in sample_coords)
            coords_c = f"static const uint16_t sample_xy[{max(num_coords, 1)}][2] = {{ {pairs or '{0, 0}'} }};\n"
        else:
            coords_c = "static const uint16_t sample_xy[1][2] = { {0, 0} };\n"

        src = f"""#include "rpi.h"
#include "memmap.h"
#include "h264_engine.h"
#include "lz.h"
#include <string.h>

#define NUM_COORDS {num_coords}u
#define EXPECT_W {width}u
#define EXPECT_H {height}u
{_c_bytes("init_rle", init_rle)}
{_c_bytes("loop_rle", loop_rle)}
{coords_c}

static h264_engine_t eng;
static uint32_t last_w, last_h, last_stride, last_slice_h, last_fnv;
static int target_seen;
static uint8_t *captured_y;
static uint8_t *captured_samples;

static void on_frame(const uint8_t *y, uint32_t stride, uint32_t slice_h,
                     uint32_t w, uint32_t h, uint32_t frame_idx, void *ud) {{
    (void)ud;
    int tgt = {target_frame};
    if (tgt >= 0 && (int)frame_idx != tgt) return;
    if (w != EXPECT_W || h != EXPECT_H || stride < w)
        panic("unexpected geometry %ux%u stride=%u\\n", w, h, stride);
    target_seen = 1;
    last_w = w; last_h = h; last_stride = stride; last_slice_h = slice_h;
    uint32_t hash = 2166136261u;
    for (uint32_t row = 0; row < h; row++) {{
        const uint8_t *r = y + row * stride;
        for (uint32_t col = 0; col < w; col++) {{
            hash ^= r[col];
            hash *= 16777619u;
        }}
        if (captured_y) memcpy(captured_y + row * w, r, w);
    }}
    last_fnv = hash;
#if {num_coords} > 0
    if (captured_samples) {{
        for (uint32_t i = 0; i < NUM_COORDS; i++) {{
            uint32_t sx = sample_xy[i][0], sy = sample_xy[i][1];
            if (sx >= w || sy >= h) panic("sample coord out of bounds\\n");
            captured_samples[i] = y[sy * stride + sx];
        }}
    }}
#endif
}}

void notmain(void) {{
    uint32_t vc_base, vc_size;
    if (mbox_vc_mem(&vc_base, &vc_size) || vc_base < 24u * 1024u * 1024u)
        panic("vc_mem invalid\\n");
    uintptr_t hs = ((uintptr_t)__heap_start__ + 4095u) & ~4095u;
    if (hs < 1024u * 1024u) hs = 1024u * 1024u;
    kmalloc_init_set_start((void *)hs, 16u * 1024u * 1024u);

    uint32_t init_len = {len(init_bytes)}u;
    uint32_t loop_len = {len(loop_bytes)}u;
    uint8_t *init_buf = kmalloc_notzero(init_len ? init_len : 4u);
    if (init_len && vpu8_lz_decode(init_rle, {len(init_rle)}u, init_buf, init_len) != init_len)
        panic("init lz decode failed\\n");

    uint8_t *loop_buf = NULL;
    if (loop_len) {{
        loop_buf = kmalloc_notzero(loop_len);
        if (vpu8_lz_decode(loop_rle, {len(loop_rle)}u, loop_buf, loop_len) != loop_len)
            panic("loop lz decode failed\\n");
    }}

    if ({1 if dump_full else 0})
        captured_y = kmalloc_notzero({width}u * {height}u);
#if {num_coords} > 0
    captured_samples = kmalloc_notzero(NUM_COORDS);
#endif

    int rc = h264_engine_init(&eng, {width}u, {height}u, on_frame, NULL);
    if (rc < 0) panic("h264_engine_init failed: %d\\n", rc);

    uint32_t t0 = timer_get_usec();
    rc = h264_engine_run_loop(&eng, init_buf, init_len, loop_buf, loop_len, {loop_repeats}u);
    uint32_t dt = timer_get_usec() - t0;
    if (rc < 0) panic("h264_engine_run_loop failed: %d\\n", rc);
    if (!target_seen) panic("target frame not decoded\\n");

    printk("VPU8_RES: W=%u H=%u STRIDE=%u SLICE_H=%u FRAMES=%u ELAPSED_US=%u FNV1A=%x\\n",
           last_w, last_h, last_stride, last_slice_h, eng.frames_out, dt, last_fnv);

    if (captured_y) {{
        printk("VPU8_Y_BEGIN\\n");
        uint32_t total = last_w * last_h;
        for (uint32_t i = 0; i < total; i++) {{
            uint8_t v = captured_y[i];
            static const char hx[] = "0123456789abcdef";
            uart_put8(hx[v >> 4]);
            uart_put8(hx[v & 0xf]);
            if ((i & 63u) == 63u) uart_put8('\\n');
        }}
        if (total & 63u) uart_put8('\\n');
        printk("VPU8_Y_END\\n");
    }}
#if {num_coords} > 0
    if (captured_samples) {{
        printk("VPU8_SAMPLES_BEGIN\\n");
        for (uint32_t i = 0; i < NUM_COORDS; i++) {{
            uint8_t v = captured_samples[i];
            static const char hx[] = "0123456789abcdef";
            uart_put8(hx[v >> 4]);
            uart_put8(hx[v & 0xf]);
            if ((i & 63u) == 63u) uart_put8('\\n');
        }}
        if (NUM_COORDS & 63u) uart_put8('\\n');
        printk("VPU8_SAMPLES_END\\n");
    }}
#endif
    printk("VPU8_DONE\\n");
    clean_reboot();
}}
"""
        makefile = f"""CS240LX_2025_PATH ?= {self.root}
ifeq ($(VPU8_READONLY_INPUTS),)
.DEFAULT_GOAL := all
.PHONY: all $(MAKECMDGOALS)
all $(filter-out all,$(MAKECMDGOALS)):
\t$(MAKE) VPU8_READONLY_INPUTS=1 --old-file=$(CS240LX_2025_PATH)/libpi/libpi.a --old-file=$(CS240LX_2025_PATH)/libpi/staff-start.o $(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)
else
PROGS = main.c
COMMON_SRC = mbox.c vchiq.c mmal.c h264_engine.c
BOOTLOADER = {os.path.basename(self.bootloader)}
OPT_LEVEL = -O3
RUN = 0
CFLAGS_EXTRA += -std=gnu11 -Wextra -Wno-unused-parameter -I.
include $(CS240LX_2025_PATH)/libpi/mk/Makefile.robust-v2
endif
"""
        workdir = tempfile.mkdtemp(prefix="vpu8-pi-")
        try:
            for fn in ("mbox.h", "mbox.c", "vchiq.h", "vchiq.c", "mmal-wire.h", "mmal.h", "mmal.c", "h264_engine.h", "h264_engine.c", "lz.h"):
                shutil.copy(os.path.join(RUNTIME_DIR, fn), os.path.join(workdir, fn))
            with open(os.path.join(workdir, "main.c"), "w") as f:
                f.write(src)
            with open(os.path.join(workdir, "Makefile"), "w") as f:
                f.write(makefile)

            env = dict(os.environ, CS240LX_2025_PATH=self.root)
            build = subprocess.run(["make"], cwd=workdir, env=env, capture_output=True, text=True)
            if build.returncode != 0:
                raise PiError(f"make failed:\n{build.stdout}\n{build.stderr}")

            if not power.ensure_ready(self.tty):
                raise PiError(f"Pi bootloader not listening on {self.tty}")

            log = ""
            for attempt in range(2):
                log, timed_out = self._run_bootloader(os.path.join(workdir, "main.bin"))
                if "VPU8_DONE" in log:
                    break
                if attempt == 0 and "PANIC" not in log and (
                    "Expected GET_CODE" in log or timed_out or "pi exited" not in log
                ):
                    power.cycle(self.tty)
                    continue
                if timed_out:
                    raise PiError(f"Pi run timed out after {self.timeout}s:\n{log}", log=log)
                break
            if "VPU8_DONE" not in log:
                raise PiError(f"Pi did not reach VPU8_DONE:\n{log}", log=log)

            m = re.search(
                r"VPU8_RES:\s+W=(\d+)\s+H=(\d+)\s+STRIDE=(\d+)\s+SLICE_H=(\d+)\s+FRAMES=(\d+)\s+ELAPSED_US=(\d+)\s+FNV1A=(?:0x)?([0-9a-fA-F]+)",
                log,
            )
            if not m:
                raise PiError(f"Missing VPU8_RES line in log:\n{log}", log=log)
            rw, rh, rstride, rslice_h, rframes, relapsed, rfnv = (
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6)),
                int(m.group(7), 16),
            )

            y_plane = None
            if dump_full:
                ym = re.search(r"VPU8_Y_BEGIN\s+(.*?)\s+VPU8_Y_END", log, re.S)
                if not ym:
                    raise PiError("Missing VPU8_Y_BEGIN..END", log=log)
                raw = bytes.fromhex(re.sub(r"\s+", "", ym.group(1)))
                y_plane = np.frombuffer(raw, dtype=np.uint8).reshape(rh, rw).copy()

            sampled_bits = None
            if sample_coords is not None:
                sm = re.search(r"VPU8_SAMPLES_BEGIN\s+(.*?)\s+VPU8_SAMPLES_END", log, re.S)
                if not sm:
                    raise PiError("Missing VPU8_SAMPLES_BEGIN..END", log=log)
                raw_s = bytes.fromhex(re.sub(r"\s+", "", sm.group(1)))
                sampled_bits = [1 if b >= 64 else 0 for b in raw_s]

            return PiH264Result(
                width=rw,
                height=rh,
                stride=rstride,
                slice_h=rslice_h,
                frames_out=rframes,
                elapsed_us=relapsed,
                fnv1a=rfnv,
                y_plane=y_plane,
                sampled_bits=sampled_bits,
                log=log,
            )
        finally:
            if not self.keep:
                shutil.rmtree(workdir, ignore_errors=True)
