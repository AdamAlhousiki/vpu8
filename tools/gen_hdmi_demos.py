#!/usr/bin/env python3
"""Generate LZSS-compressed C stream headers for standalone Wireworld & VPU-8 HDMI demos."""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.cpu import build_vpu8_netlist, compile_vpu8_program, make_fibonacci_program, make_mini_fib_program
from vpu8.h264 import encode_pps_nal, encode_sps_nal
from vpu8.runtime.pi import _lz_encode
from vpu8.wireworld import (
    WW_EMPTY,
    add_clock_loop,
    add_diode,
    blank_grid,
    build_wireworld_program,
    draw_wire_h,
    draw_wire_v,
)


def _c_array(name: str, data: bytes) -> str:
    lines = [
        "    " + ", ".join(f"0x{b:02x}" for b in data[i : i + 16]) + ","
        for i in range(0, len(data), 16)
    ]
    return f"static const uint8_t {name}[{len(data)}] = {{\n" + "\n".join(lines) + "\n};\n"


def make_hdmi_wireworld_circuit(w: int = 64, h: int = 32) -> object:
    """Visual 64x32 Wireworld silicon canvas with dual clocks, diodes, and bus lines."""
    g = blank_grid(w, h)
    # Row 1: fast 6x3 clock driving forward diode across top copper highway
    add_clock_loop(g, 2, 2, width=6, height=3)
    draw_wire_h(g, 8, 16, 3)
    add_diode(g, 17, 3, forward=True)
    draw_wire_h(g, 20, w - 3, 3)
    draw_wire_v(g, w - 3, 3, 9)
    draw_wire_h(g, 20, w - 3, 9)

    # Row 13: second 8x3 clock hitting a reverse diode (shows signal blocking!)
    add_clock_loop(g, 2, 13, width=8, height=3)
    draw_wire_h(g, 10, 16, 14)
    add_diode(g, 17, 14, forward=False)
    draw_wire_h(g, 20, w - 3, 14)

    # Row 21: wide 12x5 oscillator ring driving parallel forward tap branches
    add_clock_loop(g, 2, 21, width=12, height=5)
    draw_wire_h(g, 14, 24, 23)
    add_diode(g, 25, 23, forward=True)
    draw_wire_h(g, 28, w - 3, 23)
    draw_wire_v(g, 40, 23, 28)
    draw_wire_h(g, 40, w - 3, 28)
    assert g.shape == (h, w) and g.dtype.name == "uint8"
    return g


def generate_wireworld_header(out_path: str) -> None:
    grid_w, grid_h, cell = 64, 32, 4
    prog = build_wireworld_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
    grid0 = make_hdmi_wireworld_circuit(grid_w, grid_h)
    init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
    loop_bytes = prog.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)
    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define WW_WIDTH {grid_w * cell}u\n"
        f"#define WW_HEIGHT {grid_h * cell}u\n"
        f"#define WW_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define WW_INIT_LEN {len(init_bytes)}u\n"
        f"#define WW_LOOP_LEN {len(loop_bytes)}u\n\n"
        + _c_array("ww_init_lz", init_lz)
        + "\n"
        + _c_array("ww_loop_lz", loop_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(f"wrote {out_path}: init={len(init_bytes)} (lz {len(init_lz)}), loop={len(loop_bytes)} (lz {len(loop_lz)})")


def generate_vpu8_header(out_path: str, width: int, height: int) -> None:
    if width >= 1280:
        mem_size = 128
        img, _ = make_fibonacci_program(mem_size, count=10)
    else:
        mem_size = 64
        img, _ = make_mini_fib_program(mem_size, count=8)

    nl = build_vpu8_netlist(mem_size)
    prog = compile_vpu8_program(nl, width=width, height=height)
    init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
    loop_bytes = prog.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)

    def fmt_coords(name: str, bits: list[int]) -> str:
        pairs = ", ".join(
            f"{{{prog.state_coords[s][0] * 8 + 4}, {prog.state_coords[s][1] * 8 + 4}}}"
            for s in bits
        )
        return f"static const uint16_t {name}[{len(bits)}][2] = {{ {pairs} }};\n"

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define VPU8_WIDTH {width}u\n"
        f"#define VPU8_HEIGHT {height}u\n"
        f"#define VPU8_MEM_SIZE {mem_size}u\n"
        f"#define VPU8_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define VPU8_INIT_LEN {len(init_bytes)}u\n"
        f"#define VPU8_LOOP_LEN {len(loop_bytes)}u\n"
        f"#define VPU8_T_BITS {len(nl.state_layout['T'])}u\n\n"
        + _c_array("vpu8_init_lz", init_lz)
        + "\n"
        + _c_array("vpu8_loop_lz", loop_lz)
        + "\n"
        + fmt_coords("vpu8_pc_xy", nl.state_layout["PC"])
        + fmt_coords("vpu8_t_xy", nl.state_layout["T"])
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(f"wrote {out_path} ({width}x{height}): init={len(init_bytes)} (lz {len(init_lz)}), loop={len(loop_bytes)} (lz {len(loop_lz)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vpu8-width", type=int, default=320)
    ap.add_argument("--vpu8-height", type=int, default=240)
    args = ap.parse_args()
    generate_wireworld_header(os.path.join(ROOT, "pi", "firmware", "demo_wireworld_hdmi", "wireworld_stream.h"))
    generate_vpu8_header(
        os.path.join(ROOT, "pi", "firmware", "demo_vpu8_hdmi", "vpu8_stream.h"),
        width=args.vpu8_width,
        height=args.vpu8_height,
    )


if __name__ == "__main__":
    main()
