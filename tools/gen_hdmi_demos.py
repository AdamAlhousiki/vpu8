#!/usr/bin/env python3
"""Generate LZSS-compressed C stream headers for all 11 standalone HDMI silicon demos."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.ai_doom import compile_ai_doom_to_h264
from vpu8.cpu import (
    build_vpu8_netlist,
    compile_vpu8_cluster,
    compile_vpu8_program,
    make_counter_program,
    make_decrypt_program,
    make_mini_fib_program,
)
from vpu8.doom import DEFAULT_NUM_COLS, DUNGEON_MAP, compile_doom_to_h264
from vpu8.doom_wad import (
    DEFAULT_NUM_COLS as E1M1_DEFAULT_NUM_COLS,
    INPUT_NAMES as E1M1_INPUT_NAMES,
    RAY_STEPS as E1M1_RAY_STEPS,
    compile_e1m1_to_h264,
    get_default_e1m1_world,
)
from vpu8.h264 import (
    ebsp_to_rbsp,
    encode_idr_ipcm_frame,
    encode_pps_nal,
    encode_sps_nal,
    rbsp_to_ebsp,
    split_annex_b,
)
from vpu8.life import build_life_program, make_hdmi_life_world
from vpu8.nn import SHOWCASE_DIGITS, compile_nn_to_h264, get_pretrained_model
from vpu8.riscv import (
    RV32_CKPT_BYTES,
    RV32_NUM_STATE_BITS,
    RV32Checkpoint,
    build_rv32_netlist,
    compile_rv32_to_h264,
    make_rv32_decrypt,
    make_rv32_fibonacci,
    make_rv32_primes,
    render_checkpoint_planes,
    resume_boot_frame,
)
from vpu8.runtime.pi import _lz_encode
from vpu8.verilog import compile_verilog_to_h264, make_7seg_visual_layout
from vpu8.wireworld import build_wireworld_program, make_showcase_circuit


def _c_array(name: str, data: bytes) -> str:
    lines = [
        "    " + ", ".join(f"0x{b:02x}" for b in data[i : i + 16]) + ","
        for i in range(0, len(data), 16)
    ]
    return f"static const uint8_t {name}[{len(data)}] = {{\n" + "\n".join(lines) + "\n};\n"


def _fmt_coords(
    name: str,
    bits: list[int],
    state_coords: dict[int, tuple[int, int]],
    dim_macro: str | None = None,
) -> str:
    pairs = ", ".join(
        f"{{{state_coords[s][0] * 8 + 4}, {state_coords[s][1] * 8 + 4}}}"
        for s in bits
    )
    dim = dim_macro if dim_macro is not None else str(len(bits))
    return f"static const uint16_t {name}[{dim}][2] = {{ {pairs} }};\n"


def _assert_tape_layout(
    state_layout: dict[str, list[int]],
    state_coords: dict[int, tuple[int, int]],
    mem_size: int,
    w8: int,
) -> None:
    """Verify tape bit (byte_idx, bit_idx) sits strictly at linear cell s_idx = byte_idx*8 + bit_idx."""
    for byte_idx in range(mem_size):
        bits = state_layout[f"TAPE_{byte_idx}"]
        assert len(bits) == 8, f"TAPE_{byte_idx} expected 8 bits, got {len(bits)}"
        for bit_idx, s_idx in enumerate(bits):
            expected_s = byte_idx * 8 + bit_idx
            assert s_idx == expected_s, f"TAPE_{byte_idx}[{bit_idx}] s_idx={s_idx} != {expected_s}"
            expected_xy = (expected_s % w8, expected_s // w8)
            assert state_coords[s_idx] == expected_xy, (
                f"TAPE_{byte_idx}[{bit_idx}] coords={state_coords[s_idx]} != {expected_xy}"
            )


def generate_vpu8_header(out_path: str, width: int = 320, height: int = 240) -> None:
    mem_size = 64
    w8 = width // 8

    nl = build_vpu8_netlist(mem_size)
    prog = compile_vpu8_program(nl, width=width, height=height)
    _assert_tape_layout(nl.state_layout, prog.state_coords, mem_size, w8)

    num_state = sum(len(v) for v in nl.state_layout.values())
    tape_rows_px = ((mem_size * 8) // w8) * 8
    state_rows_px = ((num_state + w8 - 1) // w8) * 8

    # 3 selectable Frame-0 programs sharing the exact same hardware loop
    img_decrypt, decrypt_addr, decrypt_len = make_decrypt_program(
        mem_size, plaintext="DECODED BY H264!", key_init=73, key_step=29
    )
    fib_count = 8
    img_fib, fib_addr = make_mini_fib_program(mem_size, count=fib_count)
    cnt_target = 42
    img_counter, cnt_addr = make_counter_program(mem_size, target=cnt_target)

    sps_pps = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps)
    init_decrypt = sps_pps + prog.boot_frame(img_decrypt)
    init_fib = sps_pps + prog.boot_frame(img_fib)
    init_counter = sps_pps + prog.boot_frame(img_counter)
    loop_bytes = prog.loop_bytes

    init_decrypt_lz = _lz_encode(init_decrypt)
    init_fib_lz = _lz_encode(init_fib)
    init_counter_lz = _lz_encode(init_counter)
    loop_lz = _lz_encode(loop_bytes)
    max_init_len = max(len(init_decrypt), len(init_fib), len(init_counter))

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define VPU8_WIDTH {width}u\n"
        f"#define VPU8_HEIGHT {height}u\n"
        f"#define VPU8_MEM_SIZE {mem_size}u\n"
        f"#define VPU8_W8 {w8}u\n"
        f"#define VPU8_T_BITS {len(nl.state_layout['T'])}u\n"
        f"#define VPU8_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define VPU8_LOOP_LEN {len(loop_bytes)}u\n"
        f"#define VPU8_TAPE_ROWS_PX {tape_rows_px}u\n"
        f"#define VPU8_STATE_ROWS_PX {state_rows_px}u\n\n"
        f"#define VPU8_INIT_DECRYPT_LEN {len(init_decrypt)}u\n"
        f"#define VPU8_DECRYPT_ADDR {decrypt_addr}u\n"
        f"#define VPU8_DECRYPT_LEN {decrypt_len}u\n\n"
        f"#define VPU8_INIT_FIB_LEN {len(init_fib)}u\n"
        f"#define VPU8_FIB_ADDR {fib_addr}u\n"
        f"#define VPU8_FIB_COUNT {fib_count}u\n\n"
        f"#define VPU8_INIT_COUNTER_LEN {len(init_counter)}u\n"
        f"#define VPU8_CNT_ADDR {cnt_addr}u\n"
        f"#define VPU8_CNT_TARGET {cnt_target}u\n\n"
        f"#define VPU8_MAX_INIT_LEN {max_init_len}u\n"
        "#define VPU8_INIT_LEN VPU8_INIT_DECRYPT_LEN\n"
        "#define vpu8_init_lz vpu8_init_decrypt_lz\n\n"
        + _c_array("vpu8_init_decrypt_lz", init_decrypt_lz)
        + "\n"
        + _c_array("vpu8_init_fib_lz", init_fib_lz)
        + "\n"
        + _c_array("vpu8_init_counter_lz", init_counter_lz)
        + "\n"
        + _c_array("vpu8_loop_lz", loop_lz)
        + "\n"
        + _fmt_coords("vpu8_pc_xy", nl.state_layout["PC"], prog.state_coords)
        + _fmt_coords("vpu8_a_xy", nl.state_layout["A"], prog.state_coords)
        + _fmt_coords("vpu8_b_xy", nl.state_layout["B"], prog.state_coords)
        + _fmt_coords("vpu8_c_xy", nl.state_layout["C"], prog.state_coords)
        + _fmt_coords("vpu8_vala_xy", nl.state_layout["ValA"], prog.state_coords)
        + _fmt_coords("vpu8_t_xy", nl.state_layout["T"], prog.state_coords, dim_macro="VPU8_T_BITS")
        + _fmt_coords("vpu8_s_xy", nl.state_layout["S"], prog.state_coords)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}, {prog.loop_frames}f/tick):\n"
        f"  init_decrypt={len(init_decrypt)}B (lz {len(init_decrypt_lz)}B), "
        f"init_fib={len(init_fib)}B (lz {len(init_fib_lz)}B), "
        f"init_counter={len(init_counter)}B (lz {len(init_counter_lz)}B)\n"
        f"  loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_lz={len(init_decrypt_lz) + len(init_fib_lz) + len(init_counter_lz) + len(loop_lz)}B"
    )


def generate_wireworld_header(out_path: str) -> None:
    grid_w, grid_h, cell = 64, 32, 4
    prog = build_wireworld_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
    grid0 = make_showcase_circuit(grid_w, grid_h)
    init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
    loop_bytes = prog.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)
    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define WW_GRID_W {grid_w}u\n"
        f"#define WW_GRID_H {grid_h}u\n"
        f"#define WW_CELL_SIZE {cell}u\n"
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
    print(
        f"wrote {out_path} ({grid_w * cell}x{grid_h * cell}, {prog.loop_frames}f/tick):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_lz={len(init_lz) + len(loop_lz)}B"
    )


def generate_life_header(out_path: str) -> None:
    grid_w, grid_h, cell = 80, 48, 4
    prog = build_life_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
    grid0 = make_hdmi_life_world(grid_w, grid_h)
    init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
    loop_bytes = prog.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)
    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define LIFE_GRID_W {grid_w}u\n"
        f"#define LIFE_GRID_H {grid_h}u\n"
        f"#define LIFE_CELL_SIZE {cell}u\n"
        f"#define LIFE_WIDTH {grid_w * cell}u\n"
        f"#define LIFE_HEIGHT {grid_h * cell}u\n"
        f"#define LIFE_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define LIFE_INIT_LEN {len(init_bytes)}u\n"
        f"#define LIFE_LOOP_LEN {len(loop_bytes)}u\n\n"
        + _c_array("life_init_lz", init_lz)
        + "\n"
        + _c_array("life_loop_lz", loop_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({grid_w * cell}x{grid_h * cell}, {prog.loop_frames}f/tick):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_lz={len(init_lz) + len(loop_lz)}B"
    )


def generate_cluster_header(out_path: str) -> None:
    mem_size = 64
    cols, rows = 2, 2
    core_w, core_h = 320, 240
    w8 = core_w // 8

    cluster = compile_vpu8_cluster(
        mem_size=mem_size,
        cols=cols,
        rows=rows,
        core_width=core_w,
        core_height=core_h,
    )
    nl = cluster.netlist
    _assert_tape_layout(nl.state_layout, cluster.local_state_coords, mem_size, w8)

    num_state = sum(len(v) for v in nl.state_layout.values())
    tape_rows_px = ((mem_size * 8) // w8) * 8
    state_rows_px = ((num_state + w8 - 1) // w8) * 8

    # Boot 4 distinct programs simultaneously in Frame 0
    img_c0, c0_addr, c0_len = make_decrypt_program(
        mem_size, plaintext="CORE0: H264!", key_init=73, key_step=29
    )
    c1_count = 8
    img_c1, c1_addr = make_mini_fib_program(mem_size, count=c1_count)
    img_c2, c2_addr, c2_len = make_decrypt_program(
        mem_size, plaintext="CORE2: SIMD!", key_init=41, key_step=17
    )
    c3_target = 99
    img_c3, c3_addr = make_counter_program(mem_size, target=c3_target)

    init_bytes = (
        encode_sps_nal(cluster.sps)
        + encode_pps_nal(cluster.pps)
        + cluster.boot_frame([img_c0, img_c1, img_c2, img_c3])
    )
    loop_bytes = cluster.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)

    origins = ", ".join(
        f"{{{cx * core_w}, {cy * core_h}}}"
        for cy in range(rows)
        for cx in range(cols)
    )

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define CLUSTER_WIDTH {cluster.width}u\n"
        f"#define CLUSTER_HEIGHT {cluster.height}u\n"
        f"#define CLUSTER_COLS {cols}u\n"
        f"#define CLUSTER_ROWS {rows}u\n"
        f"#define CLUSTER_NUM_CORES {cluster.num_cores}u\n"
        f"#define CLUSTER_CORE_W {core_w}u\n"
        f"#define CLUSTER_CORE_H {core_h}u\n"
        f"#define CLUSTER_MEM_SIZE {mem_size}u\n"
        f"#define CLUSTER_W8 {w8}u\n"
        f"#define CLUSTER_T_BITS {len(nl.state_layout['T'])}u\n"
        f"#define CLUSTER_LOOP_FRAMES {cluster.loop_frames}u\n"
        f"#define CLUSTER_INIT_LEN {len(init_bytes)}u\n"
        f"#define CLUSTER_LOOP_LEN {len(loop_bytes)}u\n"
        f"#define CLUSTER_TAPE_ROWS_PX {tape_rows_px}u\n"
        f"#define CLUSTER_STATE_ROWS_PX {state_rows_px}u\n\n"
        f"#define CLUSTER_C0_ADDR {c0_addr}u\n"
        f"#define CLUSTER_C0_LEN {c0_len}u\n"
        f"#define CLUSTER_C1_ADDR {c1_addr}u\n"
        f"#define CLUSTER_C1_COUNT {c1_count}u\n"
        f"#define CLUSTER_C2_ADDR {c2_addr}u\n"
        f"#define CLUSTER_C2_LEN {c2_len}u\n"
        f"#define CLUSTER_C3_ADDR {c3_addr}u\n"
        f"#define CLUSTER_C3_TARGET {c3_target}u\n\n"
        f"static const uint16_t cluster_core_origin[{cluster.num_cores}][2] = {{ {origins} }};\n"
        + _fmt_coords("cluster_pc_xy", nl.state_layout["PC"], cluster.local_state_coords)
        + _fmt_coords("cluster_t_xy", nl.state_layout["T"], cluster.local_state_coords, dim_macro="CLUSTER_T_BITS")
        + _fmt_coords("cluster_s_xy", nl.state_layout["S"], cluster.local_state_coords)
        + "\n"
        + _c_array("cluster_init_lz", init_lz)
        + "\n"
        + _c_array("cluster_loop_lz", loop_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({cluster.width}x{cluster.height}, {cluster.num_cores} cores, {cluster.loop_frames}f/tick):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_lz={len(init_lz) + len(loop_lz)}B"
    )


def _fmt_cell_coords(name: str, coords: list[tuple[int, int]], cell: int = 8) -> str:
    half = cell // 2
    pairs = ", ".join(f"{{{gx * cell + half}, {gy * cell + half}}}" for gx, gy in coords)
    return f"static const uint16_t {name}[{len(coords)}][2] = {{ {pairs} }};\n"


def _fmt_col_cell_coords(
    name: str,
    coords: list[tuple[int, int]],
    num_cols: int,
    bits_per_col: int,
    cell: int = 8,
) -> str:
    assert len(coords) == num_cols * bits_per_col
    half = cell // 2
    rows: list[str] = []
    for c in range(num_cols):
        sl = coords[c * bits_per_col : (c + 1) * bits_per_col]
        pairs = ", ".join(f"{{{gx * cell + half}, {gy * cell + half}}}" for gx, gy in sl)
        rows.append(f"    {{ {pairs} }},")
    return (
        f"static const uint16_t {name}[{num_cols}][{bits_per_col}][2] = {{\n"
        + "\n".join(rows)
        + "\n};\n"
    )


def generate_pong_header(out_path: str, width: int = 320, height: int = 240) -> None:
    pong_path = os.path.join(ROOT, "examples", "verilog", "pong.v")
    with open(pong_path) as f:
        src = f.read()

    prog = compile_verilog_to_h264(src, width=width, height=height)
    tpl = prog.export_c_patch_template()

    assert prog.loop_frames == 32, f"Expected Pong loop_frames=32, got {prog.loop_frames}"
    assert prog.num_in_mbs == 2, f"Expected Pong num_in_mbs=2, got {prog.num_in_mbs}"
    assert tpl["nal_header"] == 0x41, f"Unexpected nal_header: {tpl['nal_header']:#x}"
    assert tpl["inter_ipcm_header"] == b"\x83\x10", f"Unexpected inter_ipcm_header: {tpl['inter_ipcm_header']!r}"
    assert tpl["rbsp_trailer"] == b"\x80", f"Unexpected rbsp_trailer: {tpl['rbsp_trailer']!r}"

    input_order = ["p1_up", "p1_dn", "p2_up", "p2_dn", "ai_en", "rst"]
    in_map: list[tuple[int, int]] = []
    for name in input_order:
        pins = tpl["input_signals"][name]
        assert len(pins) == 1, f"Expected 1-bit input {name}, got {pins}"
        pin_idx = pins[0]
        mb_off = pin_idx // 4
        quad = pin_idx % 4
        assert mb_off in (0, 1) and quad in (0, 1, 2, 3)
        in_map.append((mb_off, quad))

    f1_prefix = tpl["frame1_rbsp_prefix"]
    assert len(f1_prefix) > 0

    # Exhaustively verify C Frame-1 live-input RBSP patcher matches encode_frame1_for_inputs BIT-FOR-BIT
    # for all 2^6 = 64 controller input combinations!
    chroma_128 = bytes([128]) * 128
    for mask in range(1 << len(input_order)):
        inp_dict = {name: (mask >> i) & 1 for i, name in enumerate(input_order)}
        ref_f1 = prog.encode_frame1_for_inputs(inp_dict)

        mb_quads = [[0x00, 0x00, 0x00, 0x00] for _ in range(prog.num_in_mbs)]
        for i, (mb_off, quad) in enumerate(in_map):
            if (mask >> i) & 1:
                mb_quads[mb_off][quad] = 0x7F

        rbsp = bytearray(f1_prefix)
        for mb_i in range(prog.num_in_mbs):
            if mb_i > 0:
                rbsp.append(0x83)
                rbsp.append(0x10)
            q0, q1, q2, q3 = mb_quads[mb_i]
            top_row = bytes([q0]) * 8 + bytes([q1]) * 8
            bot_row = bytes([q2]) * 8 + bytes([q3]) * 8
            rbsp.extend(top_row * 8)
            rbsp.extend(bot_row * 8)
            rbsp.extend(chroma_128)
        rbsp.append(0x80)

        patched_f1 = b"\x00\x00\x00\x01" + rbsp_to_ebsp(bytes([0x41]) + bytes(rbsp))
        assert patched_f1 == ref_f1, f"Pong Frame-1 patch mismatch for mask=0x{mask:02x}"

    # Verify state outputs share state_coords
    for sig in ("bx", "by", "vx", "vy", "p1_y", "p2_y", "s1", "s2"):
        expected = [prog.state_coords[s] for s in prog.netlist.state_signals[sig]]
        assert prog.output_coords[sig] == expected, f"Output {sig} coords mismatch state_coords"

    all_fixed_y = [gy for _, gy in prog.state_coords.values()] + [
        gy for coords in prog.output_coords.values() for _, gy in coords
    ]
    state_rows_px = (max(all_fixed_y) + 1) * 8

    init_bytes = tpl["sps_pps_bytes"] + tpl["boot_frame_bytes"]
    tail_bytes = tpl["frames_2_to_K_bytes"]

    init_lz = _lz_encode(init_bytes)
    f1_prefix_lz = _lz_encode(f1_prefix)
    tail_lz = _lz_encode(tail_bytes)

    in_map_str = ", ".join(f"{{{m}, {q}}}" for m, q in in_map)

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define PONG_WIDTH {width}u\n"
        f"#define PONG_HEIGHT {height}u\n"
        f"#define PONG_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define PONG_NUM_IN_MBS {prog.num_in_mbs}u\n"
        f"#define PONG_INIT_LEN {len(init_bytes)}u\n"
        f"#define PONG_F1_PREFIX_LEN {len(f1_prefix)}u\n"
        f"#define PONG_TAIL_LEN {len(tail_bytes)}u\n"
        "#define PONG_F1_NAL_HDR 0x41u\n"
        "#define PONG_INTER_MB_0 0x83u\n"
        "#define PONG_INTER_MB_1 0x10u\n"
        f"#define PONG_STATE_ROWS_PX {state_rows_px}u\n\n"
        "/* Input pin order: 0=p1_up, 1=p1_dn, 2=p2_up, 3=p2_dn, 4=ai_en, 5=rst -> {mb_off, quad} */\n"
        f"static const uint8_t pong_in_map[6][2] = {{ {in_map_str} }};\n\n"
        + _fmt_cell_coords("pong_bx_xy", prog.output_coords["bx"])
        + _fmt_cell_coords("pong_by_xy", prog.output_coords["by"])
        + _fmt_cell_coords("pong_vx_xy", prog.output_coords["vx"])
        + _fmt_cell_coords("pong_vy_xy", prog.output_coords["vy"])
        + _fmt_cell_coords("pong_p1y_xy", prog.output_coords["p1_y"])
        + _fmt_cell_coords("pong_p2y_xy", prog.output_coords["p2_y"])
        + _fmt_cell_coords("pong_s1_xy", prog.output_coords["s1"])
        + _fmt_cell_coords("pong_s2_xy", prog.output_coords["s2"])
        + _fmt_cell_coords("pong_seg1_xy", prog.output_coords["seg1"])
        + _fmt_cell_coords("pong_seg2_xy", prog.output_coords["seg2"])
        + "\n"
        + _c_array("pong_init_lz", init_lz)
        + "\n"
        + _c_array("pong_f1_prefix_lz", f1_prefix_lz)
        + "\n"
        + _c_array("pong_tail_lz", tail_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}, {prog.loop_frames}f/tick, {prog.netlist.num_gates} gates, "
        f"64/64 F1 patch bit-exact):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"f1_prefix={len(f1_prefix)}B (lz {len(f1_prefix_lz)}B), "
        f"tail={len(tail_bytes)}B (lz {len(tail_lz)}B), "
        f"total_lz={len(init_lz) + len(f1_prefix_lz) + len(tail_lz)}B"
    )


def _short_nn_sample_name(digit: int, raw_name: str) -> str:
    if not raw_name.endswith("_noisy"):
        return f"{digit} CLEAN"
    # e.g. digit_0_slanted_noisy -> "0 SLANT NOISY"
    stem = raw_name.removeprefix(f"digit_{digit}_").removesuffix("_noisy")
    short_map = {
        "slanted": "SLANT",
        "hooked": "HOOK",
    }
    style = short_map.get(stem, stem.upper())
    label = f"{digit} {style} NOISY"
    assert len(label) < 16, f"Sample name {label!r} too long for char[16]"
    return label


def generate_nn_header(out_path: str, width: int = 320, height: int = 240) -> None:
    model = get_pretrained_model()
    nn = compile_nn_to_h264(model, width=width, height=height)

    assert nn.width == 320 and nn.height == 240
    assert nn.num_frames == 16
    assert model.input_scale == 8
    assert model.logit_offset == 120
    assert len(SHOWCASE_DIGITS) == 20

    zero_digit = np.zeros((8, 8), dtype=np.uint8)
    boot_zero = nn.boot_frame(zero_digit)
    nals = split_annex_b(boot_zero)
    assert len(nals) == 3, f"Expected 3 NALs (SPS+PPS+IDR), got {len(nals)}"
    assert (nals[0][0] & 0x1F) == 7 and (nals[1][0] & 0x1F) == 8
    assert nals[2][0] == 0x65, f"Expected IDR NAL header 0x65, got {nals[2][0]:#x}"

    sps_pps = encode_sps_nal(nn.sps) + encode_pps_nal(nn.pps)
    assert boot_zero.startswith(sps_pps)

    idr_rbsp = ebsp_to_rbsp(nals[2][1:])
    assert sps_pps + b"\x00\x00\x00\x01\x65" + rbsp_to_ebsp(idr_rbsp) == boot_zero

    # Locate exact byte offsets in idr_rbsp for each of the 16 input MBs (my=1..4, mx=1..4)
    base_y = nn.render_boot_y(zero_digit)
    input_mb_off: list[int] = []
    for my in range(1, 5):
        for mx in range(1, 5):
            probe_y = base_y.copy()
            probe_y[my * 16, mx * 16] = 0x55
            probe_idr = encode_idr_ipcm_frame(nn.sps, probe_y, frame_num=0, poc_lsb=0, pps=nn.pps)
            probe_nals = split_annex_b(probe_idr)
            assert len(probe_nals) == 1 and probe_nals[0][0] == 0x65
            probe_rbsp = ebsp_to_rbsp(probe_nals[0][1:])
            assert len(probe_rbsp) == len(idr_rbsp)
            diffs = [i for i, (a, b) in enumerate(zip(idr_rbsp, probe_rbsp)) if a != b]
            assert len(diffs) == 1, f"Expected 1 diff byte for MB ({mx},{my}), got {diffs}"
            off = diffs[0]
            # Sanity-check the 256 luma bytes of this zeroed input MB are all 0x00
            assert idr_rbsp[off : off + 256] == b"\x00" * 256
            input_mb_off.append(off)

    # Verify patching idr_rbsp at input_mb_off[16] + EBSP matches nn.boot_frame(digit) BIT-FOR-BIT
    # across all 20 SHOWCASE_DIGITS plus all-ones!
    test_digits = [img for _, _, img in SHOWCASE_DIGITS] + [np.ones((8, 8), dtype=np.uint8)]
    scale = model.input_scale
    for idx, digit in enumerate(test_digits):
        patched = bytearray(idr_rbsp)
        for mb_row in range(4):
            for mb_col in range(4):
                off = input_mb_off[mb_row * 4 + mb_col]
                v00 = scale if digit[mb_row * 2, mb_col * 2] else 0
                v01 = scale if digit[mb_row * 2, mb_col * 2 + 1] else 0
                v10 = scale if digit[mb_row * 2 + 1, mb_col * 2] else 0
                v11 = scale if digit[mb_row * 2 + 1, mb_col * 2 + 1] else 0
                top = bytes([v00]) * 8 + bytes([v01]) * 8
                bot = bytes([v10]) * 8 + bytes([v11]) * 8
                patched[off : off + 128] = top * 8
                patched[off + 128 : off + 256] = bot * 8
        rebuilt = sps_pps + b"\x00\x00\x00\x01\x65" + rbsp_to_ebsp(bytes(patched))
        expected = nn.boot_frame(digit)
        assert rebuilt == expected, f"NN IDR RBSP patch mismatch on test digit #{idx}"

    idr_rbsp_lz = _lz_encode(idr_rbsp)
    net_lz = _lz_encode(nn.net_bytes)

    # Pack 20 showcase digits: 8 bytes each (bit 7 = col 0 .. bit 0 = col 7)
    sample_bit_rows: list[str] = []
    sample_labels: list[int] = []
    sample_names: list[str] = []
    for label, raw_name, img in SHOWCASE_DIGITS:
        row_bytes: list[int] = []
        for r in range(8):
            b = 0
            for c in range(8):
                if img[r, c]:
                    b |= 1 << (7 - c)
            row_bytes.append(b)
        sample_bit_rows.append("    { " + ", ".join(f"0x{b:02x}" for b in row_bytes) + " },")
        sample_labels.append(label)
        sample_names.append(_short_nn_sample_name(label, raw_name))

    mb_off_str = ", ".join(f"{o}u" for o in input_mb_off)
    labels_str = ", ".join(str(lbl) for lbl in sample_labels)
    names_lines = "\n".join(f'    "{s}",' for s in sample_names)

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define NN_WIDTH {nn.width}u\n"
        f"#define NN_HEIGHT {nn.height}u\n"
        f"#define NN_NUM_FRAMES {nn.num_frames}u\n"
        f"#define NN_INPUT_SCALE {model.input_scale}u\n"
        f"#define NN_LOGIT_OFFSET {model.logit_offset}u\n"
        f"#define NN_NUM_SAMPLES {len(SHOWCASE_DIGITS)}u\n"
        f"#define NN_SPS_PPS_LEN {len(sps_pps)}u\n"
        f"#define NN_IDR_RBSP_LEN {len(idr_rbsp)}u\n"
        f"#define NN_NET_LEN {len(nn.net_bytes)}u\n\n"
        + _c_array("nn_sps_pps", sps_pps)
        + "\n"
        + f"static const uint32_t nn_input_mb_off[16] = {{ {mb_off_str} }};\n\n"
        + _fmt_cell_coords("nn_hidden_xy", nn.hidden_coords)
        + _fmt_cell_coords("nn_logit_xy", nn.logit_coords)
        + "\n"
        + "static const uint8_t nn_samples_bits[NN_NUM_SAMPLES][8] = {\n"
        + "\n".join(sample_bit_rows)
        + "\n};\n\n"
        + f"static const uint8_t nn_samples_label[NN_NUM_SAMPLES] = {{ {labels_str} }};\n\n"
        + "static const char nn_samples_name[NN_NUM_SAMPLES][16] = {\n"
        + names_lines
        + "\n};\n\n"
        + _c_array("nn_idr_rbsp_lz", idr_rbsp_lz)
        + "\n"
        + _c_array("nn_net_lz", net_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({nn.width}x{nn.height}, {nn.num_frames}f/infer, "
        f"20/20 showcase IDR patch bit-exact):\n"
        f"  sps_pps={len(sps_pps)}B, idr_rbsp={len(idr_rbsp)}B (lz {len(idr_rbsp_lz)}B), "
        f"net={len(nn.net_bytes)}B (lz {len(net_lz)}B), "
        f"total_lz={len(sps_pps) + len(idr_rbsp_lz) + len(net_lz)}B"
    )


def generate_verilog_header(out_path: str, width: int = 320, height: int = 240) -> None:
    cnt_path = os.path.join(ROOT, "examples", "verilog", "counter_7seg.v")
    sim_path = os.path.join(ROOT, "examples", "verilog", "simon_cipher.v")
    with open(cnt_path) as f:
        cnt_src = f.read()
    with open(sim_path) as f:
        sim_src = f.read()

    prog_cnt = compile_verilog_to_h264(
        cnt_src,
        width=width,
        height=height,
        visual_output_cells=make_7seg_visual_layout(width, height, "seg"),
    )
    prog_sim = compile_verilog_to_h264(sim_src, width=width, height=height)

    assert prog_cnt.num_in_mbs == 0 and prog_sim.num_in_mbs == 0
    assert prog_cnt.loop_frames == 32, f"Expected counter_7seg K=32, got {prog_cnt.loop_frames}"
    assert prog_sim.loop_frames == 16, f"Expected simon_cipher K=16, got {prog_sim.loop_frames}"

    cnt_init = prog_cnt.sps_pps_bytes + prog_cnt.boot_frame()
    cnt_loop = prog_cnt.loop_bytes
    sim_init = prog_sim.sps_pps_bytes + prog_sim.boot_frame()
    sim_loop = prog_sim.loop_bytes

    cnt_init_lz = _lz_encode(cnt_init)
    cnt_loop_lz = _lz_encode(cnt_loop)
    sim_init_lz = _lz_encode(sim_init)
    sim_loop_lz = _lz_encode(sim_loop)

    max_init_len = max(len(cnt_init), len(sim_init))
    max_loop_len = max(len(cnt_loop), len(sim_loop))

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define VLOG_WIDTH {width}u\n"
        f"#define VLOG_HEIGHT {height}u\n"
        f"#define VLOG_MAX_INIT_LEN {max_init_len}u\n"
        f"#define VLOG_MAX_LOOP_LEN {max_loop_len}u\n\n"
        f"#define VLOG_CNT_LOOP_FRAMES {prog_cnt.loop_frames}u\n"
        f"#define VLOG_CNT_INIT_LEN {len(cnt_init)}u\n"
        f"#define VLOG_CNT_LOOP_LEN {len(cnt_loop)}u\n"
        f"#define VLOG_CNT_GATES {prog_cnt.netlist.num_gates}u\n\n"
        f"#define VLOG_SIM_LOOP_FRAMES {prog_sim.loop_frames}u\n"
        f"#define VLOG_SIM_INIT_LEN {len(sim_init)}u\n"
        f"#define VLOG_SIM_LOOP_LEN {len(sim_loop)}u\n"
        f"#define VLOG_SIM_GATES {prog_sim.netlist.num_gates}u\n\n"
        + _fmt_cell_coords("vlog_cnt_count_xy", prog_cnt.output_coords["count"])
        + _fmt_cell_coords("vlog_cnt_seg_xy", prog_cnt.output_coords["seg"])
        + _fmt_cell_coords("vlog_sim_left_xy", prog_sim.output_coords["left"])
        + _fmt_cell_coords("vlog_sim_right_xy", prog_sim.output_coords["right"])
        + _fmt_cell_coords("vlog_sim_key_xy", prog_sim.output_coords["round_key"])
        + _fmt_cell_coords("vlog_sim_round_xy", prog_sim.output_coords["round"])
        + "\n"
        + _c_array("vlog_cnt_init_lz", cnt_init_lz)
        + "\n"
        + _c_array("vlog_cnt_loop_lz", cnt_loop_lz)
        + "\n"
        + _c_array("vlog_sim_init_lz", sim_init_lz)
        + "\n"
        + _c_array("vlog_sim_loop_lz", sim_loop_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}):\n"
        f"  counter_7seg ({prog_cnt.loop_frames}f/tick, {prog_cnt.netlist.num_gates} gates): "
        f"init={len(cnt_init)}B (lz {len(cnt_init_lz)}B), loop={len(cnt_loop)}B (lz {len(cnt_loop_lz)}B)\n"
        f"  simon_cipher ({prog_sim.loop_frames}f/tick, {prog_sim.netlist.num_gates} gates): "
        f"init={len(sim_init)}B (lz {len(sim_init_lz)}B), loop={len(sim_loop)}B (lz {len(sim_loop_lz)}B)\n"
        f"  total_lz={len(cnt_init_lz) + len(cnt_loop_lz) + len(sim_init_lz) + len(sim_loop_lz)}B"
    )


def _assert_rv32_layout(
    state_layout: dict[str, list[int]],
    state_coords: dict[int, tuple[int, int]],
    num_words: int,
    w8: int,
) -> tuple[int, int]:
    """Verify RV32E RAM_0..RAM_{N-1} and X1..X15 occupy consecutive linear cells (s%w8, s//w8)."""
    ram_base_idx = state_layout["RAM_0"][0]
    for w in range(num_words):
        bits = state_layout[f"RAM_{w}"]
        assert len(bits) == 32, f"RAM_{w} expected 32 bits, got {len(bits)}"
        for bit_idx, s_idx in enumerate(bits):
            expected_s = ram_base_idx + w * 32 + bit_idx
            assert s_idx == expected_s, f"RAM_{w}[{bit_idx}] s_idx={s_idx} != {expected_s}"
            expected_xy = (expected_s % w8, expected_s // w8)
            assert state_coords[s_idx] == expected_xy, (
                f"RAM_{w}[{bit_idx}] coords={state_coords[s_idx]} != {expected_xy}"
            )

    reg_base_idx = state_layout["X1"][0]
    for r in range(1, 16):
        bits = state_layout[f"X{r}"]
        assert len(bits) == 32, f"X{r} expected 32 bits, got {len(bits)}"
        for bit_idx, s_idx in enumerate(bits):
            expected_s = reg_base_idx + (r - 1) * 32 + bit_idx
            assert s_idx == expected_s, f"X{r}[{bit_idx}] s_idx={s_idx} != {expected_s}"
            expected_xy = (expected_s % w8, expected_s // w8)
            assert state_coords[s_idx] == expected_xy, (
                f"X{r}[{bit_idx}] coords={state_coords[s_idx]} != {expected_xy}"
            )

    return ram_base_idx, reg_base_idx


def generate_riscv_header(out_path: str, width: int = 640, height: int = 480) -> None:
    num_words = 32
    w8 = width // 8
    mb_w = width // 16

    nl = build_rv32_netlist(num_words)
    prog = compile_rv32_to_h264(nl, width=width, height=height)
    assert prog.loop_frames == 48, f"Expected RV32E loop_frames=48, got {prog.loop_frames}"

    ram_base_idx, reg_base_idx = _assert_rv32_layout(nl.state_layout, prog.state_coords, num_words, w8)
    assert len(nl.state_layout["PC_W"]) == 5
    assert len(nl.state_layout["IR"]) == 32
    assert len(nl.state_layout["T"]) == 5
    assert len(nl.state_layout["STATE"]) == 8
    assert len(nl.state_layout["HALTED"]) == 1

    num_state = nl.num_state_bits
    assert num_state == RV32_NUM_STATE_BITS, f"Expected {RV32_NUM_STATE_BITS} state bits, got {num_state}"
    for s_idx in range(num_state):
        assert prog.state_coords[s_idx] == (s_idx % w8, s_idx // w8), (
            f"State bit {s_idx} coords {prog.state_coords[s_idx]} != ({s_idx % w8}, {s_idx // w8})"
        )

    ram_rows_px = ((num_words * 32) // w8) * 8
    state_rows_px = ((num_state + w8 - 1) // w8) * 8

    # 3 selectable Frame-0 programs sharing the exact same RV32E hardware loop
    words_decrypt, decrypt_word, decrypt_nwords = make_rv32_decrypt(num_words)
    fib_count = 16
    words_fib, fib_word, fib_count_out = make_rv32_fibonacci(num_words, count=fib_count)
    assert fib_count_out == fib_count
    primes_count = 10
    words_primes, primes_word, primes_count_out = make_rv32_primes(num_words, count=primes_count)
    assert primes_count_out == primes_count

    sps_pps = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps)
    init_decrypt = sps_pps + prog.boot_frame(words_decrypt)
    init_fib = sps_pps + prog.boot_frame(words_fib)
    init_primes = sps_pps + prog.boot_frame(words_primes)
    loop_bytes = prog.loop_bytes

    # Base zeroed-state IDR Frame 0 RBSP for live CPU checkpoint restore ([L])
    zero_ckpt = RV32Checkpoint(state_bits=[0] * num_state, tick=0, source="template")
    boot_zero = resume_boot_frame(prog, zero_ckpt, color_tint=True)
    nals_zero = split_annex_b(boot_zero)
    assert len(nals_zero) == 3, f"Expected 3 NALs (SPS+PPS+IDR), got {len(nals_zero)}"
    assert (nals_zero[0][0] & 0x1F) == 7 and (nals_zero[1][0] & 0x1F) == 8
    assert nals_zero[2][0] == 0x65, f"Expected IDR NAL header 0x65, got {nals_zero[2][0]:#x}"
    assert boot_zero.startswith(sps_pps)

    idr_rbsp = ebsp_to_rbsp(nals_zero[2][1:])
    assert sps_pps + b"\x00\x00\x00\x01\x65" + rbsp_to_ebsp(idr_rbsp) == boot_zero

    # Locate exact byte offset of MB 0 and verify exact 386-byte stride across all 400 state MBs
    base_y, base_cb, base_cr = render_checkpoint_planes(prog, zero_ckpt, color_tint=True)
    probe0_y = base_y.copy()
    probe0_y[0, 0] = 0x55
    probe0_nals = split_annex_b(
        encode_idr_ipcm_frame(prog.sps, probe0_y, cb_plane=base_cb, cr_plane=base_cr, frame_num=0, poc_lsb=0, pps=prog.pps)
    )
    probe0_rbsp = ebsp_to_rbsp(probe0_nals[0][1:])
    diffs0 = [i for i, (a, b) in enumerate(zip(idr_rbsp, probe0_rbsp)) if a != b]
    assert len(diffs0) == 1, f"Expected 1 diff byte for MB 0, got {diffs0}"
    idr_mb0_off = diffs0[0]
    idr_mb_stride = 386

    state_mb_rows = ((num_state + w8 - 1) // w8 + 1) // 2  # 10 MB rows = 400 MBs
    num_state_mbs = state_mb_rows * mb_w
    probe_all_y = base_y.copy()
    for my in range(state_mb_rows):
        for mx in range(mb_w):
            probe_all_y[my * 16, mx * 16] = 0x55
    probe_all_nals = split_annex_b(
        encode_idr_ipcm_frame(prog.sps, probe_all_y, cb_plane=base_cb, cr_plane=base_cr, frame_num=0, poc_lsb=0, pps=prog.pps)
    )
    probe_all_rbsp = ebsp_to_rbsp(probe_all_nals[0][1:])
    diffs_all = [i for i, (a, b) in enumerate(zip(idr_rbsp, probe_all_rbsp)) if a != b]
    expected_offs = [idr_mb0_off + m * idr_mb_stride for m in range(num_state_mbs)]
    assert diffs_all == expected_offs, (
        f"IDR MB stride mismatch: expected {num_state_mbs} MBs at {idr_mb0_off}+m*{idr_mb_stride}"
    )

    # Verify C-style RBSP patcher matches resume_boot_frame(prog, ckpt) BIT-FOR-BIT!
    mid_bits = nl.make_initial_state(words_fib)
    for _ in range(13):
        mid_bits = nl.eval_tick(mid_bits)
    ckpt_decrypt = RV32Checkpoint(nl.make_initial_state(words_decrypt), tick=0, source="decrypt")
    ckpt_fib = RV32Checkpoint(nl.make_initial_state(words_fib), tick=0, source="fib")
    ckpt_primes = RV32Checkpoint(nl.make_initial_state(words_primes), tick=0, source="primes")
    test_ckpts = [
        ckpt_decrypt,
        ckpt_fib,
        ckpt_primes,
        RV32Checkpoint(mid_bits, tick=13, source="mid_exec"),
        RV32Checkpoint([1] * num_state, tick=99, source="all_ones"),
        RV32Checkpoint([i & 1 for i in range(num_state)], tick=42, source="alt"),
    ]
    for ckpt in test_ckpts:
        raw_ckpt = ckpt.to_bytes()
        patched = bytearray(idr_rbsp)
        for s_idx in range(num_state):
            bit = (raw_ckpt[s_idx >> 3] >> (s_idx & 7)) & 1
            px_val = 127 if bit else 0
            gx = s_idx % w8
            gy = s_idx // w8
            mx = gx >> 1
            my = gy >> 1
            qx = gx & 1
            qy = gy & 1
            luma_off = idr_mb0_off + (my * mb_w + mx) * idr_mb_stride
            row_patch = bytes([px_val]) * 8
            for r in range(8):
                row_off = luma_off + (qy * 8 + r) * 16 + qx * 8
                patched[row_off : row_off + 8] = row_patch
        rebuilt = sps_pps + b"\x00\x00\x00\x01\x65" + rbsp_to_ebsp(bytes(patched))
        expected = resume_boot_frame(prog, ckpt, color_tint=True)
        assert rebuilt == expected, f"RV32 IDR RBSP patch mismatch for checkpoint {ckpt.source!r}"
        if ckpt.source == "decrypt":
            assert rebuilt == init_decrypt
        elif ckpt.source == "fib":
            assert rebuilt == init_fib
        elif ckpt.source == "primes":
            assert rebuilt == init_primes

    idr_rbsp_lz = _lz_encode(idr_rbsp)
    loop_lz = _lz_encode(loop_bytes)
    prog_ckpt_decrypt = ckpt_decrypt.to_bytes()
    prog_ckpt_fib = ckpt_fib.to_bytes()
    prog_ckpt_primes = ckpt_primes.to_bytes()
    max_init_len = len(sps_pps) + 5 + (len(idr_rbsp) * 3) // 2 + 64

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define RV32_WIDTH {width}u\n"
        f"#define RV32_HEIGHT {height}u\n"
        f"#define RV32_W8 {w8}u\n"
        f"#define RV32_MB_W {mb_w}u\n"
        f"#define RV32_NUM_WORDS {num_words}u\n"
        f"#define RV32_NUM_STATE_BITS {num_state}u\n"
        f"#define RV32_CKPT_BYTES {RV32_CKPT_BYTES}u\n"
        f"#define RV32_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define RV32_LOOP_LEN {len(loop_bytes)}u\n"
        f"#define RV32_RAM_BASE_IDX {ram_base_idx}u\n"
        f"#define RV32_REG_BASE_IDX {reg_base_idx}u\n"
        f"#define RV32_RAM_ROWS_PX {ram_rows_px}u\n"
        f"#define RV32_STATE_ROWS_PX {state_rows_px}u\n\n"
        f"#define RV32_SPS_PPS_LEN {len(sps_pps)}u\n"
        f"#define RV32_IDR_RBSP_LEN {len(idr_rbsp)}u\n"
        f"#define RV32_IDR_MB0_OFF {idr_mb0_off}u\n"
        f"#define RV32_IDR_MB_STRIDE {idr_mb_stride}u\n"
        f"#define RV32_MAX_INIT_LEN {max_init_len}u\n\n"
        f"#define RV32_DECRYPT_WORD {decrypt_word}u\n"
        f"#define RV32_DECRYPT_NWORDS {decrypt_nwords}u\n"
        f"#define RV32_FIB_WORD {fib_word}u\n"
        f"#define RV32_FIB_COUNT {fib_count}u\n"
        f"#define RV32_PRIMES_WORD {primes_word}u\n"
        f"#define RV32_PRIMES_COUNT {primes_count}u\n\n"
        + _c_array("rv32_sps_pps", sps_pps)
        + "\n"
        + _c_array("rv32_idr_rbsp_lz", idr_rbsp_lz)
        + "\n"
        + _c_array("rv32_prog_ckpt_decrypt", prog_ckpt_decrypt)
        + "\n"
        + _c_array("rv32_prog_ckpt_fib", prog_ckpt_fib)
        + "\n"
        + _c_array("rv32_prog_ckpt_primes", prog_ckpt_primes)
        + "\n"
        + _c_array("rv32_loop_lz", loop_lz)
        + "\n"
        + _fmt_coords("rv32_pcw_xy", nl.state_layout["PC_W"], prog.state_coords)
        + _fmt_coords("rv32_ir_xy", nl.state_layout["IR"], prog.state_coords)
        + _fmt_coords("rv32_t_xy", nl.state_layout["T"], prog.state_coords)
        + _fmt_coords("rv32_state_xy", nl.state_layout["STATE"], prog.state_coords)
        + _fmt_coords("rv32_halted_xy", nl.state_layout["HALTED"], prog.state_coords)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    total_lz = (
        len(sps_pps)
        + len(idr_rbsp_lz)
        + len(prog_ckpt_decrypt)
        + len(prog_ckpt_fib)
        + len(prog_ckpt_primes)
        + len(loop_lz)
    )
    print(
        f"wrote {out_path} ({width}x{height}, {prog.loop_frames}f/tick, "
        f"{nl.num_state_bits} state bits, {nl.num_comb_gates} comb gates, "
        f"{num_state_mbs} MBs @ {idr_mb0_off}+m*{idr_mb_stride}, 6/6 IDR patch bit-exact):\n"
        f"  sps_pps={len(sps_pps)}B, idr_rbsp={len(idr_rbsp)}B (lz {len(idr_rbsp_lz)}B), "
        f"3x prog_ckpt=600B\n"
        f"  loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_embedded={total_lz}B"
    )


def generate_doom_header(
    out_path: str,
    num_cols: int = DEFAULT_NUM_COLS,
    width: int = 480,
    height: int = 320,
) -> None:
    prog = compile_doom_to_h264(num_cols=num_cols, width=width, height=height)
    tpl = prog.export_c_patch_template()

    assert num_cols == 24, f"Expected DOOM num_cols=24, got {num_cols}"
    assert prog.loop_frames == 32, f"Expected DOOM loop_frames=32, got {prog.loop_frames}"
    assert prog.num_in_mbs == 2, f"Expected DOOM num_in_mbs=2, got {prog.num_in_mbs}"
    assert tpl["nal_header"] == 0x41, f"Unexpected nal_header: {tpl['nal_header']:#x}"
    assert tpl["inter_ipcm_header"] == b"\x83\x10", f"Unexpected inter_ipcm_header: {tpl['inter_ipcm_header']!r}"
    assert tpl["rbsp_trailer"] == b"\x80", f"Unexpected rbsp_trailer: {tpl['rbsp_trailer']!r}"

    input_order = ["in_fwd", "in_back", "in_left", "in_right", "in_fire", "in_rst"]
    in_map: list[tuple[int, int]] = []
    for name in input_order:
        pins = tpl["input_signals"][name]
        assert len(pins) == 1, f"Expected 1-bit input {name}, got {pins}"
        pin_idx = pins[0]
        mb_off = pin_idx // 4
        quad = pin_idx % 4
        assert mb_off in (0, 1) and quad in (0, 1, 2, 3)
        in_map.append((mb_off, quad))

    f1_prefix = tpl["frame1_rbsp_prefix"]
    assert len(f1_prefix) > 0

    # Exhaustively verify C Frame-1 live-input RBSP patcher matches encode_frame1_for_inputs BIT-FOR-BIT
    # for all 2^6 = 64 controller input combinations!
    chroma_128 = bytes([128]) * 128
    for mask in range(1 << len(input_order)):
        inp_dict = {name: (mask >> i) & 1 for i, name in enumerate(input_order)}
        ref_f1 = prog.encode_frame1_for_inputs(inp_dict)

        mb_quads = [[0x00, 0x00, 0x00, 0x00] for _ in range(prog.num_in_mbs)]
        for i, (mb_off, quad) in enumerate(in_map):
            if (mask >> i) & 1:
                mb_quads[mb_off][quad] = 0x7F

        rbsp = bytearray(f1_prefix)
        for mb_i in range(prog.num_in_mbs):
            if mb_i > 0:
                rbsp.append(0x83)
                rbsp.append(0x10)
            q0, q1, q2, q3 = mb_quads[mb_i]
            top_row = bytes([q0]) * 8 + bytes([q1]) * 8
            bot_row = bytes([q2]) * 8 + bytes([q3]) * 8
            rbsp.extend(top_row * 8)
            rbsp.extend(bot_row * 8)
            rbsp.extend(chroma_128)
        rbsp.append(0x80)

        patched_f1 = b"\x00\x00\x00\x01" + rbsp_to_ebsp(bytes([0x41]) + bytes(rbsp))
        assert patched_f1 == ref_f1, f"DOOM Frame-1 patch mismatch for mask=0x{mask:02x}"

    # Verify registered outputs share state_coords (zero duplicate output cells)
    for sig in ("out_dist", "out_mat", "out_shade", "out_px", "out_py", "out_ang", "fire_anim", "step"):
        expected = [prog.state_coords[s] for s in prog.netlist.state_signals[sig]]
        assert prog.output_coords[sig] == expected, f"Output {sig} coords mismatch state_coords"

    def state_xy(sig: str) -> list[tuple[int, int]]:
        return [prog.state_coords[s] for s in prog.netlist.state_signals[sig]]

    px_coords = state_xy("px")
    py_coords = state_xy("py")
    ang_coords = state_xy("ang")
    step_coords = state_xy("step")
    fire_coords = state_xy("fire_anim")
    out_px_coords = prog.output_coords["out_px"]
    out_py_coords = prog.output_coords["out_py"]
    out_ang_coords = prog.output_coords["out_ang"]
    out_dist_coords = prog.output_coords["out_dist"]
    out_mat_coords = prog.output_coords["out_mat"]
    out_shade_coords = prog.output_coords["out_shade"]
    rx_coords = state_xy("rx")
    ry_coords = state_xy("ry")

    assert len(px_coords) == 7 and len(py_coords) == 7 and len(ang_coords) == 6
    assert len(step_coords) == 4 and len(fire_coords) == 2
    assert len(out_px_coords) == 7 and len(out_py_coords) == 7 and len(out_ang_coords) == 6
    assert len(out_dist_coords) == num_cols * 4
    assert len(out_mat_coords) == num_cols * 2
    assert len(out_shade_coords) == num_cols
    assert len(rx_coords) == num_cols * 7 and len(ry_coords) == num_cols * 7

    all_fixed_y = [gy for _, gy in prog.state_coords.values()] + [
        gy for coords in prog.output_coords.values() for _, gy in coords
    ]
    state_rows_px = (max(all_fixed_y) + 1) * 8

    init_bytes = tpl["sps_pps_bytes"] + tpl["boot_frame_bytes"]
    tail_bytes = tpl["frames_2_to_K_bytes"]

    init_lz = _lz_encode(init_bytes)
    f1_prefix_lz = _lz_encode(f1_prefix)
    tail_lz = _lz_encode(tail_bytes)

    in_map_str = ", ".join(f"{{{m}, {q}}}" for m, q in in_map)
    map_rows = "\n".join(
        "    { " + ", ".join(str(v) for v in row) + " },"
        for row in DUNGEON_MAP
    )

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define DOOM_WIDTH {width}u\n"
        f"#define DOOM_HEIGHT {height}u\n"
        f"#define DOOM_NUM_COLS {num_cols}u\n"
        "#define DOOM_RAY_STEPS 16u\n"
        f"#define DOOM_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define DOOM_NUM_IN_MBS {prog.num_in_mbs}u\n"
        f"#define DOOM_INIT_LEN {len(init_bytes)}u\n"
        f"#define DOOM_F1_PREFIX_LEN {len(f1_prefix)}u\n"
        f"#define DOOM_TAIL_LEN {len(tail_bytes)}u\n"
        "#define DOOM_F1_NAL_HDR 0x41u\n"
        "#define DOOM_INTER_MB_0 0x83u\n"
        "#define DOOM_INTER_MB_1 0x10u\n"
        f"#define DOOM_STATE_ROWS_PX {state_rows_px}u\n\n"
        "/* Input pin order: 0=in_fwd, 1=in_back, 2=in_left, 3=in_right, 4=in_fire, 5=in_rst -> {mb_off, quad} */\n"
        f"static const uint8_t doom_in_map[6][2] = {{ {in_map_str} }};\n\n"
        "/* 8x8 dungeon map: 0=corridor, 1=crimson brick, 2=cyan pillar, 3=emerald exit portal */\n"
        "static const uint8_t doom_map[8][8] = {\n"
        + map_rows
        + "\n};\n\n"
        + _fmt_cell_coords("doom_px_xy", px_coords)
        + _fmt_cell_coords("doom_py_xy", py_coords)
        + _fmt_cell_coords("doom_ang_xy", ang_coords)
        + _fmt_cell_coords("doom_step_xy", step_coords)
        + _fmt_cell_coords("doom_fire_xy", fire_coords)
        + _fmt_cell_coords("doom_out_px_xy", out_px_coords)
        + _fmt_cell_coords("doom_out_py_xy", out_py_coords)
        + _fmt_cell_coords("doom_out_ang_xy", out_ang_coords)
        + "\n"
        + _fmt_col_cell_coords("doom_out_dist_xy", out_dist_coords, num_cols, 4)
        + "\n"
        + _fmt_col_cell_coords("doom_out_mat_xy", out_mat_coords, num_cols, 2)
        + "\n"
        + _fmt_cell_coords("doom_out_shade_xy", out_shade_coords)
        + "\n"
        + _fmt_col_cell_coords("doom_rx_xy", rx_coords, num_cols, 7)
        + "\n"
        + _fmt_col_cell_coords("doom_ry_xy", ry_coords, num_cols, 7)
        + "\n"
        + _c_array("doom_init_lz", init_lz)
        + "\n"
        + _c_array("doom_f1_prefix_lz", f1_prefix_lz)
        + "\n"
        + _c_array("doom_tail_lz", tail_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}, {num_cols} cols, {prog.loop_frames}f/tick, "
        f"{prog.netlist.num_state_bits} state bits, {prog.netlist.num_gates} gates, "
        f"64/64 F1 patch bit-exact):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"f1_prefix={len(f1_prefix)}B (lz {len(f1_prefix_lz)}B), "
        f"tail={len(tail_bytes)}B (lz {len(tail_lz)}B), "
        f"total_lz={len(init_lz) + len(f1_prefix_lz) + len(tail_lz)}B"
    )


def generate_ai_doom_header(
    out_path: str,
    num_cols: int = DEFAULT_NUM_COLS,
    width: int = 480,
    height: int = 320,
) -> None:
    prog = compile_ai_doom_to_h264(num_cols=num_cols, width=width, height=height)
    vp = prog.program

    assert num_cols == 24, f"Expected AI-DOOM num_cols=24, got {num_cols}"
    assert prog.loop_frames == 32, f"Expected AI-DOOM loop_frames=32, got {prog.loop_frames}"
    assert prog.num_in_mbs == 0, f"Expected AI-DOOM num_in_mbs=0 (100% static loop), got {prog.num_in_mbs}"

    # Verify registered outputs share state_coords (zero duplicate output cells)
    for sig in (
        "out_dist",
        "out_mat",
        "out_shade",
        "out_px",
        "out_py",
        "out_ang",
        "fire_anim",
        "ai_h",
        "ai_act",
        "ai_mem",
        "step",
    ):
        expected = [vp.state_coords[s] for s in vp.netlist.state_signals[sig]]
        assert vp.output_coords[sig] == expected, f"Output {sig} coords mismatch state_coords"

    def state_xy(sig: str) -> list[tuple[int, int]]:
        return [vp.state_coords[s] for s in vp.netlist.state_signals[sig]]

    px_coords = state_xy("px")
    py_coords = state_xy("py")
    ang_coords = state_xy("ang")
    step_coords = state_xy("step")
    fire_coords = state_xy("fire_anim")
    out_px_coords = vp.output_coords["out_px"]
    out_py_coords = vp.output_coords["out_py"]
    out_ang_coords = vp.output_coords["out_ang"]
    out_dist_coords = vp.output_coords["out_dist"]
    out_mat_coords = vp.output_coords["out_mat"]
    out_shade_coords = vp.output_coords["out_shade"]
    rx_coords = state_xy("rx")
    ry_coords = state_xy("ry")
    h_coords = vp.output_coords["ai_h"]
    act_coords = vp.output_coords["ai_act"]
    mem_coords = vp.output_coords["ai_mem"]

    assert len(px_coords) == 7 and len(py_coords) == 7 and len(ang_coords) == 6
    assert len(step_coords) == 4 and len(fire_coords) == 2
    assert len(out_px_coords) == 7 and len(out_py_coords) == 7 and len(out_ang_coords) == 6
    assert len(out_dist_coords) == num_cols * 4
    assert len(out_mat_coords) == num_cols * 2
    assert len(out_shade_coords) == num_cols
    assert len(rx_coords) == num_cols * 7 and len(ry_coords) == num_cols * 7
    assert len(h_coords) == 8 and len(act_coords) == 4 and len(mem_coords) == 1

    # State rows cover strictly the 762 FFs so combinational NN/DOOM gates + bottom v3d corridor render green
    state_rows_px = (max(gy for _, gy in vp.state_coords.values()) + 1) * 8

    init_bytes = prog.sps_pps_bytes + prog.boot_frame()
    loop_bytes = prog.loop_bytes

    init_lz = _lz_encode(init_bytes)
    loop_lz = _lz_encode(loop_bytes)

    map_rows = "\n".join(
        "    { " + ", ".join(str(v) for v in row) + " },"
        for row in DUNGEON_MAP
    )

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define AIDOOM_WIDTH {width}u\n"
        f"#define AIDOOM_HEIGHT {height}u\n"
        f"#define AIDOOM_NUM_COLS {num_cols}u\n"
        "#define AIDOOM_RAY_STEPS 16u\n"
        f"#define AIDOOM_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define AIDOOM_INIT_LEN {len(init_bytes)}u\n"
        f"#define AIDOOM_LOOP_LEN {len(loop_bytes)}u\n"
        f"#define AIDOOM_STATE_ROWS_PX {state_rows_px}u\n\n"
        "/* 8x8 dungeon map: 0=corridor, 1=crimson brick, 2=cyan pillar, 3=emerald exit portal */\n"
        "static const uint8_t ai_doom_map[8][8] = {\n"
        + map_rows
        + "\n};\n\n"
        + _fmt_cell_coords("ai_doom_px_xy", px_coords)
        + _fmt_cell_coords("ai_doom_py_xy", py_coords)
        + _fmt_cell_coords("ai_doom_ang_xy", ang_coords)
        + _fmt_cell_coords("ai_doom_step_xy", step_coords)
        + _fmt_cell_coords("ai_doom_fire_xy", fire_coords)
        + _fmt_cell_coords("ai_doom_out_px_xy", out_px_coords)
        + _fmt_cell_coords("ai_doom_out_py_xy", out_py_coords)
        + _fmt_cell_coords("ai_doom_out_ang_xy", out_ang_coords)
        + "\n"
        + _fmt_col_cell_coords("ai_doom_out_dist_xy", out_dist_coords, num_cols, 4)
        + "\n"
        + _fmt_col_cell_coords("ai_doom_out_mat_xy", out_mat_coords, num_cols, 2)
        + "\n"
        + _fmt_cell_coords("ai_doom_out_shade_xy", out_shade_coords)
        + "\n"
        + _fmt_col_cell_coords("ai_doom_rx_xy", rx_coords, num_cols, 7)
        + "\n"
        + _fmt_col_cell_coords("ai_doom_ry_xy", ry_coords, num_cols, 7)
        + "\n"
        + "/* Live on-silicon Neural Network brain flip-flops (17->8->4 + recurrent mem) */\n"
        + _fmt_cell_coords("ai_doom_h_xy", h_coords)
        + _fmt_cell_coords("ai_doom_act_xy", act_coords)
        + _fmt_cell_coords("ai_doom_mem_xy", mem_coords)
        + "\n"
        + _c_array("ai_doom_init_lz", init_lz)
        + "\n"
        + _c_array("ai_doom_loop_lz", loop_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}, {num_cols} cols, {prog.loop_frames}f/tick, "
        f"{prog.netlist.num_state_bits} state bits, {prog.netlist.num_gates} gates, "
        f"0 I_PCM MBs / 100% static loop):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"loop={len(loop_bytes)}B (lz {len(loop_lz)}B), "
        f"total_lz={len(init_lz) + len(loop_lz)}B"
    )


def generate_e1m1_header(
    out_path: str = "pi/firmware/demo_e1m1_hdmi/e1m1_stream.h",
    num_cols: int = E1M1_DEFAULT_NUM_COLS,
    width: int = 640,
    height: int = 432,
) -> None:
    world = get_default_e1m1_world()
    prog = compile_e1m1_to_h264(world=world, num_cols=num_cols, width=width, height=height)
    tpl = prog.export_c_patch_template()

    assert num_cols == 24, f"Expected E1M1 num_cols=24, got {num_cols}"
    assert prog.loop_frames == 32, f"Expected E1M1 loop_frames=32, got {prog.loop_frames}"
    assert prog.num_in_mbs == 2, f"Expected E1M1 num_in_mbs=2, got {prog.num_in_mbs}"
    assert tpl["nal_header"] == 0x41, f"Unexpected nal_header: {tpl['nal_header']:#x}"
    assert tpl["inter_ipcm_header"] == b"\x83\x10", f"Unexpected inter_ipcm_header: {tpl['inter_ipcm_header']!r}"
    assert tpl["rbsp_trailer"] == b"\x80", f"Unexpected rbsp_trailer: {tpl['rbsp_trailer']!r}"

    input_order = list(E1M1_INPUT_NAMES)
    assert input_order == ["in_fwd", "in_back", "in_left", "in_right", "in_fire", "in_use", "in_rst"]
    in_map: list[tuple[int, int]] = []
    for name in input_order:
        pins = tpl["input_signals"][name]
        assert len(pins) == 1, f"Expected 1-bit input {name}, got {pins}"
        pin_idx = pins[0]
        mb_off = pin_idx // 4
        quad = pin_idx % 4
        assert mb_off in (0, 1) and quad in (0, 1, 2, 3)
        in_map.append((mb_off, quad))

    f1_prefix = tpl["frame1_rbsp_prefix"]
    assert len(f1_prefix) > 0

    # Exhaustively verify C Frame-1 live-input RBSP patcher matches encode_frame1_for_inputs BIT-FOR-BIT
    # for all 2^7 = 128 controller input combinations!
    chroma_128 = bytes([128]) * 128
    for mask in range(1 << len(input_order)):
        inp_dict = {name: (mask >> i) & 1 for i, name in enumerate(input_order)}
        ref_f1 = prog.encode_frame1_for_inputs(inp_dict)

        mb_quads = [[0x00, 0x00, 0x00, 0x00] for _ in range(prog.num_in_mbs)]
        for i, (mb_off, quad) in enumerate(in_map):
            if (mask >> i) & 1:
                mb_quads[mb_off][quad] = 0x7F

        rbsp = bytearray(f1_prefix)
        for mb_i in range(prog.num_in_mbs):
            if mb_i > 0:
                rbsp.append(0x83)
                rbsp.append(0x10)
            q0, q1, q2, q3 = mb_quads[mb_i]
            top_row = bytes([q0]) * 8 + bytes([q1]) * 8
            bot_row = bytes([q2]) * 8 + bytes([q3]) * 8
            rbsp.extend(top_row * 8)
            rbsp.extend(bot_row * 8)
            rbsp.extend(chroma_128)
        rbsp.append(0x80)

        patched_f1 = b"\x00\x00\x00\x01" + rbsp_to_ebsp(bytes([0x41]) + bytes(rbsp))
        assert patched_f1 == ref_f1, f"E1M1 Frame-1 patch mismatch for mask=0x{mask:02x}"

    # Verify all registered outputs share state_coords (zero duplicate output cells)
    for sig in prog.output_coords:
        expected = [prog.state_coords[s] for s in prog.netlist.state_signals[sig]]
        assert prog.output_coords[sig] == expected, f"Output {sig} coords mismatch state_coords"

    def state_xy(sig: str) -> list[tuple[int, int]]:
        return [prog.state_coords[s] for s in prog.netlist.state_signals[sig]]

    px_coords = state_xy("px")
    py_coords = state_xy("py")
    ang_coords = state_xy("ang")
    step_coords = state_xy("step")
    fire_coords = state_xy("fire_anim")
    hp_coords = state_xy("player_hp")
    ammo_coords = state_xy("player_ammo")
    hurt_coords = state_xy("hurt_flash")
    kills_coords = state_xy("kills")
    door0_coords = state_xy("door0_open")
    door1_coords = state_xy("door1_open")
    medkit_coords = state_xy("medkit_taken")
    win_coords = state_xy("level_win")

    out_px_coords = prog.output_coords["out_px"]
    out_py_coords = prog.output_coords["out_py"]
    out_ang_coords = prog.output_coords["out_ang"]
    out_dist_coords = prog.output_coords["out_dist"]
    out_tex_coords = prog.output_coords["out_tex"]
    out_u_coords = prog.output_coords["out_u"]
    out_shade_coords = prog.output_coords["out_shade"]

    rx_coords = state_xy("rx")
    ry_coords = state_xy("ry")

    ex_coords = [xy for i in range(3) for xy in prog.output_coords[f"e{i}_x"]]
    ey_coords = [xy for i in range(3) for xy in prog.output_coords[f"e{i}_y"]]
    ehp_coords = [xy for i in range(3) for xy in prog.output_coords[f"e{i}_hp"]]
    ehurt_coords = [xy for i in range(3) for xy in prog.output_coords[f"e{i}_hurt"]]
    efire_coords = [xy for i in range(3) for xy in prog.output_coords[f"e{i}_fire"]]

    assert len(px_coords) == 8 and len(py_coords) == 8 and len(ang_coords) == 6
    assert len(step_coords) == 4 and len(fire_coords) == 2
    assert len(hp_coords) == 7 and len(ammo_coords) == 6
    assert len(hurt_coords) == 2 and len(kills_coords) == 2
    assert len(door0_coords) == 1 and len(door1_coords) == 1
    assert len(medkit_coords) == 1 and len(win_coords) == 1
    assert len(out_px_coords) == 8 and len(out_py_coords) == 8 and len(out_ang_coords) == 6
    assert len(out_dist_coords) == num_cols * 4
    assert len(out_tex_coords) == num_cols * 3
    assert len(out_u_coords) == num_cols * 4
    assert len(out_shade_coords) == num_cols
    assert len(rx_coords) == num_cols * 8 and len(ry_coords) == num_cols * 8
    assert len(ex_coords) == 3 * 8 and len(ey_coords) == 3 * 8
    assert len(ehp_coords) == 3 * 2 and len(ehurt_coords) == 3 * 2 and len(efire_coords) == 3 * 2

    all_fixed_y = [gy for _, gy in prog.state_coords.values()] + [
        gy for coords in prog.output_coords.values() for _, gy in coords
    ]
    state_rows_px = (max(all_fixed_y) + 1) * 8

    init_bytes = tpl["sps_pps_bytes"] + tpl["boot_frame_bytes"]
    tail_bytes = tpl["frames_2_to_K_bytes"]

    init_lz = _lz_encode(init_bytes)
    f1_prefix_lz = _lz_encode(f1_prefix)
    tail_lz = _lz_encode(tail_bytes)

    in_map_str = ", ".join(f"{{{m}, {q}}}" for m, q in in_map)
    map_rows = "\n".join(
        "    { " + ", ".join(str(v) for v in row) + " },"
        for row in world.grid
    )

    content = (
        "#pragma once\n"
        "#include <stdint.h>\n\n"
        f"#define E1M1_WIDTH {width}u\n"
        f"#define E1M1_HEIGHT {height}u\n"
        f"#define E1M1_NUM_COLS {num_cols}u\n"
        f"#define E1M1_RAY_STEPS {E1M1_RAY_STEPS}u\n"
        f"#define E1M1_LOOP_FRAMES {prog.loop_frames}u\n"
        f"#define E1M1_NUM_IN_MBS {prog.num_in_mbs}u\n"
        f"#define E1M1_NUM_INPUTS {len(input_order)}u\n"
        f"#define E1M1_INIT_LEN {len(init_bytes)}u\n"
        f"#define E1M1_F1_PREFIX_LEN {len(f1_prefix)}u\n"
        f"#define E1M1_TAIL_LEN {len(tail_bytes)}u\n"
        f"#define E1M1_STATE_ROWS_PX {state_rows_px}u\n"
        "#define E1M1_F1_NAL_HDR 0x41u\n"
        "#define E1M1_INTER_MB_0 0x83u\n"
        "#define E1M1_INTER_MB_1 0x10u\n"
        "#define E1M1_RBSP_TRAILER 0x80u\n\n"
        "/* Input pin order: 0=in_fwd, 1=in_back, 2=in_left, 3=in_right, 4=in_fire, 5=in_use, 6=in_rst -> {mb_off, quad} */\n"
        f"static const uint8_t e1m1_in_map[7][2] = {{ {in_map_str} }};\n\n"
        "/* 16x16 E1M1: Hangar map from DOOM1.WAD: 0=open, 1=STARTAN3, 2=BROWNGRN, 3=COMPTILE, 4=BROWN1, 5=BIGDOOR2, 6=BIGDOOR4, 7=EXITDOOR */\n"
        "static const uint8_t e1m1_map[16][16] = {\n"
        + map_rows
        + "\n};\n\n"
        + _fmt_cell_coords("e1m1_px_xy", px_coords)
        + _fmt_cell_coords("e1m1_py_xy", py_coords)
        + _fmt_cell_coords("e1m1_ang_xy", ang_coords)
        + _fmt_cell_coords("e1m1_step_xy", step_coords)
        + _fmt_cell_coords("e1m1_fire_xy", fire_coords)
        + _fmt_cell_coords("e1m1_hp_xy", hp_coords)
        + _fmt_cell_coords("e1m1_ammo_xy", ammo_coords)
        + _fmt_cell_coords("e1m1_hurt_xy", hurt_coords)
        + _fmt_cell_coords("e1m1_kills_xy", kills_coords)
        + _fmt_cell_coords("e1m1_door0_xy", door0_coords)
        + _fmt_cell_coords("e1m1_door1_xy", door1_coords)
        + _fmt_cell_coords("e1m1_medkit_xy", medkit_coords)
        + _fmt_cell_coords("e1m1_win_xy", win_coords)
        + _fmt_cell_coords("e1m1_out_px_xy", out_px_coords)
        + _fmt_cell_coords("e1m1_out_py_xy", out_py_coords)
        + _fmt_cell_coords("e1m1_out_ang_xy", out_ang_coords)
        + "\n"
        + _fmt_col_cell_coords("e1m1_out_dist_xy", out_dist_coords, num_cols, 4)
        + "\n"
        + _fmt_col_cell_coords("e1m1_out_tex_xy", out_tex_coords, num_cols, 3)
        + "\n"
        + _fmt_col_cell_coords("e1m1_out_u_xy", out_u_coords, num_cols, 4)
        + "\n"
        + _fmt_cell_coords("e1m1_out_shade_xy", out_shade_coords)
        + "\n"
        + _fmt_col_cell_coords("e1m1_rx_xy", rx_coords, num_cols, 8)
        + "\n"
        + _fmt_col_cell_coords("e1m1_ry_xy", ry_coords, num_cols, 8)
        + "\n"
        + _fmt_col_cell_coords("e1m1_ex_xy", ex_coords, 3, 8)
        + "\n"
        + _fmt_col_cell_coords("e1m1_ey_xy", ey_coords, 3, 8)
        + "\n"
        + _fmt_col_cell_coords("e1m1_ehp_xy", ehp_coords, 3, 2)
        + "\n"
        + _fmt_col_cell_coords("e1m1_ehurt_xy", ehurt_coords, 3, 2)
        + "\n"
        + _fmt_col_cell_coords("e1m1_efire_xy", efire_coords, 3, 2)
        + "\n"
        + _c_array("e1m1_init_lz", init_lz)
        + "\n"
        + _c_array("e1m1_f1_prefix_lz", f1_prefix_lz)
        + "\n"
        + _c_array("e1m1_tail_lz", tail_lz)
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(content)
    print(
        f"wrote {out_path} ({width}x{height}, {num_cols} cols, {prog.loop_frames}f/tick, "
        f"{prog.netlist.num_state_bits} state bits, {prog.netlist.num_gates} gates, "
        f"128/128 F1 patch bit-exact):\n"
        f"  init={len(init_bytes)}B (lz {len(init_lz)}B), "
        f"f1_prefix={len(f1_prefix)}B (lz {len(f1_prefix_lz)}B), "
        f"tail={len(tail_bytes)}B (lz {len(tail_lz)}B), "
        f"total_lz={len(init_lz) + len(f1_prefix_lz) + len(tail_lz)}B"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate LZSS-compressed C stream headers for all HDMI demos.")
    ap.add_argument("--vpu8-width", type=int, default=320)
    ap.add_argument("--vpu8-height", type=int, default=240)
    ap.add_argument(
        "--only",
        choices=["vpu8", "wireworld", "life", "cluster", "pong", "nn", "verilog", "riscv", "doom", "ai-doom", "e1m1"],
        default=None,
        help="Generate only the specified demo header (default: all 11).",
    )
    args = ap.parse_args()

    def want(name: str) -> bool:
        return args.only is None or args.only == name

    if want("vpu8"):
        generate_vpu8_header(
            os.path.join(ROOT, "pi", "firmware", "demo_vpu8_hdmi", "vpu8_stream.h"),
            width=args.vpu8_width,
            height=args.vpu8_height,
        )
    if want("wireworld"):
        generate_wireworld_header(
            os.path.join(ROOT, "pi", "firmware", "demo_wireworld_hdmi", "wireworld_stream.h"),
        )
    if want("life"):
        generate_life_header(
            os.path.join(ROOT, "pi", "firmware", "demo_life_hdmi", "life_stream.h"),
        )
    if want("cluster"):
        generate_cluster_header(
            os.path.join(ROOT, "pi", "firmware", "demo_cluster_hdmi", "cluster_stream.h"),
        )
    if want("pong"):
        generate_pong_header(
            os.path.join(ROOT, "pi", "firmware", "demo_pong_hdmi", "pong_stream.h"),
        )
    if want("nn"):
        generate_nn_header(
            os.path.join(ROOT, "pi", "firmware", "demo_nn_hdmi", "nn_stream.h"),
        )
    if want("verilog"):
        generate_verilog_header(
            os.path.join(ROOT, "pi", "firmware", "demo_verilog_hdmi", "verilog_stream.h"),
        )
    if want("riscv"):
        generate_riscv_header(
            os.path.join(ROOT, "pi", "firmware", "demo_riscv_hdmi", "riscv_stream.h"),
        )
    if want("doom"):
        generate_doom_header(
            os.path.join(ROOT, "pi", "firmware", "demo_doom_hdmi", "doom_stream.h"),
        )
    if want("ai-doom"):
        generate_ai_doom_header(
            os.path.join(ROOT, "pi", "firmware", "demo_ai_doom_hdmi", "ai_doom_stream.h"),
        )
    if want("e1m1"):
        generate_e1m1_header(
            os.path.join(ROOT, "pi", "firmware", "demo_e1m1_hdmi", "e1m1_stream.h"),
        )


if __name__ == "__main__":
    main()
