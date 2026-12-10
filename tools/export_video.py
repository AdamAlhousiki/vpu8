#!/usr/bin/env python3
"""Export standalone playable Annex-B .h264 (and lossless .mp4) proof videos for VPU-8 demos."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vpu8.ai_doom import (
    ACTION_NAMES,
    ai_doom_step_ref,
    compile_ai_doom_to_h264,
    compute_v3d_grid,
    make_ai_doom_initial_state,
    render_v3d_ascii,
)
from vpu8.cpu import (
    build_vpu8_netlist,
    compile_vpu8_cluster,
    compile_vpu8_program,
    make_counter_program,
    make_decrypt_program,
    make_mini_fib_program,
)
from vpu8.doom import (
    DEFAULT_NUM_COLS,
    compile_doom_to_h264,
    doom_step_ref,
    make_initial_state,
    render_ascii_3d,
    unpack_col_field,
    unpack_doom_frame,
)
from vpu8.doom_wad import (
    DEFAULT_NUM_COLS as E1M1_DEFAULT_NUM_COLS,
    compile_e1m1_to_h264,
    e1m1_step_ref,
    get_default_e1m1_world,
    make_e1m1_initial_state,
    unpack_e1m1_frame,
)
from vpu8.h264 import encode_pps_nal, encode_sps_nal
from vpu8.life import LIFE_ALIVE, build_life_program, life_step_ref, make_hdmi_life_world
from vpu8.nn import SHOWCASE_DIGITS, compile_nn_to_h264, get_pretrained_model
from vpu8.riscv import (
    STATE_NAMES,
    build_rv32_netlist,
    compile_rv32_to_h264,
    make_rv32_decrypt,
    make_rv32_fibonacci,
    make_rv32_primes,
    rv32_disasm,
    rv32_run,
)
from vpu8.verilog import compile_verilog_to_h264, make_7seg_visual_layout
from vpu8.wireworld import (
    WW_COPPER,
    WW_HEAD,
    WW_TAIL,
    build_wireworld_program,
    make_showcase_circuit,
    wireworld_step_ref,
)

DEFAULT_TICKS: dict[str, int] = {
    "vpu8-decrypt": 600,
    "vpu8-fib": 600,
    "vpu8-cluster": 600,
    "life": 60,
    "wireworld": 60,
    "pong": 120,
    "nn": 1,
    "verilog-7seg": 20,
    "verilog-simon": 16,
    "riscv-decrypt": 4500,
    "riscv-fib": 3900,
    "riscv-primes": 4000,
    "doom": 96,
    "ai-doom": 480,
    "e1m1": 240,
}


def _find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("ffmpeg not found on PATH or standard locations; required for --mp4 / --verify")


def _write_h264_stream(out_path: str, init_bytes: bytes, loop_bytes: bytes, ticks: int) -> int:
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    total = 0
    with open(out_path, "wb") as f:
        f.write(init_bytes)
        total += len(init_bytes)
        # Write loop in modest batches to stay fast with minimal memory usage
        batch_n = max(1, min(ticks, (1024 * 1024) // max(1, len(loop_bytes))))
        batch = loop_bytes * batch_n
        rem = ticks
        while rem >= batch_n:
            f.write(batch)
            total += len(batch)
            rem -= batch_n
        if rem > 0:
            tail = loop_bytes * rem
            f.write(tail)
            total += len(tail)
    return total


def _wrap_mp4(h264_path: str, mp4_path: str, fps: float) -> int:
    ffmpeg = _find_ffmpeg()
    parent = os.path.dirname(os.path.abspath(mp4_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "+genpts",
        "-r",
        f"{fps:g}",
        "-f",
        "h264",
        "-i",
        h264_path,
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        mp4_path,
    ]
    subprocess.run(cmd, check=True)
    return os.path.getsize(mp4_path)


def _write_raw_stream(out_path: str, data: bytes) -> int:
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)
    return len(data)


def _decode_frames_y(h264_path: str, width: int, height: int, frame_indices: list[int]) -> list[np.ndarray]:
    ffmpeg = _find_ffmpeg()
    expr = "+".join(f"eq(n\\,{idx})" for idx in frame_indices)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "h264",
        "-i",
        h264_path,
        "-vf",
        f"select={expr}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = width * height * 3 // 2
    expected = frame_bytes * len(frame_indices)
    if len(proc.stdout) != expected:
        raise RuntimeError(
            f"ffmpeg returned {len(proc.stdout)} bytes for {len(frame_indices)} frames (expected {expected})"
        )
    y_size = width * height
    frames: list[np.ndarray] = []
    for i in range(len(frame_indices)):
        off = i * frame_bytes
        y = np.frombuffer(proc.stdout[off : off + y_size], dtype=np.uint8).reshape(height, width).copy()
        frames.append(y)
    return frames


def _decode_final_y(h264_path: str, width: int, height: int, final_frame_idx: int) -> np.ndarray:
    return _decode_frames_y(h264_path, width, height, [final_frame_idx])[0]


def _fmt_ascii(data: list[int]) -> str:
    return "".join(chr(b) if 32 <= b < 127 else "." for b in data)


def _words_to_bytes_le(words: list[int]) -> list[int]:
    out: list[int] = []
    for w in words:
        out.append(w & 0xFF)
        out.append((w >> 8) & 0xFF)
        out.append((w >> 16) & 0xFF)
        out.append((w >> 24) & 0xFF)
    return out


def _rv32_state_name(state_oh: int) -> str:
    for i, name in enumerate(STATE_NAMES):
        if state_oh & (1 << i):
            return name
    return f"0x{state_oh:02x}"


def _fmt_size(nbytes: int) -> str:
    if nbytes >= 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.2f} MiB ({nbytes:,} B)"
    if nbytes >= 1024:
        return f"{nbytes / 1024:.1f} KiB ({nbytes:,} B)"
    return f"{nbytes} B"


def _render_e1m1_ascii_3d(
    out_dist: list[int],
    out_tex: list[int],
    out_shade: list[int],
    height: int = 14,
    fire_anim: int = 0,
) -> str:
    """Render a 2-chars-per-column ASCII 3D perspective viewport for E1M1 textures (1..7)."""
    n_cols = len(out_dist)
    # 1=STARTAN3, 2=BROWNGRN, 3=COMPTILE, 4=BROWN1, 5=BIGDOOR2, 6=BIGDOOR4, 7=EXITDOOR
    wall_glyph = {
        (1, 0): "##", (1, 1): "::",
        (2, 0): "%%", (2, 1): ";;",
        (3, 0): "@@", (3, 1): "==",
        (4, 0): "&&", (4, 1): "--",
        (5, 0): "[]", (5, 1): "{}",
        (6, 0): "][", (6, 1): "}{",
        (7, 0): "$$", (7, 1): "++",
    }
    border = "+" + "--" * n_cols + "+"
    rows: list[str] = [border]
    half_h = height / 2.0

    for r in range(height):
        line = ["|"]
        for c in range(n_cols):
            d = out_dist[c]
            t = out_tex[c]
            s = out_shade[c]
            if t == 0:
                wall_h = 0
            else:
                eff_d = max(1, d - 1)
                wall_h = min(height, max(2, int(round((height * 2.4) / eff_d))))
            top = int(round(half_h - wall_h / 2.0))
            bot = top + wall_h
            if top <= r < bot:
                line.append(wall_glyph.get((t, s), "##"))
            elif r < top:
                line.append("  ")
            else:
                line.append(".." if r >= height - 3 else " .")
        line.append("|")
        rows.append("".join(line))

    if fire_anim > 0 and height >= 4:
        mid = 1 + n_cols
        row_gun = list(rows[-1])
        row_flash = list(rows[-2])
        if mid + 2 < len(row_gun):
            row_gun[mid - 2 : mid + 2] = list("/||\\")
            if fire_anim >= 2:
                row_flash[mid - 2 : mid + 2] = list("*##*")
            else:
                row_flash[mid - 1 : mid + 1] = list("**")
        rows[-1] = "".join(row_gun)
        rows[-2] = "".join(row_flash)

    rows.append(border)
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export standalone playable Annex-B .h264 (and optional lossless .mp4) proof videos."
    )
    ap.add_argument(
        "--demo",
        required=True,
        choices=[
            "vpu8-decrypt",
            "vpu8-fib",
            "vpu8-cluster",
            "life",
            "wireworld",
            "pong",
            "nn",
            "verilog-7seg",
            "verilog-simon",
            "riscv-decrypt",
            "riscv-fib",
            "riscv-primes",
            "doom",
            "ai-doom",
            "e1m1",
        ],
        help="Silicon demo to compile and export.",
    )
    ap.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Number of computation ticks to append (defaults vary per demo).",
    )
    ap.add_argument(
        "--message",
        default=None,
        help="Plaintext message for vpu8-decrypt (default: 'DECODED BY H264!') or riscv-decrypt (default: 'RISC-V RV32E IN H.264!! ').",
    )
    ap.add_argument(
        "--digit",
        default="all",
        help="Digit for --demo nn: 'all' (0..9 concatenated) or a single digit 0..9 (default: 'all').",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output Annex-B .h264 path (default: <demo>.h264).",
    )
    ap.add_argument(
        "--mp4",
        default=None,
        help="Optional output .mp4 path wrapped losslessly with ffmpeg (-c:v copy).",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frame rate metadata for --mp4 wrapper (default: 30).",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Decode the final frame with ffmpeg and print verified CPU / cellular-automaton state.",
    )
    args = ap.parse_args()

    ticks = DEFAULT_TICKS[args.demo] if args.ticks is None else args.ticks
    if ticks < 0:
        ap.error("--ticks must be >= 0")
    out_path = args.out or f"{args.demo}.h264"

    raw_stream: bytes | None = None
    custom_verify_fn = None
    total_frames: int | None = None

    if args.demo == "vpu8-decrypt":
        mem_size = 64
        msg = args.message if args.message is not None else "DECODED BY H264!"
        nl = build_vpu8_netlist(mem_size)
        prog = compile_vpu8_program(nl, width=320, height=240)
        img, buf_addr, msg_len = make_decrypt_program(
            mem_size, plaintext=msg, key_init=73, key_step=29
        )
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            mem, regs = prog.read_state_from_y(y)
            buf = mem[buf_addr : buf_addr + msg_len]
            text = _fmt_ascii(buf)
            matched = sum(1 for a, b in zip(buf, msg.encode("latin-1")) if a == b)
            print(
                f"[verify] vpu8-decrypt @ tick {ticks}: "
                f"PC={regs['PC']} T={regs['T']} S=0x{regs['S']:02x} | "
                f"buf=\"{text}\" ({matched}/{msg_len} chars decrypted)"
            )

    elif args.demo == "vpu8-fib":
        mem_size = 64
        fib_count = 8
        nl = build_vpu8_netlist(mem_size)
        prog = compile_vpu8_program(nl, width=320, height=240)
        img, fib_addr = make_mini_fib_program(mem_size, count=fib_count)
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(img)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            mem, regs = prog.read_state_from_y(y)
            fib_vals = mem[fib_addr : fib_addr + fib_count]
            print(
                f"[verify] vpu8-fib @ tick {ticks}: "
                f"PC={regs['PC']} T={regs['T']} S=0x{regs['S']:02x} | "
                f"fib[0..{fib_count - 1}]={fib_vals}"
            )

    elif args.demo == "vpu8-cluster":
        mem_size = 64
        cluster = compile_vpu8_cluster(
            mem_size=mem_size, cols=2, rows=2, core_width=320, core_height=240
        )
        c0_msg = "CORE0: H264!"
        c2_msg = "CORE2: SIMD!"
        img_c0, c0_addr, c0_len = make_decrypt_program(mem_size, plaintext=c0_msg, key_init=73, key_step=29)
        c1_count = 8
        img_c1, c1_addr = make_mini_fib_program(mem_size, count=c1_count)
        img_c2, c2_addr, c2_len = make_decrypt_program(mem_size, plaintext=c2_msg, key_init=41, key_step=17)
        c3_target = 99
        img_c3, c3_addr = make_counter_program(mem_size, target=c3_target)

        init_bytes = (
            encode_sps_nal(cluster.sps)
            + encode_pps_nal(cluster.pps)
            + cluster.boot_frame([img_c0, img_c1, img_c2, img_c3])
        )
        loop_bytes = cluster.loop_bytes
        width, height, loop_frames = cluster.width, cluster.height, cluster.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            m0, r0 = cluster.read_core_state_from_y(y, 0)
            m1, r1 = cluster.read_core_state_from_y(y, 1)
            m2, r2 = cluster.read_core_state_from_y(y, 2)
            m3, r3 = cluster.read_core_state_from_y(y, 3)
            b0 = m0[c0_addr : c0_addr + c0_len]
            b2 = m2[c2_addr : c2_addr + c2_len]
            k0 = sum(1 for a, b in zip(b0, c0_msg.encode("latin-1")) if a == b)
            k2 = sum(1 for a, b in zip(b2, c2_msg.encode("latin-1")) if a == b)
            print(f"[verify] vpu8-cluster (4 cores) @ tick {ticks}:")
            print(f"  Core 0 (Decrypt): PC={r0['PC']:2d} T={r0['T']:2d} buf=\"{_fmt_ascii(b0)}\" ({k0}/{c0_len})")
            print(f"  Core 1 (Fib):     PC={r1['PC']:2d} T={r1['T']:2d} fib={m1[c1_addr : c1_addr + c1_count]}")
            print(f"  Core 2 (Decrypt): PC={r2['PC']:2d} T={r2['T']:2d} buf=\"{_fmt_ascii(b2)}\" ({k2}/{c2_len})")
            print(f"  Core 3 (Counter): PC={r3['PC']:2d} T={r3['T']:2d} count={m3[c3_addr]}/{c3_target}")

    elif args.demo == "life":
        grid_w, grid_h, cell = 80, 48, 4
        prog = build_life_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
        grid0 = make_hdmi_life_world(grid_w, grid_h)
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = grid_w * cell, grid_h * cell, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            ref = grid0.copy()
            for _ in range(ticks):
                ref = life_step_ref(ref)
            exp_y = np.repeat(np.repeat(ref, cell, axis=0), cell, axis=1)
            exact = bool(np.array_equal(y, exp_y))
            grid = y[cell // 2 :: cell, cell // 2 :: cell]
            alive = int(np.sum(grid == LIFE_ALIVE))
            print(
                f"[verify] life @ gen {ticks}: alive_cells={alive} / {grid_w * grid_h} | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            if not exact:
                raise SystemExit(1)

    elif args.demo == "wireworld":
        grid_w, grid_h, cell = 64, 32, 4
        prog = build_wireworld_program(grid_w=grid_w, grid_h=grid_h, cell_size=cell)
        grid0 = make_showcase_circuit(grid_w, grid_h)
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(grid0)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = grid_w * cell, grid_h * cell, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            ref = grid0.copy()
            for _ in range(ticks):
                ref = wireworld_step_ref(ref)
            exp_y = np.repeat(np.repeat(ref, cell, axis=0), cell, axis=1)
            exact = bool(np.array_equal(y, exp_y))
            grid = y[cell // 2 :: cell, cell // 2 :: cell]
            heads = int(np.sum(grid == WW_HEAD))
            tails = int(np.sum(grid == WW_TAIL))
            copper = int(np.sum(grid == WW_COPPER))
            print(
                f"[verify] wireworld @ tick {ticks}: "
                f"heads={heads} tails={tails} copper={copper} | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            if not exact:
                raise SystemExit(1)

    elif args.demo == "pong":
        pong_path = os.path.join(ROOT, "examples", "verilog", "pong.v")
        with open(pong_path) as f:
            src = f.read()
        prog = compile_verilog_to_h264(src, width=320, height=240)
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        # Scripted AI-vs-AI rally with live Frame-1 I_PCM button inputs:
        # P2 uses built-in Verilog AI (ai_en=1), P1 tracks the ball, with two brief
        # scripted openings so both players rally AND score during the 120-tick match!
        st = list(prog.netlist.init_bits)
        ref_out: dict[str, int] = dict(prog.netlist.init_output_values)
        for sig in ("bx", "by", "vx", "vy", "p1_y", "p2_y", "s1", "s2"):
            ref_out[sig] = prog.netlist.decode_state(st)[sig]
        inputs_per_tick: list[dict[str, int]] = []
        for t in range(ticks):
            cur = prog.netlist.decode_state(st)
            by, p1_y = cur["by"], cur["p1_y"]
            if 32 <= t < 48:
                p1_up, p1_dn = 1, 0
            else:
                p1_up = 1 if by < p1_y + 1 else 0
                p1_dn = 1 if by > p1_y + 2 else 0
            if 102 <= t < 120:
                ai_en, p2_up, p2_dn = 0, 0, 1
            else:
                ai_en, p2_up, p2_dn = 1, 0, 0
            inp = {
                "p1_up": p1_up,
                "p1_dn": p1_dn,
                "p2_up": p2_up,
                "p2_dn": p2_dn,
                "ai_en": ai_en,
                "rst": 0,
            }
            inputs_per_tick.append(inp)
            st, ref_out = prog.netlist.eval_tick(st, inp)

        raw_stream = prog.full_stream(ticks, inputs_per_tick=inputs_per_tick)
        total_frames = 1 + ticks * loop_frames

        def verify_fn(y: np.ndarray) -> None:
            out = prog.read_outputs_from_y(y)
            exact = out == ref_out
            print(
                f"[verify] pong @ tick {ticks}: "
                f"ball=({out['bx']},{out['by']}) vel=({out['vx']},{out['vy']}) "
                f"p1_y={out['p1_y']} p2_y={out['p2_y']} "
                f"score={out['s1']}-{out['s2']} "
                f"seg=({out['seg1']:07b},{out['seg2']:07b}) | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            if not exact:
                print(f"  expected={ref_out}\n  got     ={out}")
                raise SystemExit(1)

    elif args.demo == "nn":
        model = get_pretrained_model()
        nn = compile_nn_to_h264(model, width=320, height=240)
        width, height, loop_frames = nn.width, nn.height, nn.num_frames

        if args.digit == "all":
            selected = list(SHOWCASE_DIGITS[:10])
        elif args.digit.isdigit() and 0 <= int(args.digit) <= 9:
            selected = [SHOWCASE_DIGITS[int(args.digit)]]
        else:
            ap.error("--digit must be 'all' or an integer in 0..9")

        raw_stream = b"".join(nn.infer_stream(img) for _, _, img in selected)
        per_digit_frames = 1 + nn.num_frames
        ticks = len(selected)
        total_frames = len(selected) * per_digit_frames

        def _verify_nn() -> None:
            indices = [i * per_digit_frames + nn.num_frames for i in range(len(selected))]
            ys = _decode_frames_y(out_path, width, height, indices)
            offset = model.logit_offset
            all_exact = True
            correct = 0
            print(f"[verify] nn ({len(selected)} digit(s), {nn.num_frames} B-frames/digit):")
            for (label, name, img), y in zip(selected, ys):
                hidden, logits, pred = nn.read_outputs_from_y(y)
                ref_h, ref_l, ref_p = nn.forward_ref(img)
                exact = bool(np.array_equal(hidden, ref_h) and np.array_equal(logits, ref_l) and pred == ref_p)
                if not exact:
                    all_exact = False
                if pred == label:
                    correct += 1
                top3 = np.argsort(logits)[::-1][:3]
                top_str = ", ".join(f"{int(c)}:{int(logits[c]) - offset:+d}({int(logits[c])})" for c in top3)
                print(
                    f"  {name:18s} label={label} pred={pred} top3=[{top_str}] | "
                    f"ref_exact={'PASS' if exact else 'MISMATCH'}"
                )
            print(f"  summary: {correct}/{len(selected)} correct | bit_exact={'PASS' if all_exact else 'MISMATCH'}")
            if not all_exact:
                raise SystemExit(1)

        custom_verify_fn = _verify_nn

    elif args.demo == "verilog-7seg":
        cnt_path = os.path.join(ROOT, "examples", "verilog", "counter_7seg.v")
        with open(cnt_path) as f:
            src = f.read()
        vis = make_7seg_visual_layout(320, 240, "seg")
        prog = compile_verilog_to_h264(src, width=320, height=240, visual_output_cells=vis)
        init_bytes = prog.sps_pps_bytes + prog.boot_frame()
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        st = list(prog.netlist.init_bits)
        ref_out = {
            "count": prog.netlist.decode_state(st)["count"],
            "seg": prog.netlist.init_output_values["seg"],
        }
        for _ in range(ticks):
            st, ref_out = prog.netlist.eval_tick(st, None)

        def verify_fn(y: np.ndarray) -> None:
            out = prog.read_outputs_from_y(y)
            exact = out == ref_out and out["count"] == (ticks % 10)
            vis_ok = True
            for bit_i, cells in enumerate(vis["seg"]):
                want = 1 if ((out["seg"] >> bit_i) & 1) else 0
                for gx, gy in cells:
                    got = 1 if int(y[gy * 8 + 4, gx * 8 + 4]) >= 64 else 0
                    if got != want:
                        vis_ok = False
            print(
                f"[verify] verilog-7seg @ tick {ticks}: "
                f"count={out['count']} seg=0b{out['seg']:07b} | "
                f"visual_7seg={'PASS' if vis_ok else 'MISMATCH'} "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            if not (exact and vis_ok):
                raise SystemExit(1)

    elif args.demo == "verilog-simon":
        sim_path = os.path.join(ROOT, "examples", "verilog", "simon_cipher.v")
        with open(sim_path) as f:
            src = f.read()
        prog = compile_verilog_to_h264(src, width=320, height=240)
        init_bytes = prog.sps_pps_bytes + prog.boot_frame()
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        st = list(prog.netlist.init_bits)
        ref_out = prog.netlist.decode_state(st)
        for _ in range(ticks):
            st, ref_out = prog.netlist.eval_tick(st, None)

        def verify_fn(y: np.ndarray) -> None:
            out = prog.read_outputs_from_y(y)
            exact = out == ref_out
            print(
                f"[verify] verilog-simon @ tick {ticks}: "
                f"left=0x{out['left']:02x} right=0x{out['right']:02x} "
                f"round_key=0x{out['round_key']:02x} round={out['round']} | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            if not exact:
                print(f"  expected={ref_out}\n  got     ={out}")
                raise SystemExit(1)

    elif args.demo == "riscv-decrypt":
        num_words = 32
        msg = args.message if args.message is not None else "RISC-V RV32E IN H.264!! "
        nl = build_rv32_netlist(num_words)
        prog = compile_rv32_to_h264(nl, width=640, height=480)
        words, buf_word, num_buf_words = make_rv32_decrypt(num_words, plaintext=msg)
        ref_mem, _, _, _ = rv32_run(words)
        ref_buf_words = ref_mem[buf_word : buf_word + num_buf_words]
        ref_buf_bytes = _words_to_bytes_le(ref_buf_words)
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(words)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            ram, regs, meta = prog.read_state_from_y(y)
            buf_words = ram[buf_word : buf_word + num_buf_words]
            buf_bytes = _words_to_bytes_le(buf_words)
            text = _fmt_ascii(buf_bytes)
            matched = sum(1 for a, b in zip(buf_bytes, ref_buf_bytes) if a == b)
            done_words = max(0, min(num_buf_words, (regs[1] // 4) - buf_word))
            if meta["HALTED"]:
                ok = buf_words == ref_buf_words
            else:
                ok = buf_words[:done_words] == ref_buf_words[:done_words]
            print(
                f"[verify] riscv-decrypt @ tick {ticks}: "
                f"PC=0x{meta['PC']:02x} T={meta['T']} STATE={_rv32_state_name(meta['STATE'])} "
                f"HALTED={meta['HALTED']} IR=\"{rv32_disasm(meta['IR'])}\" | "
                f"buf=\"{text}\" ({matched}/{len(ref_buf_bytes)} chars decrypted) | "
                f"ref_check={'PASS' if ok else 'MISMATCH'}"
            )
            if not ok:
                raise SystemExit(1)

    elif args.demo == "riscv-fib":
        num_words = 32
        fib_count = 16
        nl = build_rv32_netlist(num_words)
        prog = compile_rv32_to_h264(nl, width=640, height=480)
        words, out_word, _ = make_rv32_fibonacci(num_words, count=fib_count)
        ref_mem, _, _, _ = rv32_run(words)
        ref_fib = ref_mem[out_word : out_word + fib_count]
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(words)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            ram, _, meta = prog.read_state_from_y(y)
            fib_vals = ram[out_word : out_word + fib_count]
            computed = [v for v in fib_vals if v != 0]
            ok = (fib_vals == ref_fib) if meta["HALTED"] else (computed == ref_fib[: len(computed)])
            print(
                f"[verify] riscv-fib @ tick {ticks}: "
                f"PC=0x{meta['PC']:02x} T={meta['T']} STATE={_rv32_state_name(meta['STATE'])} "
                f"HALTED={meta['HALTED']} IR=\"{rv32_disasm(meta['IR'])}\" | "
                f"fib({len(computed)}/{fib_count})={computed} | "
                f"ref_check={'PASS' if ok else 'MISMATCH'}"
            )
            if not ok:
                raise SystemExit(1)

    elif args.demo == "riscv-primes":
        num_words = 32
        primes_count = 10
        nl = build_rv32_netlist(num_words)
        prog = compile_rv32_to_h264(nl, width=640, height=480)
        words, out_word, _ = make_rv32_primes(num_words, count=primes_count)
        ref_mem, _, _, _ = rv32_run(words)
        ref_primes = ref_mem[out_word : out_word + primes_count]
        init_bytes = encode_sps_nal(prog.sps) + encode_pps_nal(prog.pps) + prog.boot_frame(words)
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        def verify_fn(y: np.ndarray) -> None:
            ram, _, meta = prog.read_state_from_y(y)
            prime_vals = ram[out_word : out_word + primes_count]
            computed = [v for v in prime_vals if v != 0]
            ok = (prime_vals == ref_primes) if meta["HALTED"] else (computed == ref_primes[: len(computed)])
            print(
                f"[verify] riscv-primes @ tick {ticks}: "
                f"PC=0x{meta['PC']:02x} T={meta['T']} STATE={_rv32_state_name(meta['STATE'])} "
                f"HALTED={meta['HALTED']} IR=\"{rv32_disasm(meta['IR'])}\" | "
                f"primes({len(computed)}/{primes_count})={computed} | "
                f"ref_check={'PASS' if ok else 'MISMATCH'}"
            )
            if not ok:
                raise SystemExit(1)

    elif args.demo == "doom":
        num_cols = DEFAULT_NUM_COLS
        prog = compile_doom_to_h264(num_cols=num_cols, width=480, height=320)
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        # Scripted first-person dungeon walkthrough (16 ticks = 1 complete 3D frame):
        #   Frame 0: walk forward down the entry corridor
        #   Frame 1: walk forward & turn right toward the cyan pillar and emerald portal
        #   Frame 2: turn right & fire the plasma blaster
        #   Frame 3: walk forward & fire plasma blaster (pillar + portal + crimson walls framed)
        #   Frame 4: continue walking forward down the hallway
        #   Frame 5: walk forward, turn right & fire plasma blaster
        frame_script: list[dict[str, int]] = [
            {"in_fwd": 1},
            {"in_fwd": 1, "in_right": 1},
            {"in_right": 1, "in_fire": 1},
            {"in_fwd": 1, "in_fire": 1},
            {"in_fwd": 1},
            {"in_fwd": 1, "in_right": 1, "in_fire": 1},
        ]
        ref_state = make_initial_state(num_cols=num_cols)
        inputs_per_tick: list[dict[str, int]] = []
        for t in range(ticks):
            frame_idx = t // 16
            step_inp = frame_script[frame_idx % len(frame_script)]
            inp = {
                "in_fwd": step_inp.get("in_fwd", 0),
                "in_back": step_inp.get("in_back", 0),
                "in_left": step_inp.get("in_left", 0),
                "in_right": step_inp.get("in_right", 0),
                "in_fire": step_inp.get("in_fire", 0),
                "in_rst": step_inp.get("in_rst", 0),
            }
            inputs_per_tick.append(inp)
            ref_state = doom_step_ref(ref_state, inp, num_cols=num_cols)

        raw_stream = prog.full_stream(ticks, inputs_per_tick=inputs_per_tick)
        total_frames = 1 + ticks * loop_frames

        def verify_fn(y: np.ndarray) -> None:
            out = prog.read_outputs_from_y(y)
            dec = unpack_doom_frame(out, num_cols=num_cols)
            ref = unpack_doom_frame(ref_state, num_cols=num_cols)
            exact = (
                out["step"] == ref_state["step"]
                and dec["px"] == ref["px"]
                and dec["py"] == ref["py"]
                and dec["ang"] == ref["ang"]
                and dec["fire_anim"] == ref["fire_anim"]
                and dec["dist"] == ref["dist"]
                and dec["mat"] == ref["mat"]
                and dec["shade"] == ref["shade"]
            )
            ang_deg = dec["ang"] * 360.0 / 64.0
            print(
                f"[verify] doom @ tick {ticks} ({ticks // 16} 3D frames, step={dec['step']}): "
                f"pos=({dec['px'] / 16.0:.2f},{dec['py'] / 16.0:.2f}) "
                f"ang={dec['ang']} ({ang_deg:.1f}deg) fire={dec['fire_anim']} | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            print(
                render_ascii_3d(
                    dec["dist"],
                    dec["mat"],
                    dec["shade"],
                    height=14,
                    fire_anim=dec["fire_anim"],
                )
            )
            if not exact:
                print(f"  expected={ref}\n  got     ={dec}")
                raise SystemExit(1)

    elif args.demo == "ai-doom":
        num_cols = DEFAULT_NUM_COLS
        prog = compile_ai_doom_to_h264(num_cols=num_cols, width=480, height=320)
        init_bytes = prog.sps_pps_bytes + prog.boot_frame()
        loop_bytes = prog.loop_bytes
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        ref_state = make_ai_doom_initial_state(num_cols=num_cols)
        for _ in range(ticks):
            ref_state = ai_doom_step_ref(ref_state, policy=prog.policy, num_cols=num_cols)

        def verify_fn(y: np.ndarray) -> None:
            raw = prog.read_raw_state_from_y(y)
            st = prog.read_state_from_y(y)
            v3d = prog.read_v3d_from_y(y)

            ref_dist = unpack_col_field(ref_state["out_dist"], num_cols, 4)
            ref_mat = unpack_col_field(ref_state["out_mat"], num_cols, 2)
            ref_shade = unpack_col_field(ref_state["out_shade"], num_cols, 1)
            ref_h = [(ref_state["ai_h"] >> j) & 1 for j in range(8)]
            ref_act = [(ref_state["ai_act"] >> k) & 1 for k in range(4)]
            ref_mem = ref_state["ai_mem"] & 1
            ref_v3d = compute_v3d_grid(ref_dist, ref_mat)

            pose_ok = (
                raw["px"] == ref_state["px"]
                and raw["py"] == ref_state["py"]
                and raw["ang"] == ref_state["ang"]
                and st.out_px == ref_state["out_px"]
                and st.out_py == ref_state["out_py"]
                and st.out_ang == ref_state["out_ang"]
                and st.step == ref_state["step"]
                and st.fire_anim == ref_state["fire_anim"]
            )
            cols_ok = (
                st.out_dist == ref_dist
                and st.out_mat == ref_mat
                and st.out_shade == ref_shade
            )
            nn_ok = (
                st.ai_h == ref_h
                and st.ai_act == ref_act
                and st.ai_mem == ref_mem
            )
            v3d_ok = v3d == ref_v3d
            exact = pose_ok and cols_ok and nn_ok and v3d_ok

            active_h = [f"H{j}" for j, b in enumerate(st.ai_h) if b]
            active_act = [ACTION_NAMES[k] for k, b in enumerate(st.ai_act) if b]
            ang_deg = st.out_ang * 360.0 / 64.0
            print(
                f"[verify] ai-doom @ tick {ticks} ({ticks // 16} 3D frames, step={st.step}): "
                f"pos=({st.out_px / 16.0:.2f},{st.out_py / 16.0:.2f}) "
                f"ang={st.out_ang} ({ang_deg:.1f}deg) fire={st.fire_anim} | "
                f"H=[{','.join(active_h) or 'none'}] "
                f"ACT=[{','.join(active_act) or 'IDLE'}] mem={st.ai_mem} | "
                f"v3d={'PASS' if v3d_ok else 'MISMATCH'} "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            print(
                render_ascii_3d(
                    st.out_dist,
                    st.out_mat,
                    st.out_shade,
                    height=14,
                    fire_anim=st.fire_anim,
                )
            )
            print("Self-rendered 24x8 H.264 pixel viewport (v3d):")
            print(render_v3d_ascii(v3d))
            if not exact:
                print(
                    f"  checks: pose={pose_ok} cols={cols_ok} nn={nn_ok} v3d={v3d_ok}\n"
                    f"  expected: pos=({ref_state['out_px']},{ref_state['out_py']}) ang={ref_state['out_ang']} "
                    f"H={ref_h} ACT={ref_act} mem={ref_mem}\n"
                    f"  got     : pos=({st.out_px},{st.out_py}) ang={st.out_ang} "
                    f"H={st.ai_h} ACT={st.ai_act} mem={st.ai_mem}"
                )
                raise SystemExit(1)

    elif args.demo == "e1m1":
        world = get_default_e1m1_world()
        num_cols = E1M1_DEFAULT_NUM_COLS
        prog = compile_e1m1_to_h264(world=world, num_cols=num_cols, width=640, height=432)
        width, height, loop_frames = prog.width, prog.height, prog.loop_frames

        # Scripted authentic E1M1: Hangar playthrough (16 ticks = 1 complete 3D frame):
        #   Frames 0..5:   Walk North down Hangar between STARTAN3 pillars, shoot & kill Zombieman #0
        #   Frames 6..14:  Advance past pillars and turn right to frame BIGDOOR2 + Computer Room
        #   Frames 15..19: Approach & open BIGDOOR2 (in_use=1) and look into the Blue Computer Room
        frame_script: list[dict[str, int]] = [
            {"in_fwd": 1},                                # F0: walk down Hangar
            {"in_fwd": 1, "in_fire": 1},                  # F1: shoot Zombieman #0 (HP 2->1)
            {"in_fwd": 1},                                # F2: advance down Hangar
            {"in_fwd": 1},                                # F3: advance down Hangar
            {"in_fwd": 1, "in_right": 1},                 # F4: slight turn NE (ang=50)
            {"in_fwd": 1, "in_fire": 1},                  # F5: kill Zombieman #0 (HP 1->0, kills=1)
            {"in_fwd": 1},                                # F6: stride between Hangar pillars
            {"in_fwd": 1},                                # F7
            {"in_fwd": 1},                                # F8
            {"in_fwd": 1},                                # F9
            {"in_fwd": 1},                                # F10
            {"in_fwd": 1, "in_right": 1},                 # F11: turn toward BIGDOOR2 (ang=52)
            {"in_fwd": 1, "in_right": 1},                 # F12: clear right pillar (ang=54)
            {"in_fwd": 1, "in_right": 1},                 # F13: head NE toward BIGDOOR2 (ang=56)
            {"in_fwd": 1, "in_right": 1, "in_use": 1},    # F14: frame BIGDOOR2 + COMPTILE (ang=58)
            {"in_fwd": 1, "in_use": 1},                   # F15: approach BIGDOOR2
            {"in_fwd": 1, "in_use": 1},                   # F16: open BIGDOOR2
            {"in_fwd": 1, "in_use": 1},                   # F17: look into Blue Computer Room
            {"in_fwd": 1, "in_right": 1},                 # F18: turn into Computer Room
            {"in_fwd": 1, "in_right": 1},                 # F19: advance into Computer Room
        ]
        ref_state = make_e1m1_initial_state(world=world, num_cols=num_cols)
        inputs_per_tick: list[dict[str, int]] = []
        for t in range(ticks):
            frame_idx = t // 16
            step_inp = frame_script[frame_idx] if frame_idx < len(frame_script) else {"in_fwd": 1, "in_use": 1}
            inp = {
                "in_fwd": step_inp.get("in_fwd", 0),
                "in_back": step_inp.get("in_back", 0),
                "in_left": step_inp.get("in_left", 0),
                "in_right": step_inp.get("in_right", 0),
                "in_fire": step_inp.get("in_fire", 0),
                "in_use": step_inp.get("in_use", 0),
                "in_rst": step_inp.get("in_rst", 0),
            }
            inputs_per_tick.append(inp)
            ref_state = e1m1_step_ref(ref_state, inp, world=world, num_cols=num_cols)

        raw_stream = prog.full_stream(ticks, inputs_per_tick=inputs_per_tick)
        total_frames = 1 + ticks * loop_frames

        def verify_fn(y: np.ndarray) -> None:
            out = prog.read_outputs_from_y(y)
            dec = unpack_e1m1_frame(out, num_cols=num_cols)
            ref = unpack_e1m1_frame(ref_state, num_cols=num_cols)
            mismatches = {k: (ref_state[k], out[k]) for k in out if out[k] != ref_state[k]}
            exact = len(mismatches) == 0 and dec == ref
            ang_deg = dec["ang"] * 360.0 / 64.0
            print(
                f"[verify] e1m1 @ tick {ticks} ({ticks // 16} 3D frames, step={dec['step']}): "
                f"pos=({dec['px'] / 16.0:.2f},{dec['py'] / 16.0:.2f}) "
                f"ang={dec['ang']} ({ang_deg:.1f}deg) | "
                f"HP={dec['player_hp']} AMMO={dec['player_ammo']} KILLS={dec['kills']} "
                f"fire={dec['fire_anim']} hurt={dec['hurt_flash']} | "
                f"doors=({dec['door0_open']},{dec['door1_open']}) "
                f"medkit={dec['medkit_taken']} win={dec['level_win']} | "
                f"ref_exact={'PASS' if exact else 'MISMATCH'}"
            )
            enemy_names = [e[0] for e in world.enemies]
            enemy_strs = [
                f"E{i}:{enemy_names[i]}@({e['x'] / 16.0:.2f},{e['y'] / 16.0:.2f}) "
                f"hp={e['hp']} hurt={e['hurt']} fire={e['fire']}"
                for i, e in enumerate(dec["enemies"])
            ]
            print("  enemies: " + " | ".join(enemy_strs))
            print(
                _render_e1m1_ascii_3d(
                    dec["dist"],
                    dec["tex"],
                    dec["shade"],
                    height=14,
                    fire_anim=dec["fire_anim"],
                )
            )
            if not exact:
                print(f"  mismatches={mismatches}")
                raise SystemExit(1)

    else:
        raise AssertionError(f"Unknown demo: {args.demo}")

    if raw_stream is not None:
        assert total_frames is not None
        h264_size = _write_raw_stream(out_path, raw_stream)
    else:
        total_frames = 1 + ticks * loop_frames
        h264_size = _write_h264_stream(out_path, init_bytes, loop_bytes, ticks)

    print(
        f"wrote {out_path}: demo={args.demo} {width}x{height} "
        f"ticks={ticks} frames={total_frames} ({loop_frames}f/tick) size={_fmt_size(h264_size)}"
    )

    if args.mp4:
        mp4_size = _wrap_mp4(out_path, args.mp4, args.fps)
        print(f"wrote {args.mp4}: lossless copy @ {args.fps:g} fps size={_fmt_size(mp4_size)}")

    if args.verify:
        if custom_verify_fn is not None:
            custom_verify_fn()
        else:
            final_y = _decode_final_y(out_path, width, height, ticks * loop_frames)
            verify_fn(final_y)


if __name__ == "__main__":
    main()
