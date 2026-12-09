"""2-frame DPB H.264 B-slice compiler for arbitrary Verilog/Yosys NOT/NOR netlists with live I_PCM inputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vpu8.h264 import (
    BitWriter,
    MacroblockSpec,
    PPSConfig,
    PRED_BI,
    PRED_L0,
    PredWeightTable,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    Sub8x8Pred,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    encode_pps_nal,
    encode_sps_nal,
    pack_nal_unit,
    ref_mod_offsets,
    weight_entry,
)
from vpu8.h264.headers import SliceHeaderConfig, write_slice_header
from vpu8.h264.macroblock import encode_macroblocks

from .netlist import CircuitNetlist
from .parser import parse_verilog_to_netlist

# Exact 2-byte aligned header between consecutive I_PCM macroblocks inside SLICE_B:
# ue(0) [1 bit: 1] + ue(48) [11 bits: 00000 110001] + align_zero [4 bits: 0000]
# = 10000011 00010000 = 0x83 0x10
INTER_IPCM_HEADER = b"\x83\x10"
RBSP_TRAILER = b"\x80"
SLICE_B_NAL_HEADER = 0x41  # nal_ref_idc=2, nal_unit_type=1


def make_7seg_visual_layout(
    width: int = 320,
    height: int = 240,
    port_name: str = "seg",
    x0: int | None = None,
    y0: int | None = None,
) -> dict[str, list[list[tuple[int, int]]]]:
    """Build a visual 7-segment display coordinate map in 8x8 cell units.

    Bit order (LSB first): seg[0]=a(top), seg[1]=b(TR), seg[2]=c(BR),
    seg[3]=d(bot), seg[4]=e(BL), seg[5]=f(TL), seg[6]=g(mid).
    """
    w8 = width // 8
    h8 = height // 8
    ox = (w8 - 8) // 2 if x0 is None else x0
    oy = max(4, (h8 - 15) // 2) if y0 is None else y0
    segs: list[list[tuple[int, int]]] = [
        [(ox + i, oy) for i in range(1, 7)],           # 0: a (top)
        [(ox + 7, oy + i) for i in range(1, 7)],       # 1: b (top-right)
        [(ox + 7, oy + i) for i in range(8, 14)],      # 2: c (bot-right)
        [(ox + i, oy + 14) for i in range(1, 7)],      # 3: d (bottom)
        [(ox, oy + i) for i in range(8, 14)],          # 4: e (bot-left)
        [(ox, oy + i) for i in range(1, 7)],           # 5: f (top-left)
        [(ox + i, oy + 7) for i in range(1, 7)],       # 6: g (middle)
    ]
    return {port_name: segs}


@dataclass(frozen=True)
class VerilogH264Program:
    """Compiled H.264 bitstream program for a sequential Verilog/Yosys netlist."""

    netlist: CircuitNetlist
    sps: SPSConfig
    pps: PPSConfig
    width: int
    height: int
    cell_size: int
    loop_frames: int
    num_in_mbs: int
    first_ipcm_mb: int
    sps_pps_bytes: bytes
    frame1_rbsp_prefix: bytes          # Non-empty when num_in_mbs > 0
    frame1_static_bytes: bytes         # Non-empty when num_in_mbs == 0
    frames_2_to_K_bytes: bytes
    state_coords: dict[int, tuple[int, int]]            # state_idx -> (gx, gy)
    input_coords: dict[int, tuple[int, int]]            # pin_idx -> (gx, gy)
    output_coords: dict[str, list[tuple[int, int]]]     # port -> [(gx, gy), ...] LSB first
    visual_output_cells: dict[str, list[list[tuple[int, int]]]] = field(default_factory=dict)
    max_comb_level: int = 0
    peak_cells_used: int = 0

    @property
    def loop_bytes(self) -> bytes:
        """Static 1-tick loop bytes (with all inputs = 0 if circuit has inputs)."""
        return self.step_bytes(None)

    def boot_frame(self, state_overrides: dict[str, int] | None = None) -> bytes:
        """Render initial state bits + initial combinational outputs into Frame 0 IDR I_PCM."""
        y = np.zeros((self.height, self.width), dtype=np.uint8)
        bits = list(self.netlist.init_bits)
        if state_overrides:
            for name, val in state_overrides.items():
                if name not in self.netlist.state_signals:
                    raise KeyError(f"Unknown state signal {name!r}")
                for i, s_idx in enumerate(self.netlist.state_signals[name]):
                    bits[s_idx] = (val >> i) & 1

        for s_idx, bit in enumerate(bits):
            gx, gy = self.state_coords[s_idx]
            y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = 127 if bit else 0

        # Render initial output values into non-state output cells & visual display cells
        state_coord_set = set(self.state_coords.values())
        for port, coords in self.output_coords.items():
            init_v = self.netlist.init_output_values.get(port, 0)
            for bit_i, (gx, gy) in enumerate(coords):
                if (gx, gy) in state_coord_set:
                    continue
                val = 127 if ((init_v >> bit_i) & 1) else 0
                y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = val

        for port, bit_groups in self.visual_output_cells.items():
            init_v = self.netlist.init_output_values.get(port, 0)
            for bit_i, cells in enumerate(bit_groups):
                val = 127 if ((init_v >> bit_i) & 1) else 0
                for gx, gy in cells:
                    y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = val

        return encode_idr_ipcm_frame(self.sps, y, frame_num=0, poc_lsb=0, pps=self.pps)

    def encode_frame1_for_inputs(
        self,
        input_values: dict[str, int] | list[int] | None = None,
    ) -> bytes:
        """Encode Frame 1 Annex-B NAL unit using fast RBSP prefix + I_PCM tail patching."""
        if self.num_in_mbs == 0:
            return self.frame1_static_bytes

        pin_bits = self.netlist.pack_inputs(input_values)
        rbsp = bytearray(self.frame1_rbsp_prefix)
        chroma_128 = bytes([128]) * 128

        for mb_i in range(self.num_in_mbs):
            if mb_i > 0:
                rbsp.extend(INTER_IPCM_HEADER)
            base_p = mb_i * 4
            vals = [
                0x7F if (base_p + q < len(pin_bits) and pin_bits[base_p + q]) else 0x00
                for q in range(4)
            ]
            top_row = bytes([vals[0]]) * 8 + bytes([vals[1]]) * 8
            bot_row = bytes([vals[2]]) * 8 + bytes([vals[3]]) * 8
            rbsp.extend(top_row * 8)
            rbsp.extend(bot_row * 8)
            rbsp.extend(chroma_128)

        rbsp.extend(RBSP_TRAILER)
        return pack_nal_unit(nal_ref_idc=2, nal_unit_type=1, rbsp=bytes(rbsp))

    def step_bytes(self, input_values: dict[str, int] | list[int] | None = None) -> bytes:
        """Return the complete K-frame Annex-B byte payload for 1 clock tick with live inputs."""
        return self.encode_frame1_for_inputs(input_values) + self.frames_2_to_K_bytes

    def full_stream(
        self,
        ticks: int,
        inputs_per_tick: list[dict[str, int] | list[int] | None] | None = None,
        state_overrides: dict[str, int] | None = None,
    ) -> bytes:
        """Build a full Annex-B stream: SPS + PPS + Frame 0 + `ticks` execution loops."""
        out = bytearray(self.sps_pps_bytes)
        out.extend(self.boot_frame(state_overrides=state_overrides))
        for t in range(ticks):
            inp = inputs_per_tick[t] if (inputs_per_tick is not None and t < len(inputs_per_tick)) else None
            out.extend(self.step_bytes(inp))
        return bytes(out)

    def read_outputs_from_y(self, y: np.ndarray) -> dict[str, int]:
        """Decode all output port values from an output Y plane (Frame 0 or Frame t*K)."""
        out: dict[str, int] = {}
        for port, coords in self.output_coords.items():
            v = 0
            for bit_i, (gx, gy) in enumerate(coords):
                if int(y[gy * 8 + 4, gx * 8 + 4]) >= 64:
                    v |= 1 << bit_i
            out[port] = v
        return out

    def read_state_from_y(self, y: np.ndarray) -> dict[str, int]:
        """Decode all state registers (excluding __const1__) from an output Y plane."""
        out: dict[str, int] = {}
        for name, s_list in self.netlist.state_signals.items():
            if name == "__const1__":
                continue
            v = 0
            for bit_i, s_idx in enumerate(s_list):
                gx, gy = self.state_coords[s_idx]
                if int(y[gy * 8 + 4, gx * 8 + 4]) >= 64:
                    v |= 1 << bit_i
            out[name] = v
        return out

    def export_c_patch_template(self) -> dict[str, Any]:
        """Export bare-metal C live-input patching data & coordinate tables."""
        return {
            "name": self.netlist.name,
            "width": self.width,
            "height": self.height,
            "loop_frames": self.loop_frames,
            "num_inputs": self.netlist.num_inputs,
            "num_in_mbs": self.num_in_mbs,
            "first_ipcm_mb": self.first_ipcm_mb,
            "sps_pps_bytes": self.sps_pps_bytes,
            "boot_frame_bytes": self.boot_frame(),
            "frame1_rbsp_prefix": self.frame1_rbsp_prefix,
            "inter_ipcm_header": INTER_IPCM_HEADER,
            "rbsp_trailer": RBSP_TRAILER,
            "nal_header": SLICE_B_NAL_HEADER,
            "frames_2_to_K_bytes": self.frames_2_to_K_bytes,
            "input_signals": {k: list(v) for k, v in self.netlist.input_signals.items()},
            "input_coords": dict(self.input_coords),
            "output_coords": {k: list(v) for k, v in self.output_coords.items()},
            "state_coords": dict(self.state_coords),
        }


def _schedule_circuit(
    netlist: CircuitNetlist,
    width: int,
    height: int,
    loop_frames: int | None = None,
    visual_output_cells: dict[str, list[list[tuple[int, int]]]] | None = None,
) -> tuple[
    dict[int, tuple[int, int]],
    dict[int, tuple[int, int]],
    dict[str, list[tuple[int, int]]],
    list[dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]]],
    int,
    int,
    int,
    int,
    int,
]:
    """Schedule a CircuitNetlist onto 8x8 cells with 2-frame DPB ping-pong & bottom-right I_PCM inputs."""
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    mb_w = width // 16
    mb_h = (height + 15) // 16
    total_mbs = mb_w * mb_h
    w8 = mb_w * 2
    h8 = mb_h * 2
    total_cells = w8 * h8

    # 1. Reserve trailing I_PCM macroblocks for live inputs
    num_inputs = netlist.num_inputs
    num_in_mbs = (num_inputs + 3) // 4
    first_ipcm_mb = total_mbs - num_in_mbs
    part_coords = ((0, 0), (1, 0), (0, 1), (1, 1))

    reserved_input_cells: set[tuple[int, int]] = set()
    for mb_idx in range(first_ipcm_mb, total_mbs):
        mx = mb_idx % mb_w
        my = mb_idx // mb_w
        for px, py in part_coords:
            reserved_input_cells.add((mx * 2 + px, my * 2 + py))

    input_coords: dict[int, tuple[int, int]] = {}
    for p in range(num_inputs):
        mb_idx = first_ipcm_mb + (p // 4)
        mx = mb_idx % mb_w
        my = mb_idx // mb_w
        px, py = part_coords[p % 4]
        input_coords[p] = (mx * 2 + px, my * 2 + py)

    # 2. Allocate persistent state cells in top rows
    num_state = netlist.num_state_bits
    state_coords: dict[int, tuple[int, int]] = {}
    cursor = 0
    for s_idx in range(num_state):
        while cursor < total_cells and (cursor % w8, cursor // w8) in reserved_input_cells:
            cursor += 1
        if cursor >= total_cells:
            raise RuntimeError(f"Frame {width}x{height} too small for {num_state} state bits")
        state_coords[s_idx] = (cursor % w8, cursor // w8)
        cursor += 1

    # 3. Allocate combinational output cells (output regs share their state_coords!)
    output_coords: dict[str, list[tuple[int, int]]] = {}
    comb_output_cell_nodes: list[tuple[tuple[int, int], int]] = []  # ((gx, gy), node_id)
    reserved_visual_cells: set[tuple[int, int]] = set()
    if visual_output_cells:
        for port, bit_groups in visual_output_cells.items():
            if port not in netlist.output_signals:
                raise KeyError(f"visual_output_cells port {port!r} not in netlist.output_signals")
            out_nids = netlist.output_signals[port]
            if len(bit_groups) != len(out_nids):
                raise ValueError(f"visual_output_cells[{port!r}] length {len(bit_groups)} != {len(out_nids)}")
            for cells in bit_groups:
                for xy in cells:
                    if xy in reserved_input_cells or xy in state_coords.values():
                        raise ValueError(f"Visual cell {xy} overlaps state or input cells")
                    reserved_visual_cells.add(xy)

    for port, node_ids in netlist.output_signals.items():
        if port in netlist.state_signals and len(netlist.state_signals[port]) == len(node_ids):
            s_list = netlist.state_signals[port]
            if all(netlist.next_state_nodes[s] == nid for s, nid in zip(s_list, node_ids)):
                output_coords[port] = [state_coords[s] for s in s_list]
                continue
        coords: list[tuple[int, int]] = []
        for nid in node_ids:
            while cursor < total_cells and (
                (cursor % w8, cursor // w8) in reserved_input_cells
                or (cursor % w8, cursor // w8) in reserved_visual_cells
            ):
                cursor += 1
            if cursor >= total_cells:
                raise RuntimeError(f"Frame {width}x{height} too small for output port {port!r}")
            xy = (cursor % w8, cursor // w8)
            cursor += 1
            coords.append(xy)
            comb_output_cell_nodes.append((xy, nid))
        output_coords[port] = coords

    if visual_output_cells:
        for port, bit_groups in visual_output_cells.items():
            out_nids = netlist.output_signals[port]
            for nid, cells in zip(out_nids, bit_groups):
                for xy in cells:
                    comb_output_cell_nodes.append((xy, nid))

    fixed_cells = (
        set(state_coords.values())
        | reserved_input_cells
        | reserved_visual_cells
        | {xy for xy, _ in comb_output_cell_nodes}
    )
    scratch_pool: list[tuple[int, int]] = [
        (c % w8, c // w8) for c in range(total_cells) if (c % w8, c // w8) not in fixed_cells
    ]

    # 4. Identify canonical persistent negations (state_neg & input_neg toggle in place for free!)
    state_neg_to_s: dict[int, int] = {}
    input_neg_to_p: dict[int, int] = {}
    seen_s_neg: set[int] = set()
    seen_p_neg: set[int] = set()
    for nid, op in enumerate(netlist.nodes):
        if op.op == "NOT":
            src = netlist.nodes[op.a]
            if src.op == "STATE_INIT" and src.state_idx not in seen_s_neg:
                seen_s_neg.add(src.state_idx)
                state_neg_to_s[nid] = src.state_idx
            elif src.op == "INPUT_PIN" and src.pin_idx not in seen_p_neg:
                seen_p_neg.add(src.pin_idx)
                input_neg_to_p[nid] = src.pin_idx

    def is_persistent(nid: int) -> bool:
        op = netlist.nodes[nid]
        return op.op in ("STATE_INIT", "INPUT_PIN") or nid in state_neg_to_s or nid in input_neg_to_p

    # 5. Compute ASAP level for every node
    level: dict[int, int] = {}
    for nid, op in enumerate(netlist.nodes):
        if op.op == "STATE_INIT":
            level[nid] = 0
        elif nid in state_neg_to_s:
            level[nid] = 1
        elif op.op == "INPUT_PIN":
            level[nid] = 1
        elif nid in input_neg_to_p:
            level[nid] = 2
        elif op.op == "NOT":
            level[nid] = level[op.a] + 1
        elif op.op == "NOR":
            level[nid] = max(level[op.a], level[op.b]) + 1
        else:
            raise ValueError(f"Unknown GateOp {op.op}")

    root_nodes: list[int] = list(netlist.next_state_nodes) + [nid for _, nid in comb_output_cell_nodes]
    max_comb_level = max((level[n] for n in root_nodes), default=0)
    # Frame K must be a multiple of 16 and >= max_comb_level + 2 (so parity=1 is available at K-1 or K-2)
    min_k = max(2, max_comb_level + 2)
    K = ((min_k + 15) // 16) * 16
    if loop_frames is not None:
        if loop_frames < min_k or loop_frames % 16 != 0:
            raise ValueError(f"loop_frames={loop_frames} must be multiple of 16 and >= {min_k}")
        K = loop_frames

    # 6. Group non-persistent gates by ASAP frame and compute required propagation end frame
    gates_at_frame: dict[int, list[int]] = {f: [] for f in range(1, K)}
    for nid in range(len(netlist.nodes)):
        if not is_persistent(nid):
            gates_at_frame[level[nid]].append(nid)

    max_use: dict[int, int] = {}
    for nid, op in enumerate(netlist.nodes):
        if is_persistent(nid):
            continue
        f_g = level[nid]
        for inp in (op.a, op.b):
            if inp >= 0 and not is_persistent(inp):
                max_use[inp] = max(max_use.get(inp, 0), f_g)
    for r in root_nodes:
        if not is_persistent(r):
            max_use[r] = max(max_use.get(r, 0), K)

    # 7. Schedule frames 1 .. K using 2-frame DPB ping-pong invariant
    frame_cells: list[dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]]] = [
        {} for _ in range(K + 1)
    ]
    wire_hist: dict[tuple[int, int], tuple[int, tuple[int, int]]] = {}  # (nid, f) -> (parity, xy)
    latest_wire_f: dict[int, int] = {}

    def resolve_wire(f: int, nid: int, want_parity: int) -> tuple[int, tuple[int, int]]:
        op = netlist.nodes[nid]
        if op.op == "STATE_INIT":
            xy = state_coords[op.state_idx]
            want_odd = want_parity & 1
            if ((f - 1) & 1) == want_odd:
                return 1, xy
            assert f >= 2 and ((f - 2) & 1) == want_odd
            return 2, xy
        if nid in state_neg_to_s:
            xy = state_coords[state_neg_to_s[nid]]
            want_odd = (want_parity ^ 1) & 1
            if ((f - 1) & 1) == want_odd:
                return 1, xy
            assert f >= 3 and ((f - 2) & 1) == want_odd
            return 2, xy
        if op.op == "INPUT_PIN":
            xy = input_coords[op.pin_idx]
            # Input cell at frame t >= 1 holds parity (t - 1) & 1
            assert f >= 2
            if ((f - 2) & 1) == (want_parity & 1):
                return 1, xy
            assert f >= 3 and ((f - 3) & 1) == (want_parity & 1)
            return 2, xy
        if nid in input_neg_to_p:
            xy = input_coords[input_neg_to_p[nid]]
            # Input_neg at frame t >= 2 holds parity ((t - 1) & 1) ^ 1
            assert f >= 3
            if (((f - 2) & 1) ^ 1) == (want_parity & 1):
                return 1, xy
            assert f >= 4 and (((f - 3) & 1) ^ 1) == (want_parity & 1)
            return 2, xy

        for age in (1, 2):
            if (nid, f - age) in wire_hist:
                par, xy = wire_hist[(nid, f - age)]
                if par == want_parity:
                    return age, xy
        raise AssertionError(f"Wire {nid} (want_parity={want_parity}) not available at frame {f}")

    peak_scratch = 0
    for f in range(1, K):
        scratch_idx = 0

        def alloc_scratch() -> tuple[int, int]:
            nonlocal scratch_idx
            if scratch_idx >= len(scratch_pool):
                raise RuntimeError(
                    f"Out of scratch cells at frame {f} (need > {len(scratch_pool)}) for {width}x{height}"
                )
            xy = scratch_pool[scratch_idx]
            scratch_idx += 1
            return xy

        # State cells toggle in place during frames 1 .. K-1
        for s_idx in range(num_state):
            dst_xy = state_coords[s_idx]
            frame_cells[f][dst_xy] = (PRED_L0, 1, dst_xy, 1, dst_xy)

        # Input cells toggle in place during frames 2 .. K-1 (Frame 1 is I_PCM)
        if f >= 2:
            for p_idx in range(num_inputs):
                dst_xy = input_coords[p_idx]
                frame_cells[f][dst_xy] = (PRED_L0, 1, dst_xy, 1, dst_xy)

        # Propagate live wires from f-1 only while still needed after f (f <= max_use[nid] - 1)
        for nid, lf in list(latest_wire_f.items()):
            if lf == f - 1 and f <= max_use.get(nid, 0) - 1:
                par, xy = wire_hist[(nid, lf)]
                dst_xy = alloc_scratch()
                frame_cells[f][dst_xy] = (PRED_L0, 1, xy, 1, xy)
                wire_hist[(nid, f)] = (1 - par, dst_xy)
                latest_wire_f[nid] = f

        # Emit gates scheduled at ASAP frame f
        for nid in gates_at_frame[f]:
            op = netlist.nodes[nid]
            dst_xy = alloc_scratch()
            if op.op == "NOT":
                a0, xy0 = resolve_wire(f, op.a, 0)
                frame_cells[f][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)
            else:
                a0, xy0 = resolve_wire(f, op.a, 0)
                a1, xy1 = resolve_wire(f, op.b, 0)
                frame_cells[f][dst_xy] = (PRED_BI, a0, xy0, a1, xy1)
            if max_use.get(nid, 0) >= f + 1:
                wire_hist[(nid, f)] = (0, dst_xy)
                latest_wire_f[nid] = f

        if scratch_idx > peak_scratch:
            peak_scratch = scratch_idx

    # Frame K (even): latch next_state into state_coords, write combinational outputs + visual outputs,
    # and restore input cells right-side-up for clean visual inspection!
    for s_idx in range(num_state):
        dst_xy = state_coords[s_idx]
        ns = netlist.next_state_nodes[s_idx]
        a0, xy0 = resolve_wire(K, ns, 1)
        frame_cells[K][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)

    for dst_xy, out_nid in comb_output_cell_nodes:
        a0, xy0 = resolve_wire(K, out_nid, 1)
        frame_cells[K][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)

    for p_idx in range(num_inputs):
        dst_xy = input_coords[p_idx]
        # At K-2 (even), input cell holds ~pin -> NOT gives pin at Frame K
        frame_cells[K][dst_xy] = (PRED_L0, 2, dst_xy, 2, dst_xy)

    peak_cells_used = len(fixed_cells) + peak_scratch
    return (
        state_coords,
        input_coords,
        output_coords,
        frame_cells,
        K,
        num_in_mbs,
        first_ipcm_mb,
        max_comb_level,
        peak_cells_used,
    )


def _build_b8x8_mb(
    mx: int,
    my: int,
    cells: dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]],
) -> MacroblockSpec:
    part_coords = ((0, 0), (1, 0), (0, 1), (1, 1))
    parts: list[Sub8x8Pred] = []
    for px_off, py_off in part_coords:
        gx = mx * 2 + px_off
        gy = my * 2 + py_off
        if (gx, gy) in cells:
            mode, a0, (sx0, sy0), a1, (sx1, sy1) = cells[(gx, gy)]
            mv0 = ((sx0 - gx) * 32, (sy0 - gy) * 32)
            mv1 = ((sx1 - gx) * 32, (sy1 - gy) * 32)
            parts.append(Sub8x8Pred(mode=mode, ref_l0=a0 - 1, mv_l0=mv0, ref_l1=a1 - 1, mv_l1=mv1))
        else:
            parts.append(Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)))
    return MacroblockSpec(kind="B_8x8", parts=tuple(parts))  # type: ignore[arg-type]


def compile_verilog_to_h264(
    source_or_netlist: str | CircuitNetlist,
    width: int = 320,
    height: int = 240,
    loop_frames: int | None = None,
    visual_output_cells: dict[str, list[list[tuple[int, int]]]] | None = None,
) -> VerilogH264Program:
    """Compile Verilog RTL source or a CircuitNetlist into a 2-frame DPB H.264 bitstream program."""
    netlist = (
        parse_verilog_to_netlist(source_or_netlist)
        if isinstance(source_or_netlist, str)
        else source_or_netlist
    )

    (
        state_coords,
        input_coords,
        output_coords,
        frame_cells,
        K,
        num_in_mbs,
        first_ipcm_mb,
        max_comb_level,
        peak_cells_used,
    ) = _schedule_circuit(
        netlist,
        width=width,
        height=height,
        loop_frames=loop_frames,
        visual_output_cells=visual_output_cells,
    )

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=2, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=1, num_ref_idx_l1_default_active_minus1=1)
    mb_w, mb_h = sps.mb_width, sps.mb_height

    # Encode Frame 1
    pwt1 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(-2, 127)],
        l1=[weight_entry(-2, 127)],
    )
    mods1 = ref_mod_offsets([1])

    frame1_rbsp_prefix = b""
    frame1_static_bytes = b""

    if num_in_mbs > 0:
        b_mbs: list[MacroblockSpec] = []
        for mb_idx in range(first_ipcm_mb):
            mx = mb_idx % mb_w
            my = mb_idx // mb_w
            b_mbs.append(_build_b8x8_mb(mx, my, frame_cells[1]))

        bw = BitWriter()
        sh1 = SliceHeaderConfig(
            first_mb_in_slice=0,
            slice_type=SLICE_B,
            frame_num=1,
            pic_order_cnt_lsb=1,
            nal_ref_idc=2,
            nal_unit_type=1,
            pps_id=pps.pps_id,
            num_ref_idx_l0_active=1,
            num_ref_idx_l1_active=1,
            ref_pic_list_mod_l0=list(mods1),
            ref_pic_list_mod_l1=list(mods1),
            pred_weight_table=pwt1,
        )
        write_slice_header(bw, sps, pps, sh1)
        encode_macroblocks(bw, SLICE_B, mb_w, mb_h, 0, b_mbs, num_ref_l0=1, num_ref_l1=1)
        # Emit header of first I_PCM MB and align to exact byte boundary!
        bw.write_ue(0)   # mb_skip_run = 0
        bw.write_ue(48)  # mb_type = 48 (I_PCM in B-slice)
        bw.align_zero()
        frame1_rbsp_prefix = bw.to_rbsp()
    else:
        mbs1 = [_build_b8x8_mb(mx, my, frame_cells[1]) for my in range(mb_h) for mx in range(mb_w)]
        sl1 = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs1,
            num_ref_l0=1,
            num_ref_l1=1,
            ref_pic_list_mod_l0=mods1,
            ref_pic_list_mod_l1=mods1,
            pred_weight_table=pwt1,
        )
        frame1_static_bytes = encode_frame_slices(sps, pps, [sl1], frame_num=1, poc_lsb=1, nal_ref_idc=2)

    # Encode static Frames 2 .. K
    pwt2 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(-2, 127), weight_entry(-2, 127)],
        l1=[weight_entry(-2, 127), weight_entry(-2, 127)],
    )
    mods2 = ref_mod_offsets([1, 2])
    frames_rest: list[bytes] = []
    for f in range(2, K + 1):
        fn = f % 16
        mbs = [_build_b8x8_mb(mx, my, frame_cells[f]) for my in range(mb_h) for mx in range(mb_w)]
        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=2,
            num_ref_l1=2,
            ref_pic_list_mod_l0=mods2,
            ref_pic_list_mod_l1=mods2,
            pred_weight_table=pwt2,
        )
        frames_rest.append(encode_frame_slices(sps, pps, [sl], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    sps_pps_bytes = encode_sps_nal(sps) + encode_pps_nal(pps)

    return VerilogH264Program(
        netlist=netlist,
        sps=sps,
        pps=pps,
        width=width,
        height=height,
        cell_size=8,
        loop_frames=K,
        num_in_mbs=num_in_mbs,
        first_ipcm_mb=first_ipcm_mb,
        sps_pps_bytes=sps_pps_bytes,
        frame1_rbsp_prefix=frame1_rbsp_prefix,
        frame1_static_bytes=frame1_static_bytes,
        frames_2_to_K_bytes=b"".join(frames_rest),
        state_coords=state_coords,
        input_coords=input_coords,
        output_coords=output_coords,
        visual_output_cells=dict(visual_output_cells) if visual_output_cells else {},
        max_comb_level=max_comb_level,
        peak_cells_used=peak_cells_used,
    )
