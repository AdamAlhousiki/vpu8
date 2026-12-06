"""Floorplan & 2-frame DPB H.264 bitstream compiler for VPU-8 SUBLEQ."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
    PRED_BI,
    PRED_L0,
    PredWeightTable,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    Sub8x8Pred,
    build_stream,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    ref_mod_offsets,
    weight_entry,
)

from .netlist import GateOp, VPU8Netlist


@dataclass(frozen=True)
class VPU8Program:
    netlist: VPU8Netlist
    sps: SPSConfig
    pps: PPSConfig
    width: int
    height: int
    cell_size: int  # 8 pixels
    loop_frames: int
    loop_bytes: bytes
    state_coords: dict[int, tuple[int, int]]  # state_idx -> (gx, gy) in 8x8 cell coords

    def boot_frame(self, program_bytes: list[int], color_tint: bool = True) -> bytes:
        """Render initial program + registers into Frame 0 I_PCM (black=0, gray=127)."""
        assert len(program_bytes) == self.netlist.mem_size
        y = np.zeros((self.height, self.width), dtype=np.uint8)
        bits = [0] * sum(len(v) for v in self.netlist.state_layout.values())
        for w, val in enumerate(program_bytes):
            for b, s_idx in enumerate(self.netlist.state_layout[f"TAPE_{w}"]):
                bits[s_idx] = (val >> b) & 1
        # S0 = 1 (FETCH_A)
        bits[self.netlist.state_layout["S"][0]] = 1

        for s_idx, bit in enumerate(bits):
            gx, gy = self.state_coords[s_idx]
            val = 127 if bit else 0
            y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = val

        cb = None
        cr = None
        if color_tint:
            cb = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8)
            cr = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8)
            # Subtle static region tinting in chroma (Tape=cyan-ish, Regs=amber-ish, ALU/Logic=emerald-ish)
            for name, s_list in self.netlist.state_layout.items():
                is_tape = name.startswith("TAPE_")
                c_cb, c_cr = (146, 112) if is_tape else (106, 148)
                for s_idx in s_list:
                    gx, gy = self.state_coords[s_idx]
                    cb[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cb
                    cr[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cr

        return encode_idr_ipcm_frame(self.sps, y, cb_plane=cb, cr_plane=cr, frame_num=0, poc_lsb=0)

    def full_stream(self, program_bytes: list[int], ticks: int, color_tint: bool = True) -> bytes:
        return build_stream(self.sps, self.pps, [self.boot_frame(program_bytes, color_tint=color_tint)]) + (
            self.loop_bytes * ticks
        )

    def read_state_from_y(self, y: np.ndarray) -> tuple[list[int], dict[str, int]]:
        """Decode Tape memory (un-rotated using T) and registers from an output Y plane."""
        regs: dict[str, int] = {}
        for name, s_list in self.netlist.state_layout.items():
            if name.startswith("TAPE_"):
                continue
            v = 0
            for b, s_idx in enumerate(s_list):
                gx, gy = self.state_coords[s_idx]
                px = int(y[gy * 8 + 4, gx * 8 + 4])
                if px >= 64:
                    v |= 1 << b
            regs[name] = v

        t = regs["T"]
        n = self.netlist.mem_size
        mem = [0] * n
        for w in range(n):
            v = 0
            for b, s_idx in enumerate(self.netlist.state_layout[f"TAPE_{w}"]):
                gx, gy = self.state_coords[s_idx]
                px = int(y[gy * 8 + 4, gx * 8 + 4])
                if px >= 64:
                    v |= 1 << b
            mem[(t + w) % n] = v
        return mem, regs


def compile_vpu8_program(
    netlist: VPU8Netlist,
    width: int = 320,
    height: int = 240,
    loop_frames: int | None = None,
) -> VPU8Program:
    """Schedule `netlist` into a static looping H.264 stream (multiple of 16 frames, max_num_ref=2)."""
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    w8 = width // 8
    h8 = (height + 15) // 16 * 2  # coded 8x8 rows
    total_cells = w8 * h8

    num_state = sum(len(v) for v in netlist.state_layout.values())
    if num_state >= total_cells:
        raise ValueError(f"Frame {width}x{height} ({total_cells} cells) too small for {num_state} state bits")

    # 1. Assign state bits in top rows cleanly (left-to-right, top-to-bottom)
    state_coords: dict[int, tuple[int, int]] = {}
    # Keep state_neg node ids mapped for fast lookup
    state_neg_to_s: dict[int, int] = {}
    for s_idx in range(num_state):
        gx = s_idx % w8
        gy = s_idx // w8
        state_coords[s_idx] = (gx, gy)
    for node_id, op in enumerate(netlist.nodes):
        if op.op == "NOT" and netlist.nodes[op.a].op == "STATE_INIT":
            s_idx = netlist.nodes[op.a].state_idx
            # Only the canonical first state_neg per state_idx lives at the state slot in odd frames
            if s_idx not in state_neg_to_s.values():
                state_neg_to_s[node_id] = s_idx

    scratch_start_cell = ((num_state + w8 - 1) // w8) * w8  # start scratch on a clean row

    # 2. Compute ASAP level for every combinational node
    level: dict[int, int] = {}
    for nid, op in enumerate(netlist.nodes):
        if op.op == "STATE_INIT":
            level[nid] = 0
        elif nid in state_neg_to_s:
            level[nid] = 1
        elif op.op == "NOT":
            a = op.a
            # STATE_INIT is ready at frame 0; state_neg is ready at frame 1; others at level[a]
            level[nid] = level[a] + 1
        elif op.op == "NOR":
            level[nid] = max(level[op.a], level[op.b]) + 1
        else:
            raise ValueError(op.op)

    max_comb_level = max(level[n] for n in netlist.next_state_nodes)
    # Frame K must be even and >= max_comb_level + 2 (so inverted next_state is ready at K-1), and a multiple of 16
    min_k = max_comb_level + 2
    K = ((min_k + 15) // 16) * 16
    if loop_frames is not None:
        if loop_frames < min_k or loop_frames % 16 != 0:
            raise ValueError(f"loop_frames={loop_frames} must be multiple of 16 and >= {min_k}")
        K = loop_frames

    # 3. Determine required lifetime (latest frame each non-state node is read)
    # Note: state_pos (STATE_INIT) and canonical state_neg are ALWAYS available at state_coords in every frame!
    def is_persistent_state(nid: int) -> bool:
        return netlist.nodes[nid].op == "STATE_INIT" or nid in state_neg_to_s

    # Build per-frame combinational nodes and auto-insert 1-frame NOT buffers when a wire spans > 2 frames
    # Represent live non-state value as (orig_nid, parity) where parity=0 means value, parity=1 means ~value.
    needed_at: dict[tuple[int, int], int] = {}  # (orig_nid, parity) -> max consumer frame
    # Next state nodes must be available inverted (parity=1) at frame K-1 (so frame K outputs parity=0 via NOT!)
    # Exception: tape_rotate_override states are handled automatically in-place on state slots!
    non_rot_states = [s for s in range(num_state) if s not in netlist.tape_rotate_override]
    for s in non_rot_states:
        ns = netlist.next_state_nodes[s]
        if not is_persistent_state(ns):
            needed_at[(ns, 1)] = max(needed_at.get((ns, 1), 0), K)
            # Also ensure ns itself (parity=0) is produced and converted to parity=1 by K-1
            needed_at[(ns, 0)] = max(needed_at.get((ns, 0), 0), K - 1)

    # Walk backwards from max level to propagate max consumer frame
    # First group non-state gates by their ASAP frame
    gates_at_frame: dict[int, list[int]] = {f: [] for f in range(1, K)}
    for nid, op in enumerate(netlist.nodes):
        if is_persistent_state(nid):
            continue
        gates_at_frame[level[nid]].append(nid)

    for f in range(K - 1, 0, -1):
        for nid in gates_at_frame[f]:
            op = netlist.nodes[nid]
            # Wait: check if nid itself is needed (either by a gate or as next_state)
            for inp in (op.a, op.b):
                if inp >= 0 and not is_persistent_state(inp):
                    needed_at[(inp, 0)] = max(needed_at.get((inp, 0), 0), f)

    # Collect max consumer frame for each non-state wire
    max_use: dict[int, int] = {}
    for nid, op in enumerate(netlist.nodes):
        if is_persistent_state(nid):
            continue
        f_g = level[nid]
        for inp in (op.a, op.b):
            if inp >= 0 and not is_persistent_state(inp):
                max_use[inp] = max(max_use.get(inp, 0), f_g)
    for s in non_rot_states:
        ns = netlist.next_state_nodes[s]
        if not is_persistent_state(ns):
            max_use[ns] = max(max_use.get(ns, 0), K - 1)

    # Frame scheduler using the 1-frame-delay ping-pong invariant:
    # Any non-state wire `nid` with consumers at > f simply gets NOT-toggled every frame after creation!
    frame_cells: list[dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]]] = [
        {} for _ in range(K + 1)
    ]
    wire_hist: dict[tuple[int, int], tuple[int, tuple[int, int]]] = {}  # (nid, f) -> (parity, (gx, gy))
    latest_wire_f: dict[int, int] = {}

    def resolve_wire(f: int, nid: int, want_parity: int) -> tuple[int, tuple[int, int]]:
        op = netlist.nodes[nid]
        if op.op == "STATE_INIT":
            s_idx = op.state_idx
            gx, gy = state_coords[s_idx]
            want_odd = want_parity & 1
            if ((f - 1) & 1) == want_odd:
                return 1, (gx, gy)
            assert f >= 2 and ((f - 2) & 1) == want_odd
            return 2, (gx, gy)
        if nid in state_neg_to_s:
            s_idx = state_neg_to_s[nid]
            gx, gy = state_coords[s_idx]
            want_odd = (want_parity ^ 1) & 1
            if ((f - 1) & 1) == want_odd:
                return 1, (gx, gy)
            assert f >= 2 and ((f - 2) & 1) == want_odd
            return 2, (gx, gy)

        for age in (1, 2):
            if (nid, f - age) in wire_hist:
                par, xy = wire_hist[(nid, f - age)]
                if par == want_parity:
                    return age, xy
        raise AssertionError(f"Wire {nid} (want_parity={want_parity}) not available at frame {f}")

    for f in range(1, K):
        cell_cursor = scratch_start_cell

        def alloc_cell2() -> tuple[int, int]:
            nonlocal cell_cursor
            if cell_cursor >= total_cells:
                raise RuntimeError(
                    f"Out of scratch cells at frame {f} ({cell_cursor}/{total_cells}) for {width}x{height}"
                )
            cx = cell_cursor % w8
            cy = cell_cursor // w8
            cell_cursor += 1
            return cx, cy

        for s_idx in range(num_state):
            dst_xy = state_coords[s_idx]
            if f == 1 and s_idx in netlist.tape_rotate_override:
                src_xy = state_coords[netlist.tape_rotate_override[s_idx]]
                frame_cells[f][dst_xy] = (PRED_L0, 1, src_xy, 1, src_xy)
            else:
                frame_cells[f][dst_xy] = (PRED_L0, 1, dst_xy, 1, dst_xy)

        # 1. Propagate live wires from f - 1 (NOT-toggle every frame until max_use[nid])
        for nid, lf in list(latest_wire_f.items()):
            if lf == f - 1 and f <= max_use.get(nid, 0):
                par, xy = wire_hist[(nid, lf)]
                dst_xy = alloc_cell2()
                frame_cells[f][dst_xy] = (PRED_L0, 1, xy, 1, xy)
                wire_hist[(nid, f)] = (1 - par, dst_xy)
                latest_wire_f[nid] = f

        # 2. Emit gates at ASAP frame f
        for nid in gates_at_frame[f]:
            op = netlist.nodes[nid]
            dst_xy = alloc_cell2()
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

    # Frame K (even): update every state bit to its next value via NOT of parity=1 from K-1 or K-2!
    for s_idx in range(num_state):
        dst_xy = state_coords[s_idx]
        if s_idx in netlist.tape_rotate_override:
            frame_cells[K][dst_xy] = (PRED_L0, 1, dst_xy, 1, dst_xy)
        else:
            ns = netlist.next_state_nodes[s_idx]
            a0, xy0 = resolve_wire(K, ns, 1)
            frame_cells[K][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)

    # 4. Encode frames 1 .. K into H.264 B_8x8 slices!
    sps = SPSConfig(width=width, height=height, max_num_ref_frames=2, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=1, num_ref_idx_l1_default_active_minus1=1)
    mb_w, mb_h = sps.mb_width, sps.mb_height

    frames_bytes: list[bytes] = []
    for f in range(1, K + 1):
        fn = f % 16
        cells = frame_cells[f]
        mbs: list[MacroblockSpec] = []
        n_refs = 1 if f == 1 else 2
        mods = ref_mod_offsets([1]) if f == 1 else ref_mod_offsets([1, 2])
        pwt = PredWeightTable(
            luma_log2_weight_denom=0,
            chroma_log2_weight_denom=0,
            l0=[weight_entry(-2, 127)] * n_refs,
            l1=[weight_entry(-2, 127)] * n_refs,
        )
        part_coords = ((0, 0), (1, 0), (0, 1), (1, 1))
        for my in range(mb_h):
            for mx in range(mb_w):
                parts: list[Sub8x8Pred] = []
                for px_off, py_off in part_coords:
                    gx = mx * 2 + px_off
                    gy = my * 2 + py_off
                    if (gx, gy) in cells:
                        mode, a0, (sx0, sy0), a1, (sx1, sy1) = cells[(gx, gy)]
                        mv0 = ((sx0 - gx) * 32, (sy0 - gy) * 32)  # 8 pixels * 4 qpel = 32
                        mv1 = ((sx1 - gx) * 32, (sy1 - gy) * 32)
                        parts.append(
                            Sub8x8Pred(mode=mode, ref_l0=a0 - 1, mv_l0=mv0, ref_l1=a1 - 1, mv_l1=mv1)
                        )
                    else:
                        # Unused cell: stay (0,0) with NOT
                        parts.append(Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)))
                mbs.append(MacroblockSpec(kind="B_8x8", parts=tuple(parts)))  # type: ignore[arg-type]

        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=n_refs,
            num_ref_l1=n_refs,
            ref_pic_list_mod_l0=mods,
            ref_pic_list_mod_l1=mods,
            pred_weight_table=pwt,
        )
        frames_bytes.append(encode_frame_slices(sps, pps, [sl], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    return VPU8Program(
        netlist=netlist,
        sps=sps,
        pps=pps,
        width=width,
        height=height,
        cell_size=8,
        loop_frames=K,
        loop_bytes=b"".join(frames_bytes),
        state_coords=state_coords,
    )
