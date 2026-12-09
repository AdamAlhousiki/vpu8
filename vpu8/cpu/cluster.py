"""Multi-Core Parallel VPU-8 SIMD Cluster compiled to a single H.264 bitstream."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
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

from .floorplan import _schedule_vpu8_cells
from .netlist import VPU8Netlist, build_vpu8_netlist

# Distinct subtle chroma palettes (tape_cb, tape_cr, reg_cb, reg_cr) per core tile
_CORE_TINTS: tuple[tuple[int, int, int, int], ...] = (
    (146, 112, 106, 148),  # Core 0: cyan tape / amber regs
    (118, 112, 140, 146),  # Core 1: emerald tape / magenta regs
    (142, 138, 104, 136),  # Core 2: violet tape / gold regs
    (120, 144, 148, 116),  # Core 3: coral tape / sky regs
)


@dataclass(frozen=True)
class VPU8ClusterProgram:
    """N = cols * rows independent VPU-8 CPUs tiled into a single H.264 stream."""

    netlist: VPU8Netlist
    sps: SPSConfig
    pps: PPSConfig
    cols: int
    rows: int
    core_width: int
    core_height: int
    width: int
    height: int
    cell_size: int  # 8 pixels
    loop_frames: int
    loop_bytes: bytes
    local_state_coords: dict[int, tuple[int, int]]

    @property
    def num_cores(self) -> int:
        return self.cols * self.rows

    def core_state_coords(self, core_idx: int) -> dict[int, tuple[int, int]]:
        """Return global 8x8 cell coordinates for every state bit of `core_idx`."""
        if not (0 <= core_idx < self.num_cores):
            raise IndexError(f"core_idx {core_idx} out of range 0..{self.num_cores - 1}")
        cx = core_idx % self.cols
        cy = core_idx // self.cols
        off_x = cx * (self.core_width // 8)
        off_y = cy * (self.core_height // 8)
        return {s_idx: (off_x + gx, off_y + gy) for s_idx, (gx, gy) in self.local_state_coords.items()}

    def boot_frame(self, program_images: list[list[int]], color_tint: bool = True) -> bytes:
        """Render `cols * rows` independent SUBLEQ programs into Frame 0 I_PCM."""
        if len(program_images) != self.num_cores:
            raise ValueError(f"Expected {self.num_cores} program images, got {len(program_images)}")

        y = np.zeros((self.height, self.width), dtype=np.uint8)
        cb = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8) if color_tint else None
        cr = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8) if color_tint else None

        num_state = sum(len(v) for v in self.netlist.state_layout.values())
        for core_idx, prog_bytes in enumerate(program_images):
            if len(prog_bytes) != self.netlist.mem_size:
                raise ValueError(
                    f"Core {core_idx} program length {len(prog_bytes)} != mem_size {self.netlist.mem_size}"
                )
            coords = self.core_state_coords(core_idx)
            bits = [0] * num_state
            for w, val in enumerate(prog_bytes):
                for b, s_idx in enumerate(self.netlist.state_layout[f"TAPE_{w}"]):
                    bits[s_idx] = (val >> b) & 1
            # S0 = 1 (FETCH_A)
            bits[self.netlist.state_layout["S"][0]] = 1

            for s_idx, bit in enumerate(bits):
                gx, gy = coords[s_idx]
                y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = 127 if bit else 0

            if cb is not None and cr is not None:
                t_cb, t_cr, r_cb, r_cr = _CORE_TINTS[core_idx % len(_CORE_TINTS)]
                for name, s_list in self.netlist.state_layout.items():
                    is_tape = name.startswith("TAPE_")
                    c_cb, c_cr = (t_cb, t_cr) if is_tape else (r_cb, r_cr)
                    for s_idx in s_list:
                        gx, gy = coords[s_idx]
                        cb[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cb
                        cr[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cr

        return encode_idr_ipcm_frame(self.sps, y, cb_plane=cb, cr_plane=cr, frame_num=0, poc_lsb=0)

    def full_stream(self, program_images: list[list[int]], ticks: int, color_tint: bool = True) -> bytes:
        """Build boot frame + `ticks` repetitions of the static multi-core clock stream."""
        return build_stream(
            self.sps,
            self.pps,
            [self.boot_frame(program_images, color_tint=color_tint)],
        ) + (self.loop_bytes * ticks)

    def read_core_state_from_y(self, y: np.ndarray, core_idx: int) -> tuple[list[int], dict[str, int]]:
        """Decode un-rotated Tape memory and registers for `core_idx` from an output Y plane."""
        coords = self.core_state_coords(core_idx)
        regs: dict[str, int] = {}
        for name, s_list in self.netlist.state_layout.items():
            if name.startswith("TAPE_"):
                continue
            v = 0
            for b, s_idx in enumerate(s_list):
                gx, gy = coords[s_idx]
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
                gx, gy = coords[s_idx]
                px = int(y[gy * 8 + 4, gx * 8 + 4])
                if px >= 64:
                    v |= 1 << b
            mem[(t + w) % n] = v
        return mem, regs


def compile_vpu8_cluster(
    mem_size: int = 64,
    cols: int = 2,
    rows: int = 2,
    core_width: int = 320,
    core_height: int = 240,
    loop_frames: int | None = None,
) -> VPU8ClusterProgram:
    """Compile `cols * rows` independent VPU-8 CPUs tiled into a single Level 4.1 H.264 stream.

    Each core tile runs the identical VPU-8 gate schedule shifted spatially onto its own
    (core_width x core_height) macroblock tile, so all motion vectors stay strictly local
    and zero cross-core interference occurs.
    """
    if cols < 1 or rows < 1:
        raise ValueError(f"cols ({cols}) and rows ({rows}) must be >= 1")
    if core_width % 16 != 0 or core_height % 16 != 0:
        raise ValueError(f"core_width ({core_width}) and core_height ({core_height}) must be multiples of 16")

    width = cols * core_width
    height = rows * core_height
    netlist = build_vpu8_netlist(mem_size)
    local_state_coords, local_frame_cells, K, _, _ = _schedule_vpu8_cells(
        netlist, width=core_width, height=core_height, loop_frames=loop_frames
    )

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=2, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=1, num_ref_idx_l1_default_active_minus1=1)
    core_mb_w = core_width // 16
    core_mb_h = core_height // 16

    frames_bytes: list[bytes] = []
    part_coords = ((0, 0), (1, 0), (0, 1), (1, 1))
    for f in range(1, K + 1):
        fn = f % 16
        cells = local_frame_cells[f]
        n_refs = 1 if f == 1 else 2
        mods = ref_mod_offsets([1]) if f == 1 else ref_mod_offsets([1, 2])
        pwt = PredWeightTable(
            luma_log2_weight_denom=0,
            chroma_log2_weight_denom=0,
            l0=[weight_entry(-2, 127)] * n_refs,
            l1=[weight_entry(-2, 127)] * n_refs,
        )

        # Build the single-core macroblock tile once (MVs are relative, so identical for all cores!)
        core_mb_rows: list[list[MacroblockSpec]] = []
        for lmy in range(core_mb_h):
            row_mbs: list[MacroblockSpec] = []
            for lmx in range(core_mb_w):
                parts: list[Sub8x8Pred] = []
                for px_off, py_off in part_coords:
                    gx = lmx * 2 + px_off
                    gy = lmy * 2 + py_off
                    if (gx, gy) in cells:
                        mode, a0, (sx0, sy0), a1, (sx1, sy1) = cells[(gx, gy)]
                        mv0 = ((sx0 - gx) * 32, (sy0 - gy) * 32)
                        mv1 = ((sx1 - gx) * 32, (sy1 - gy) * 32)
                        parts.append(
                            Sub8x8Pred(mode=mode, ref_l0=a0 - 1, mv_l0=mv0, ref_l1=a1 - 1, mv_l1=mv1)
                        )
                    else:
                        parts.append(Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)))
                row_mbs.append(MacroblockSpec(kind="B_8x8", parts=tuple(parts)))  # type: ignore[arg-type]
            core_mb_rows.append(row_mbs)

        # Tile the single-core macroblock grid across (rows x cols) in raster order
        mbs: list[MacroblockSpec] = []
        for _cy in range(rows):
            for lmy in range(core_mb_h):
                row_tile = core_mb_rows[lmy]
                for _cx in range(cols):
                    mbs.extend(row_tile)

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

    return VPU8ClusterProgram(
        netlist=netlist,
        sps=sps,
        pps=pps,
        cols=cols,
        rows=rows,
        core_width=core_width,
        core_height=core_height,
        width=width,
        height=height,
        cell_size=8,
        loop_frames=K,
        loop_bytes=b"".join(frames_bytes),
        local_state_coords=local_state_coords,
    )
