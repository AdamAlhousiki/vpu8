"""Wireworld cellular automaton compiled to a static looping H.264 B-frame bitstream."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
    PredWeightTable,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    build_stream,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    ref_mod_prev,
    weight_entry,
)

# Canonical Wireworld luma values
WW_EMPTY = 0
WW_COPPER = 64
WW_TAIL = 128
WW_HEAD = 192


def wireworld_step_ref(grid: np.ndarray) -> np.ndarray:
    """Exact pure-Python/NumPy Wireworld reference step (0=Empty, 64=Copper, 128=Tail, 192=Head)."""
    is_head = (grid == WW_HEAD).astype(np.int32)
    # Clamped edge padding matches H.264 edge motion-vector clamping
    padded = np.pad(is_head, 1, mode="edge")
    neighbors = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    out = grid.copy()
    out[grid == WW_HEAD] = WW_TAIL
    out[grid == WW_TAIL] = WW_COPPER
    fire = (grid == WW_COPPER) & ((neighbors == 1) | (neighbors == 2))
    out[fire] = WW_HEAD
    return out


@dataclass(frozen=True)
class WireworldProgram:
    sps: SPSConfig
    pps: PPSConfig
    cell_size: int
    grid_w: int
    grid_h: int
    loop_frames: int
    loop_bytes: bytes

    def boot_frame(self, grid: np.ndarray) -> bytes:
        """Render a (grid_h, grid_w) uint8 grid of {0,64,128,192} to Frame 0 I_PCM."""
        assert grid.shape == (self.grid_h, self.grid_w)
        y = np.repeat(np.repeat(grid, self.cell_size, axis=0), self.cell_size, axis=1).astype(np.uint8)
        # Subtle copper/cyan chroma tint on cells? Keep neutral 128 in I420 so HDMI palette or Y-plane is pure.
        return encode_idr_ipcm_frame(self.sps, y, frame_num=0, poc_lsb=0)

    def full_stream(self, grid: np.ndarray, ticks: int) -> bytes:
        """Build boot frame + `ticks` repetitions of the static looping clock stream."""
        return build_stream(self.sps, self.pps, [self.boot_frame(grid)]) + (self.loop_bytes * ticks)


def build_wireworld_program(grid_w: int, grid_h: int, cell_size: int = 4) -> WireworldProgram:
    """Compile a static 32-frame (2*16) H.264 loop executing 1 Wireworld tick per pass.

    Uses max_num_ref_frames = 4 so the stream is strictly H.264 Level 4.1 legal up to 1920x1080.
    All macroblocks are uniform 16x16 (B_L0_16x16 / B_Bi_16x16), so 1080p fits in tiny bitstream size.
    """
    width = grid_w * cell_size
    height = grid_h * cell_size
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=4, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=0, num_ref_idx_l1_default_active_minus1=0)
    mb_count = sps.mb_width * sps.mb_height
    cs4 = cell_size * 4  # quarter-pel per cell

    # Plan the sequence of ops with automatic DPB age management (max 4 ref frames in DPB).
    # Each op: (out_name, kind, l0_src, mv0, l1_src, mv1, log2_wd, w0, o0, w1, o1)
    dpb: list[str] = ["S"]  # oldest -> newest; after tick, final state will be renamed back to "S"
    ops: list[tuple] = []

    def age_of(name: str) -> int:
        # 1 = most recent (dpb[-1]), ..., 4 = oldest (dpb[-4])
        age = dpb[::-1].index(name) + 1
        if age > 4:
            raise RuntimeError(f"Signal {name} evicted from 4-slot DPB (dpb={dpb})")
        return age

    def ensure_protected(protect: list[str]) -> None:
        while True:
            oldest = [p for p in protect if p in dpb and age_of(p) == 4]
            if not oldest:
                break
            p = oldest[0]
            a0 = age_of(p)
            ops.append((p, "B_L0_16x16", a0, (0, 0), 1, (0, 0), 0, 1, 0, 0, 0))
            dpb.append(p)
            if len(dpb) > 4:
                dpb.pop(0)

    def emit_uni(out: str, src: str, mv: tuple[int, int], wd: int, w0: int, o0: int, protect: list[str]) -> None:
        ensure_protected(protect)
        a0 = age_of(src)
        ops.append((out, "B_L0_16x16", a0, mv, 1, (0, 0), wd, w0, o0, 0, 0))
        dpb.append(out)
        if len(dpb) > 4:
            dpb.pop(0)

    def emit_bi(
        out: str,
        src0: str,
        mv0: tuple[int, int],
        src1: str,
        mv1: tuple[int, int],
        wd: int,
        w0: int,
        o0: int,
        w1: int,
        o1: int,
        protect: list[str],
    ) -> None:
        ensure_protected(protect)
        a0 = age_of(src0)
        a1 = age_of(src1)
        ops.append((out, "B_Bi_16x16", a0, mv0, a1, mv1, wd, w0, o0, w1, o1))
        dpb.append(out)
        if len(dpb) > 4:
            dpb.pop(0)

    def copy(name: str, protect: list[str]) -> None:
        emit_uni(name, name, (0, 0), 0, 1, 0, protect)

    # 1. Extract H = 16 iff S == 192 else 0
    emit_uni("H", "S", (0, 0), 2, 1, -32, protect=["S"])
    # 2. Sum 8 neighbors cleanly while keeping S and H alive via refreshes when age hits 4:
    # Pair 0: E + W -> A
    emit_bi("A", "H", (cs4, 0), "H", (-cs4, 0), 0, 2, 0, 2, 0, protect=["S", "H"])
    # Refresh S if aged, then A += N, A += S
    copy("S", protect=["H", "A"])
    copy("H", protect=["S", "A"])
    emit_bi("A", "A", (0, 0), "H", (0, -cs4), 0, 2, 0, 2, 0, protect=["S", "H"])
    emit_bi("A", "A", (0, 0), "H", (0, cs4), 0, 2, 0, 2, 0, protect=["S", "H"])
    copy("S", protect=["H", "A"])
    copy("H", protect=["S", "A"])
    emit_bi("A", "A", (0, 0), "H", (cs4, -cs4), 0, 2, 0, 2, 0, protect=["S", "H"])
    emit_bi("A", "A", (0, 0), "H", (-cs4, -cs4), 0, 2, 0, 2, 0, protect=["S", "H"])
    copy("S", protect=["H", "A"])
    copy("H", protect=["S", "A"])
    emit_bi("A", "A", (0, 0), "H", (cs4, cs4), 0, 2, 0, 2, 0, protect=["S", "H"])
    emit_bi("A", "A", (0, 0), "H", (-cs4, cs4), 0, 2, 0, 2, 0, protect=["S"])
    # Now A = 16 * count in {0..128}, and S is in DPB!
    copy("S", protect=["A"])
    # 3. C12 = 127 iff count in {1, 2}
    emit_uni("Z", "A", (0, 0), 0, -8, 127, protect=["S", "A"])
    emit_uni("G", "A", (0, 0), 0, 4, -128, protect=["S", "Z"])
    emit_bi("C12", "Z", (0, 0), "G", (0, 0), 0, -2, 127, -4, 127, protect=["S"])
    # 4. Compute B(S) and is_copper64 from S while keeping C12 alive
    copy("S", protect=["C12"])
    emit_uni("Zs", "S", (0, 0), 0, -2, 64, protect=["S", "C12"])
    emit_uni("NE64", "Zs", (0, 0), 0, -1, 64, protect=["S", "C12"])
    emit_uni("H64", "S", (0, 0), 0, 1, -128, protect=["S", "C12", "NE64"])
    emit_bi("B", "NE64", (0, 0), "H64", (0, 0), 0, 2, 0, 2, 0, protect=["S", "C12", "NE64"])
    emit_uni("GE128", "S", (0, 0), 0, 1, -64, protect=["C12", "NE64", "B"])
    emit_bi("COP64", "NE64", (0, 0), "GE128", (0, 0), 0, 2, 0, -2, 0, protect=["C12", "B"])
    # 5. fire127 = Clip1Y(2*COP64 + C12 - 128), fire128 = Clip1Y(2*fire127 - 126)
    emit_bi("F127", "COP64", (0, 0), "C12", (0, 0), 0, 4, -128, 2, -128, protect=["B"])
    emit_uni("F128", "F127", (0, 0), 0, 2, -126, protect=["B"])
    # 6. S_next = B + F128
    emit_bi("S", "B", (0, 0), "F128", (0, 0), 0, 2, 0, 2, 0, protect=[])

    # Pad to multiple of 16 frames (32 frames) with COPY(S) so (frame_num, poc_lsb) wraps 15->0 cleanly!
    total_frames = ((len(ops) + 15) // 16) * 16
    while len(ops) < total_frames:
        copy("S", protect=[])

    frames: list[bytes] = []
    for k, (out_name, kind, a0, mv0, a1, mv1, wd, w0, o0, w1, o1) in enumerate(ops):
        fn = (k + 1) % 16
        mb_spec = MacroblockSpec(kind=kind, ref_l0=0, mv_l0=mv0, ref_l1=0, mv_l1=mv1)
        mbs = [mb_spec] * mb_count
        pwt = PredWeightTable(
            luma_log2_weight_denom=wd,
            chroma_log2_weight_denom=0,
            l0=[weight_entry(w0, o0)],
            l1=[weight_entry(w1, o1)],
        )
        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=1,
            num_ref_l1=1,
            ref_pic_list_mod_l0=ref_mod_prev(a0),
            ref_pic_list_mod_l1=ref_mod_prev(a1 if kind == "B_Bi_16x16" else a0),
            pred_weight_table=pwt,
        )
        frames.append(encode_frame_slices(sps, pps, [sl], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    return WireworldProgram(
        sps=sps,
        pps=pps,
        cell_size=cell_size,
        grid_w=grid_w,
        grid_h=grid_h,
        loop_frames=total_frames,
        loop_bytes=b"".join(frames),
    )
