"""Conway's Game of Life compiled to a static 16-frame looping H.264 B-frame bitstream."""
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

# Canonical Game of Life luma values (clean exact integer arithmetic in H.264 WP)
LIFE_DEAD = 0
LIFE_ALIVE = 128


def life_step_ref(grid: np.ndarray) -> np.ndarray:
    """Exact pure-Python/NumPy Conway's Game of Life step (0=Dead, 128=Alive).

    Uses edge-clamped boundary padding matching H.264 edge motion-vector clamping,
    so keep active patterns inside a 1-cell dead border.
    """
    is_alive = (grid == LIFE_ALIVE).astype(np.int32)
    padded = np.pad(is_alive, 1, mode="edge")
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
    alive_next = (neighbors == 3) | ((is_alive == 1) & (neighbors == 2))
    return np.where(alive_next, LIFE_ALIVE, LIFE_DEAD).astype(np.uint8)


@dataclass(frozen=True)
class LifeProgram:
    sps: SPSConfig
    pps: PPSConfig
    cell_size: int
    grid_w: int
    grid_h: int
    loop_frames: int
    loop_bytes: bytes

    def boot_frame(self, grid: np.ndarray) -> bytes:
        """Render a (grid_h, grid_w) uint8 grid of {0, 128} to Frame 0 I_PCM."""
        assert grid.shape == (self.grid_h, self.grid_w)
        y = np.repeat(np.repeat(grid, self.cell_size, axis=0), self.cell_size, axis=1).astype(np.uint8)
        return encode_idr_ipcm_frame(self.sps, y, frame_num=0, poc_lsb=0)

    def full_stream(self, grid: np.ndarray, ticks: int) -> bytes:
        """Build boot frame + `ticks` repetitions of the static looping clock stream."""
        return build_stream(self.sps, self.pps, [self.boot_frame(grid)]) + (self.loop_bytes * ticks)


def build_life_program(grid_w: int, grid_h: int, cell_size: int = 4) -> LifeProgram:
    """Compile a static 16-frame H.264 loop executing 1 Conway's Game of Life tick per pass.

    Uses max_num_ref_frames = 4 (strictly H.264 Level 4.1 legal up to 1920x1080) and
    uniform 16x16 macroblocks (B_L0_16x16 / B_Bi_16x16).

    Exact integer arithmetic per tick (S in {0, 128}):
      1. H = Clip1Y((S + 4) >> 3)                     -> 16 if alive else 0
      2. A = sum of 8 neighbor shifts of H            -> 16 * count in {0..128}
      3. M = ((2*A + H + 1) >> 1)                     -> 16 * count + 8 * alive
         Note: Conway's B3/S23 holds iff 40 <= M <= 56 (M in {40, 48, 56})!
      4. LT40 = Clip1Y(-3 * M + 120)                  -> >= 24 if M <= 32 else 0
      5. GT56 = Clip1Y(2 * M - 112)                   -> 0 if M <= 56 else >= 16
      6. S127 = Clip1Y(((-20*LT40 - 20*GT56 + 1) >> 1) + 127) -> 127 iff 40 <= M <= 56 else 0
      7. S_next = Clip1Y(2 * S127 - 126)              -> 128 iff alive_next else 0
    """
    width = grid_w * cell_size
    height = grid_h * cell_size
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=4, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=0, num_ref_idx_l1_default_active_minus1=0)
    mb_count = sps.mb_width * sps.mb_height
    cs4 = cell_size * 4  # quarter-pel per cell

    # Plan ops with automatic 4-slot DPB age management
    dpb: list[str] = ["S"]
    ops: list[tuple] = []

    def age_of(name: str) -> int:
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

    # 1. H = 16 iff S == 128 else 0 (H already encodes center cell liveness, so S can be dropped!)
    emit_uni("H", "S", (0, 0), 3, 1, 0, protect=[])

    # 2. Sum all 8 neighbors of H into A = 16 * count (only H and A live in 4-slot DPB!)
    emit_bi("A", "H", (cs4, 0), "H", (-cs4, 0), 0, 2, 0, 2, 0, protect=["H"])
    emit_bi("A", "A", (0, 0), "H", (0, -cs4), 0, 2, 0, 2, 0, protect=["H"])
    emit_bi("A", "A", (0, 0), "H", (0, cs4), 0, 2, 0, 2, 0, protect=["H"])
    emit_bi("A", "A", (0, 0), "H", (cs4, -cs4), 0, 2, 0, 2, 0, protect=["H", "A"])
    emit_bi("A", "A", (0, 0), "H", (-cs4, -cs4), 0, 2, 0, 2, 0, protect=["H", "A"])
    emit_bi("A", "A", (0, 0), "H", (cs4, cs4), 0, 2, 0, 2, 0, protect=["H", "A"])
    emit_bi("A", "A", (0, 0), "H", (-cs4, cs4), 0, 2, 0, 2, 0, protect=["H", "A"])

    # 3. M = A + (H >> 1) = 16 * count + 8 * alive
    emit_bi("M", "A", (0, 0), "H", (0, 0), 0, 2, 0, 1, 0, protect=[])

    # 4. Exact single-interval test: alive_next iff 40 <= M <= 56
    emit_uni("LT40", "M", (0, 0), 0, -3, 120, protect=["M"])
    emit_uni("GT56", "M", (0, 0), 0, 2, -112, protect=["LT40"])
    emit_bi("S127", "LT40", (0, 0), "GT56", (0, 0), 0, -20, 127, -20, 127, protect=[])
    emit_uni("S", "S127", (0, 0), 0, 2, -126, protect=[])

    # Pad to multiple of 16 frames (16 frames total!) so (frame_num, poc_lsb) wraps 15->0 cleanly
    total_frames = ((len(ops) + 15) // 16) * 16
    while len(ops) < total_frames:
        copy("S", protect=[])

    frames: list[bytes] = []
    for k, (_out_name, kind, a0, mv0, a1, mv1, wd, w0, o0, w1, o1) in enumerate(ops):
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

    return LifeProgram(
        sps=sps,
        pps=pps,
        cell_size=cell_size,
        grid_w=grid_w,
        grid_h=grid_h,
        loop_frames=total_frames,
        loop_bytes=b"".join(frames),
    )
