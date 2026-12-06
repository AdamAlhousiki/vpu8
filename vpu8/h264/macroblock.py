"""H.264 CAVLC macroblock encoding (I_PCM, P_L0_16x16, B_L0/L1/Bi_16x16, B_8x8) and MV prediction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bitstream import BitWriter

# Sub-MB types in B-slices
SUB_B_DIRECT_8x8 = 0
SUB_B_L0_8x8 = 1
SUB_B_L1_8x8 = 2
SUB_B_BI_8x8 = 3

# Prediction direction flags
PRED_NONE = 0
PRED_L0 = 1
PRED_L1 = 2
PRED_BI = 3


def write_te(bw: BitWriter, val: int, max_val: int) -> None:
    """Truncated Exp-Golomb te(v) per ITU-T H.264 section 9.1.2."""
    if val < 0 or val > max_val:
        raise ValueError(f"te(v) value {val} out of range 0..{max_val}")
    if max_val == 0:
        return
    if max_val == 1:
        bw.write_bit(0 if val == 1 else 1)
    else:
        bw.write_ue(val)


@dataclass(frozen=True)
class Sub8x8Pred:
    """Prediction specification for one 8x8 partition inside B_8x8."""
    mode: int  # PRED_L0, PRED_L1, or PRED_BI
    ref_l0: int = 0
    mv_l0: tuple[int, int] = (0, 0)  # quarter-pel (dx, dy)
    ref_l1: int = 0
    mv_l1: tuple[int, int] = (0, 0)  # quarter-pel (dx, dy)


@dataclass(frozen=True)
class MacroblockSpec:
    """Macroblock specification for I_PCM, 16x16 inter, or B_8x8 inter."""
    kind: str  # "I_PCM", "P_L0_16x16", "B_L0_16x16", "B_L1_16x16", "B_Bi_16x16", "B_8x8"
    # For I_PCM:
    luma: np.ndarray | None = None  # shape (16, 16), uint8
    cb: np.ndarray | None = None    # shape (8, 8), uint8
    cr: np.ndarray | None = None    # shape (8, 8), uint8
    # For 16x16 inter:
    ref_l0: int = 0
    mv_l0: tuple[int, int] = (0, 0)  # quarter-pel
    ref_l1: int = 0
    mv_l1: tuple[int, int] = (0, 0)  # quarter-pel
    # For B_8x8 (4 partitions: TL, TR, BL, BR):
    parts: tuple[Sub8x8Pred, Sub8x8Pred, Sub8x8Pred, Sub8x8Pred] | None = None


class MVGrid:
    """Tracks per-4x4-block MVs and ref_idxs in quarter-pel for exact H.264 8.4.1.3.1 mvp."""

    def __init__(self, mb_width: int, mb_height: int, first_mb_in_slice: int) -> None:
        self.mb_width = mb_width
        self.mb_height = mb_height
        self.first_mb = first_mb_in_slice
        w4 = mb_width * 4
        h4 = mb_height * 4
        # ref == -1 means unavailable/unused for that list; mv = (0, 0)
        self.ref = np.full((2, h4, w4), -1, dtype=np.int16)
        self.mv = np.zeros((2, h4, w4, 2), dtype=np.int32)
        self.decoded_mb = np.zeros(mb_width * mb_height, dtype=bool)
        # Track decoded 8x8 partition inside current MB for intra-MB availability
        self.curr_mb = -1
        self.curr_part_done = [False, False, False, False]

    def _is_available(self, gx: int, gy: int) -> bool:
        if gx < 0 or gy < 0 or gx >= self.mb_width * 4 or gy >= self.mb_height * 4:
            return False
        mb_x = gx // 4
        mb_y = gy // 4
        mb_idx = mb_y * self.mb_width + mb_x
        if mb_idx < self.first_mb:
            return False
        if mb_idx < self.curr_mb:
            return bool(self.decoded_mb[mb_idx])
        if mb_idx == self.curr_mb:
            part_idx = ((gy & 3) // 2) * 2 + ((gx & 3) // 2)
            return self.curr_part_done[part_idx]
        return False

    def _neighbor(self, lst: int, gx: int, gy: int) -> tuple[bool, int, tuple[int, int]]:
        if not self._is_available(gx, gy):
            return False, -1, (0, 0)
        r = int(self.ref[lst, gy, gx])
        mvx = int(self.mv[lst, gy, gx, 0])
        mvy = int(self.mv[lst, gy, gx, 1])
        return True, r, (mvx, mvy)

    def predict_mv(
        self,
        lst: int,
        mb_x: int,
        mb_y: int,
        bx: int,
        by: int,
        bw: int,
        ref_curr: int,
    ) -> tuple[int, int]:
        """Compute (mvp_x, mvp_y) in quarter-pel units for partition at (bx, by) width bw (in 4x4 units)."""
        gx = mb_x * 4 + bx
        gy = mb_y * 4 + by
        avail_a, ref_a, mv_a = self._neighbor(lst, gx - 1, gy)
        avail_b, ref_b, mv_b = self._neighbor(lst, gx, gy - 1)
        avail_c, ref_c, mv_c = self._neighbor(lst, gx + bw, gy - 1)
        if not avail_c:
            avail_c, ref_c, mv_c = self._neighbor(lst, gx - 1, gy - 1)

        # Special rule in ITU-T H.264 8.4.1.3.1:
        # When both B and C (after D substitution) are unavailable and A is available,
        # B and C take A's ref and mv.
        if (not avail_b) and (not avail_c) and avail_a:
            ref_b = ref_a
            mv_b = mv_a
            ref_c = ref_a
            mv_c = mv_a

        matches = [
            mv
            for avail, r, mv in ((avail_a, ref_a, mv_a), (avail_b, ref_b, mv_b), (avail_c, ref_c, mv_c))
            if avail and r == ref_curr
        ]
        # Note: if special rule triggered and ref_a == ref_curr, matches has 3 identical entries;
        # if ref_a != ref_curr, matches has 0 entries and median(mv_a, mv_a, mv_a) == mv_a.
        if len(matches) == 1:
            return matches[0]

        xs = sorted((mv_a[0], mv_b[0], mv_c[0]))
        ys = sorted((mv_a[1], mv_b[1], mv_c[1]))
        return xs[1], ys[1]

    def set_block(self, lst: int, mb_x: int, mb_y: int, bx: int, by: int, bw: int, bh: int, ref_idx: int, mv: tuple[int, int]) -> None:
        gx = mb_x * 4 + bx
        gy = mb_y * 4 + by
        self.ref[lst, gy : gy + bh, gx : gx + bw] = ref_idx
        self.mv[lst, gy : gy + bh, gx : gx + bw, 0] = mv[0]
        self.mv[lst, gy : gy + bh, gx : gx + bw, 1] = mv[1]

    def set_intra_mb(self, mb_x: int, mb_y: int) -> None:
        gx = mb_x * 4
        gy = mb_y * 4
        self.ref[:, gy : gy + 4, gx : gx + 4] = -1
        self.mv[:, gy : gy + 4, gx : gx + 4, :] = 0


def encode_macroblocks(
    bw: BitWriter,
    slice_type: int,
    mb_width: int,
    mb_height: int,
    first_mb_in_slice: int,
    mbs: list[MacroblockSpec],
    num_ref_l0: int = 1,
    num_ref_l1: int = 1,
) -> None:
    """Encode macroblocks of a slice into BitWriter (CAVLC)."""
    grid = MVGrid(mb_width, mb_height, first_mb_in_slice)
    max_ref_l0 = num_ref_l0 - 1
    max_ref_l1 = num_ref_l1 - 1

    for offset, mb in enumerate(mbs):
        mb_idx = first_mb_in_slice + offset
        mb_x = mb_idx % mb_width
        mb_y = mb_idx // mb_width
        grid.curr_mb = mb_idx
        grid.curr_part_done = [False, False, False, False]

        if slice_type != 2:  # P or B slice
            bw.write_ue(0)  # mb_skip_run = 0

        if mb.kind == "I_PCM":
            if slice_type == 2:
                mb_type = 25
            elif slice_type == 0:
                mb_type = 30
            elif slice_type == 1:
                mb_type = 48
            else:
                raise ValueError(f"Unsupported slice_type {slice_type}")
            bw.write_ue(mb_type)
            bw.align_zero()
            assert mb.luma is not None and mb.cb is not None and mb.cr is not None
            assert mb.luma.shape == (16, 16) and mb.cb.shape == (8, 8) and mb.cr.shape == (8, 8)
            bw.write_bytes(mb.luma.astype(np.uint8, copy=False).tobytes())
            bw.write_bytes(mb.cb.astype(np.uint8, copy=False).tobytes())
            bw.write_bytes(mb.cr.astype(np.uint8, copy=False).tobytes())
            grid.set_intra_mb(mb_x, mb_y)
            grid.decoded_mb[mb_idx] = True
            continue

        if mb.kind == "P_L0_16x16":
            assert slice_type == 0
            bw.write_ue(0)  # P_L0_16x16
            write_te(bw, mb.ref_l0, max_ref_l0)
            mvp_x, mvp_y = grid.predict_mv(0, mb_x, mb_y, 0, 0, 4, mb.ref_l0)
            bw.write_se(mb.mv_l0[0] - mvp_x)
            bw.write_se(mb.mv_l0[1] - mvp_y)
            bw.write_ue(0)  # coded_block_pattern = 0
            grid.set_block(0, mb_x, mb_y, 0, 0, 4, 4, mb.ref_l0, mb.mv_l0)
            grid.decoded_mb[mb_idx] = True
            continue

        if mb.kind in ("B_L0_16x16", "B_L1_16x16", "B_Bi_16x16"):
            assert slice_type == 1
            mb_type_map = {"B_L0_16x16": 1, "B_L1_16x16": 2, "B_Bi_16x16": 3}
            use_l0 = mb.kind in ("B_L0_16x16", "B_Bi_16x16")
            use_l1 = mb.kind in ("B_L1_16x16", "B_Bi_16x16")
            bw.write_ue(mb_type_map[mb.kind])

            if use_l0:
                write_te(bw, mb.ref_l0, max_ref_l0)
            if use_l1:
                write_te(bw, mb.ref_l1, max_ref_l1)

            if use_l0:
                mvp_x, mvp_y = grid.predict_mv(0, mb_x, mb_y, 0, 0, 4, mb.ref_l0)
                bw.write_se(mb.mv_l0[0] - mvp_x)
                bw.write_se(mb.mv_l0[1] - mvp_y)
                grid.set_block(0, mb_x, mb_y, 0, 0, 4, 4, mb.ref_l0, mb.mv_l0)
            if use_l1:
                mvp_x, mvp_y = grid.predict_mv(1, mb_x, mb_y, 0, 0, 4, mb.ref_l1)
                bw.write_se(mb.mv_l1[0] - mvp_x)
                bw.write_se(mb.mv_l1[1] - mvp_y)
                grid.set_block(1, mb_x, mb_y, 0, 0, 4, 4, mb.ref_l1, mb.mv_l1)

            bw.write_ue(0)  # coded_block_pattern = 0
            grid.decoded_mb[mb_idx] = True
            continue

        if mb.kind == "B_8x8":
            assert slice_type == 1 and mb.parts is not None and len(mb.parts) == 4
            bw.write_ue(22)  # B_8x8

            sub_types: list[int] = []
            for p in mb.parts:
                if p.mode == PRED_L0:
                    sub_types.append(SUB_B_L0_8x8)
                elif p.mode == PRED_L1:
                    sub_types.append(SUB_B_L1_8x8)
                elif p.mode == PRED_BI:
                    sub_types.append(SUB_B_BI_8x8)
                else:
                    raise ValueError(f"Unsupported 8x8 partition mode {p.mode}")
                bw.write_ue(sub_types[-1])

            # ref_idx_l0 for all L0-using 8x8 parts
            if max_ref_l0 > 0:
                for p in mb.parts:
                    if p.mode in (PRED_L0, PRED_BI):
                        write_te(bw, p.ref_l0, max_ref_l0)
            # ref_idx_l1 for all L1-using 8x8 parts
            if max_ref_l1 > 0:
                for p in mb.parts:
                    if p.mode in (PRED_L1, PRED_BI):
                        write_te(bw, p.ref_l1, max_ref_l1)

            # Note: MV prediction for L0 uses only L0 neighbor state, and L1 uses only L1 neighbor state,
            # so writing L0 mvds while updating L0 grid, then L1 mvds while updating L1 grid, is exact!
            part_coords = ((0, 0), (2, 0), (0, 2), (2, 2))
            for idx, p in enumerate(mb.parts):
                bx, by = part_coords[idx]
                if p.mode in (PRED_L0, PRED_BI):
                    mvp_x, mvp_y = grid.predict_mv(0, mb_x, mb_y, bx, by, 2, p.ref_l0)
                    bw.write_se(p.mv_l0[0] - mvp_x)
                    bw.write_se(p.mv_l0[1] - mvp_y)
                    grid.set_block(0, mb_x, mb_y, bx, by, 2, 2, p.ref_l0, p.mv_l0)
                grid.curr_part_done[idx] = True

            grid.curr_part_done = [False, False, False, False]
            for idx, p in enumerate(mb.parts):
                bx, by = part_coords[idx]
                if p.mode in (PRED_L1, PRED_BI):
                    mvp_x, mvp_y = grid.predict_mv(1, mb_x, mb_y, bx, by, 2, p.ref_l1)
                    bw.write_se(p.mv_l1[0] - mvp_x)
                    bw.write_se(p.mv_l1[1] - mvp_y)
                    grid.set_block(1, mb_x, mb_y, bx, by, 2, 2, p.ref_l1, p.mv_l1)
                grid.curr_part_done[idx] = True

            bw.write_ue(0)  # coded_block_pattern = 0
            grid.decoded_mb[mb_idx] = True
            continue

        raise ValueError(f"Unknown macroblock kind {mb.kind}")
