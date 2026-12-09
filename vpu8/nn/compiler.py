"""Compile a quantized ternary 64->16->10 MLP into a static H.264 B-frame bitstream.

Every matrix multiply (binary adder trees) and ReLU activation is physically
executed by H.264 motion vectors + explicit weighted prediction:
  - Addition / Pass-through: B_Bi(w0=2, o0=0, w1=2, o1=0, wd=0) -> Clip1Y(A + B)
  - ReLU (P1 - N1):          B_Bi(w0=2, o0=0, w1=-2, o1=0, wd=0) -> Clip1Y(P1 - N1)
  - Right-shift + Copy:      B_L0(w0=1, wd=S) for (h + 2^(S-1))>>S, B_L1(w1=2^S, wd=S) for identity
  - Centered Logits:         B_Bi(w0=2, o0=off, w1=-2, o1=off, wd=0) -> Clip1Y(P2 - N2 + off)
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
    PRED_BI,
    PRED_L0,
    PRED_L1,
    PredWeightTable,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    Sub8x8Pred,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    encode_pps_nal,
    encode_sps_nal,
    ref_mod_offsets,
    ref_mod_prev,
    weight_entry,
)

from .train import QuantizedMLP, get_pretrained_model

# Fixed 8x8 cell layout (fits cleanly inside 320x240 -> 40x30 cells):
#   MB (0, 0) -> cells (0..1, 0..1): 16x16 all-ZERO anchor block
#   MB (1..4, 1..4) -> cells (2..9, 2..9): 8x8 input digit (64 cells)
#   MB (6..9, 1)    -> cells (12..19, 2..3): 16 hidden ReLU activations (8x2)
#   MB (6..10, 3)   -> cells (12..21, 6): 10 output class logits (row gy=6)
#   MB (11..18, 1)  -> cells (22..37, 2..3): b1_pos (gy=2) and b1_neg (gy=3) in Frame 0
#   MB (6..10, 4)   -> cells (12..21, 8..9): b2_pos (gy=8) and b2_neg (gy=9) carried Frames 0..7
#   Rows gy=10..29  -> 800 scratchpad cells for Layer-1 & Layer-2 binary adder trees
ZERO_CELL = (0, 0)
INPUT_ORIGIN = (2, 2)
HIDDEN_ORIGIN = (12, 2)
LOGIT_ORIGIN = (12, 6)
B1_POS_ORIGIN = (22, 2)
B1_NEG_ORIGIN = (22, 3)
B2_POS_ORIGIN = (12, 8)
B2_NEG_ORIGIN = (12, 9)
SCRATCH_ROW_START = 10


@dataclass(frozen=True)
class H264NeuralNet:
    """Compiled static H.264 bitstream for a 64->16->10 Neural Network."""

    model: QuantizedMLP
    sps: SPSConfig
    pps: PPSConfig
    width: int
    height: int
    cell_size: int
    num_frames: int
    net_bytes: bytes
    input_coords: list[tuple[int, int]]
    hidden_coords: list[tuple[int, int]]
    logit_coords: list[tuple[int, int]]
    b1_pos_coords: list[tuple[int, int]]
    b1_neg_coords: list[tuple[int, int]]
    b2_pos_coords: list[tuple[int, int]]
    b2_neg_coords: list[tuple[int, int]]

    def render_boot_y(self, digit_8x8: np.ndarray) -> np.ndarray:
        """Render the Frame 0 Y-plane containing the input digit and quantized biases."""
        if digit_8x8.shape != (8, 8):
            raise ValueError(f"Expected 8x8 digit array, got {digit_8x8.shape}")
        y = np.zeros((self.height, self.width), dtype=np.uint8)
        cs = self.cell_size

        # Input pixels (0 or input_scale)
        flat = (digit_8x8.reshape(64) != 0).astype(np.uint8) * np.uint8(self.model.input_scale)
        for idx, (gx, gy) in enumerate(self.input_coords):
            val = int(flat[idx])
            if val:
                y[gy * cs : (gy + 1) * cs, gx * cs : (gx + 1) * cs] = val

        # Layer 1 biases (split into non-negative b1_pos and b1_neg)
        for j in range(16):
            b = int(self.model.b1[j])
            if b > 0:
                gx, gy = self.b1_pos_coords[j]
                y[gy * cs : (gy + 1) * cs, gx * cs : (gx + 1) * cs] = b
            elif b < 0:
                gx, gy = self.b1_neg_coords[j]
                y[gy * cs : (gy + 1) * cs, gx * cs : (gx + 1) * cs] = -b

        # Layer 2 biases (split into non-negative b2_pos and b2_neg)
        for c in range(10):
            b = int(self.model.b2[c])
            if b > 0:
                gx, gy = self.b2_pos_coords[c]
                y[gy * cs : (gy + 1) * cs, gx * cs : (gx + 1) * cs] = b
            elif b < 0:
                gx, gy = self.b2_neg_coords[c]
                y[gy * cs : (gy + 1) * cs, gx * cs : (gx + 1) * cs] = -b

        return y

    def boot_frame(self, digit_8x8: np.ndarray) -> bytes:
        """Return SPS + PPS + IDR Frame 0 (I_PCM) for a single 8x8 input digit."""
        y = self.render_boot_y(digit_8x8)
        idr = encode_idr_ipcm_frame(self.sps, y, frame_num=0, poc_lsb=0, pps=self.pps)
        return encode_sps_nal(self.sps) + encode_pps_nal(self.pps) + idr

    def infer_stream(self, digit_8x8: np.ndarray) -> bytes:
        """Return complete Annex-B H.264 stream (boot_frame + static net_bytes)."""
        return self.boot_frame(digit_8x8) + self.net_bytes

    def read_outputs_from_y(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Read (hidden_16, logits_10, predicted_digit) from the final decoded Y-plane."""
        cs = self.cell_size
        half = cs // 2
        hidden = np.array(
            [int(y[gy * cs + half, gx * cs + half]) for gx, gy in self.hidden_coords],
            dtype=np.uint8,
        )
        logits = np.array(
            [int(y[gy * cs + half, gx * cs + half]) for gx, gy in self.logit_coords],
            dtype=np.uint8,
        )
        pred = int(np.argmax(logits))
        return hidden, logits, pred

    def read_input_from_y(self, y: np.ndarray) -> np.ndarray:
        """Read the carried-forward 8x8 input digit back out of the final decoded Y-plane."""
        cs = self.cell_size
        half = cs // 2
        vals = [int(y[gy * cs + half, gx * cs + half]) for gx, gy in self.input_coords]
        return np.array(vals, dtype=np.uint8).reshape(8, 8)

    def forward_ref(self, digit_8x8: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Exact integer reference forward pass matching H.264 output bit-for-bit."""
        return self.model.forward_ref(digit_8x8)


def _mv_between(dst_cell: tuple[int, int], src_cell: tuple[int, int]) -> tuple[int, int]:
    """Quarter-pel motion vector from dst 8x8 cell to src 8x8 cell (8 px = 32 qpel)."""
    return ((src_cell[0] - dst_cell[0]) * 32, (src_cell[1] - dst_cell[1]) * 32)


def _zero_cell_in_mb(gx: int, gy: int) -> tuple[int, int]:
    """Map cell (gx, gy) to the matching quadrant inside the 16x16 ZERO MB (0..1, 0..1)."""
    return (gx & 1, gy & 1)


def _encode_cell_grid_to_mbs(
    w8: int,
    h8: int,
    cell_preds: dict[tuple[int, int], Sub8x8Pred],
    default_zero_mode: int,
    prev_nonzero_mbs: set[tuple[int, int]],
    zero_ref_l0: int = 0,
    zero_ref_l1: int = 0,
) -> tuple[list[MacroblockSpec], set[tuple[int, int]]]:
    """Pack per-8x8-cell predictions into macroblocks, auto-collapsing uniform 16x16 MBs.

    Returns (mbs, curr_nonzero_mbs).
    """
    mb_w = w8 // 2
    mb_h = h8 // 2
    mbs: list[MacroblockSpec] = []
    curr_nonzero: set[tuple[int, int]] = set()

    for my in range(mb_h):
        for mx in range(mb_w):
            coords = (
                (2 * mx, 2 * my),
                (2 * mx + 1, 2 * my),
                (2 * mx, 2 * my + 1),
                (2 * mx + 1, 2 * my + 1),
            )
            has_active = any(c in cell_preds for c in coords)
            if has_active:
                curr_nonzero.add((mx, my))

            parts_list: list[Sub8x8Pred] = []
            for gx, gy in coords:
                p = cell_preds.get((gx, gy))
                if p is not None:
                    parts_list.append(p)
                else:
                    # Background cell: if this MB was already all-zero in ref, point to self (mv=0,0);
                    # otherwise point to the matching quadrant of the 16x16 ZERO MB (0..1, 0..1).
                    if (mx, my) not in prev_nonzero_mbs and not has_active:
                        mv_z = (0, 0)
                    else:
                        mv_z = _mv_between((gx, gy), _zero_cell_in_mb(gx, gy))
                    if default_zero_mode == PRED_BI:
                        parts_list.append(
                            Sub8x8Pred(
                                mode=PRED_BI,
                                ref_l0=zero_ref_l0,
                                mv_l0=mv_z,
                                ref_l1=zero_ref_l1,
                                mv_l1=mv_z,
                            )
                        )
                    elif default_zero_mode == PRED_L0:
                        parts_list.append(Sub8x8Pred(mode=PRED_L0, ref_l0=zero_ref_l0, mv_l0=mv_z))
                    elif default_zero_mode == PRED_L1:
                        parts_list.append(Sub8x8Pred(mode=PRED_L1, ref_l1=zero_ref_l1, mv_l1=mv_z))
                    else:
                        raise ValueError(f"Unsupported default_zero_mode {default_zero_mode}")

            p0, p1, p2, p3 = parts_list
            if p0 == p1 == p2 == p3:
                if p0.mode == PRED_L0:
                    mbs.append(MacroblockSpec(kind="B_L0_16x16", ref_l0=p0.ref_l0, mv_l0=p0.mv_l0))
                elif p0.mode == PRED_L1:
                    mbs.append(MacroblockSpec(kind="B_L1_16x16", ref_l1=p0.ref_l1, mv_l1=p0.mv_l1))
                else:
                    mbs.append(
                        MacroblockSpec(
                            kind="B_Bi_16x16",
                            ref_l0=p0.ref_l0,
                            mv_l0=p0.mv_l0,
                            ref_l1=p0.ref_l1,
                            mv_l1=p0.mv_l1,
                        )
                    )
            else:
                mbs.append(MacroblockSpec(kind="B_8x8", parts=(p0, p1, p2, p3)))

    return mbs, curr_nonzero


def _carry_bi(cell_preds: dict[tuple[int, int], Sub8x8Pred], coords: list[tuple[int, int]]) -> None:
    """Carry cells forward unchanged in a B_Bi add/sub frame via B_Bi(self, ZERO_MB_quadrant)."""
    for gx, gy in coords:
        z = _zero_cell_in_mb(gx, gy)
        cell_preds[(gx, gy)] = Sub8x8Pred(
            mode=PRED_BI,
            ref_l0=0,
            mv_l0=(0, 0),
            ref_l1=0,
            mv_l1=_mv_between((gx, gy), z),
        )


def _alloc_scratch_coords(count: int, w8: int, h8: int) -> list[tuple[int, int]]:
    """Allocate `count` contiguous 8x8 scratchpad cells starting at SCRATCH_ROW_START."""
    max_cells = (h8 - SCRATCH_ROW_START) * w8
    if count > max_cells:
        raise ValueError(f"Need {count} scratch cells, only {max_cells} available in {w8*8}x{h8*8}")
    return [(i % w8, SCRATCH_ROW_START + i // w8) for i in range(count)]


def _build_adder_tree_frames(
    groups: list[list[tuple[int, int]]],
    carry_coords: list[tuple[int, int]],
    w8: int,
    h8: int,
    depth: int,
    prev_nonzero_mbs: set[tuple[int, int]],
) -> tuple[list[list[MacroblockSpec]], list[tuple[int, int]], set[tuple[int, int]]]:
    """Build `depth` B_Bi addition frames reducing each group of source cells to 1 summed cell.

    Returns (frames_mbs, final_coords_per_group, final_nonzero_mbs).
    """
    cur_groups = [list(g) if g else [ZERO_CELL] for g in groups]
    frames_mbs: list[list[MacroblockSpec]] = []

    for _lvl in range(depth):
        # Count output cells needed at this level
        pairs_per_group: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []
        total_out = 0
        for g in cur_groups:
            pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
            i = 0
            while i < len(g):
                a = g[i]
                b = g[i + 1] if (i + 1) < len(g) else ZERO_CELL
                pairs.append((a, b))
                i += 2
            pairs_per_group.append(pairs)
            total_out += len(pairs)

        out_coords = _alloc_scratch_coords(total_out, w8, h8)
        cell_preds: dict[tuple[int, int], Sub8x8Pred] = {}
        _carry_bi(cell_preds, carry_coords)

        next_groups: list[list[tuple[int, int]]] = []
        cursor = 0
        for pairs in pairs_per_group:
            g_out: list[tuple[int, int]] = []
            for a, b in pairs:
                dst = out_coords[cursor]
                cursor += 1
                cell_preds[dst] = Sub8x8Pred(
                    mode=PRED_BI,
                    ref_l0=0,
                    mv_l0=_mv_between(dst, a),
                    ref_l1=0,
                    mv_l1=_mv_between(dst, b),
                )
                g_out.append(dst)
            next_groups.append(g_out)

        mbs, prev_nonzero_mbs = _encode_cell_grid_to_mbs(
            w8, h8, cell_preds, default_zero_mode=PRED_BI, prev_nonzero_mbs=prev_nonzero_mbs
        )
        frames_mbs.append(mbs)
        cur_groups = next_groups

    for idx, g in enumerate(cur_groups):
        if len(g) != 1:
            raise RuntimeError(f"Adder tree group {idx} did not converge to 1 cell (got {len(g)})")
    return frames_mbs, [g[0] for g in cur_groups], prev_nonzero_mbs


def compile_nn_to_h264(
    model: QuantizedMLP | None = None,
    width: int = 320,
    height: int = 240,
) -> H264NeuralNet:
    """Compile a quantized 64->16->10 MLP into a static 16-frame H.264 B-frame bitstream."""
    if model is None:
        model = get_pretrained_model()
    bounds = model.verify_non_saturation()

    if width < 320 or height < 240:
        raise ValueError(f"Minimum resolution is 320x240, got {width}x{height}")
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=4, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=0, num_ref_idx_l1_default_active_minus1=0)
    w8 = sps.mb_width * 2
    h8 = sps.mb_height * 2
    mb_count = sps.mb_width * sps.mb_height

    # Canonical coordinates
    input_coords = [(INPUT_ORIGIN[0] + c, INPUT_ORIGIN[1] + r) for r in range(8) for c in range(8)]
    hidden_coords = [(HIDDEN_ORIGIN[0] + (j % 8), HIDDEN_ORIGIN[1] + (j // 8)) for j in range(16)]
    logit_coords = [(LOGIT_ORIGIN[0] + c, LOGIT_ORIGIN[1]) for c in range(10)]
    b1_pos_coords = [(B1_POS_ORIGIN[0] + j, B1_POS_ORIGIN[1]) for j in range(16)]
    b1_neg_coords = [(B1_NEG_ORIGIN[0] + j, B1_NEG_ORIGIN[1]) for j in range(16)]
    b2_pos_coords = [(B2_POS_ORIGIN[0] + c, B2_POS_ORIGIN[1]) for c in range(10)]
    b2_neg_coords = [(B2_NEG_ORIGIN[0] + c, B2_NEG_ORIGIN[1]) for c in range(10)]

    # Track which 16x16 MBs are nonzero in Frame 0
    frame0_nonzero: set[tuple[int, int]] = set()
    for gx, gy in input_coords + b1_pos_coords + b1_neg_coords + b2_pos_coords + b2_neg_coords:
        frame0_nonzero.add((gx // 2, gy // 2))

    # Build Layer-1 input groups: 16 positive sums P1[0..15] + 16 negative sums N1[0..15]
    l1_groups: list[list[tuple[int, int]]] = []
    for j in range(16):
        pos_terms = [input_coords[i] for i in range(64) if int(model.W1[j, i]) == 1]
        if int(model.b1[j]) > 0:
            pos_terms.append(b1_pos_coords[j])
        l1_groups.append(pos_terms)
    for j in range(16):
        neg_terms = [input_coords[i] for i in range(64) if int(model.W1[j, i]) == -1]
        if int(model.b1[j]) < 0:
            neg_terms.append(b1_neg_coords[j])
        l1_groups.append(neg_terms)

    depth1 = max(1, math.ceil(math.log2(max(2, bounds["terms1_max"]))))
    depth2 = max(1, math.ceil(math.log2(max(2, bounds["terms2_max"]))))

    # Sequence of (mbs, num_ref_l0, num_ref_l1, mod_l0, mod_l1, pwt)
    frame_specs: list[tuple[list[MacroblockSpec], int, int, list, list, PredWeightTable]] = []

    pwt_add = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(2, 0)],
        l1=[weight_entry(2, 0)],
    )
    pwt_relu = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(2, 0)],
        l1=[weight_entry(-2, 0)],
    )
    pwt_logits = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(2, model.logit_offset)],
        l1=[weight_entry(-2, model.logit_offset)],
    )
    pwt_copy1 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(1, 0)],
        l1=[weight_entry(1, 0)],
    )
    pwt_copy2 = PredWeightTable(
        luma_log2_weight_denom=0,
        chroma_log2_weight_denom=0,
        l0=[weight_entry(1, 0), weight_entry(1, 0)],
        l1=[weight_entry(1, 0)],
    )

    # --- Stage 1: Layer-1 binary adder tree (depth1 frames) ---
    carry_s1 = input_coords + b2_pos_coords + b2_neg_coords
    l1_mbs_list, l1_sum_coords, prev_nz = _build_adder_tree_frames(
        l1_groups, carry_s1, w8, h8, depth1, frame0_nonzero
    )
    for mbs in l1_mbs_list:
        frame_specs.append((mbs, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_add))

    p1_coords = l1_sum_coords[:16]
    n1_coords = l1_sum_coords[16:]

    # --- Stage 2: Layer-1 ReLU frame (1 frame): h_raw[j] = Clip1Y(P1[j] - N1[j]) ---
    relu_preds: dict[tuple[int, int], Sub8x8Pred] = {}
    _carry_bi(relu_preds, carry_s1)
    for j in range(16):
        dst = hidden_coords[j]
        relu_preds[dst] = Sub8x8Pred(
            mode=PRED_BI,
            ref_l0=0,
            mv_l0=_mv_between(dst, p1_coords[j]),
            ref_l1=0,
            mv_l1=_mv_between(dst, n1_coords[j]),
        )
    mbs_relu, prev_nz = _encode_cell_grid_to_mbs(
        w8, h8, relu_preds, default_zero_mode=PRED_BI, prev_nonzero_mbs=prev_nz
    )
    frame_specs.append((mbs_relu, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_relu))

    # --- Stage 3: Layer-1 right-shift frame (1 frame if hidden_shift >= 1) ---
    # L0: (p0 * 1 + 2^(S-1)) >> S for hidden_coords
    # L1: (p1 * 2^S + 2^(S-1)) >> S = p1 (exact identity copy!) for all other cells
    if model.hidden_shift >= 1:
        wd = model.hidden_shift
        pwt_shift = PredWeightTable(
            luma_log2_weight_denom=wd,
            chroma_log2_weight_denom=0,
            l0=[weight_entry(1, 0)],
            l1=[weight_entry(1 << wd, 0)],
        )
        shift_preds: dict[tuple[int, int], Sub8x8Pred] = {}
        for gx, gy in hidden_coords:
            shift_preds[(gx, gy)] = Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0))
        for gx, gy in carry_s1:
            shift_preds[(gx, gy)] = Sub8x8Pred(mode=PRED_L1, ref_l1=0, mv_l1=(0, 0))
        mbs_shift, prev_nz = _encode_cell_grid_to_mbs(
            w8, h8, shift_preds, default_zero_mode=PRED_L1, prev_nonzero_mbs=prev_nz
        )
        frame_specs.append((mbs_shift, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_shift))

    # --- Stage 4: Layer-2 binary adder tree (depth2 frames) ---
    l2_groups: list[list[tuple[int, int]]] = []
    for c in range(10):
        pos_terms = [hidden_coords[j] for j in range(16) if int(model.W2[c, j]) == 1]
        if int(model.b2[c]) > 0:
            pos_terms.append(b2_pos_coords[c])
        l2_groups.append(pos_terms)
    for c in range(10):
        neg_terms = [hidden_coords[j] for j in range(16) if int(model.W2[c, j]) == -1]
        if int(model.b2[c]) < 0:
            neg_terms.append(b2_neg_coords[c])
        l2_groups.append(neg_terms)

    carry_s2 = input_coords + hidden_coords
    l2_mbs_list, l2_sum_coords, prev_nz = _build_adder_tree_frames(
        l2_groups, carry_s2, w8, h8, depth2, prev_nz
    )
    for mbs in l2_mbs_list:
        frame_specs.append((mbs, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_add))

    p2_coords = l2_sum_coords[:10]
    n2_coords = l2_sum_coords[10:]
    # Remember which MBs are nonzero in the frame right before logits (Frame age=2 at assembly)
    pre_logit_nz = set(prev_nz)

    # --- Stage 5: Layer-2 centered logits frame (1 frame): Clip1Y(P2 - N2 + logit_offset) ---
    logit_preds: dict[tuple[int, int], Sub8x8Pred] = {}
    for c in range(10):
        dst = logit_coords[c]
        logit_preds[dst] = Sub8x8Pred(
            mode=PRED_BI,
            ref_l0=0,
            mv_l0=_mv_between(dst, p2_coords[c]),
            ref_l1=0,
            mv_l1=_mv_between(dst, n2_coords[c]),
        )
    mbs_logits, _ = _encode_cell_grid_to_mbs(
        w8, h8, logit_preds, default_zero_mode=PRED_BI, prev_nonzero_mbs=prev_nz
    )
    frame_specs.append((mbs_logits, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_logits))

    # --- Stage 6: Final clean assembly frame (1 frame) ---
    # L0[0] = prev frame (age=1, has logits), L0[1] = pre-logit frame (age=2, has input, hidden, ZERO)
    asm_preds: dict[tuple[int, int], Sub8x8Pred] = {}
    for gx, gy in logit_coords:
        asm_preds[(gx, gy)] = Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0))
    for gx, gy in input_coords + hidden_coords:
        asm_preds[(gx, gy)] = Sub8x8Pred(mode=PRED_L0, ref_l0=1, mv_l0=(0, 0))
    mbs_asm, _ = _encode_cell_grid_to_mbs(
        w8,
        h8,
        asm_preds,
        default_zero_mode=PRED_L0,
        prev_nonzero_mbs=pre_logit_nz,
        zero_ref_l0=1,
    )
    frame_specs.append((mbs_asm, 2, 1, ref_mod_offsets([1, 2]), ref_mod_prev(1), pwt_copy2))

    # --- Stage 7: Pad to multiple of 16 frames (e.g., 16) with tiny 16x16 identity copies ---
    total_frames = ((len(frame_specs) + 15) // 16) * 16
    ident_mbs = [MacroblockSpec(kind="B_L0_16x16", ref_l0=0, mv_l0=(0, 0))] * mb_count
    while len(frame_specs) < total_frames:
        frame_specs.append((ident_mbs, 1, 1, ref_mod_prev(1), ref_mod_prev(1), pwt_copy1))

    # Encode all static B-frames into Annex-B bytes
    encoded_frames: list[bytes] = []
    for k, (mbs, n_l0, n_l1, mod_l0, mod_l1, pwt) in enumerate(frame_specs):
        fn = (k + 1) % 16
        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=n_l0,
            num_ref_l1=n_l1,
            ref_pic_list_mod_l0=mod_l0,
            ref_pic_list_mod_l1=mod_l1,
            pred_weight_table=pwt,
        )
        encoded_frames.append(encode_frame_slices(sps, pps, [sl], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    return H264NeuralNet(
        model=model,
        sps=sps,
        pps=pps,
        width=width,
        height=height,
        cell_size=8,
        num_frames=total_frames,
        net_bytes=b"".join(encoded_frames),
        input_coords=input_coords,
        hidden_coords=hidden_coords,
        logit_coords=logit_coords,
        b1_pos_coords=b1_pos_coords,
        b1_neg_coords=b1_neg_coords,
        b2_pos_coords=b2_pos_coords,
        b2_neg_coords=b2_neg_coords,
    )
