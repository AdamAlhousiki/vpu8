"""H264-AI-DOOM: Fused 24-column 3D DOOM raycaster + 2-layer recurrent NN + self-rendered 24x8 3D viewport.

Compiles into ONE 100% static looping H.264 bitstream (`0` external inputs, `0` I_PCM macroblocks!):
  - `step == 0`:     Autonomous player physics reads `(ai_fwd, ai_left, ai_right, ai_fire)` directly
                     from the neural network's output flip-flops, updates pose with wall-sliding +
                     corner-safe collision, updates `fire_anim`, and launches all 24 rays.
  - `step == 1..15`: All 24 fish-eye-free camera-plane rays march in parallel across the 8x8 dungeon.
  - `step == 14`:    NN Stage 1 (Layer 1) extracts 16 vision features from `(out_dist, out_mat)` +
                     recurrent `ai_mem` and latches 8 hidden threshold neurons `ai_h[0..7]`.
  - `step == 15`:    NN Stage 2 (Layer 2) computes 4 action neurons `(FWD, LEFT, RIGHT, FIRE)` +
                     next recurrent turn memory `ai_mem` from `ai_h[0..7]`, while simultaneously
                     double-buffering the newly completed 24-column 3D frame into `out_*`.
  - Frame K display: 96 combinational 3D perspective band signals (`v3d`) drive a self-rendered
                     24x8 glowing 3D corridor directly in the bottom rows of Frame K pixels!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from vpu8.doom.core import (
    fast_add_n,
    fast_add_u7_s3,
    fast_lut,
    fast_mux,
    fast_mux_n,
    fast_sub_n,
    lean_add_u7_s4,
    synth_map_lookup,
)
from vpu8.doom.map import (
    DEFAULT_NUM_COLS,
    MOVE_DX,
    MOVE_DY,
    SPAWN_ANG,
    SPAWN_PX,
    SPAWN_PY,
    build_ray_tables,
    doom_step_ref,
    is_wall,
    make_initial_state,
    move_dx,
    move_dy,
    pack_col_field,
    unpack_col_field,
)
from vpu8.verilog.compiler import VerilogH264Program, compile_verilog_to_h264
from vpu8.verilog.netlist import CircuitNetlist, GateBuilder

from .policy import (
    CENTER_COLS,
    SECT_COLS,
    TECH_COLS,
    TrainedPolicy,
    extract_vision_features,
    get_trained_policy,
)


class AIDoomState(NamedTuple):
    """Decoded H264-AI-DOOM state returned by `AIDoomProgram.read_state_from_y(y)`."""

    out_px: int
    out_py: int
    out_ang: int
    out_dist: list[int]
    out_mat: list[int]
    out_shade: list[int]
    fire_anim: int
    ai_h: list[int]
    ai_act: list[int]
    ai_mem: int
    rx: list[int]
    ry: list[int]
    step: int


# ---------------------------------------------------------------------------
# Reference Simulator & Self-Rendered 24x8 3D Corridor Helpers
# ---------------------------------------------------------------------------

def make_ai_doom_initial_state(num_cols: int = DEFAULT_NUM_COLS) -> dict[str, int]:
    """Return the exact initial register state matching the H264-AI-DOOM boot frame."""
    st = make_initial_state(num_cols=num_cols)
    st["ai_h"] = 0
    st["ai_act"] = 0
    st["ai_mem"] = 0
    return st


def ai_doom_step_ref(
    state: dict[str, int],
    policy: TrainedPolicy | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> dict[str, int]:
    """Exact bit-accurate 1-tick reference simulator for H264-AI-DOOM (0 external inputs)."""
    pol = policy if policy is not None else get_trained_policy()
    step = state["step"] & 0xF
    ai_h_reg = state["ai_h"] & 0xFF
    ai_act_reg = state["ai_act"] & 0xF
    ai_mem_reg = state["ai_mem"] & 0x1

    # Player physics at step == 0 reads ai_act flip-flops directly (in_back=0, in_rst=0)
    ai_inputs = {
        "in_fwd": (ai_act_reg >> 0) & 1,
        "in_back": 0,
        "in_left": (ai_act_reg >> 1) & 1,
        "in_right": (ai_act_reg >> 2) & 1,
        "in_fire": (ai_act_reg >> 3) & 1,
        "in_rst": 0,
    }
    nxt = doom_step_ref(state, inputs=ai_inputs, num_cols=num_cols)

    next_ai_h = ai_h_reg
    next_ai_act = ai_act_reg
    next_ai_mem = ai_mem_reg

    if step == 14:
        # Stage 1: Layer 1 reads double-buffered (out_dist, out_mat) + ai_mem -> latches ai_h[0..7]
        out_dist = unpack_col_field(state["out_dist"], num_cols, 4)
        out_mat = unpack_col_field(state["out_mat"], num_cols, 2)
        feats = extract_vision_features(out_dist, out_mat, ai_mem_reg)
        h_bits = pol.layer1(feats)
        next_ai_h = sum((b & 1) << j for j, b in enumerate(h_bits))

    if step == 15:
        # Stage 2: Layer 2 reads ai_h[0..7] -> latches ai_act[0..3] and updates ai_mem
        h_bits = [(ai_h_reg >> j) & 1 for j in range(8)]
        act_bits = pol.layer2(h_bits)
        next_ai_act = sum((b & 1) << k for k, b in enumerate(act_bits))
        turn_l = 1 if (act_bits[1] and not act_bits[2]) else 0
        turn_r = 1 if (act_bits[2] and not act_bits[1]) else 0
        if turn_r:
            next_ai_mem = 1
        elif turn_l:
            next_ai_mem = 0
        else:
            next_ai_mem = ai_mem_reg

    nxt["ai_h"] = next_ai_h
    nxt["ai_act"] = next_ai_act
    nxt["ai_mem"] = next_ai_mem
    return nxt


def compute_v3d_bands(out_dist: list[int], out_mat: list[int]) -> list[int]:
    """Compute the 96 combinational 3D display bits (`col * 4 + band`, band 0..3)."""
    thresholds = (13, 9, 6, 3)
    bits: list[int] = []
    for d, m in zip(out_dist, out_mat):
        has_mat = m != 0
        for thr in thresholds:
            bits.append(1 if (has_mat and d <= thr) else 0)
    return bits


def compute_v3d_grid(out_dist: list[int], out_mat: list[int]) -> list[list[int]]:
    """Compute the self-rendered 8x24 binary 3D corridor display grid symmetric around the horizon."""
    n_cols = len(out_dist)
    bands = compute_v3d_bands(out_dist, out_mat)
    # Row mapping symmetric around horizon:
    #   row 0, 7 -> band 3 (dist <= 3)
    #   row 1, 6 -> band 2 (dist <= 6)
    #   row 2, 5 -> band 1 (dist <= 9)
    #   row 3, 4 -> band 0 (dist <= 13)
    row_to_band = (3, 2, 1, 0, 0, 1, 2, 3)
    return [
        [bands[col * 4 + row_to_band[r]] for col in range(n_cols)]
        for r in range(8)
    ]


def render_v3d_ascii(grid: list[list[int]]) -> str:
    """Render the self-rendered 8x24 H.264 pixel viewport as compact ASCII blocks."""
    n_cols = len(grid[0]) if grid else 0
    border = "+" + "--" * n_cols + "+"
    lines = [border]
    for row in grid:
        lines.append("|" + "".join("##" if cell else "  " for cell in row) + "|")
    lines.append(border)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact NOT/NOR Neural Network & Self-Rendered 3D Band Synthesis
# ---------------------------------------------------------------------------

def _synth_at_least(
    gb: GateBuilder,
    lits: tuple[int, ...],
    thresh: int,
    memo: dict[tuple[tuple[int, ...], int], int],
) -> int:
    """Synthesize exact popcount threshold `sum(lits) >= thresh` using balanced divide-and-conquer."""
    n = len(lits)
    if thresh <= 0:
        return gb.const1
    if thresh > n:
        return gb.const0
    key = (lits, thresh)
    if key in memo:
        return memo[key]
    if n == 1:
        res = lits[0]
    elif thresh == 1:
        res = gb.or_tree(list(lits))
    elif thresh == n:
        res = gb.and_tree(list(lits))
    else:
        mid = n // 2
        left = lits[:mid]
        right = lits[mid:]
        lo_k = max(0, thresh - len(right))
        hi_k = min(len(left), thresh)
        terms = [
            gb.and_(
                _synth_at_least(gb, left, k, memo),
                _synth_at_least(gb, right, thresh - k, memo),
            )
            for k in range(lo_k, hi_k + 1)
        ]
        res = gb.or_tree(terms)
    memo[key] = res
    return res


def synth_threshold_neuron(
    gb: GateBuilder,
    inputs: list[int],
    weights: tuple[int, ...],
    bias: int,
    memo: dict[tuple[tuple[int, ...], int], int] | None = None,
) -> int:
    """Compile ternary-weight threshold neuron `sum(w_i * x_i) + bias >= 0` into NOT/NOR gates.

    Using `-x_j = (~x_j) - 1`, any ternary neuron reduces exactly to a monotone popcount threshold:
      sum_{w_i=+1} x_i + sum_{w_j=-1} (~x_j) >= (count(w == -1) - bias).
    """
    lits: list[int] = []
    n_neg = 0
    for x_bit, w in zip(inputs, weights):
        if w == 1:
            lits.append(x_bit)
        elif w == -1:
            lits.append(gb.not_(x_bit))
            n_neg += 1
    thresh = n_neg - bias
    m = memo if memo is not None else {}
    return _synth_at_least(gb, tuple(lits), thresh, m)


def _synth_vision_features(
    gb: GateBuilder,
    out_dist_all: list[int],
    out_mat_all: list[int],
    ai_mem_bit: int,
) -> list[int]:
    """Synthesize the 16 binary vision features + 1 recurrent memory bit from level-0 `out_*`."""
    def dist_col(c: int) -> list[int]:
        return out_dist_all[c * 4 : (c + 1) * 4]

    def mat_col(c: int) -> list[int]:
        return out_mat_all[c * 2 : (c + 1) * 2]

    feats: list[int] = []

    # 0..5: near[s] = (dist[c] <= 3) == ~(d3 | d2) == NOR(d3, d2)
    for c in SECT_COLS:
        d = dist_col(c)
        feats.append(gb.nor(d[3], d[2]))

    # 6..11: open[s] = (dist[c] >= 7) == d3 | (d2 & d1 & d0)
    for c in SECT_COLS:
        d = dist_col(c)
        feats.append(gb.or_(d[3], gb.and_(d[2], gb.and_(d[1], d[0]))))

    # 12: center_blocked = any(dist[c] <= 4 for c in 10..13)
    #     d <= 4  <=>  ~d3 & ~(d2 & (d1 | d0))  <=>  NOR(d3, AND(d2, OR(d1, d0)))
    cb_terms = []
    for c in CENTER_COLS:
        d = dist_col(c)
        cb_terms.append(gb.nor(d[3], gb.and_(d[2], gb.or_(d[1], d[0]))))
    feats.append(gb.or_tree(cb_terms))

    # 13: right_more_open = (dist[17] > dist[6])
    feats.append(gb.gt_u_n(dist_col(17), dist_col(6)))

    # 14: portal_seen = any(mat[c] == 3 for c in 10..13)
    portal_terms = []
    for c in CENTER_COLS:
        m = mat_col(c)
        portal_terms.append(gb.and_(m[0], m[1]))
    feats.append(gb.or_tree(portal_terms))

    # 15: tech_seen = any(mat[c] == 2 for c in 11..12)
    tech_terms = []
    for c in TECH_COLS:
        m = mat_col(c)
        tech_terms.append(gb.nor(m[0], gb.not_(m[1])))  # (~m0) & m1
    feats.append(gb.or_tree(tech_terms))

    # 16: recurrent turn memory bit
    feats.append(ai_mem_bit)
    return feats


def _synth_v3d_bands(
    gb: GateBuilder,
    dist_all: list[int],
    mat_all: list[int],
    num_cols: int,
) -> list[int]:
    """Synthesize 24x4 = 96 combinational 3D perspective band bits for Frame K self-rendering."""
    v3d_bits: list[int] = []
    for c in range(num_cols):
        d = dist_all[c * 4 : (c + 1) * 4]
        m = mat_all[c * 2 : (c + 1) * 2]
        no_mat = gb.nor(m[0], m[1])
        d_gt_13 = gb.and_(d[3], gb.and_(d[2], d[1]))                       # d >= 14
        d_gt_9 = gb.and_(d[3], gb.or_(d[2], d[1]))                         # d >= 10
        d_gt_6 = gb.or_(d[3], gb.and_(d[2], gb.and_(d[1], d[0])))          # d >= 7
        d_gt_3 = gb.or_(d[3], d[2])                                        # d >= 4
        v3d_bits.append(gb.nor(no_mat, d_gt_13))  # band 0: dist <= 13
        v3d_bits.append(gb.nor(no_mat, d_gt_9))   # band 1: dist <= 9
        v3d_bits.append(gb.nor(no_mat, d_gt_6))   # band 2: dist <= 6
        v3d_bits.append(gb.nor(no_mat, d_gt_3))   # band 3: dist <= 3
    return v3d_bits


def make_v3d_visual_layout(
    width: int,
    height: int,
    num_cols: int = DEFAULT_NUM_COLS,
    port_name: str = "v3d",
) -> tuple[dict[str, list[list[tuple[int, int]]]], tuple[int, int]]:
    """Build centered bottom-strip 24x8 visual display cell layout in 8x8 cell coordinates.

    Returns `(visual_output_cells, (x0, y0))` where `(x0, y0)` is the top-left 8x8 cell of the
    24x8 corridor display in Frame K.
    """
    w8 = width // 8
    h8 = (height + 15) // 16 * 2
    x0 = (w8 - num_cols) // 2
    y0 = h8 - 8
    bit_groups: list[list[tuple[int, int]]] = []
    for col in range(num_cols):
        gx = x0 + col
        # band 0 (horizon center 2 rows), band 1, band 2, band 3 (outermost 2 rows)
        bit_groups.append([(gx, y0 + 3), (gx, y0 + 4)])
        bit_groups.append([(gx, y0 + 2), (gx, y0 + 5)])
        bit_groups.append([(gx, y0 + 1), (gx, y0 + 6)])
        bit_groups.append([(gx, y0 + 0), (gx, y0 + 7)])
    return {port_name: bit_groups}, (x0, y0)


# ---------------------------------------------------------------------------
# Fused H264-AI-DOOM Netlist Builder (0 Inputs, 2-Stage Pipelined NN + 3D Display)
# ---------------------------------------------------------------------------

def build_ai_doom_netlist(
    policy: TrainedPolicy | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> CircuitNetlist:
    """Synthesize the complete autonomous H264-AI-DOOM circuit (0 external inputs) into NOT/NOR gates."""
    pol = policy if policy is not None else get_trained_policy()
    gb = GateBuilder(name=f"ai_doom_{num_cols}c")

    # --- Global DOOM state registers (0 INPUT_PINs -> 100% static H.264 bitstream!) ---
    step = gb.add_state("step", 4, init_val=0)
    px = gb.add_state("px", 7, init_val=SPAWN_PX)
    py = gb.add_state("py", 7, init_val=SPAWN_PY)
    ang = gb.add_state("ang", 6, init_val=SPAWN_ANG)
    fire_anim = gb.add_state("fire_anim", 2, init_val=0)
    mdx_reg = gb.add_state("mdx", 3, init_val=move_dx(SPAWN_ANG) & 0x7)
    mdy_reg = gb.add_state("mdy", 3, init_val=move_dy(SPAWN_ANG) & 0x7)
    out_px = gb.add_state("out_px", 7, init_val=SPAWN_PX)
    out_py = gb.add_state("out_py", 7, init_val=SPAWN_PY)
    out_ang = gb.add_state("out_ang", 6, init_val=SPAWN_ANG)

    # --- Neural Network pipeline & recurrent memory flip-flops ---
    ai_h = gb.add_state("ai_h", 8, init_val=0)
    ai_act = gb.add_state("ai_act", 4, init_val=0)     # [FWD, LEFT, RIGHT, FIRE]
    ai_mem = gb.add_state("ai_mem", 1, init_val=0)     # recurrent turn memory bit

    # --- Per-column ray state & double-buffered 3D outputs ---
    rx_all = gb.add_state("rx", 7 * num_cols, init_val=pack_col_field([SPAWN_PX] * num_cols, 7))
    ry_all = gb.add_state("ry", 7 * num_cols, init_val=pack_col_field([SPAWN_PY] * num_cols, 7))
    prev_tx0_all = gb.add_state(
        "prev_tx0", num_cols, init_val=pack_col_field([(SPAWN_PX >> 4) & 1] * num_cols, 1)
    )
    dist_all = gb.add_state("dist", 4 * num_cols, init_val=pack_col_field([15] * num_cols, 4))
    mat_all = gb.add_state("mat", 2 * num_cols, init_val=0)
    shade_all = gb.add_state("shade", num_cols, init_val=0)

    out_dist_all = gb.add_state("out_dist", 4 * num_cols, init_val=pack_col_field([15] * num_cols, 4))
    out_mat_all = gb.add_state("out_mat", 2 * num_cols, init_val=0)
    out_shade_all = gb.add_state("out_shade", num_cols, init_val=0)

    # --- Step phase decoders (from level-0 `step` register) ---
    is_step0 = gb.and_(gb.nor(step[0], step[1]), gb.nor(step[2], step[3]))
    step_hi2 = gb.and_(step[2], step[3])
    step_14_or_15 = gb.and_(step[1], step_hi2)
    is_step14 = gb.nor(step[0], gb.not_(step_14_or_15))
    is_step15 = gb.and_(step[0], step_14_or_15)
    next_step = fast_add_n(gb, step, gb.const_bits(1, 4))

    # =========================================================================
    # 1. Autonomous Player Physics (`step == 0`) driven directly by `ai_act`!
    # =========================================================================
    ai_fwd, ai_left, ai_right, ai_fire = ai_act[0], ai_act[1], ai_act[2], ai_act[3]
    turn_l = gb.nor(gb.not_(ai_left), ai_right)   # ai_left & ~ai_right
    turn_r = gb.nor(gb.not_(ai_right), ai_left)   # ai_right & ~ai_left

    ang_plus2 = [ang[0]] + fast_add_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_minus2 = [ang[0]] + fast_sub_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_step0 = fast_mux_n(gb, turn_l, ang_minus2, fast_mux_n(gb, turn_r, ang_plus2, ang))
    next_ang = fast_mux_n(gb, is_step0, ang_step0, ang)

    px_fwd, inc_xf, dec_xf = fast_add_u7_s3(gb, px, mdx_reg, sub=False)
    py_fwd, inc_yf, dec_yf = fast_add_u7_s3(gb, py, mdy_reg, sub=False)

    cand_px = fast_mux_n(gb, ai_fwd, px_fwd, px)
    cand_py = fast_mux_n(gb, ai_fwd, py_fwd, py)
    inc_x = gb.and_(ai_fwd, inc_xf)
    dec_x = gb.and_(ai_fwd, dec_xf)
    inc_y = gb.and_(ai_fwd, inc_yf)
    dec_y = gb.and_(ai_fwd, dec_yf)

    # Pre-baked wall-sliding + 45-degree corner-safe 3x3 neighborhood LUT (level 0!)
    nbr_table: list[int] = []
    for ty_v in range(8):
        for tx_v in range(8):
            w00 = is_wall(tx_v, ty_v)
            wxp = is_wall((tx_v + 1) & 7, ty_v)
            wxm = is_wall((tx_v - 1) & 7, ty_v)
            wyp = is_wall(tx_v, (ty_v + 1) & 7)
            wym = is_wall(tx_v, (ty_v - 1) & 7)
            wpp = is_wall((tx_v + 1) & 7, (ty_v + 1) & 7)
            wpm = is_wall((tx_v + 1) & 7, (ty_v - 1) & 7)
            wmp = is_wall((tx_v - 1) & 7, (ty_v + 1) & 7)
            wmm = is_wall((tx_v - 1) & 7, (ty_v - 1) & 7)
            byp_xp = 1 if (wyp or ((not wxp) and wpp)) else 0
            byp_xm = 1 if (wyp or ((not wxm) and wmp)) else 0
            bym_xp = 1 if (wym or ((not wxp) and wpm)) else 0
            bym_xm = 1 if (wym or ((not wxm) and wmm)) else 0
            nbr_table.append(
                (w00 << 0)
                | (wxp << 1)
                | (wxm << 2)
                | (wyp << 3)
                | (wym << 4)
                | (byp_xp << 5)
                | (byp_xm << 6)
                | (bym_xp << 7)
                | (bym_xm << 8)
            )

    w00, wxp, wxm, wyp, wym, byp_xp, byp_xm, bym_xp, bym_xm = fast_lut(
        gb, px[4:7] + py[4:7], nbr_table, 9
    )

    blk_x = fast_mux(gb, inc_x, wxp, fast_mux(gb, dec_x, wxm, w00))
    by_row_yp = fast_mux(gb, inc_x, byp_xp, fast_mux(gb, dec_x, byp_xm, wyp))
    by_row_ym = fast_mux(gb, inc_x, bym_xp, fast_mux(gb, dec_x, bym_xm, wym))
    block_y_eff = fast_mux(gb, inc_y, by_row_yp, fast_mux(gb, dec_y, by_row_ym, w00))

    px_step0 = fast_mux_n(gb, blk_x, px, cand_px)
    py_step0 = fast_mux_n(gb, block_y_eff, py, cand_py)
    next_px = fast_mux_n(gb, is_step0, px_step0, px)
    next_py = fast_mux_n(gb, is_step0, py_step0, py)

    # Fire animation counter (2-bit saturating countdown: 3 -> 2 -> 1 -> 0)
    fire_nz = gb.or_(fire_anim[0], fire_anim[1])
    fire_dec = [
        gb.nor(gb.not_(fire_anim[1]), fire_anim[0]),
        gb.and_(fire_anim[1], fire_anim[0]),
    ]
    fire_step0 = fast_mux_n(
        gb, ai_fire, gb.const_bits(3, 2), fast_mux_n(gb, fire_nz, fire_dec, gb.const_bits(0, 2))
    )
    next_fire = fast_mux_n(gb, is_step0, fire_step0, fire_anim)

    # =========================================================================
    # 2. Shared 32-Angle LUTs (`ang[5:1]`, sharing 90-deg symmetry via Shannon CSE)
    # =========================================================================
    ang_sel = ang[1:]
    ang_idx = range(0, 64, 2)
    ang_lut_memo: dict[tuple[int, tuple[int, ...]], int] = {}

    mdx_lut = fast_lut(gb, ang_sel, [MOVE_DX[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    mdy_lut = fast_lut(gb, ang_sel, [MOVE_DY[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    next_mdx = fast_mux_n(gb, is_step0, mdx_reg, mdx_lut)
    next_mdy = fast_mux_n(gb, is_step0, mdy_reg, mdy_lut)

    # =========================================================================
    # 3. Parallel 24-Column Ray Marching (`step == 1..15`) + Double-Buffer (`step == 15`)
    # =========================================================================
    rdx_tab, rdy_tab = build_ray_tables(num_cols)

    next_rx_all: list[int] = []
    next_ry_all: list[int] = []
    next_prev_tx0_all: list[int] = []
    next_dist_all: list[int] = []
    next_mat_all: list[int] = []
    next_shade_all: list[int] = []

    next_out_dist_all: list[int] = []
    next_out_mat_all: list[int] = []
    next_out_shade_all: list[int] = []

    for c in range(num_cols):
        rx_c = rx_all[c * 7 : (c + 1) * 7]
        ry_c = ry_all[c * 7 : (c + 1) * 7]
        ptx0_c = prev_tx0_all[c]
        dist_c = dist_all[c * 4 : (c + 1) * 4]
        mat_c = mat_all[c * 2 : (c + 1) * 2]
        shade_c = shade_all[c]

        out_dist_c = out_dist_all[c * 4 : (c + 1) * 4]
        out_mat_c = out_mat_all[c * 2 : (c + 1) * 2]
        out_shade_c = out_shade_all[c]

        hit_c, m_c = synth_map_lookup(gb, rx_c[4:7], ry_c[4:7])
        not_done_c = gb.nor(mat_c[0], mat_c[1])
        not_done_bar = gb.not_(not_done_c)
        first_hit_c = gb.nor(not_done_bar, gb.not_(hit_c))
        first_hit_bar = gb.not_(first_hit_c)
        shade_now_c = gb.xor(rx_c[4], ptx0_c)

        rdx_c = fast_lut(gb, ang_sel, [rdx_tab[c][a] & 0xF for a in ang_idx], 4, memo=ang_lut_memo)
        rdy_c = fast_lut(gb, ang_sel, [rdy_tab[c][a] & 0xF for a in ang_idx], 4, memo=ang_lut_memo)
        rx_adv = lean_add_u7_s4(gb, rx_c, rdx_c)
        ry_adv = lean_add_u7_s4(gb, ry_c, rdy_c)

        dist_march = [gb.nor(gb.not_(dist_c[i]), gb.nor(first_hit_bar, step[i])) for i in range(4)]
        mat_march_bar = [gb.nor(mat_c[i], gb.nor(not_done_bar, gb.not_(m_c[i]))) for i in range(2)]
        mat_march = [gb.not_(mat_march_bar[i]) for i in range(2)]
        shade_march_bar = gb.nor(shade_c, gb.nor(first_hit_bar, gb.not_(shade_now_c)))
        shade_march = gb.not_(shade_march_bar)

        next_rx_all.extend(fast_mux_n(gb, is_step0, px_step0, rx_adv))
        next_ry_all.extend(fast_mux_n(gb, is_step0, py_step0, ry_adv))
        next_prev_tx0_all.append(fast_mux(gb, is_step0, px_step0[4], rx_c[4]))
        next_dist_all.extend([gb.or_(is_step0, dist_march[i]) for i in range(4)])
        next_mat_all.extend([gb.nor(is_step0, mat_march_bar[i]) for i in range(2)])
        next_shade_all.append(gb.nor(is_step0, shade_march_bar))

        next_out_dist_all.extend(fast_mux_n(gb, is_step15, dist_march, out_dist_c))
        next_out_mat_all.extend(fast_mux_n(gb, is_step15, mat_march, out_mat_c))
        next_out_shade_all.append(fast_mux(gb, is_step15, shade_march, out_shade_c))

    next_out_px = fast_mux_n(gb, is_step15, px, out_px)
    next_out_py = fast_mux_n(gb, is_step15, py, out_py)
    next_out_ang = fast_mux_n(gb, is_step15, ang, out_ang)

    # =========================================================================
    # 4. 2-Stage Pipelined Trained Neural Network (`step == 14` & `step == 15`)
    # =========================================================================
    # Stage 1 (`step == 14`): 16 vision features + ai_mem -> 8 hidden threshold neurons `ai_h`
    vision_feats = _synth_vision_features(gb, out_dist_all, out_mat_all, ai_mem[0])
    nn_memo1: dict[tuple[tuple[int, ...], int], int] = {}
    nn_h = [
        synth_threshold_neuron(gb, vision_feats, pol.W1[j], pol.b1[j], memo=nn_memo1)
        for j in range(8)
    ]
    next_ai_h = fast_mux_n(gb, is_step14, nn_h, ai_h)

    # Stage 2 (`step == 15`): 8 hidden neurons `ai_h` -> 4 actions `ai_act` + recurrent `ai_mem`
    nn_memo2: dict[tuple[tuple[int, ...], int], int] = {}
    nn_act = [
        synth_threshold_neuron(gb, ai_h, pol.W2[k], pol.b2[k], memo=nn_memo2)
        for k in range(4)
    ]
    nn_turn_l = gb.nor(gb.not_(nn_act[1]), nn_act[2])
    nn_turn_r = gb.nor(gb.not_(nn_act[2]), nn_act[1])
    nn_mem = gb.or_(nn_turn_r, gb.nor(nn_turn_l, gb.not_(ai_mem[0])))

    next_ai_act = fast_mux_n(gb, is_step15, nn_act, ai_act)
    next_ai_mem = [fast_mux(gb, is_step15, nn_mem, ai_mem[0])]

    # =========================================================================
    # 5. Self-Rendered 24x8 3D Corridor Viewport (96 combinational band bits!)
    #    Reads `next_out_dist` / `next_out_mat` so Frame K updates on the exact
    #    same tick `step == 15 -> 0` with zero 1-tick lag and depth <= 24!
    # =========================================================================
    v3d_bits = _synth_v3d_bands(gb, next_out_dist_all, next_out_mat_all, num_cols)

    next_state_map = {
        "step": next_step,
        "px": next_px,
        "py": next_py,
        "ang": next_ang,
        "fire_anim": next_fire,
        "mdx": next_mdx,
        "mdy": next_mdy,
        "out_px": next_out_px,
        "out_py": next_out_py,
        "out_ang": next_out_ang,
        "ai_h": next_ai_h,
        "ai_act": next_ai_act,
        "ai_mem": next_ai_mem,
        "rx": next_rx_all,
        "ry": next_ry_all,
        "prev_tx0": next_prev_tx0_all,
        "dist": next_dist_all,
        "mat": next_mat_all,
        "shade": next_shade_all,
        "out_dist": next_out_dist_all,
        "out_mat": next_out_mat_all,
        "out_shade": next_out_shade_all,
    }

    output_signals = {
        "out_dist": next_out_dist_all,
        "out_mat": next_out_mat_all,
        "out_shade": next_out_shade_all,
        "out_px": next_out_px,
        "out_py": next_out_py,
        "out_ang": next_out_ang,
        "fire_anim": next_fire,
        "ai_h": next_ai_h,
        "ai_act": next_ai_act,
        "ai_mem": next_ai_mem,
        "step": next_step,
        "v3d": v3d_bits,
    }

    init_output_values = {
        "out_dist": pack_col_field([15] * num_cols, 4),
        "out_mat": 0,
        "out_shade": 0,
        "out_px": SPAWN_PX,
        "out_py": SPAWN_PY,
        "out_ang": SPAWN_ANG,
        "fire_anim": 0,
        "ai_h": 0,
        "ai_act": 0,
        "ai_mem": 0,
        "step": 0,
        "v3d": 0,
    }

    return gb.build(
        next_state_map=next_state_map,
        output_signals=output_signals,
        init_output_values=init_output_values,
        prune=True,
    )


# ---------------------------------------------------------------------------
# AIDoomProgram Wrapper & H.264 Bitstream Compiler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AIDoomProgram:
    """Compiled 100% static H264-AI-DOOM bitstream program (0 inputs, 0 I_PCM MBs)."""

    program: VerilogH264Program
    policy: TrainedPolicy
    num_cols: int
    v3d_origin: tuple[int, int]  # (x0, y0) in 8x8 cell coordinates of the 24x8 corridor display

    @property
    def netlist(self) -> CircuitNetlist:
        return self.program.netlist

    @property
    def width(self) -> int:
        return self.program.width

    @property
    def height(self) -> int:
        return self.program.height

    @property
    def loop_frames(self) -> int:
        return self.program.loop_frames

    @property
    def num_in_mbs(self) -> int:
        return self.program.num_in_mbs

    @property
    def max_comb_level(self) -> int:
        return self.program.max_comb_level

    @property
    def peak_cells_used(self) -> int:
        return self.program.peak_cells_used

    @property
    def sps_pps_bytes(self) -> bytes:
        return self.program.sps_pps_bytes

    @property
    def frame1_static_bytes(self) -> bytes:
        return self.program.frame1_static_bytes

    @property
    def frames_2_to_K_bytes(self) -> bytes:
        return self.program.frames_2_to_K_bytes

    @property
    def loop_bytes(self) -> bytes:
        """100% static K-frame H.264 loop payload (identical for every clock tick!)."""
        return self.program.loop_bytes

    def boot_frame(self, state_overrides: dict[str, int] | None = None) -> bytes:
        """Render initial spawn state + blank 3D viewport into Frame 0 IDR I_PCM."""
        return self.program.boot_frame(state_overrides=state_overrides)

    def full_stream(
        self,
        ticks: int,
        state_overrides: dict[str, int] | None = None,
    ) -> bytes:
        """Build complete Annex-B stream: SPS + PPS + Frame 0 + `loop_bytes * ticks`."""
        return self.sps_pps_bytes + self.boot_frame(state_overrides=state_overrides) + (self.loop_bytes * ticks)

    def read_raw_state_from_y(self, y: np.ndarray) -> dict[str, int]:
        """Decode raw integer state dictionary matching `ai_doom_step_ref()`."""
        return self.program.read_state_from_y(y)

    def read_state_from_y(self, y: np.ndarray) -> AIDoomState:
        """Decode `(out_px, out_py, out_ang, out_dist, out_mat, out_shade, fire_anim, ai_h, ai_act, ai_mem, rx, ry, step)`."""
        raw = self.program.read_state_from_y(y)
        return AIDoomState(
            out_px=raw["out_px"],
            out_py=raw["out_py"],
            out_ang=raw["out_ang"],
            out_dist=unpack_col_field(raw["out_dist"], self.num_cols, 4),
            out_mat=unpack_col_field(raw["out_mat"], self.num_cols, 2),
            out_shade=unpack_col_field(raw["out_shade"], self.num_cols, 1),
            fire_anim=raw["fire_anim"],
            ai_h=[(raw["ai_h"] >> j) & 1 for j in range(8)],
            ai_act=[(raw["ai_act"] >> k) & 1 for k in range(4)],
            ai_mem=raw["ai_mem"] & 1,
            rx=unpack_col_field(raw["rx"], self.num_cols, 7),
            ry=unpack_col_field(raw["ry"], self.num_cols, 7),
            step=raw["step"],
        )

    def read_v3d_from_y(self, y: np.ndarray) -> list[list[int]]:
        """Read the self-rendered 8x24 3D corridor display directly from Frame K pixels."""
        x0, y0 = self.v3d_origin
        grid: list[list[int]] = []
        for r in range(8):
            gy = y0 + r
            row: list[int] = []
            for col in range(self.num_cols):
                gx = x0 + col
                row.append(1 if int(y[gy * 8 + 4, gx * 8 + 4]) >= 64 else 0)
            grid.append(row)
        return grid


def compile_ai_doom_to_h264(
    policy: TrainedPolicy | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
    width: int = 480,
    height: int = 320,
    loop_frames: int | None = None,
) -> AIDoomProgram:
    """Compile H264-AI-DOOM into a 100% static 2-frame DPB H.264 bitstream program."""
    pol = policy if policy is not None else get_trained_policy()
    netlist = build_ai_doom_netlist(policy=pol, num_cols=num_cols)
    visual_cells, v3d_origin = make_v3d_visual_layout(
        width=width, height=height, num_cols=num_cols, port_name="v3d"
    )
    prog = compile_verilog_to_h264(
        netlist,
        width=width,
        height=height,
        loop_frames=loop_frames,
        visual_output_cells=visual_cells,
    )
    return AIDoomProgram(
        program=prog,
        policy=pol,
        num_cols=num_cols,
        v3d_origin=v3d_origin,
    )
