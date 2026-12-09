"""24-column parallel hardware 3D raycaster netlist and H.264 bitstream compiler (H264-DOOM)."""
from __future__ import annotations

from vpu8.verilog.compiler import VerilogH264Program, compile_verilog_to_h264
from vpu8.verilog.netlist import CircuitNetlist, GateBuilder

from .map import (
    DEFAULT_NUM_COLS,
    DUNGEON_MAP,
    MOVE_DX,
    MOVE_DY,
    SPAWN_ANG,
    SPAWN_PX,
    SPAWN_PY,
    build_ray_tables,
    is_wall,
    move_dx,
    move_dy,
    pack_col_field,
)


# ---------------------------------------------------------------------------
# Low-depth NOT/NOR synthesis primitives (2-level MUX, Shannon LUT, fast CLA,
# and 9-NOR ripple adder)
# ---------------------------------------------------------------------------

def fast_mux(gb: GateBuilder, sel: int, if1: int, if0: int) -> int:
    """2-level NOR-only 2:1 multiplexer: MUX(s, a, b) = NOR(NOR(s, b), NOR(~s, a))."""
    if if1 == if0:
        return if1
    if sel == gb.const1:
        return if1
    if sel == gb.const0:
        return if0
    if if1 == gb.const1 and if0 == gb.const0:
        return sel
    if if1 == gb.const0 and if0 == gb.const1:
        return gb.not_(sel)
    if if1 == gb.const1:
        return gb.or_(sel, if0)
    if if0 == gb.const0:
        return gb.and_(sel, if1)
    if if1 == gb.const0:
        return gb.nor(sel, gb.not_(if0))
    if if0 == gb.const1:
        return gb.or_(gb.not_(sel), if1)
    t0 = gb.nor(sel, if0)
    t1 = gb.nor(gb.not_(sel), if1)
    return gb.nor(t0, t1)


def fast_mux_dual(gb: GateBuilder, sel: int, sel_bar: int, if1: int, if0: int) -> int:
    """2-level NOR mux when both `sel` and `sel_bar = ~sel` are already computed."""
    if if1 == if0:
        return if1
    if sel == gb.const1:
        return if1
    if sel == gb.const0:
        return if0
    if if1 == gb.const1 and if0 == gb.const0:
        return sel
    if if1 == gb.const0 and if0 == gb.const1:
        return sel_bar
    if if1 == gb.const1:
        return gb.or_(sel, if0)
    if if0 == gb.const0:
        return gb.nor(sel_bar, gb.not_(if1))
    if if1 == gb.const0:
        return gb.nor(sel, gb.not_(if0))
    if if0 == gb.const1:
        return gb.or_(sel_bar, if1)
    return gb.nor(gb.nor(sel, if0), gb.nor(sel_bar, if1))


def fast_mux_n(gb: GateBuilder, sel: int, if1: list[int], if0: list[int]) -> list[int]:
    """Vectorized 2-level NOR multiplexer."""
    w = max(len(if1), len(if0))
    a1 = gb.fit_width(if1, w)
    a0 = gb.fit_width(if0, w)
    return [fast_mux(gb, sel, a1[i], a0[i]) for i in range(w)]


def fast_mux_dual_n(
    gb: GateBuilder, sel: int, sel_bar: int, if1: list[int], if0: list[int]
) -> list[int]:
    """Vectorized 2-level NOR mux when both `sel` and `sel_bar` are already computed."""
    w = max(len(if1), len(if0))
    a1 = gb.fit_width(if1, w)
    a0 = gb.fit_width(if0, w)
    return [fast_mux_dual(gb, sel, sel_bar, a1[i], a0[i]) for i in range(w)]


def fast_lut_bit(
    gb: GateBuilder,
    sel_bits: list[int],
    bit_table: tuple[int, ...],
    memo: dict[tuple[int, tuple[int, ...]], int],
) -> int:
    """Single-bit Shannon mux-tree LUT with sub-function memoization.

    `sel_bits` is ordered from leaf (index 0, earliest-arriving) to root (index -1, latest-arriving).
    `bit_table` has length `1 << len(sel_bits)`, indexed by `sum((sel_bits[i] << i))`.
    """
    n = len(sel_bits)
    key = (n, bit_table)
    if key in memo:
        return memo[key]
    if all(b == 0 for b in bit_table):
        memo[key] = gb.const0
        return gb.const0
    if all(b == 1 for b in bit_table):
        memo[key] = gb.const1
        return gb.const1
    if n == 1:
        res = sel_bits[0] if bit_table == (0, 1) else gb.not_(sel_bits[0])
        memo[key] = res
        return res
    half = len(bit_table) >> 1
    lo = fast_lut_bit(gb, sel_bits[:-1], bit_table[:half], memo)
    hi = fast_lut_bit(gb, sel_bits[:-1], bit_table[half:], memo)
    res = fast_mux(gb, sel_bits[-1], hi, lo)
    memo[key] = res
    return res


def fast_lut(
    gb: GateBuilder,
    sel_bits: list[int],
    table_values: list[int],
    out_width: int,
    memo: dict[tuple[int, tuple[int, ...]], int] | None = None,
) -> list[int]:
    """Multi-bit Shannon mux-tree LUT (LSB first) sharing subtrees across calls via `memo`."""
    expected = 1 << len(sel_bits)
    if len(table_values) != expected:
        raise ValueError(f"Expected table length {expected}, got {len(table_values)}")
    m = memo if memo is not None else {}
    out: list[int] = []
    for bit_i in range(out_width):
        bt = tuple((v >> bit_i) & 1 for v in table_values)
        out.append(fast_lut_bit(gb, sel_bits, bt, m))
    return out


def fast_add_n_carry(
    gb: GateBuilder,
    a: list[int],
    b: list[int],
    cin: int | None = None,
) -> tuple[list[int], int, int]:
    """Low-depth NOR-optimized Kogge-Stone adder returning `(sum_bits, carry_out, carry_out_bar)`."""
    w = max(len(a), len(b))
    if w == 0:
        c = gb.const0 if cin is None else cin
        return [], c, gb.not_(c)
    aa = gb.fit_width(a, w)
    bb = gb.fit_width(b, w)
    c0 = gb.const0 if cin is None else cin

    k = [gb.nor(aa[i], bb[i]) for i in range(w)]
    g = [gb.and_(aa[i], bb[i]) for i in range(w)]
    x = [gb.nor(k[i], g[i]) for i in range(w)]

    G = list(g)
    G_bar = [gb.not_(g[i]) for i in range(w)]
    P_bar = list(k)

    if c0 != gb.const0:
        pc = gb.nor(k[0], gb.not_(c0))
        G_bar[0] = gb.nor(g[0], pc)
        G[0] = gb.not_(G_bar[0])

    d = 1
    while d < w:
        nG = list(G)
        nG_bar = list(G_bar)
        nP_bar = list(P_bar)
        for i in range(d, w):
            pg = gb.nor(P_bar[i], G_bar[i - d])
            nG_bar[i] = gb.nor(G[i], pg)
            nG[i] = gb.not_(nG_bar[i])
            if i - d > 0:
                nP_bar[i] = gb.or_(P_bar[i], P_bar[i - d])
        G, G_bar, P_bar = nG, nG_bar, nP_bar
        d <<= 1

    sums = [gb.xor(x[0], c0)]
    for i in range(1, w):
        sums.append(gb.nor(gb.nor(x[i], G[i - 1]), gb.nor(gb.not_(x[i]), G_bar[i - 1])))
    return sums, G[w - 1], G_bar[w - 1]


def fast_add_n(gb: GateBuilder, a: list[int], b: list[int], cin: int | None = None) -> list[int]:
    """Low-depth NOR-optimized Kogge-Stone prefix adder."""
    w = max(len(a), len(b))
    if w == 0:
        return []
    if w == 1:
        c0 = gb.const0 if cin is None else cin
        return [gb.xor(gb.xor(a[0], b[0]), c0)]
    aa = gb.fit_width(a, w)
    bb = gb.fit_width(b, w)
    c0 = gb.const0 if cin is None else cin

    k = [gb.nor(aa[i], bb[i]) for i in range(w)]
    g = [gb.and_(aa[i], bb[i]) for i in range(w)]
    x = [gb.nor(k[i], g[i]) for i in range(w)]

    m = w - 1
    G = list(g[:m])
    G_bar = [gb.not_(g[i]) for i in range(m)]
    P_bar = list(k[:m])

    if c0 != gb.const0:
        pc = gb.nor(k[0], gb.not_(c0))
        G_bar[0] = gb.nor(g[0], pc)
        G[0] = gb.not_(G_bar[0])

    d = 1
    while d < m:
        nG = list(G)
        nG_bar = list(G_bar)
        nP_bar = list(P_bar)
        for i in range(d, m):
            pg = gb.nor(P_bar[i], G_bar[i - d])
            nG_bar[i] = gb.nor(G[i], pg)
            nG[i] = gb.not_(nG_bar[i])
            if i - d > 0:
                nP_bar[i] = gb.or_(P_bar[i], P_bar[i - d])
        G, G_bar, P_bar = nG, nG_bar, nP_bar
        d <<= 1

    sums = [gb.xor(x[0], c0)]
    for i in range(1, w):
        sums.append(gb.nor(gb.nor(x[i], G[i - 1]), gb.nor(gb.not_(x[i]), G_bar[i - 1])))
    return sums


def fast_sub_n(gb: GateBuilder, a: list[int], b: list[int]) -> list[int]:
    """Low-depth N-bit two's-complement subtractor: a - b = a + (~b) + 1."""
    w = max(len(a), len(b))
    aa = gb.fit_width(a, w)
    bb = gb.fit_width(b, w)
    return fast_add_n(gb, aa, gb.not_n(bb), cin=gb.const1)


def _inc3(gb: GateBuilder, t: list[int]) -> list[int]:
    """Tiny 3-bit incrementer (t + 1) mod 8."""
    b0 = gb.not_(t[0])
    b1 = gb.xor(t[1], t[0])
    b2 = gb.xor(t[2], gb.and_(t[0], t[1]))
    return [b0, b1, b2]


def _dec3(gb: GateBuilder, t: list[int]) -> list[int]:
    """Tiny 3-bit decrementer (t - 1) mod 8."""
    b0 = gb.not_(t[0])
    b1 = gb.xnor(t[1], t[0])
    b2 = gb.xor(t[2], gb.nor(t[0], t[1]))
    return [b0, b1, b2]


def fast_add_u7_s3(
    gb: GateBuilder, u7: list[int], s3: list[int], sub: bool = False
) -> tuple[list[int], int, int]:
    """Ultra-low-depth 7-bit unsigned + 3-bit signed player position adder/subtractor.

    Returns `(sum7, inc_tile, dec_tile)` where `inc_tile`/`dec_tile` flag +/-1 tile crossings
    using `(c4, c4_bar)` directly for minimum combinational depth.
    """
    s4 = [s3[0], s3[1], s3[2], s3[2]]
    if not sub:
        lo_sum, c4, c4_bar = fast_add_n_carry(gb, u7[:4], s4, cin=gb.const0)
        s_neg = s3[2]
        s_neg_bar = gb.not_(s_neg)
    else:
        lo_sum, c4, c4_bar = fast_add_n_carry(gb, u7[:4], gb.not_n(s4), cin=gb.const1)
        s_neg = gb.not_(s3[2])
        s_neg_bar = s3[2]

    tx = u7[4:7]
    tx_inc = _inc3(gb, tx)
    tx_dec = _dec3(gb, tx)

    hi_if_c4_1 = fast_mux_dual_n(gb, s_neg, s_neg_bar, tx, tx_inc)
    hi_if_c4_0 = fast_mux_dual_n(gb, s_neg, s_neg_bar, tx_dec, tx)
    hi_sum = fast_mux_dual_n(gb, c4, c4_bar, hi_if_c4_1, hi_if_c4_0)

    inc_tile = gb.nor(s_neg, c4_bar)     # (~s_neg) & c4
    dec_tile = gb.nor(s_neg_bar, c4)     # s_neg & (~c4)
    return lo_sum + hi_sum, inc_tile, dec_tile


def lean_add_u7_s4(gb: GateBuilder, u7: list[int], s4: list[int]) -> list[int]:
    """Ultra-compact 58-gate pure-NOR 7-bit unsigned + 4-bit signed ripple-carry ray adder.

    Uses the 9-NOR full adder (only 2 NOR levels per carry bit, zero NOT gates on carry path!):
      u = NOR(a, b), v = NOR(a, u), w = NOR(b, u), x = NOR(v, w) [a XNOR b]
      p = NOR(x, cin), cout = NOR(u, p), sum = NOR(NOR(x, p), NOR(cin, p))
    """
    k0 = gb.nor(u7[0], s4[0])
    c = gb.and_(u7[0], s4[0])
    sums = [gb.nor(k0, c)]

    sign = s4[3]
    for i, bi in enumerate([s4[1], s4[2], sign, sign, sign], start=1):
        ai = u7[i]
        u = gb.nor(ai, bi)
        v = gb.nor(ai, u)
        w = gb.nor(bi, u)
        x = gb.nor(v, w)
        p = gb.nor(x, c)
        sums.append(gb.nor(gb.nor(x, p), gb.nor(c, p)))
        c = gb.nor(u, p)

    a6 = u7[6]
    u = gb.nor(a6, sign)
    v = gb.nor(a6, u)
    w = gb.nor(sign, u)
    x = gb.nor(v, w)
    p = gb.nor(x, c)
    sums.append(gb.nor(gb.nor(x, p), gb.nor(c, p)))
    return sums


# ---------------------------------------------------------------------------
# Compact Perimeter-Factored 8x8 Dungeon Map Synthesizer
# ---------------------------------------------------------------------------

def _eq3_const(gb: GateBuilder, bits3: list[int], val: int) -> int:
    """3-bit equality `bits3 == val`."""
    lits = [bits3[i] if ((val >> i) & 1) else gb.not_(bits3[i]) for i in range(3)]
    return gb.and_(gb.and_(lits[0], lits[1]), lits[2])


def _eq3_pair(gb: GateBuilder, bits3: list[int], v0: int, v1: int) -> int:
    """Match a pair of 3-bit constants differing in 1 bit (2-bit cube) or OR of two _eq3_const."""
    diff = v0 ^ v1
    if diff in (1, 2, 4):
        keep = [i for i in range(3) if not ((diff >> i) & 1)]
        lits = [bits3[i] if ((v0 >> i) & 1) else gb.not_(bits3[i]) for i in keep]
        return gb.and_(lits[0], lits[1])
    return gb.or_(_eq3_const(gb, bits3, v0), _eq3_const(gb, bits3, v1))


def synth_map_lookup(
    gb: GateBuilder,
    tx: list[int],
    ty: list[int],
) -> tuple[int, list[int]]:
    """Synthesize `(hit, mat[1:0])` directly from `DUNGEON_MAP` with perimeter factoring & shared cubes."""
    border_all_1 = all(
        DUNGEON_MAP[y][x] == 1
        for y in range(8)
        for x in range(8)
        if x in (0, 7) or y in (0, 7)
    )

    tx_eq_cache: dict[int, int] = {}
    ty_eq_cache: dict[int, int] = {}

    def tx_eq(v: int) -> int:
        if v not in tx_eq_cache:
            tx_eq_cache[v] = _eq3_const(gb, tx, v)
        return tx_eq_cache[v]

    def ty_eq(v: int) -> int:
        if v not in ty_eq_cache:
            ty_eq_cache[v] = _eq3_const(gb, ty, v)
        return ty_eq_cache[v]

    if border_all_1:
        tx0 = gb.nor(tx[0], gb.or_(tx[1], tx[2]))
        ty0 = gb.nor(ty[0], gb.or_(ty[1], ty[2]))
        on_border = gb.or_(gb.or_(tx0, tx_eq(7)), gb.or_(ty0, ty_eq(7)))
        interior_coords = [(x, y) for y in range(1, 7) for x in range(1, 7)]
    else:
        on_border = gb.const0
        interior_coords = [(x, y) for y in range(8) for x in range(8)]

    def build_cube_or(coords: list[tuple[int, int]]) -> int:
        if not coords:
            return gb.const0
        rem = set(coords)
        terms: list[int] = []
        by_x: dict[int, list[int]] = {}
        for x, y in sorted(rem):
            by_x.setdefault(x, []).append(y)
        for x, ys in by_x.items():
            if len(ys) >= 2:
                used_y: set[int] = set()
                for i in range(len(ys)):
                    if ys[i] in used_y:
                        continue
                    for j in range(i + 1, len(ys)):
                        if ys[j] not in used_y and ((ys[i] ^ ys[j]) in (1, 2, 4)):
                            terms.append(gb.and_(tx_eq(x), _eq3_pair(gb, ty, ys[i], ys[j])))
                            used_y.add(ys[i])
                            used_y.add(ys[j])
                            rem.discard((x, ys[i]))
                            rem.discard((x, ys[j]))
                            break
        by_y: dict[int, list[int]] = {}
        for x, y in sorted(rem):
            by_y.setdefault(y, []).append(x)
        for y, xs in by_y.items():
            if len(xs) >= 2:
                used_x: set[int] = set()
                for i in range(len(xs)):
                    if xs[i] in used_x:
                        continue
                    for j in range(i + 1, len(xs)):
                        if xs[j] not in used_x and ((xs[i] ^ xs[j]) in (1, 2, 4)):
                            terms.append(gb.and_(ty_eq(y), _eq3_pair(gb, tx, xs[i], xs[j])))
                            used_x.add(xs[i])
                            used_x.add(xs[j])
                            rem.discard((xs[i], y))
                            rem.discard((xs[j], y))
                            break
        for x, y in sorted(rem):
            terms.append(gb.and_(tx_eq(x), ty_eq(y)))
        return gb.or_tree(terms)

    m1_only = build_cube_or([(x, y) for (x, y) in interior_coords if DUNGEON_MAP[y][x] == 1])
    m2_only = build_cube_or([(x, y) for (x, y) in interior_coords if DUNGEON_MAP[y][x] == 2])
    m3_both = build_cube_or([(x, y) for (x, y) in interior_coords if DUNGEON_MAP[y][x] == 3])
    mat0 = gb.or_(gb.or_(on_border, m1_only), m3_both)
    mat1 = gb.or_(m2_only, m3_both)
    hit = gb.or_(mat0, mat1)
    return hit, [mat0, mat1]


# ---------------------------------------------------------------------------
# 24-Column Parallel Hardware 3D Raycaster Netlist Builder
# ---------------------------------------------------------------------------

def build_doom_netlist(num_cols: int = DEFAULT_NUM_COLS) -> CircuitNetlist:
    """Synthesize the complete `num_cols`-column parallel H264-DOOM 3D raycaster into NOT/NOR gates.

    Architecture (16 ticks per complete double-buffered 3D frame, `loop_frames = 32` at `480x320`):
      - `step == 0`: Sample 6 live I_PCM inputs (`in_fwd, in_back, in_left, in_right, in_fire, in_rst`),
        update angle (`+/- 2`), compute wall-sliding + corner-safe collision for `(px, py)` via level-0
        3x3 neighborhood pre-lookups and pre-latched `(mdx, mdy)`, update `fire_anim`, and launch all
        `num_cols` rays from `(px_next, py_next)`.
      - `step == 1..15`: All `num_cols` rays probe the 8x8 dungeon map in parallel with advancing
        `(rx[c], ry[c]) += ray_lut(ang[5:1], c)` (fish-eye-free camera-plane step vectors!), recording
        first-hit distance, 2-bit material (`mat != 0` doubles as `done`!), and N/S vs E/W shading
        (`rx[4] ^ prev_tx0`). Simultaneously pre-latches `(mdx, mdy) <= move_lut(ang[5:1])`.
      - `step == 15`: Double-buffer latches complete 3D columns (`out_dist, out_mat, out_shade`)
        plus `(out_px, out_py, out_ang)` for glitch-free display!
    """
    gb = GateBuilder(name=f"doom_raycaster_{num_cols}c")

    # --- Live I_PCM input pins (6 bits -> 2 trailing I_PCM macroblocks in Frame 1) ---
    in_fwd = gb.add_input("in_fwd", 1)[0]
    in_back = gb.add_input("in_back", 1)[0]
    in_left = gb.add_input("in_left", 1)[0]
    in_right = gb.add_input("in_right", 1)[0]
    in_fire = gb.add_input("in_fire", 1)[0]
    in_rst = gb.add_input("in_rst", 1)[0]

    # --- Global state registers ---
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

    # --- Per-column ray state & double-buffered 3D outputs (packed LSB-first across columns) ---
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
    is_step15 = gb.and_(gb.and_(step[0], step[1]), gb.and_(step[2], step[3]))
    next_step = fast_add_n(gb, step, gb.const_bits(1, 4))

    # =========================================================================
    # 1. Player update (`step == 0`) with Level-0 3x3 Neighborhood Collision!
    # =========================================================================
    turn_l = gb.nor(gb.not_(in_left), in_right)   # in_left & ~in_right
    turn_r = gb.nor(gb.not_(in_right), in_left)   # in_right & ~in_left
    move_f = gb.nor(gb.not_(in_fwd), in_back)     # in_fwd & ~in_back
    move_b = gb.nor(gb.not_(in_back), in_fwd)     # in_back & ~in_fwd

    ang_plus2 = [ang[0]] + fast_add_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_minus2 = [ang[0]] + fast_sub_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_turned = fast_mux_n(gb, turn_l, ang_minus2, fast_mux_n(gb, turn_r, ang_plus2, ang))
    ang_step0 = fast_mux_n(gb, in_rst, gb.const_bits(SPAWN_ANG, 6), ang_turned)
    next_ang = fast_mux_n(gb, is_step0, ang_step0, ang)

    px_fwd, inc_xf, dec_xf = fast_add_u7_s3(gb, px, mdx_reg, sub=False)
    px_back, inc_xb, dec_xb = fast_add_u7_s3(gb, px, mdx_reg, sub=True)
    py_fwd, inc_yf, dec_yf = fast_add_u7_s3(gb, py, mdy_reg, sub=False)
    py_back, inc_yb, dec_yb = fast_add_u7_s3(gb, py, mdy_reg, sub=True)

    cand_px = fast_mux_n(gb, move_f, px_fwd, fast_mux_n(gb, move_b, px_back, px))
    cand_py = fast_mux_n(gb, move_f, py_fwd, fast_mux_n(gb, move_b, py_back, py))
    inc_x = fast_mux(gb, move_f, inc_xf, fast_mux(gb, move_b, inc_xb, gb.const0))
    dec_x = fast_mux(gb, move_f, dec_xf, fast_mux(gb, move_b, dec_xb, gb.const0))
    inc_y = fast_mux(gb, move_f, inc_yf, fast_mux(gb, move_b, inc_yb, gb.const0))
    dec_y = fast_mux(gb, move_f, dec_yf, fast_mux(gb, move_b, dec_yb, gb.const0))

    # Pre-bake wall-sliding + 45-degree corner-safe Y-block booleans for all 64 player tiles (level 0!)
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

    px_step0 = fast_mux_n(gb, in_rst, gb.const_bits(SPAWN_PX, 7), fast_mux_n(gb, blk_x, px, cand_px))
    py_step0 = fast_mux_n(gb, in_rst, gb.const_bits(SPAWN_PY, 7), fast_mux_n(gb, block_y_eff, py, cand_py))
    next_px = fast_mux_n(gb, is_step0, px_step0, px)
    next_py = fast_mux_n(gb, is_step0, py_step0, py)

    # Fire animation counter (2-bit saturating countdown: 3 -> 2 -> 1 -> 0)
    fire_nz = gb.or_(fire_anim[0], fire_anim[1])
    fire_dec = [
        gb.nor(gb.not_(fire_anim[1]), fire_anim[0]),
        gb.and_(fire_anim[1], fire_anim[0]),
    ]
    fire_non_rst = fast_mux_n(
        gb, in_fire, gb.const_bits(3, 2), fast_mux_n(gb, fire_nz, fire_dec, gb.const_bits(0, 2))
    )
    next_fire = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(0, 2), fire_non_rst), fire_anim
    )

    # =========================================================================
    # 2. Shared 32-Angle LUTs (`ang[5:1]`, sharing 90-deg symmetry via Shannon CSE!)
    # =========================================================================
    ang_sel = ang[1:]
    ang_idx = range(0, 64, 2)
    ang_lut_memo: dict[tuple[int, tuple[int, ...]], int] = {}

    mdx_lut = fast_lut(gb, ang_sel, [MOVE_DX[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    mdy_lut = fast_lut(gb, ang_sel, [MOVE_DY[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    next_mdx = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(move_dx(SPAWN_ANG) & 0x7, 3), mdx_reg), mdx_lut
    )
    next_mdy = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(move_dy(SPAWN_ANG) & 0x7, 3), mdy_reg), mdy_lut
    )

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

        # Probe map at CURRENT (rx_c[6:4], ry_c[6:4]) in parallel with advancing ray!
        hit_c, m_c = synth_map_lookup(gb, rx_c[4:7], ry_c[4:7])
        not_done_c = gb.nor(mat_c[0], mat_c[1])           # done iff mat != 0
        not_done_bar = gb.not_(not_done_c)
        first_hit_c = gb.nor(not_done_bar, gb.not_(hit_c))
        first_hit_bar = gb.not_(first_hit_c)
        shade_now_c = gb.xor(rx_c[4], ptx0_c)

        # Ray step from shared angle LUT using ultra-compact 58-gate pure-NOR adder
        rdx_c = fast_lut(gb, ang_sel, [rdx_tab[c][a] & 0xF for a in ang_idx], 4, memo=ang_lut_memo)
        rdy_c = fast_lut(gb, ang_sel, [rdy_tab[c][a] & 0xF for a in ang_idx], 4, memo=ang_lut_memo)
        rx_adv = lean_add_u7_s4(gb, rx_c, rdx_c)
        ry_adv = lean_add_u7_s4(gb, ry_c, rdy_c)

        # Monotone hit latches (dist starts 1111, mat starts 00, shade starts 0 -> saves 240+ gates!)
        dist_march = [gb.nor(gb.not_(dist_c[i]), gb.nor(first_hit_bar, step[i])) for i in range(4)]
        mat_march_bar = [gb.nor(mat_c[i], gb.nor(not_done_bar, gb.not_(m_c[i]))) for i in range(2)]
        mat_march = [gb.not_(mat_march_bar[i]) for i in range(2)]
        shade_march_bar = gb.nor(shade_c, gb.nor(first_hit_bar, gb.not_(shade_now_c)))
        shade_march = gb.not_(shade_march_bar)

        # Select between step == 0 (ray launch) and step == 1..15 (ray march)
        next_rx_all.extend(fast_mux_n(gb, is_step0, px_step0, rx_adv))
        next_ry_all.extend(fast_mux_n(gb, is_step0, py_step0, ry_adv))
        next_prev_tx0_all.append(fast_mux(gb, is_step0, px_step0[4], rx_c[4]))
        next_dist_all.extend([gb.or_(is_step0, dist_march[i]) for i in range(4)])
        next_mat_all.extend([gb.nor(is_step0, mat_march_bar[i]) for i in range(2)])
        next_shade_all.append(gb.nor(is_step0, shade_march_bar))

        # Double-buffered outputs latch at step == 15!
        next_out_dist_all.extend(fast_mux_n(gb, is_step15, dist_march, out_dist_c))
        next_out_mat_all.extend(fast_mux_n(gb, is_step15, mat_march, out_mat_c))
        next_out_shade_all.append(fast_mux(gb, is_step15, shade_march, out_shade_c))

    next_out_px = fast_mux_n(gb, is_step15, px, out_px)
    next_out_py = fast_mux_n(gb, is_step15, py, out_py)
    next_out_ang = fast_mux_n(gb, is_step15, ang, out_ang)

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

    # Registered outputs share state_coords (zero duplicate cells in H.264 frame!)
    output_signals = {
        "out_dist": next_out_dist_all,
        "out_mat": next_out_mat_all,
        "out_shade": next_out_shade_all,
        "out_px": next_out_px,
        "out_py": next_out_py,
        "out_ang": next_out_ang,
        "fire_anim": next_fire,
        "step": next_step,
    }

    init_output_values = {
        "out_dist": pack_col_field([15] * num_cols, 4),
        "out_mat": 0,
        "out_shade": 0,
        "out_px": SPAWN_PX,
        "out_py": SPAWN_PY,
        "out_ang": SPAWN_ANG,
        "fire_anim": 0,
        "step": 0,
    }

    return gb.build(
        next_state_map=next_state_map,
        output_signals=output_signals,
        init_output_values=init_output_values,
        prune=True,
    )


def compile_doom_to_h264(
    num_cols: int = DEFAULT_NUM_COLS,
    width: int = 480,
    height: int = 320,
    loop_frames: int | None = None,
) -> VerilogH264Program:
    """Compile the H264-DOOM parallel 3D raycaster into a 2-frame DPB H.264 bitstream program."""
    netlist = build_doom_netlist(num_cols=num_cols)
    return compile_verilog_to_h264(
        netlist,
        width=width,
        height=height,
        loop_frames=loop_frames,
    )
