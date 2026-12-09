"""8x8 3D dungeon map, fish-eye-free ray tables, reference simulator, and ASCII 3D renderer for H264-DOOM."""
from __future__ import annotations

import math
from typing import Any

MAP_SIZE = 8
NUM_ANGLES = 64
DEFAULT_NUM_COLS = 24

# Q3.4 fixed-point spawn: (1.5, 1.5) facing ang=4 (22.5 degrees) down the main dungeon corridor
SPAWN_PX = 24
SPAWN_PY = 24
SPAWN_ANG = 4

# Movement step magnitude (~0.19 tiles per frame, range [-3, +3] fits 3-bit signed)
# and ray march step (5/16 = 0.3125 tiles per step, range [-6, +6] fits 4-bit signed)
MOVE_SPEED = 3.0
RAY_STEP_SIZE = 5.0
FOV_DEG = 68.0

# 8x8 Dungeon Map:
#   0 = empty corridor
#   1 = crimson DOOM stone/brick wall (full outer perimeter + interior walls)
#   2 = cyan tech-steel pillars (3D landmarks with dual-shaded corners)
#   3 = glowing emerald exit portal wall (framed ahead from spawn!)
#
# Continuous outer ring loop: (1,1) -> (6,1) -> (6,5) -> (1,5) -> (1,1) is completely open!
DUNGEON_MAP: tuple[tuple[int, ...], ...] = (
    (1, 1, 1, 1, 1, 1, 1, 1),  # y = 0: north perimeter wall
    (1, 0, 0, 0, 0, 0, 0, 1),  # y = 1: spawn at (1.5, 1.5) facing 22.5 deg
    (1, 0, 0, 0, 0, 3, 0, 1),  # y = 2: glowing emerald exit portal (north section)
    (1, 0, 0, 2, 0, 3, 0, 1),  # y = 3: cyan tech-steel pillar at (3,3), emerald portal at (5,3)
    (1, 0, 1, 1, 0, 1, 0, 1),  # y = 4: stone alcove (2,4)-(3,4) & divider (5,4), center corridor at x=4
    (1, 0, 0, 0, 0, 0, 0, 1),  # y = 5: south corridor (completes continuous outer loop!)
    (1, 0, 0, 2, 0, 0, 0, 1),  # y = 6: south gallery with cyan pillar at (3, 6)
    (1, 1, 1, 1, 1, 1, 1, 1),  # y = 7: south perimeter wall
)


def _clamp_s(val: int, lo: int, hi: int) -> int:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _build_move_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    mdx: list[int] = []
    mdy: list[int] = []
    for ang in range(NUM_ANGLES):
        theta = (2.0 * math.pi * ang) / NUM_ANGLES
        mdx.append(_clamp_s(int(round(math.cos(theta) * MOVE_SPEED)), -3, 3))
        mdy.append(_clamp_s(int(round(math.sin(theta) * MOVE_SPEED)), -3, 3))
    return tuple(mdx), tuple(mdy)


MOVE_DX, MOVE_DY = _build_move_tables()


def move_dx(ang: int) -> int:
    """Signed 3-bit (-3..+3) X movement delta for 6-bit angle `ang` (0..63)."""
    return MOVE_DX[ang & 63]


def move_dy(ang: int) -> int:
    """Signed 3-bit (-3..+3) Y movement delta for 6-bit angle `ang` (0..63)."""
    return MOVE_DY[ang & 63]


def build_ray_tables(num_cols: int = DEFAULT_NUM_COLS) -> tuple[list[list[int]], list[list[int]]]:
    """Build fish-eye-free signed ray step tables `dx[col][ang]`, `dy[col][ang]` (range [-6, +6]).

    Uses camera-plane projection:
      forward = (cos(theta), sin(theta))
      plane   = (-sin(theta) * tan(FOV/2), cos(theta) * tan(FOV/2))
      dir(c)  = forward + cam_x(c) * plane
    Advancing along `dir(c)` by `RAY_STEP_SIZE` increments perpendicular depth Z
    by an exact constant 5/16 = 0.3125 tiles per step, eliminating fish-eye distortion.
    """
    half_fov_tan = math.tan(math.radians(FOV_DEG * 0.5))
    rdx: list[list[int]] = []
    rdy: list[list[int]] = []
    half = (num_cols - 1) * 0.5
    for col in range(num_cols):
        cam_x = ((col - half) / half) * half_fov_tan if half > 0.0 else 0.0
        col_dx: list[int] = []
        col_dy: list[int] = []
        for ang in range(NUM_ANGLES):
            theta = (2.0 * math.pi * ang) / NUM_ANGLES
            fx = math.cos(theta)
            fy = math.sin(theta)
            rx_f = fx - fy * cam_x
            ry_f = fy + fx * cam_x
            col_dx.append(_clamp_s(int(round(rx_f * RAY_STEP_SIZE)), -7, 7))
            col_dy.append(_clamp_s(int(round(ry_f * RAY_STEP_SIZE)), -7, 7))
        rdx.append(col_dx)
        rdy.append(col_dy)
    return rdx, rdy


RAY_DX_24, RAY_DY_24 = build_ray_tables(DEFAULT_NUM_COLS)


def ray_dx(ang: int, col: int, num_cols: int = DEFAULT_NUM_COLS) -> int:
    """Signed 4-bit (-7..+7) X step for ray column `col` at 6-bit angle `ang`."""
    if num_cols == DEFAULT_NUM_COLS:
        return RAY_DX_24[col][ang & 63]
    rdx, _ = build_ray_tables(num_cols)
    return rdx[col][ang & 63]


def ray_dy(ang: int, col: int, num_cols: int = DEFAULT_NUM_COLS) -> int:
    """Signed 4-bit (-7..+7) Y step for ray column `col` at 6-bit angle `ang`."""
    if num_cols == DEFAULT_NUM_COLS:
        return RAY_DY_24[col][ang & 63]
    _, rdy = build_ray_tables(num_cols)
    return rdy[col][ang & 63]


def map_cell(tx: int, ty: int) -> int:
    """Return 2-bit wall material (0..3) at 3-bit tile coordinates (tx, ty)."""
    return DUNGEON_MAP[ty & 7][tx & 7]


def is_wall(tx: int, ty: int) -> int:
    """Return 1 if tile (tx, ty) is solid, else 0."""
    return 1 if map_cell(tx, ty) != 0 else 0


def pack_col_field(values: list[int], bits_per_col: int) -> int:
    """Pack per-column values LSB-first into a single integer."""
    mask = (1 << bits_per_col) - 1
    out = 0
    for c, v in enumerate(values):
        out |= (int(v) & mask) << (c * bits_per_col)
    return out


def unpack_col_field(packed: int, num_cols: int, bits_per_col: int) -> list[int]:
    """Unpack a packed per-column integer into a list of `num_cols` ints."""
    mask = (1 << bits_per_col) - 1
    return [(packed >> (c * bits_per_col)) & mask for c in range(num_cols)]


def unpack_doom_frame(outputs: dict[str, int], num_cols: int = DEFAULT_NUM_COLS) -> dict[str, Any]:
    """Unpack packed H264-DOOM output registers into lists and scalars."""
    return {
        "step": outputs.get("step", 0),
        "px": outputs.get("out_px", outputs.get("px", 0)),
        "py": outputs.get("out_py", outputs.get("py", 0)),
        "ang": outputs.get("out_ang", outputs.get("ang", 0)),
        "fire_anim": outputs.get("fire_anim", 0),
        "dist": unpack_col_field(outputs["out_dist"], num_cols, 4),
        "mat": unpack_col_field(outputs["out_mat"], num_cols, 2),
        "shade": unpack_col_field(outputs["out_shade"], num_cols, 1),
    }


def make_initial_state(num_cols: int = DEFAULT_NUM_COLS) -> dict[str, int]:
    """Return the exact initial register state matching the hardware netlist reset/boot state."""
    return {
        "step": 0,
        "px": SPAWN_PX,
        "py": SPAWN_PY,
        "ang": SPAWN_ANG,
        "fire_anim": 0,
        "mdx": move_dx(SPAWN_ANG) & 0x7,
        "mdy": move_dy(SPAWN_ANG) & 0x7,
        "out_px": SPAWN_PX,
        "out_py": SPAWN_PY,
        "out_ang": SPAWN_ANG,
        "rx": pack_col_field([SPAWN_PX] * num_cols, 7),
        "ry": pack_col_field([SPAWN_PY] * num_cols, 7),
        "prev_tx0": pack_col_field([(SPAWN_PX >> 4) & 1] * num_cols, 1),
        "dist": pack_col_field([15] * num_cols, 4),
        "mat": 0,
        "shade": 0,
        "out_dist": pack_col_field([15] * num_cols, 4),
        "out_mat": 0,
        "out_shade": 0,
    }


def _sext_to_7(val: int, width: int) -> int:
    """Sign-extend a `width`-bit two's complement value to 7-bit unsigned mask (0..127)."""
    mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    v = val & mask
    if v & sign_bit:
        v |= (~mask) & 0x7F
    return v & 0x7F


def doom_step_ref(
    state: dict[str, int],
    inputs: dict[str, int] | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> dict[str, int]:
    """Exact bit-accurate 1-tick reference simulator matching the NOT/NOR hardware netlist 100%."""
    inp = inputs or {}
    in_fwd = 1 if inp.get("in_fwd", 0) else 0
    in_back = 1 if inp.get("in_back", 0) else 0
    in_left = 1 if inp.get("in_left", 0) else 0
    in_right = 1 if inp.get("in_right", 0) else 0
    in_fire = 1 if inp.get("in_fire", 0) else 0
    in_rst = 1 if inp.get("in_rst", 0) else 0

    step = state["step"] & 0xF
    px = state["px"] & 0x7F
    py = state["py"] & 0x7F
    ang = state["ang"] & 0x3F
    fire_anim = state["fire_anim"] & 0x3
    mdx_reg = state["mdx"] & 0x7
    mdy_reg = state["mdy"] & 0x7

    rx_list = unpack_col_field(state["rx"], num_cols, 7)
    ry_list = unpack_col_field(state["ry"], num_cols, 7)
    prev_tx0_list = unpack_col_field(state["prev_tx0"], num_cols, 1)
    dist_list = unpack_col_field(state["dist"], num_cols, 4)
    mat_list = unpack_col_field(state["mat"], num_cols, 2)
    shade_list = unpack_col_field(state["shade"], num_cols, 1)

    out_dist_list = unpack_col_field(state["out_dist"], num_cols, 4)
    out_mat_list = unpack_col_field(state["out_mat"], num_cols, 2)
    out_shade_list = unpack_col_field(state["out_shade"], num_cols, 1)
    out_px = state["out_px"] & 0x7F
    out_py = state["out_py"] & 0x7F
    out_ang = state["out_ang"] & 0x3F

    rdx_tab, rdy_tab = (RAY_DX_24, RAY_DY_24) if num_cols == DEFAULT_NUM_COLS else build_ray_tables(num_cols)
    next_step = (step + 1) & 0xF

    if step == 0:
        # Update player, check wall-sliding + corner-safe collision, and launch all num_cols rays
        if in_rst:
            px_next = SPAWN_PX
            py_next = SPAWN_PY
            ang_next = SPAWN_ANG
            fire_next = 0
        else:
            if in_left and not in_right:
                ang_next = (ang - 2) & 0x3F
            elif in_right and not in_left:
                ang_next = (ang + 2) & 0x3F
            else:
                ang_next = ang

            mdx7 = _sext_to_7(mdx_reg, 3)
            mdy7 = _sext_to_7(mdy_reg, 3)
            if in_fwd and not in_back:
                cand_px = (px + mdx7) & 0x7F
                cand_py = (py + mdy7) & 0x7F
            elif in_back and not in_fwd:
                cand_px = (px - mdx7) & 0x7F
                cand_py = (py - mdy7) & 0x7F
            else:
                cand_px = px
                cand_py = py

            blk_x = is_wall(cand_px >> 4, py >> 4)
            blk_y = is_wall(px >> 4, cand_py >> 4)
            blk_xy = is_wall(cand_px >> 4, cand_py >> 4)

            px_next = px if blk_x else cand_px
            py_next = py if (blk_y or ((not blk_x) and blk_xy)) else cand_py

            if in_fire:
                fire_next = 3
            elif fire_anim > 0:
                fire_next = fire_anim - 1
            else:
                fire_next = 0

        n_mdx = (move_dx(SPAWN_ANG) & 0x7) if in_rst else mdx_reg
        n_mdy = (move_dy(SPAWN_ANG) & 0x7) if in_rst else mdy_reg

        return {
            "step": next_step,
            "px": px_next,
            "py": py_next,
            "ang": ang_next,
            "fire_anim": fire_next,
            "mdx": n_mdx,
            "mdy": n_mdy,
            "out_px": out_px,
            "out_py": out_py,
            "out_ang": out_ang,
            "rx": pack_col_field([px_next] * num_cols, 7),
            "ry": pack_col_field([py_next] * num_cols, 7),
            "prev_tx0": pack_col_field([(px_next >> 4) & 1] * num_cols, 1),
            "dist": pack_col_field([15] * num_cols, 4),
            "mat": 0,
            "shade": 0,
            "out_dist": pack_col_field(out_dist_list, 4),
            "out_mat": pack_col_field(out_mat_list, 2),
            "out_shade": pack_col_field(out_shade_list, 1),
        }

    # step == 1..15: All num_cols rays march 1 step in parallel!
    # Hardware angle LUT indexes the 32 even angles `ang[5:1]` (matching spawn=4 and +/-2 turns 100%).
    ang_lut = ang & 0x3E

    n_rx: list[int] = []
    n_ry: list[int] = []
    n_prev_tx0: list[int] = []
    n_dist: list[int] = []
    n_mat: list[int] = []
    n_shade: list[int] = []

    for c in range(num_cols):
        rx = rx_list[c]
        ry = ry_list[c]
        tx = rx >> 4
        ty = ry >> 4
        m = map_cell(tx, ty)
        done = 1 if mat_list[c] != 0 else 0
        hit = 1 if m != 0 else 0
        first_hit = 1 if (not done and hit) else 0
        shade_now = (tx & 1) ^ prev_tx0_list[c]

        d_next = step if first_hit else dist_list[c]
        m_next = m if first_hit else mat_list[c]
        s_next = shade_now if first_hit else shade_list[c]

        dx7 = _sext_to_7(rdx_tab[c][ang_lut], 4)
        dy7 = _sext_to_7(rdy_tab[c][ang_lut], 4)

        n_rx.append((rx + dx7) & 0x7F)
        n_ry.append((ry + dy7) & 0x7F)
        n_prev_tx0.append(tx & 1)
        n_dist.append(d_next)
        n_mat.append(m_next)
        n_shade.append(s_next)

    n_mdx = move_dx(ang_lut) & 0x7
    n_mdy = move_dy(ang_lut) & 0x7

    if step == 15:
        n_out_dist = list(n_dist)
        n_out_mat = list(n_mat)
        n_out_shade = list(n_shade)
        n_out_px = px
        n_out_py = py
        n_out_ang = ang
    else:
        n_out_dist = out_dist_list
        n_out_mat = out_mat_list
        n_out_shade = out_shade_list
        n_out_px = out_px
        n_out_py = out_py
        n_out_ang = out_ang

    return {
        "step": next_step,
        "px": px,
        "py": py,
        "ang": ang,
        "fire_anim": fire_anim,
        "mdx": n_mdx,
        "mdy": n_mdy,
        "out_px": n_out_px,
        "out_py": n_out_py,
        "out_ang": n_out_ang,
        "rx": pack_col_field(n_rx, 7),
        "ry": pack_col_field(n_ry, 7),
        "prev_tx0": pack_col_field(n_prev_tx0, 1),
        "dist": pack_col_field(n_dist, 4),
        "mat": pack_col_field(n_mat, 2),
        "shade": pack_col_field(n_shade, 1),
        "out_dist": pack_col_field(n_out_dist, 4),
        "out_mat": pack_col_field(n_out_mat, 2),
        "out_shade": pack_col_field(n_out_shade, 1),
    }


def render_ascii_3d(
    out_dist: list[int],
    out_mat: list[int],
    out_shade: list[int],
    height: int = 14,
    fire_anim: int = 0,
) -> str:
    """Render a crisp 2-chars-per-column ASCII 3D perspective viewport from raycaster outputs.

    Glyph key:
      mat=1 (crimson brick):   '##' (bright N/S) / '::' (shaded E/W)
      mat=2 (cyan pillar):     '@@' (bright N/S) / '%%' (shaded E/W)
      mat=3 (emerald portal):  '$$' (bright N/S) / '++' (shaded E/W)
      mat=0 (distant fog):     '  '
    """
    n_cols = len(out_dist)
    wall_glyph = {
        (1, 0): "##",
        (1, 1): "::",
        (2, 0): "@@",
        (2, 1): "%%",
        (3, 0): "$$",
        (3, 1): "++",
    }
    border = "+" + "--" * n_cols + "+"
    rows: list[str] = [border]
    half_h = height / 2.0

    for r in range(height):
        line = ["|"]
        for c in range(n_cols):
            d = out_dist[c]
            m = out_mat[c]
            s = out_shade[c]
            if m == 0:
                wall_h = 0
            else:
                eff_d = max(1, d - 1)
                wall_h = min(height, max(2, int(round((height * 2.4) / eff_d))))
            top = int(round(half_h - wall_h / 2.0))
            bot = top + wall_h
            if top <= r < bot:
                line.append(wall_glyph.get((m, s), "##"))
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


def render_minimap_ascii(px: int, py: int, ang: int) -> str:
    """Render an 8x8 ASCII minimap with player tile and facing arrow."""
    arrows = ">v<^"
    arrow = arrows[((ang + 8) // 16) & 3]
    ptx, pty = px >> 4, py >> 4
    ch_map = {0: ".", 1: "#", 2: "P", 3: "E"}
    lines: list[str] = []
    for ty in range(MAP_SIZE):
        row = []
        for tx in range(MAP_SIZE):
            if tx == ptx and ty == pty:
                row.append(arrow)
            else:
                row.append(ch_map[DUNGEON_MAP[ty][tx]])
        lines.append(" ".join(row))
    return "\n".join(lines)
