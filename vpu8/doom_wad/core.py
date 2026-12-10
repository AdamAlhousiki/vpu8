"""100% H.264-silicon real DOOM1.WAD E1M1: Hangar 24-column textured raycaster & game engine."""
from __future__ import annotations

import math
from typing import Any

from vpu8.doom.core import (
    fast_add_n,
    fast_add_n_carry,
    fast_lut,
    fast_mux,
    fast_mux_dual,
    fast_mux_dual_n,
    fast_mux_n,
    fast_sub_n,
)
from vpu8.doom.map import (
    FOV_DEG,
    MOVE_DX,
    MOVE_DY,
    MOVE_SPEED,
    NUM_ANGLES,
    move_dx,
    move_dy,
    pack_col_field,
    unpack_col_field,
)
from vpu8.verilog.compiler import VerilogH264Program, compile_verilog_to_h264
from vpu8.verilog.netlist import CircuitNetlist, GateBuilder

from .wad import (
    TEX_BIGDOOR2,
    TEX_BIGDOOR4,
    TEX_EMPTY,
    DoomWad,
    E1M1World,
    extract_e1m1_from_wad,
)

DEFAULT_NUM_COLS = 24
RAY_STEPS = 16
RAY_STEP_SIZE = 8.0  # 8/16 = 0.5 tiles/step -> 7.0-tile horizon across 16x16 E1M1 Hangar!
INIT_HP = 100
INIT_AMMO = 50
MEDKIT_HEAL = 25

INPUT_NAMES: tuple[str, ...] = (
    "in_fwd",
    "in_back",
    "in_left",
    "in_right",
    "in_fire",
    "in_use",
    "in_rst",
)

# Staggered enemy attack schedule (tick_cnt % 8) and damage (Zombieman=4, Zombieman=4, Imp=8)
E1M1_ENEMY_ATK_TICKS: tuple[int, int, int] = (2, 5, 7)
E1M1_ENEMY_DAMAGE: tuple[int, int, int] = (4, 4, 8)

# Optimal Shannon LUT variable order for 16x16 E1M1 map: [gy0, gy1, gy2, gx0, gx1, gx2, gy3, gx3]
_MAP_LUT_PERM: tuple[int, ...] = (4, 5, 6, 0, 1, 2, 7, 3)

_NBR9_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)
)

_DEFAULT_WORLD_CACHE: E1M1World | None = None


def get_default_e1m1_world(wad_path: str | None = None) -> E1M1World:
    """Load and cache the authentic E1M1World extracted from real DOOM1.WAD."""
    global _DEFAULT_WORLD_CACHE
    if wad_path is not None:
        return extract_e1m1_from_wad(DoomWad.from_file(wad_path))
    if _DEFAULT_WORLD_CACHE is None:
        _DEFAULT_WORLD_CACHE = extract_e1m1_from_wad(DoomWad.from_file())
    return _DEFAULT_WORLD_CACHE


# ---------------------------------------------------------------------------
# Fish-eye-free 5-bit signed ray tables & power-of-2 hitscan direction tables
# ---------------------------------------------------------------------------

def _clamp_s(val: int, lo: int, hi: int) -> int:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def build_e1m1_ray_tables(num_cols: int = DEFAULT_NUM_COLS) -> tuple[list[list[int]], list[list[int]]]:
    """Build 5-bit signed (-15..+15) fish-eye-free camera-plane ray step tables for 16x16 E1M1."""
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
            col_dx.append(_clamp_s(int(round(rx_f * RAY_STEP_SIZE)), -15, 15))
            col_dy.append(_clamp_s(int(round(ry_f * RAY_STEP_SIZE)), -15, 15))
        rdx.append(col_dx)
        rdy.append(col_dy)
    return rdx, rdy


E1M1_RAY_DX_24, E1M1_RAY_DY_24 = build_e1m1_ray_tables(DEFAULT_NUM_COLS)


def _build_hitscan_dir_table() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build power-of-2 forward direction vectors (fx, fy) in {-2, -1, 0, +1, +2} for 64 angles."""
    fx_t: list[int] = []
    fy_t: list[int] = []
    for ang in range(NUM_ANGLES):
        theta = (2.0 * math.pi * ang) / NUM_ANGLES
        fx_t.append(_clamp_s(int(round(math.cos(theta) * 2.0)), -2, 2))
        fy_t.append(_clamp_s(int(round(math.sin(theta) * 2.0)), -2, 2))
    return tuple(fx_t), tuple(fy_t)


HIT_FX, HIT_FY = _build_hitscan_dir_table()


def _encode_hit_fctrl(ang: int) -> int:
    """Encode 6-bit hitscan direction control word (fx_neg, fx_1, fx_2, fy_neg, fy_1, fy_2)."""
    a = ang & 0x3E
    fx = HIT_FX[a]
    fy = HIT_FY[a]
    return (
        ((1 if fx < 0 else 0) << 0)
        | ((1 if abs(fx) == 1 else 0) << 1)
        | ((1 if abs(fx) == 2 else 0) << 2)
        | ((1 if fy < 0 else 0) << 3)
        | ((1 if abs(fy) == 1 else 0) << 4)
        | ((1 if abs(fy) == 2 else 0) << 5)
    )


def map_tex_e1m1(world: E1M1World, tx: int, ty: int, door0_open: int, door1_open: int) -> int:
    """Return live 3-bit wall texture ID (0..7) at tile (tx, ty), masking opened doors."""
    t = world.grid[ty & 15][tx & 15]
    if t == TEX_BIGDOOR2 and door0_open:
        return TEX_EMPTY
    if t == TEX_BIGDOOR4 and door1_open:
        return TEX_EMPTY
    return t


def is_solid_e1m1(world: E1M1World, tx: int, ty: int, door0_open: int, door1_open: int) -> int:
    """Return 1 if tile (tx, ty) is currently solid, else 0."""
    return 1 if map_tex_e1m1(world, tx, ty, door0_open, door1_open) != 0 else 0


def _nbr9_static_word(world: E1M1World, tx: int, ty: int) -> int:
    """9-bit static solid neighborhood mask around tile (tx, ty) with doors treated as open (0)."""
    word = 0
    for bit_i, (dx, dy) in enumerate(_NBR9_OFFSETS):
        t = world.grid[(ty + dy) & 15][(tx + dx) & 15]
        if t != TEX_EMPTY and t != TEX_BIGDOOR2 and t != TEX_BIGDOOR4:
            word |= 1 << bit_i
    return word


# ---------------------------------------------------------------------------
# Reference Simulator (100% bit-exact mirror of the NOT/NOR H.264 silicon)
# ---------------------------------------------------------------------------

def _sext_to_8(val: int, width: int) -> int:
    mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    v = val & mask
    if v & sign_bit:
        v |= (~mask) & 0xFF
    return v & 0xFF


def _scale_s7_by_fctrl(v7: int, neg: int, is1: int, is2: int) -> int:
    """Multiply 7-bit 2's-complement v7 by {-2, -1, 0, +1, +2} using 1's-complement neg (exact HW match)."""
    v7 &= 0x7F
    s7 = (~v7 & 0x7F) if neg else v7
    s9 = s7 | (0x180 if (s7 & 0x40) else 0)
    if is1:
        return s9 & 0x1FF
    if is2:
        return (s9 << 1) & 0x1FF
    return 0


def _hitscan_proj_ref(dx4_7: int, dy4_7: int, fctrl: int) -> tuple[int, int]:
    """Stage A: compute 9-bit signed `(fwd, perp)` from `(dx4, dy4, fctrl)`."""
    fx_neg = (fctrl >> 0) & 1
    fx_1 = (fctrl >> 1) & 1
    fx_2 = (fctrl >> 2) & 1
    fy_neg = (fctrl >> 3) & 1
    fy_1 = (fctrl >> 4) & 1
    fy_2 = (fctrl >> 5) & 1

    tx_f = _scale_s7_by_fctrl(dx4_7, fx_neg, fx_1, fx_2)
    ty_f = _scale_s7_by_fctrl(dy4_7, fy_neg, fy_1, fy_2)
    fwd = (tx_f + ty_f) & 0x1FF

    tx_p = _scale_s7_by_fctrl(dx4_7, 1 - fy_neg, fy_1, fy_2)
    ty_p = _scale_s7_by_fctrl(dy4_7, fx_neg, fx_1, fx_2)
    perp = (tx_p + ty_p) & 0x1FF
    return fwd, perp


def _hitscan_eval_ref(fwd: int, perp: int) -> tuple[int, int]:
    """Stage B: compute `(aim_ok: 1b, approx_dist: 4b)` from 9-bit signed `(fwd, perp)`."""
    fwd &= 0x1FF
    perp &= 0x1FF
    fwd_neg = (fwd >> 8) & 1
    fwd_u8 = fwd & 0xFF
    fwd_pos = 1 if (not fwd_neg and fwd_u8 != 0) else 0
    fwd_in_horizon = 1 if (fwd_u8 < 64) else 0
    approx_dist = (fwd_u8 >> 2) & 0xF

    perp_neg = (perp >> 8) & 1
    abs_perp = ((~perp) & 0xFF) if perp_neg else (perp & 0xFF)

    close_cone = 1 if abs_perp < 8 else 0
    far_cone = 1 if (abs_perp < 16 and (abs_perp & 0xF) <= approx_dist) else 0
    in_cone = 1 if (close_cone or far_cone) else 0

    aim_ok = 1 if (fwd_pos and fwd_in_horizon and in_cone) else 0
    return aim_ok, approx_dist


def make_e1m1_initial_state(
    world: E1M1World | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> dict[str, int]:
    """Return the exact initial register state matching the E1M1 H.264 netlist boot state."""
    w = world or get_default_e1m1_world()
    px0, py0, ang0 = w.spawn_px & 0xFF, w.spawn_py & 0xFF, w.spawn_ang & 0x3F
    fctrl0 = _encode_hit_fctrl(ang0)

    e2_dx4_0 = ((w.enemies[2][2] >> 2) - (px0 >> 2)) & 0x7F
    e2_dy4_0 = ((w.enemies[2][3] >> 2) - (py0 >> 2)) & 0x7F
    sh_fwd0, sh_perp0 = _hitscan_proj_ref(e2_dx4_0, e2_dy4_0, fctrl0)

    st: dict[str, int] = {
        "step": 0,
        "px": px0,
        "py": py0,
        "ang": ang0,
        "mdx": move_dx(ang0) & 0x7,
        "mdy": move_dy(ang0) & 0x7,
        "hit_fctrl": fctrl0,
        "sh_fwd": sh_fwd0,
        "sh_perp": sh_perp0,
        "p_nbr9": _nbr9_static_word(w, px0 >> 4, py0 >> 4),
        "out_px": px0,
        "out_py": py0,
        "out_ang": ang0,
        "player_hp": INIT_HP,
        "player_ammo": INIT_AMMO,
        "fire_anim": 0,
        "hurt_flash": 0,
        "door0_open": 0,
        "door1_open": 0,
        "medkit_taken": 0,
        "level_win": 0,
        "kills": 0,
        "tick_cnt": 0,
        "rx": pack_col_field([px0] * num_cols, 8),
        "ry": pack_col_field([py0] * num_cols, 8),
        "prev_tx0": pack_col_field([(px0 >> 4) & 1] * num_cols, 1),
        "dist": pack_col_field([15] * num_cols, 4),
        "tex": 0,
        "u": 0,
        "shade": 0,
        "out_dist": pack_col_field([15] * num_cols, 4),
        "out_tex": 0,
        "out_u": 0,
        "out_shade": 0,
    }
    for i, (_name, _kind, ex, ey, hp, _gate) in enumerate(w.enemies):
        dx4 = ((ex >> 2) - (px0 >> 2)) & 0x7F
        dy4 = ((ey >> 2) - (py0 >> 2)) & 0x7F
        fwd_i, perp_i = _hitscan_proj_ref(dx4, dy4, fctrl0)
        aim_ok, approx_dist = _hitscan_eval_ref(fwd_i, perp_i)
        st[f"e{i}_x"] = ex & 0xFF
        st[f"e{i}_y"] = ey & 0xFF
        st[f"e{i}_hp"] = hp & 0x3
        st[f"e{i}_hurt"] = 0
        st[f"e{i}_fire"] = 0
        st[f"e{i}_dx4"] = dx4
        st[f"e{i}_dy4"] = dy4
        st[f"e{i}_aim_ok"] = aim_ok
        st[f"e{i}_approx_dist"] = approx_dist
        st[f"e{i}_nbr9"] = _nbr9_static_word(w, ex >> 4, ey >> 4)
    return st


def unpack_e1m1_frame(outputs: dict[str, int], num_cols: int = DEFAULT_NUM_COLS) -> dict[str, Any]:
    """Unpack packed H264-E1M1 output registers into structured lists, scalars, and enemy dicts."""
    enemies = [
        {
            "x": outputs[f"e{i}_x"],
            "y": outputs[f"e{i}_y"],
            "hp": outputs[f"e{i}_hp"],
            "hurt": outputs[f"e{i}_hurt"],
            "fire": outputs[f"e{i}_fire"],
        }
        for i in range(3)
    ]
    return {
        "step": outputs.get("step", 0),
        "px": outputs.get("out_px", outputs.get("px", 0)),
        "py": outputs.get("out_py", outputs.get("py", 0)),
        "ang": outputs.get("out_ang", outputs.get("ang", 0)),
        "player_hp": outputs["player_hp"],
        "player_ammo": outputs["player_ammo"],
        "fire_anim": outputs["fire_anim"],
        "hurt_flash": outputs["hurt_flash"],
        "door0_open": outputs["door0_open"],
        "door1_open": outputs["door1_open"],
        "medkit_taken": outputs["medkit_taken"],
        "level_win": outputs["level_win"],
        "kills": outputs["kills"],
        "tick_cnt": outputs["tick_cnt"],
        "dist": unpack_col_field(outputs["out_dist"], num_cols, 4),
        "tex": unpack_col_field(outputs["out_tex"], num_cols, 3),
        "u": unpack_col_field(outputs["out_u"], num_cols, 4),
        "shade": unpack_col_field(outputs["out_shade"], num_cols, 1),
        "enemies": enemies,
    }


def _eval_live_nbr9_ref(
    world: E1M1World,
    nbr9: int,
    tx: int,
    ty: int,
    inc_x: int,
    dec_x: int,
    inc_y: int,
    dec_y: int,
    door0_open: int,
    door1_open: int,
) -> tuple[int, int]:
    """Exact mirror of hardware live-door 3x3 wall-sliding collision from cached `nbr9`."""
    d0x, d0y = world.door0_tile
    d1x, d1y = world.door1_tile
    w00 = (nbr9 >> 0) & 1
    wxp = ((nbr9 >> 1) & 1) | (1 if (not door0_open and tx == ((d0x - 1) & 15) and ty == d0y) else 0)
    wxm = ((nbr9 >> 2) & 1) | (1 if (not door0_open and tx == ((d0x + 1) & 15) and ty == d0y) else 0)
    wyp = ((nbr9 >> 3) & 1) | (1 if (not door1_open and tx == d1x and ty == ((d1y - 1) & 15)) else 0)
    wym = ((nbr9 >> 4) & 1) | (1 if (not door1_open and tx == d1x and ty == ((d1y + 1) & 15)) else 0)
    wpp = (nbr9 >> 5) & 1
    wpm = (nbr9 >> 6) & 1
    wmp = (nbr9 >> 7) & 1
    wmm = (nbr9 >> 8) & 1

    byp_xp = 1 if (wyp or ((not wxp) and wpp)) else 0
    byp_xm = 1 if (wyp or ((not wxm) and wmp)) else 0
    bym_xp = 1 if (wym or ((not wxp) and wpm)) else 0
    bym_xm = 1 if (wym or ((not wxm) and wmm)) else 0

    blk_x = wxp if inc_x else (wxm if dec_x else w00)
    by_yp = byp_xp if inc_x else (byp_xm if dec_x else wyp)
    by_ym = bym_xp if inc_x else (bym_xm if dec_x else wym)
    blk_y = by_yp if inc_y else (by_ym if dec_y else w00)
    return blk_x, blk_y


def e1m1_step_ref(
    state: dict[str, int],
    inputs: dict[str, int] | None = None,
    world: E1M1World | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> dict[str, int]:
    """Exact bit-accurate 1-tick reference simulator matching the E1M1 H.264 NOT/NOR netlist 100%."""
    w = world or get_default_e1m1_world()
    inp = inputs or {}
    in_fwd = 1 if inp.get("in_fwd", 0) else 0
    in_back = 1 if inp.get("in_back", 0) else 0
    in_left = 1 if inp.get("in_left", 0) else 0
    in_right = 1 if inp.get("in_right", 0) else 0
    in_fire = 1 if inp.get("in_fire", 0) else 0
    in_use = 1 if inp.get("in_use", 0) else 0
    in_rst = 1 if inp.get("in_rst", 0) else 0

    step = state["step"] & 0xF
    px = state["px"] & 0xFF
    py = state["py"] & 0xFF
    ang = state["ang"] & 0x3F
    mdx_reg = state["mdx"] & 0x7
    mdy_reg = state["mdy"] & 0x7
    hit_fctrl = state["hit_fctrl"] & 0x3F
    sh_fwd = state["sh_fwd"] & 0x1FF
    sh_perp = state["sh_perp"] & 0x1FF
    p_nbr9 = state["p_nbr9"] & 0x1FF
    out_px = state["out_px"] & 0xFF
    out_py = state["out_py"] & 0xFF
    out_ang = state["out_ang"] & 0x3F
    player_hp = state["player_hp"] & 0x7F
    player_ammo = state["player_ammo"] & 0x3F
    fire_anim = state["fire_anim"] & 0x3
    hurt_flash = state["hurt_flash"] & 0x3
    door0_open = state["door0_open"] & 1
    door1_open = state["door1_open"] & 1
    medkit_taken = state["medkit_taken"] & 1
    level_win = state["level_win"] & 1
    kills = state["kills"] & 0x3
    tick_cnt = state["tick_cnt"] & 0xF

    rx_list = unpack_col_field(state["rx"], num_cols, 8)
    ry_list = unpack_col_field(state["ry"], num_cols, 8)
    prev_tx0_list = unpack_col_field(state["prev_tx0"], num_cols, 1)
    dist_list = unpack_col_field(state["dist"], num_cols, 4)
    tex_list = unpack_col_field(state["tex"], num_cols, 3)
    u_list = unpack_col_field(state["u"], num_cols, 4)
    shade_list = unpack_col_field(state["shade"], num_cols, 1)

    out_dist_list = unpack_col_field(state["out_dist"], num_cols, 4)
    out_tex_list = unpack_col_field(state["out_tex"], num_cols, 3)
    out_u_list = unpack_col_field(state["out_u"], num_cols, 4)
    out_shade_list = unpack_col_field(state["out_shade"], num_cols, 1)

    rdx_tab, rdy_tab = (
        (E1M1_RAY_DX_24, E1M1_RAY_DY_24)
        if num_cols == DEFAULT_NUM_COLS
        else build_e1m1_ray_tables(num_cols)
    )
    next_step = (step + 1) & 0xF

    if step == 0:
        if in_rst:
            init_st = make_e1m1_initial_state(w, num_cols)
            init_st["step"] = next_step
            init_st["out_px"] = out_px
            init_st["out_py"] = out_py
            init_st["out_ang"] = out_ang
            init_st["out_dist"] = pack_col_field(out_dist_list, 4)
            init_st["out_tex"] = pack_col_field(out_tex_list, 3)
            init_st["out_u"] = pack_col_field(out_u_list, 4)
            init_st["out_shade"] = pack_col_field(out_shade_list, 1)
            return init_st

        game_active = 1 if (player_hp != 0 and level_win == 0) else 0

        if not game_active:
            px_next, py_next, ang_next = px, py, ang
            hp_next, ammo_next = player_hp, player_ammo
            fire_next, hurt_next = fire_anim, hurt_flash
            d0_next, d1_next = door0_open, door1_open
            med_next, win_next = medkit_taken, level_win
            kills_next, tick_next = kills, tick_cnt
            enemies_next = [
                (
                    state[f"e{i}_x"] & 0xFF,
                    state[f"e{i}_y"] & 0xFF,
                    state[f"e{i}_hp"] & 0x3,
                    state[f"e{i}_hurt"] & 0x3,
                    state[f"e{i}_fire"] & 0x3,
                )
                for i in range(3)
            ]
        else:
            # 1. Angle update
            if in_left and not in_right:
                ang_next = (ang - 2) & 0x3F
            elif in_right and not in_left:
                ang_next = (ang + 2) & 0x3F
            else:
                ang_next = ang

            # 2. Player movement with live-door wall-sliding & corner-safe collision
            mdx8 = _sext_to_8(mdx_reg, 3)
            mdy8 = _sext_to_8(mdy_reg, 3)
            if in_fwd and not in_back:
                cand_px = (px + mdx8) & 0xFF
                cand_py = (py + mdy8) & 0xFF
            elif in_back and not in_fwd:
                cand_px = (px - mdx8) & 0xFF
                cand_py = (py - mdy8) & 0xFF
            else:
                cand_px, cand_py = px, py

            tx_diff = ((cand_px >> 4) - (px >> 4)) & 0xF
            ty_diff = ((cand_py >> 4) - (py >> 4)) & 0xF
            p_inc_x = 1 if tx_diff == 1 else 0
            p_dec_x = 1 if tx_diff == 15 else 0
            p_inc_y = 1 if ty_diff == 1 else 0
            p_dec_y = 1 if ty_diff == 15 else 0
            blk_x, blk_y = _eval_live_nbr9_ref(
                w, p_nbr9, px >> 4, py >> 4, p_inc_x, p_dec_x, p_inc_y, p_dec_y, door0_open, door1_open
            )
            px_next = px if blk_x else cand_px
            py_next = py if blk_y else cand_py

            # 3. Interactive [E] (doors & exit)
            d0x, d0y = w.door0_tile[0] * 16 + 8, w.door0_tile[1] * 16 + 8
            d1x, d1y = w.door1_tile[0] * 16 + 8, w.door1_tile[1] * 16 + 8
            exx, exy = w.exit_tile[0] * 16 + 8, w.exit_tile[1] * 16 + 8
            near_d0 = 1 if (abs(px - d0x) < 36 and abs(py - d0y) < 36) else 0
            near_d1 = 1 if (abs(px - d1x) < 36 and abs(py - d1y) < 36) else 0
            near_exit = 1 if (abs(px - exx) < 36 and abs(py - exy) < 36) else 0
            d0_next = 1 if (door0_open or (in_use and near_d0)) else 0
            d1_next = 1 if (door1_open or (in_use and near_d1)) else 0
            win_next = 1 if (level_win or (in_use and near_exit)) else 0

            # 4. Medkit pickup at (11, 8)
            on_med = 1 if ((px >> 4) == w.medkit_tile[0] and (py >> 4) == w.medkit_tile[1]) else 0
            pickup_med = 1 if ((not medkit_taken) and player_hp < INIT_HP and on_med) else 0
            med_next = 1 if (medkit_taken or pickup_med) else 0
            hp_after_med = min(INIT_HP, player_hp + MEDKIT_HEAL) if pickup_med else player_hp

            # 5. Pistol fire & hitscan combat
            do_fire = 1 if (in_fire and fire_anim == 0 and player_ammo > 0) else 0
            ammo_next = (player_ammo - 1) & 0x3F if do_fire else player_ammo
            fire_next = 3 if do_fire else (fire_anim - 1 if fire_anim > 0 else 0)

            center_dist = out_dist_list[num_cols // 2]
            kills_add = 0
            dmg_total = 0
            any_atk = 0
            enemies_next = []
            for i, (_nm, _kind, _sx, _sy, _shp, gate) in enumerate(w.enemies):
                ex = state[f"e{i}_x"] & 0xFF
                ey = state[f"e{i}_y"] & 0xFF
                ehp = state[f"e{i}_hp"] & 0x3
                ehurt = state[f"e{i}_hurt"] & 0x3
                efire = state[f"e{i}_fire"] & 0x3
                edx4 = state[f"e{i}_dx4"] & 0x7F
                edy4 = state[f"e{i}_dy4"] & 0x7F
                aim_ok = state[f"e{i}_aim_ok"] & 1
                approx_dist = state[f"e{i}_approx_dist"] & 0xF
                enbr9 = state[f"e{i}_nbr9"] & 0x1FF

                alive = 1 if ehp != 0 else 0
                gate_ok = 1 if (gate == 0 or (gate == 1 and door0_open) or (gate == 2 and door1_open)) else 0
                active = 1 if (alive and gate_ok) else 0

                hit_i = 1 if (do_fire and alive and aim_ok and approx_dist <= center_dist) else 0
                ehp_next = (ehp - 1) & 0x3 if hit_i else ehp
                if hit_i and ehp == 1:
                    kills_add += 1
                ehurt_next = 3 if hit_i else (ehurt - 1 if ehurt > 0 else 0)

                dx4_neg = (edx4 >> 6) & 1
                dy4_neg = (edy4 >> 6) & 1
                abs_dx4 = ((~edx4) & 0x3F) if dx4_neg else (edx4 & 0x3F)
                abs_dy4 = ((~edy4) & 0x3F) if dy4_neg else (edy4 & 0x3F)
                far_enough = 1 if (abs_dx4 >= 5 or abs_dy4 >= 5) else 0
                should_move = 1 if (active and ((tick_cnt & 1) == 0) and far_enough) else 0

                e_inc_x = 1 if (should_move and dx4_neg) else 0
                e_dec_x = 1 if (should_move and (not dx4_neg) and edx4 != 0) else 0
                e_inc_y = 1 if (should_move and dy4_neg) else 0
                e_dec_y = 1 if (should_move and (not dy4_neg) and edy4 != 0) else 0

                cand_ex = (ex + 2) & 0xFF if e_inc_x else ((ex - 2) & 0xFF if e_dec_x else ex)
                cand_ey = (ey + 2) & 0xFF if e_inc_y else ((ey - 2) & 0xFF if e_dec_y else ey)

                c_xp = 1 if (e_inc_x and ((ex >> 1) & 7) == 7) else 0
                c_xm = 1 if (e_dec_x and ((ex >> 1) & 7) == 0) else 0
                c_yp = 1 if (e_inc_y and ((ey >> 1) & 7) == 7) else 0
                c_ym = 1 if (e_dec_y and ((ey >> 1) & 7) == 0) else 0
                e_blk_x, e_blk_y = _eval_live_nbr9_ref(
                    w, enbr9, ex >> 4, ey >> 4, c_xp, c_xm, c_yp, c_ym, door0_open, door1_open
                )
                ex_next = ex if e_blk_x else cand_ex
                ey_next = ey if e_blk_y else cand_ey

                in_rng_x = 1 if (((edx4 >> 6) & 1) == ((edx4 >> 5) & 1) == ((edx4 >> 4) & 1)) else 0
                in_rng_y = 1 if (((edy4 >> 6) & 1) == ((edy4 >> 5) & 1) == ((edy4 >> 4) & 1)) else 0
                atk_i = 1 if (active and ((tick_cnt & 7) == E1M1_ENEMY_ATK_TICKS[i]) and in_rng_x and in_rng_y) else 0
                if atk_i:
                    dmg_total += E1M1_ENEMY_DAMAGE[i]
                    any_atk = 1
                efire_next = 3 if atk_i else (efire - 1 if efire > 0 else 0)

                enemies_next.append((ex_next, ey_next, ehp_next, ehurt_next, efire_next))

            hp_next = max(0, hp_after_med - dmg_total)
            hurt_next = 3 if any_atk else (hurt_flash - 1 if hurt_flash > 0 else 0)
            kills_next = (kills + kills_add) & 0x3
            tick_next = (tick_cnt + 1) & 0xF

        out_st: dict[str, int] = {
            "step": next_step,
            "px": px_next,
            "py": py_next,
            "ang": ang_next,
            "mdx": mdx_reg,
            "mdy": mdy_reg,
            "hit_fctrl": hit_fctrl,
            "sh_fwd": sh_fwd,
            "sh_perp": sh_perp,
            "p_nbr9": p_nbr9,
            "out_px": out_px,
            "out_py": out_py,
            "out_ang": out_ang,
            "player_hp": hp_next,
            "player_ammo": ammo_next,
            "fire_anim": fire_next,
            "hurt_flash": hurt_next,
            "door0_open": d0_next,
            "door1_open": d1_next,
            "medkit_taken": med_next,
            "level_win": win_next,
            "kills": kills_next,
            "tick_cnt": tick_next,
            "rx": pack_col_field([px_next] * num_cols, 8),
            "ry": pack_col_field([py_next] * num_cols, 8),
            "prev_tx0": pack_col_field([(px_next >> 4) & 1] * num_cols, 1),
            "dist": pack_col_field([15] * num_cols, 4),
            "tex": 0,
            "u": 0,
            "shade": 0,
            "out_dist": pack_col_field(out_dist_list, 4),
            "out_tex": pack_col_field(out_tex_list, 3),
            "out_u": pack_col_field(out_u_list, 4),
            "out_shade": pack_col_field(out_shade_list, 1),
        }
        for i, (ex_n, ey_n, ehp_n, ehurt_n, efire_n) in enumerate(enemies_next):
            out_st[f"e{i}_x"] = ex_n
            out_st[f"e{i}_y"] = ey_n
            out_st[f"e{i}_hp"] = ehp_n
            out_st[f"e{i}_hurt"] = ehurt_n
            out_st[f"e{i}_fire"] = efire_n
            out_st[f"e{i}_dx4"] = state[f"e{i}_dx4"] & 0x7F
            out_st[f"e{i}_dy4"] = state[f"e{i}_dy4"] & 0x7F
            out_st[f"e{i}_aim_ok"] = state[f"e{i}_aim_ok"] & 1
            out_st[f"e{i}_approx_dist"] = state[f"e{i}_approx_dist"] & 0xF
            out_st[f"e{i}_nbr9"] = state[f"e{i}_nbr9"] & 0x1FF
        return out_st

    # step == 1..15: Parallel 24-column ray march + pipelined single nbr9 & 2-stage hitscan unit
    ang_lut = ang & 0x3E
    n_rx: list[int] = []
    n_ry: list[int] = []
    n_prev_tx0: list[int] = []
    n_dist: list[int] = []
    n_tex: list[int] = []
    n_u: list[int] = []
    n_shade: list[int] = []

    for c in range(num_cols):
        rx = rx_list[c]
        ry = ry_list[c]
        tx = rx >> 4
        ty = ry >> 4
        m = map_tex_e1m1(w, tx, ty, door0_open, door1_open)
        done = 1 if tex_list[c] != 0 else 0
        hit = 1 if m != 0 else 0
        first_hit = 1 if (not done and hit) else 0
        shade_now = (tx & 1) ^ prev_tx0_list[c]
        u_now = (ry & 0xF) if shade_now else (rx & 0xF)

        d_next = step if first_hit else dist_list[c]
        t_next = m if first_hit else tex_list[c]
        u_next = u_now if first_hit else u_list[c]
        s_next = shade_now if first_hit else shade_list[c]

        dx8 = _sext_to_8(rdx_tab[c][ang_lut], 5)
        dy8 = _sext_to_8(rdy_tab[c][ang_lut], 5)
        n_rx.append((rx + dx8) & 0xFF)
        n_ry.append((ry + dy8) & 0xFF)
        n_prev_tx0.append(tx & 1)
        n_dist.append(d_next)
        n_tex.append(t_next)
        n_u.append(u_next)
        n_shade.append(s_next)

    n_mdx = move_dx(ang_lut) & 0x7
    n_mdy = move_dy(ang_lut) & 0x7
    n_fctrl = _encode_hit_fctrl(ang_lut)

    # Time-multiplexed single nbr9_static LUT (slot = step & 3):
    #   slot 1 -> p_nbr9, slot 2 -> e0_nbr9, slot 3 -> e1_nbr9, slot 0 -> e2_nbr9
    slot = step & 3
    n_p_nbr9 = _nbr9_static_word(w, px >> 4, py >> 4) if slot == 1 else p_nbr9

    # 2-stage pipelined single hitscan unit:
    #   Stage A (proj): slot 2 -> e0, slot 3 -> e1, slot 0/1 -> e2 => writes (sh_fwd, sh_perp)
    #   Stage B (eval): reads (sh_fwd, sh_perp) => slot 3 -> e0, slot 0 -> e1, slot 1 -> e2
    proj_e = 0 if slot == 2 else (1 if slot == 3 else 2)
    n_sh_fwd, n_sh_perp = _hitscan_proj_ref(
        state[f"e{proj_e}_dx4"] & 0x7F,
        state[f"e{proj_e}_dy4"] & 0x7F,
        hit_fctrl,
    )
    eval_aim_ok, eval_approx_dist = _hitscan_eval_ref(sh_fwd, sh_perp)
    eval_slot_map = {3: 0, 0: 1, 1: 2}
    active_eval_e = eval_slot_map.get(slot, -1)

    if step == 15:
        n_out_dist = list(n_dist)
        n_out_tex = list(n_tex)
        n_out_u = list(n_u)
        n_out_shade = list(n_shade)
        n_out_px = px
        n_out_py = py
        n_out_ang = ang
    else:
        n_out_dist = out_dist_list
        n_out_tex = out_tex_list
        n_out_u = out_u_list
        n_out_shade = out_shade_list
        n_out_px = out_px
        n_out_py = out_py
        n_out_ang = out_ang

    out_st = {
        "step": next_step,
        "px": px,
        "py": py,
        "ang": ang,
        "mdx": n_mdx,
        "mdy": n_mdy,
        "hit_fctrl": n_fctrl,
        "sh_fwd": n_sh_fwd,
        "sh_perp": n_sh_perp,
        "p_nbr9": n_p_nbr9,
        "out_px": n_out_px,
        "out_py": n_out_py,
        "out_ang": n_out_ang,
        "player_hp": player_hp,
        "player_ammo": player_ammo,
        "fire_anim": fire_anim,
        "hurt_flash": hurt_flash,
        "door0_open": door0_open,
        "door1_open": door1_open,
        "medkit_taken": medkit_taken,
        "level_win": level_win,
        "kills": kills,
        "tick_cnt": tick_cnt,
        "rx": pack_col_field(n_rx, 8),
        "ry": pack_col_field(n_ry, 8),
        "prev_tx0": pack_col_field(n_prev_tx0, 1),
        "dist": pack_col_field(n_dist, 4),
        "tex": pack_col_field(n_tex, 3),
        "u": pack_col_field(n_u, 4),
        "shade": pack_col_field(n_shade, 1),
        "out_dist": pack_col_field(n_out_dist, 4),
        "out_tex": pack_col_field(n_out_tex, 3),
        "out_u": pack_col_field(n_out_u, 4),
        "out_shade": pack_col_field(n_out_shade, 1),
    }

    nbr_slot_map = {2: 0, 3: 1, 0: 2}
    for i in range(3):
        ex = state[f"e{i}_x"] & 0xFF
        ey = state[f"e{i}_y"] & 0xFF
        n_dx4 = ((ex >> 2) - (px >> 2)) & 0x7F
        n_dy4 = ((ey >> 2) - (py >> 2)) & 0x7F
        out_st[f"e{i}_x"] = ex
        out_st[f"e{i}_y"] = ey
        out_st[f"e{i}_hp"] = state[f"e{i}_hp"] & 0x3
        out_st[f"e{i}_hurt"] = state[f"e{i}_hurt"] & 0x3
        out_st[f"e{i}_fire"] = state[f"e{i}_fire"] & 0x3
        out_st[f"e{i}_dx4"] = n_dx4
        out_st[f"e{i}_dy4"] = n_dy4
        out_st[f"e{i}_aim_ok"] = eval_aim_ok if active_eval_e == i else (state[f"e{i}_aim_ok"] & 1)
        out_st[f"e{i}_approx_dist"] = (
            eval_approx_dist if active_eval_e == i else (state[f"e{i}_approx_dist"] & 0xF)
        )
        out_st[f"e{i}_nbr9"] = (
            _nbr9_static_word(w, ex >> 4, ey >> 4)
            if nbr_slot_map.get(slot, -1) == i
            else (state[f"e{i}_nbr9"] & 0x1FF)
        )
    return out_st


# ---------------------------------------------------------------------------
# Low-Depth NOT/NOR Synthesis Helpers for 16x16 E1M1 Hardware Engine
# ---------------------------------------------------------------------------

def _fast_nor_all(gb: GateBuilder, bits: list[int]) -> int:
    """Return 1 iff all bits are 0, using a minimum-depth NOR/AND tree."""
    if not bits:
        return gb.const1
    if len(bits) == 1:
        return gb.not_(bits[0])
    pairs: list[int] = []
    for i in range(0, len(bits), 2):
        if i + 1 < len(bits):
            pairs.append(gb.nor(bits[i], bits[i + 1]))
        else:
            pairs.append(gb.not_(bits[i]))
    return gb.and_tree(pairs)


def _fast_or_all(gb: GateBuilder, bits: list[int]) -> int:
    """Return 1 iff any bit is 1."""
    return gb.not_(_fast_nor_all(gb, bits))


def _eq_const(gb: GateBuilder, bits: list[int], val: int) -> int:
    """Return 1 iff unsigned bit vector `bits` equals `val`."""
    lits = [bits[i] if ((val >> i) & 1) else gb.not_(bits[i]) for i in range(len(bits))]
    return gb.and_tree(lits)


def _dec2_sat(gb: GateBuilder, v: list[int]) -> list[int]:
    """2-bit saturating decrement (3->2->1->0->0) in 2 gates."""
    return [
        gb.nor(gb.not_(v[1]), v[0]),
        gb.and_(v[1], v[0]),
    ]


def _fast_ge5_u6(gb: GateBuilder, v6: list[int]) -> int:
    """Ultra-low-depth 6-bit unsigned `v6 >= 5` (only 4 levels, 6 gates!)."""
    # v6 >= 5 iff v6[5]|v6[4]|v6[3] | (v6[2] & (v6[1]|v6[0]))
    hi = gb.or_(v6[5], gb.or_(v6[4], v6[3]))
    lo = gb.and_(v6[2], gb.or_(v6[1], v6[0]))
    return gb.or_(hi, lo)


def _fast_le_u4(gb: GateBuilder, a: list[int], b: list[int]) -> int:
    """Ultra-low-depth 4-bit unsigned comparator `a <= b`."""
    gt = [gb.nor(gb.not_(a[i]), b[i]) for i in range(4)]
    lt = [gb.nor(a[i], gb.not_(b[i])) for i in range(4)]
    eq_bar = [gb.or_(gt[i], lt[i]) for i in range(4)]
    gt_hi = gb.or_(gt[3], gb.nor(eq_bar[3], gb.not_(gt[2])))
    eq_hi_bar = gb.or_(eq_bar[3], eq_bar[2])
    gt_lo = gb.or_(gt[1], gb.nor(eq_bar[1], gb.not_(gt[0])))
    gt_all = gb.or_(gt_hi, gb.nor(eq_hi_bar, gb.not_(gt_lo)))
    return gb.not_(gt_all)


def _inc4(gb: GateBuilder, t: list[int]) -> list[int]:
    """Low-depth 4-bit incrementer (t + 1) mod 16."""
    c1 = t[0]
    c2 = gb.and_(t[0], t[1])
    c3 = gb.and_(c2, t[2])
    return [
        gb.not_(t[0]),
        gb.xor(t[1], c1),
        gb.xor(t[2], c2),
        gb.xor(t[3], c3),
    ]


def _dec4(gb: GateBuilder, t: list[int]) -> list[int]:
    """Low-depth 4-bit decrementer (t - 1) mod 16."""
    b1 = gb.not_(t[0])
    b2 = gb.nor(t[0], t[1])
    b3 = gb.and_(b2, gb.not_(t[2]))
    return [
        b1,
        gb.xor(t[1], b1),
        gb.xor(t[2], b2),
        gb.xor(t[3], b3),
    ]


def fast_add_u8_s3(
    gb: GateBuilder, u8: list[int], s3: list[int], sub: bool = False
) -> tuple[list[int], int, int]:
    """Ultra-low-depth 8-bit unsigned + 3-bit signed player position adder/subtractor."""
    s4 = [s3[0], s3[1], s3[2], s3[2]]
    if not sub:
        lo_sum, c4, c4_bar = fast_add_n_carry(gb, u8[:4], s4, cin=gb.const0)
        s_neg = s3[2]
        s_neg_bar = gb.not_(s_neg)
    else:
        lo_sum, c4, c4_bar = fast_add_n_carry(gb, u8[:4], gb.not_n(s4), cin=gb.const1)
        s_neg = gb.not_(s3[2])
        s_neg_bar = s3[2]

    tx = u8[4:8]
    tx_inc = _inc4(gb, tx)
    tx_dec = _dec4(gb, tx)

    hi_if_c4_1 = fast_mux_dual_n(gb, s_neg, s_neg_bar, tx, tx_inc)
    hi_if_c4_0 = fast_mux_dual_n(gb, s_neg, s_neg_bar, tx_dec, tx)
    hi_sum = fast_mux_dual_n(gb, c4, c4_bar, hi_if_c4_1, hi_if_c4_0)

    inc_tile = gb.nor(s_neg, c4_bar)
    dec_tile = gb.nor(s_neg_bar, c4)
    return lo_sum + hi_sum, inc_tile, dec_tile


def lean_add_u8_s5(gb: GateBuilder, u8: list[int], s5: list[int]) -> list[int]:
    """Ultra-compact 66-gate pure-NOR 8-bit unsigned + 5-bit signed ripple-carry ray adder."""
    k0 = gb.nor(u8[0], s5[0])
    c = gb.and_(u8[0], s5[0])
    sums = [gb.nor(k0, c)]

    sign = s5[4]
    for i, bi in enumerate([s5[1], s5[2], s5[3], sign, sign, sign], start=1):
        ai = u8[i]
        u = gb.nor(ai, bi)
        v = gb.nor(ai, u)
        w = gb.nor(bi, u)
        x = gb.nor(v, w)
        p = gb.nor(x, c)
        sums.append(gb.nor(gb.nor(x, p), gb.nor(c, p)))
        c = gb.nor(u, p)

    a7 = u8[7]
    u = gb.nor(a7, sign)
    v = gb.nor(a7, u)
    w = gb.nor(sign, u)
    x = gb.nor(v, w)
    p = gb.nor(x, c)
    sums.append(gb.nor(gb.nor(x, p), gb.nor(c, p)))
    return sums


def _build_permuted_map_table(world: E1M1World) -> list[int]:
    """Build 256-entry 3-bit static texture table ordered by `_MAP_LUT_PERM`."""
    tab: list[int] = []
    for idx in range(256):
        bvals = [0] * 8
        for k, bi in enumerate(_MAP_LUT_PERM):
            bvals[bi] = (idx >> k) & 1
        gx = bvals[0] | (bvals[1] << 1) | (bvals[2] << 2) | (bvals[3] << 3)
        gy = bvals[4] | (bvals[5] << 1) | (bvals[6] << 2) | (bvals[7] << 3)
        tab.append(world.grid[gy][gx])
    return tab


def _build_permuted_nbr9_static_table(world: E1M1World) -> list[int]:
    """Build 256-entry 9-bit static solid 3x3 neighborhood table (doors treated as open=0)."""
    tab: list[int] = []
    for idx in range(256):
        bvals = [0] * 8
        for k, bi in enumerate(_MAP_LUT_PERM):
            bvals[bi] = (idx >> k) & 1
        gx = bvals[0] | (bvals[1] << 1) | (bvals[2] << 2) | (bvals[3] << 3)
        gy = bvals[4] | (bvals[5] << 1) | (bvals[6] << 2) | (bvals[7] << 3)
        tab.append(_nbr9_static_word(world, gx, gy))
    return tab


def _synth_live_nbr9_from_reg(
    gb: GateBuilder,
    nbr9: list[int],
    tx: list[int],
    ty: list[int],
    inc_x: int,
    dec_x: int,
    inc_y: int,
    dec_y: int,
    door0_closed: int,
    door1_closed: int,
    world: E1M1World,
) -> tuple[int, int]:
    """Ultra-low-depth live wall-sliding collision from level-0 `nbr9` register + live door patch."""
    d0x, d0y = world.door0_tile
    d1x, d1y = world.door1_tile

    at_d0_y = _eq_const(gb, ty, d0y)
    at_d1_x = _eq_const(gb, tx, d1x)
    d0_xp = gb.and_(door0_closed, gb.and_(_eq_const(gb, tx, (d0x - 1) & 15), at_d0_y))
    d0_xm = gb.and_(door0_closed, gb.and_(_eq_const(gb, tx, (d0x + 1) & 15), at_d0_y))
    d1_yp = gb.and_(door1_closed, gb.and_(at_d1_x, _eq_const(gb, ty, (d1y - 1) & 15)))
    d1_ym = gb.and_(door1_closed, gb.and_(at_d1_x, _eq_const(gb, ty, (d1y + 1) & 15)))

    w00 = nbr9[0]
    wxp = gb.or_(nbr9[1], d0_xp)
    wxm = gb.or_(nbr9[2], d0_xm)
    wyp = gb.or_(nbr9[3], d1_yp)
    wym = gb.or_(nbr9[4], d1_ym)
    wpp, wpm, wmp, wmm = nbr9[5], nbr9[6], nbr9[7], nbr9[8]

    byp_xp = gb.or_(wyp, gb.nor(wxp, gb.not_(wpp)))
    byp_xm = gb.or_(wyp, gb.nor(wxm, gb.not_(wmp)))
    bym_xp = gb.or_(wym, gb.nor(wxp, gb.not_(wpm)))
    bym_xm = gb.or_(wym, gb.nor(wxm, gb.not_(wmm)))

    blk_x = fast_mux(gb, inc_x, wxp, fast_mux(gb, dec_x, wxm, w00))
    by_row_yp = fast_mux(gb, inc_x, byp_xp, fast_mux(gb, dec_x, byp_xm, wyp))
    by_row_ym = fast_mux(gb, inc_x, bym_xp, fast_mux(gb, dec_x, bym_xm, wym))
    block_y_eff = fast_mux(gb, inc_y, by_row_yp, fast_mux(gb, dec_y, by_row_ym, w00))
    return blk_x, block_y_eff


def _synth_scale_s7_by_fctrl(
    gb: GateBuilder, v7: list[int], neg: int, is1: int, is2: int
) -> list[int]:
    """Low-depth 9-bit signed product of 7-bit v7 by {-2, -1, 0, +1, +2} (1's-complement neg)."""
    neg_bar = gb.not_(neg)
    s7 = [fast_mux_dual(gb, neg, neg_bar, gb.not_(b), b) for b in v7]
    s9 = s7 + [s7[6], s7[6]]
    s9_x2 = [gb.const0] + s7 + [s7[6]]
    is1_bar = gb.not_(is1)
    is2_bar = gb.not_(is2)
    out: list[int] = []
    for b in range(9):
        p1 = gb.nor(gb.not_(s9[b]), is1_bar)
        p2 = gb.nor(gb.not_(s9_x2[b]), is2_bar)
        out.append(gb.or_(p1, p2))
    return out


def _synth_hitscan_proj(
    gb: GateBuilder, dx4: list[int], dy4: list[int], fctrl: list[int]
) -> tuple[list[int], list[int]]:
    """Stage A: synthesize 9-bit signed `(fwd, perp)` from `(dx4, dy4, fctrl)`."""
    fx_neg, fx_1, fx_2, fy_neg, fy_1, fy_2 = fctrl
    tx_f = _synth_scale_s7_by_fctrl(gb, dx4, fx_neg, fx_1, fx_2)
    ty_f = _synth_scale_s7_by_fctrl(gb, dy4, fy_neg, fy_1, fy_2)
    fwd = fast_add_n(gb, tx_f, ty_f)

    tx_p = _synth_scale_s7_by_fctrl(gb, dx4, gb.not_(fy_neg), fy_1, fy_2)
    ty_p = _synth_scale_s7_by_fctrl(gb, dy4, fx_neg, fx_1, fx_2)
    perp = fast_add_n(gb, tx_p, ty_p)
    return fwd, perp


def _synth_hitscan_eval(
    gb: GateBuilder, fwd: list[int], perp: list[int]
) -> tuple[int, list[int]]:
    """Stage B: synthesize `(aim_ok, approx_dist[0..3])` from level-0 `(fwd, perp)` (~16 levels!)."""
    fwd_neg = fwd[8]
    fwd_u8 = fwd[:8]
    fwd_nz = _fast_or_all(gb, fwd_u8)
    fwd_pos = gb.nor(fwd_neg, gb.not_(fwd_nz))
    fwd_in_horizon = gb.nor(fwd_u8[6], fwd_u8[7])
    approx_dist = fwd_u8[2:6]

    perp_neg = perp[8]
    perp_neg_bar = gb.not_(perp_neg)
    abs_perp = [fast_mux_dual(gb, perp_neg, perp_neg_bar, gb.not_(perp[i]), perp[i]) for i in range(8)]

    perp_hi_zero = _fast_nor_all(gb, abs_perp[4:8])
    le4 = _fast_le_u4(gb, abs_perp[:4], approx_dist)
    in_cone = gb.and_(perp_hi_zero, gb.or_(gb.not_(abs_perp[3]), le4))

    aim_ok = gb.and_(gb.and_(fwd_pos, fwd_in_horizon), in_cone)
    return aim_ok, approx_dist


# ---------------------------------------------------------------------------
# Complete E1M1: Hangar 100% H.264-Silicon Netlist Builder
# ---------------------------------------------------------------------------

def build_e1m1_netlist(
    world: E1M1World | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
) -> CircuitNetlist:
    """Synthesize the complete real DOOM1.WAD E1M1: Hangar game engine into pure NOT/NOR gates.

    Architecture (`loop_frames = 32`, `max_comb_level <= 30`, 7 live I_PCM input pins in 2 MBs):
      - `step == 0`: Full E1M1 gameplay (wall-sliding player physics respecting live doors,
        `[E]` interactive `BIGDOOR2`/`BIGDOOR4`/`EXITDOOR`, medkit pickup, pistol hitscan combat
        with crosshair cone & `out_dist[12]` wall occlusion, 3 door-gated enemies with wall-safe
        chase AI & staggered periodic retaliation, kills & timers) + launches all 24 rays.
      - `step == 1..15`: 24 parallel textured 16x16 raycasters (`out_dist`, `out_tex`, `out_u`,
        `out_shade`) + time-multiplexed single `nbr9_static` LUT and 2-stage pipelined single
        hitscan geometry unit, converging for all 3 enemies by `step == 5`.
      - `step == 15`: Double-buffers complete 3D columns + camera pose for glitch-free rendering.
    """
    w = world or get_default_e1m1_world()
    init = make_e1m1_initial_state(w, num_cols)
    gb = GateBuilder(name=f"doom_e1m1_{num_cols}c")

    # --- 7 Live I_PCM input pins (fits in 2 trailing I_PCM macroblocks in Frame 1!) ---
    in_fwd = gb.add_input("in_fwd", 1)[0]
    in_back = gb.add_input("in_back", 1)[0]
    in_left = gb.add_input("in_left", 1)[0]
    in_right = gb.add_input("in_right", 1)[0]
    in_fire = gb.add_input("in_fire", 1)[0]
    in_use = gb.add_input("in_use", 1)[0]
    in_rst = gb.add_input("in_rst", 1)[0]

    # --- Global & Player State Registers ---
    step = gb.add_state("step", 4, init_val=init["step"])
    px = gb.add_state("px", 8, init_val=init["px"])
    py = gb.add_state("py", 8, init_val=init["py"])
    ang = gb.add_state("ang", 6, init_val=init["ang"])
    mdx_reg = gb.add_state("mdx", 3, init_val=init["mdx"])
    mdy_reg = gb.add_state("mdy", 3, init_val=init["mdy"])
    hit_fctrl = gb.add_state("hit_fctrl", 6, init_val=init["hit_fctrl"])
    sh_fwd = gb.add_state("sh_fwd", 9, init_val=init["sh_fwd"])
    sh_perp = gb.add_state("sh_perp", 9, init_val=init["sh_perp"])
    p_nbr9 = gb.add_state("p_nbr9", 9, init_val=init["p_nbr9"])
    out_px = gb.add_state("out_px", 8, init_val=init["out_px"])
    out_py = gb.add_state("out_py", 8, init_val=init["out_py"])
    out_ang = gb.add_state("out_ang", 6, init_val=init["out_ang"])

    player_hp = gb.add_state("player_hp", 7, init_val=init["player_hp"])
    player_ammo = gb.add_state("player_ammo", 6, init_val=init["player_ammo"])
    fire_anim = gb.add_state("fire_anim", 2, init_val=init["fire_anim"])
    hurt_flash = gb.add_state("hurt_flash", 2, init_val=init["hurt_flash"])
    door0_open = gb.add_state("door0_open", 1, init_val=init["door0_open"])[0]
    door1_open = gb.add_state("door1_open", 1, init_val=init["door1_open"])[0]
    medkit_taken = gb.add_state("medkit_taken", 1, init_val=init["medkit_taken"])[0]
    level_win = gb.add_state("level_win", 1, init_val=init["level_win"])[0]
    kills = gb.add_state("kills", 2, init_val=init["kills"])
    tick_cnt = gb.add_state("tick_cnt", 4, init_val=init["tick_cnt"])

    # --- 3 Real E1M1 Enemy Registers ---
    e_regs: list[dict[str, Any]] = []
    for i in range(3):
        e_regs.append({
            "x": gb.add_state(f"e{i}_x", 8, init_val=init[f"e{i}_x"]),
            "y": gb.add_state(f"e{i}_y", 8, init_val=init[f"e{i}_y"]),
            "hp": gb.add_state(f"e{i}_hp", 2, init_val=init[f"e{i}_hp"]),
            "hurt": gb.add_state(f"e{i}_hurt", 2, init_val=init[f"e{i}_hurt"]),
            "fire": gb.add_state(f"e{i}_fire", 2, init_val=init[f"e{i}_fire"]),
            "dx4": gb.add_state(f"e{i}_dx4", 7, init_val=init[f"e{i}_dx4"]),
            "dy4": gb.add_state(f"e{i}_dy4", 7, init_val=init[f"e{i}_dy4"]),
            "aim_ok": gb.add_state(f"e{i}_aim_ok", 1, init_val=init[f"e{i}_aim_ok"])[0],
            "approx_dist": gb.add_state(f"e{i}_approx_dist", 4, init_val=init[f"e{i}_approx_dist"]),
            "nbr9": gb.add_state(f"e{i}_nbr9", 9, init_val=init[f"e{i}_nbr9"]),
        })

    # --- Per-Column Raycaster Registers ---
    rx_all = gb.add_state("rx", 8 * num_cols, init_val=init["rx"])
    ry_all = gb.add_state("ry", 8 * num_cols, init_val=init["ry"])
    prev_tx0_all = gb.add_state("prev_tx0", num_cols, init_val=init["prev_tx0"])
    dist_all = gb.add_state("dist", 4 * num_cols, init_val=init["dist"])
    tex_all = gb.add_state("tex", 3 * num_cols, init_val=init["tex"])
    u_all = gb.add_state("u", 4 * num_cols, init_val=init["u"])
    shade_all = gb.add_state("shade", num_cols, init_val=init["shade"])

    out_dist_all = gb.add_state("out_dist", 4 * num_cols, init_val=init["out_dist"])
    out_tex_all = gb.add_state("out_tex", 3 * num_cols, init_val=init["out_tex"])
    out_u_all = gb.add_state("out_u", 4 * num_cols, init_val=init["out_u"])
    out_shade_all = gb.add_state("out_shade", num_cols, init_val=init["out_shade"])

    # --- Step Phase Decoders & Active Game Guard ---
    is_step0 = gb.and_(gb.nor(step[0], step[1]), gb.nor(step[2], step[3]))
    is_step15 = gb.and_(gb.and_(step[0], step[1]), gb.and_(step[2], step[3]))
    not_step0 = gb.not_(is_step0)
    next_step = fast_add_n(gb, step, gb.const_bits(1, 4))

    slot0 = gb.and_(not_step0, gb.nor(step[0], step[1]))            # step 4, 8, 12
    slot1 = gb.and_(not_step0, gb.nor(gb.not_(step[0]), step[1]))   # step 1, 5, 9, 13
    slot2 = gb.and_(not_step0, gb.nor(step[0], gb.not_(step[1])))   # step 2, 6, 10, 14
    slot3 = gb.and_(not_step0, gb.and_(step[0], step[1]))           # step 3, 7, 11, 15

    hp_is_zero = _fast_nor_all(gb, player_hp)
    game_frozen = gb.or_(hp_is_zero, level_win)
    game_active = gb.not_(game_frozen)
    rst_s0 = gb.and_(is_step0, in_rst)
    act_s0 = gb.and_(is_step0, gb.nor(in_rst, game_frozen))
    door0_closed = gb.not_(door0_open)
    door1_closed = gb.not_(door1_open)

    map_tex_tab = _build_permuted_map_table(w)
    nbr9_tab = _build_permuted_nbr9_static_table(w)

    # =========================================================================
    # 0. Single Time-Multiplexed `nbr9_static` LUT & 2-Stage Hitscan Geom Unit!
    # =========================================================================
    s0, s0_b = step[0], gb.not_(step[0])
    s1, s1_b = step[1], gb.not_(step[1])

    nbr_tx_lo = fast_mux_dual_n(gb, s0, s0_b, px[4:8], e_regs[2]["x"][4:8])
    nbr_tx_hi = fast_mux_dual_n(gb, s0, s0_b, e_regs[1]["x"][4:8], e_regs[0]["x"][4:8])
    nbr_tx = fast_mux_dual_n(gb, s1, s1_b, nbr_tx_hi, nbr_tx_lo)

    nbr_ty_lo = fast_mux_dual_n(gb, s0, s0_b, py[4:8], e_regs[2]["y"][4:8])
    nbr_ty_hi = fast_mux_dual_n(gb, s0, s0_b, e_regs[1]["y"][4:8], e_regs[0]["y"][4:8])
    nbr_ty = fast_mux_dual_n(gb, s1, s1_b, nbr_ty_hi, nbr_ty_lo)

    nbr_bits = nbr_tx + nbr_ty
    shared_nbr9 = fast_lut(gb, [nbr_bits[k] for k in _MAP_LUT_PERM], nbr9_tab, 9)

    next_p_nbr9 = fast_mux_n(
        gb,
        is_step0,
        fast_mux_n(gb, in_rst, gb.const_bits(init["p_nbr9"], 9), p_nbr9),
        fast_mux_n(gb, slot1, shared_nbr9, p_nbr9),
    )

    # 2-stage pipelined single hitscan geometry unit:
    #   Stage A (proj): step[1:0] == 10->e0, 11->e1, 00/01->e2 -> latches (sh_fwd, sh_perp) (~22 lvl)
    #   Stage B (eval): level-0 (sh_fwd, sh_perp) -> latches e0 (slot3), e1 (slot0), e2 (slot1) (~18 lvl)
    hit_dx_hi = fast_mux_dual_n(gb, s0, s0_b, e_regs[1]["dx4"], e_regs[0]["dx4"])
    hit_dx = fast_mux_dual_n(gb, s1, s1_b, hit_dx_hi, e_regs[2]["dx4"])
    hit_dy_hi = fast_mux_dual_n(gb, s0, s0_b, e_regs[1]["dy4"], e_regs[0]["dy4"])
    hit_dy = fast_mux_dual_n(gb, s1, s1_b, hit_dy_hi, e_regs[2]["dy4"])
    proj_fwd, proj_perp = _synth_hitscan_proj(gb, hit_dx, hit_dy, hit_fctrl)

    next_sh_fwd = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(init["sh_fwd"], 9), sh_fwd), proj_fwd
    )
    next_sh_perp = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(init["sh_perp"], 9), sh_perp), proj_perp
    )
    eval_aim_ok, eval_approx_dist = _synth_hitscan_eval(gb, sh_fwd, sh_perp)

    # =========================================================================
    # 1. Player Movement, Turning, & Live-Door Wall-Sliding (`step == 0`)
    # =========================================================================
    turn_l = gb.nor(gb.not_(in_left), in_right)
    turn_r = gb.nor(gb.not_(in_right), in_left)
    move_f = gb.nor(gb.not_(in_fwd), in_back)
    move_b = gb.nor(gb.not_(in_back), in_fwd)

    ang_plus2 = [ang[0]] + fast_add_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_minus2 = [ang[0]] + fast_sub_n(gb, ang[1:], gb.const_bits(1, 5))
    ang_turned = fast_mux_n(gb, turn_l, ang_minus2, fast_mux_n(gb, turn_r, ang_plus2, ang))
    next_ang = fast_mux_n(
        gb, rst_s0, gb.const_bits(init["ang"], 6), fast_mux_n(gb, act_s0, ang_turned, ang)
    )

    px_fwd, inc_xf, dec_xf = fast_add_u8_s3(gb, px, mdx_reg, sub=False)
    px_back, inc_xb, dec_xb = fast_add_u8_s3(gb, px, mdx_reg, sub=True)
    py_fwd, inc_yf, dec_yf = fast_add_u8_s3(gb, py, mdy_reg, sub=False)
    py_back, inc_yb, dec_yb = fast_add_u8_s3(gb, py, mdy_reg, sub=True)

    cand_px = fast_mux_n(gb, move_f, px_fwd, fast_mux_n(gb, move_b, px_back, px))
    cand_py = fast_mux_n(gb, move_f, py_fwd, fast_mux_n(gb, move_b, py_back, py))
    inc_x = gb.or_(gb.and_(move_f, inc_xf), gb.and_(move_b, inc_xb))
    dec_x = gb.or_(gb.and_(move_f, dec_xf), gb.and_(move_b, dec_xb))
    inc_y = gb.or_(gb.and_(move_f, inc_yf), gb.and_(move_b, inc_yb))
    dec_y = gb.or_(gb.and_(move_f, dec_yf), gb.and_(move_b, dec_yb))

    p_blk_x, p_blk_y_eff = _synth_live_nbr9_from_reg(
        gb, p_nbr9, px[4:8], py[4:8], inc_x, dec_x, inc_y, dec_y, door0_closed, door1_closed, w
    )
    allow_px = gb.nor(game_frozen, p_blk_x)
    allow_py = gb.nor(game_frozen, p_blk_y_eff)
    px_step0 = fast_mux_n(gb, in_rst, gb.const_bits(init["px"], 8), fast_mux_n(gb, allow_px, cand_px, px))
    py_step0 = fast_mux_n(gb, in_rst, gb.const_bits(init["py"], 8), fast_mux_n(gb, allow_py, cand_py, py))
    next_px = fast_mux_n(gb, is_step0, px_step0, px)
    next_py = fast_mux_n(gb, is_step0, py_step0, py)

    # =========================================================================
    # 2. Interactive [E] (Doors & Exit) + Medkit Pickup (`step == 0`)
    # =========================================================================
    def _in_range_u8(vec: list[int], center: int, radius_lt: int) -> int:
        lo = max(0, center - (radius_lt - 1))
        hi = min(255, center + (radius_lt - 1))
        c_lo = gb.ge_u_n(vec, gb.const_bits(lo, 8)) if lo > 0 else gb.const1
        c_hi = gb.le_u_n(vec, gb.const_bits(hi, 8)) if hi < 255 else gb.const1
        return gb.and_(c_lo, c_hi)

    d0_cx, d0_cy = w.door0_tile[0] * 16 + 8, w.door0_tile[1] * 16 + 8
    d1_cx, d1_cy = w.door1_tile[0] * 16 + 8, w.door1_tile[1] * 16 + 8
    ex_cx, ex_cy = w.exit_tile[0] * 16 + 8, w.exit_tile[1] * 16 + 8

    near_d0 = gb.and_(_in_range_u8(px, d0_cx, 36), _in_range_u8(py, d0_cy, 36))
    near_d1_x = _in_range_u8(px, d1_cx, 36)
    near_d1 = gb.and_(near_d1_x, _in_range_u8(py, d1_cy, 36))
    near_ex_x = near_d1_x if ex_cx == d1_cx else _in_range_u8(px, ex_cx, 36)
    near_exit = gb.and_(near_ex_x, _in_range_u8(py, ex_cy, 36))

    use_active = gb.and_(game_active, in_use)
    d0_step0 = gb.and_(gb.not_(in_rst), gb.or_(door0_open, gb.and_(use_active, near_d0)))
    d1_step0 = gb.and_(gb.not_(in_rst), gb.or_(door1_open, gb.and_(use_active, near_d1)))
    win_step0 = gb.and_(gb.not_(in_rst), gb.or_(level_win, gb.and_(use_active, near_exit)))
    next_door0_open = [fast_mux(gb, is_step0, d0_step0, door0_open)]
    next_door1_open = [fast_mux(gb, is_step0, d1_step0, door1_open)]
    next_level_win = [fast_mux(gb, is_step0, win_step0, level_win)]

    on_medkit = gb.and_(
        _eq_const(gb, px[4:8], w.medkit_tile[0]),
        _eq_const(gb, py[4:8], w.medkit_tile[1]),
    )
    hp_lt_100 = gb.lt_u_n(player_hp, gb.const_bits(INIT_HP, 7))
    pickup_med = gb.and_(gb.and_(game_active, gb.not_(medkit_taken)), gb.and_(hp_lt_100, on_medkit))
    med_step0 = gb.and_(gb.not_(in_rst), gb.or_(medkit_taken, pickup_med))
    next_medkit_taken = [fast_mux(gb, is_step0, med_step0, medkit_taken)]

    # =========================================================================
    # 3. Pistol Fire, Hitscan Combat, & 3-Enemy AI / Retaliation (`step == 0`)
    # =========================================================================
    fire_ready = gb.nor(fire_anim[0], fire_anim[1])
    has_ammo = _fast_or_all(gb, player_ammo)
    do_fire = gb.and_(gb.and_(game_active, in_fire), gb.and_(fire_ready, has_ammo))

    ammo_dec = fast_sub_n(gb, player_ammo, gb.const_bits(1, 6))
    ammo_step0 = fast_mux_n(
        gb, in_rst, gb.const_bits(INIT_AMMO, 6), fast_mux_n(gb, do_fire, ammo_dec, player_ammo)
    )
    next_player_ammo = fast_mux_n(gb, is_step0, ammo_step0, player_ammo)

    fire_dec = _dec2_sat(gb, fire_anim)
    fire_act = fast_mux_n(gb, do_fire, gb.const_bits(3, 2), fire_dec)
    fire_step0 = fast_mux_n(
        gb, in_rst, gb.const_bits(0, 2), fast_mux_n(gb, game_active, fire_act, fire_anim)
    )
    next_fire_anim = fast_mux_n(gb, is_step0, fire_step0, fire_anim)

    center_col = num_cols // 2
    center_out_dist = out_dist_all[center_col * 4 : (center_col + 1) * 4]
    even_tick = gb.not_(tick_cnt[0])

    died_flags: list[int] = []
    atk_flags: list[int] = []
    next_e_state: dict[str, list[int]] = {}

    ang_sel = ang[1:]
    ang_idx = range(0, 64, 2)
    ang_lut_memo: dict[tuple[int, tuple[int, ...]], int] = {}
    fctrl_lut = fast_lut(gb, ang_sel, [_encode_hit_fctrl(a) for a in ang_idx], 6, memo=ang_lut_memo)
    next_hit_fctrl = fast_mux_n(
        gb,
        is_step0,
        fast_mux_n(gb, in_rst, gb.const_bits(init["hit_fctrl"], 6), hit_fctrl),
        fctrl_lut,
    )

    nbr_slots = (slot2, slot3, slot0)
    eval_slots = (slot3, slot0, slot1)

    for i, (_nm, _kind, _sx, _sy, _shp, gate) in enumerate(w.enemies):
        er = e_regs[i]
        ex = er["x"]
        ey = er["y"]
        ehp = er["hp"]
        ehurt = er["hurt"]
        efire = er["fire"]
        edx4 = er["dx4"]
        edy4 = er["dy4"]
        aim_ok = er["aim_ok"]
        approx_dist = er["approx_dist"]
        enbr9 = er["nbr9"]
        nbr_sl = nbr_slots[i]
        eval_sl = eval_slots[i]

        e_alive = gb.or_(ehp[0], ehp[1])
        gate_open = gb.const1 if gate == 0 else (door0_open if gate == 1 else door1_open)
        e_active = gb.and_(e_alive, gate_open)

        closer_than_wall = _fast_le_u4(gb, approx_dist, center_out_dist)
        hit_i = gb.and_(gb.and_(do_fire, e_alive), gb.and_(aim_ok, closer_than_wall))

        ehp_dec = _dec2_sat(gb, ehp)
        ehp_act = fast_mux_n(gb, hit_i, ehp_dec, ehp)
        ehp_step0 = fast_mux_n(gb, in_rst, gb.const_bits(init[f"e{i}_hp"], 2), ehp_act)
        next_e_state[f"e{i}_hp"] = fast_mux_n(gb, is_step0, ehp_step0, ehp)

        died_i = gb.and_(hit_i, gb.and_(ehp[0], gb.not_(ehp[1])))
        died_flags.append(died_i)

        ehurt_act = fast_mux_n(gb, hit_i, gb.const_bits(3, 2), _dec2_sat(gb, ehurt))
        ehurt_step0 = fast_mux_n(
            gb, in_rst, gb.const_bits(0, 2), fast_mux_n(gb, game_active, ehurt_act, ehurt)
        )
        next_e_state[f"e{i}_hurt"] = fast_mux_n(gb, is_step0, ehurt_step0, ehurt)

        # Enemy AI movement (ultra-low-depth standoff >= 5 + level-0 nbr9 live-door collision)
        dx4_neg = edx4[6]
        dy4_neg = edy4[6]
        dx4_neg_bar = gb.not_(dx4_neg)
        dy4_neg_bar = gb.not_(dy4_neg)
        abs_dx4 = [fast_mux_dual(gb, dx4_neg, dx4_neg_bar, gb.not_(edx4[b]), edx4[b]) for b in range(6)]
        abs_dy4 = [fast_mux_dual(gb, dy4_neg, dy4_neg_bar, gb.not_(edy4[b]), edy4[b]) for b in range(6)]
        far_enough = gb.or_(_fast_ge5_u6(gb, abs_dx4), _fast_ge5_u6(gb, abs_dy4))
        should_move = gb.and_(gb.and_(act_s0, e_active), gb.and_(even_tick, far_enough))

        dx4_nz = _fast_or_all(gb, edx4)
        dy4_nz = _fast_or_all(gb, edy4)
        e_inc_x = gb.and_(should_move, dx4_neg)
        e_dec_x = gb.and_(should_move, gb.and_(dx4_neg_bar, dx4_nz))
        e_inc_y = gb.and_(should_move, dy4_neg)
        e_dec_y = gb.and_(should_move, gb.and_(dy4_neg_bar, dy4_nz))

        ex_plus2 = [ex[0]] + fast_add_n(gb, ex[1:8], gb.const_bits(1, 7))
        ex_minus2 = [ex[0]] + fast_sub_n(gb, ex[1:8], gb.const_bits(1, 7))
        ey_plus2 = [ey[0]] + fast_add_n(gb, ey[1:8], gb.const_bits(1, 7))
        ey_minus2 = [ey[0]] + fast_sub_n(gb, ey[1:8], gb.const_bits(1, 7))

        cand_ex = fast_mux_n(gb, e_inc_x, ex_plus2, fast_mux_n(gb, e_dec_x, ex_minus2, ex))
        cand_ey = fast_mux_n(gb, e_inc_y, ey_plus2, fast_mux_n(gb, e_dec_y, ey_minus2, ey))

        # Note: when should_move == 0, cand_ex == ex and cand_ey == ey, so collision flags
        # only matter when should_move == 1 — computing raw crossings from level-0 registers
        # cuts 10 levels off the enemy movement critical path!
        want_inc_x = dx4_neg
        want_dec_x = gb.and_(dx4_neg_bar, dx4_nz)
        want_inc_y = dy4_neg
        want_dec_y = gb.and_(dy4_neg_bar, dy4_nz)
        cross_xp = gb.and_(want_inc_x, gb.and_tree(ex[1:4]))
        cross_xm = gb.and_(want_dec_x, _fast_nor_all(gb, ex[1:4]))
        cross_yp = gb.and_(want_inc_y, gb.and_tree(ey[1:4]))
        cross_ym = gb.and_(want_dec_y, _fast_nor_all(gb, ey[1:4]))

        e_blk_x, e_blk_y_eff = _synth_live_nbr9_from_reg(
            gb, enbr9, ex[4:8], ey[4:8], cross_xp, cross_xm, cross_yp, cross_ym, door0_closed, door1_closed, w
        )
        # Note: should_move already includes act_s0, so cand_ex == ex whenever not act_s0!
        next_e_state[f"e{i}_x"] = fast_mux_n(
            gb, rst_s0, gb.const_bits(init[f"e{i}_x"], 8), fast_mux_n(gb, e_blk_x, ex, cand_ex)
        )
        next_e_state[f"e{i}_y"] = fast_mux_n(
            gb, rst_s0, gb.const_bits(init[f"e{i}_y"], 8), fast_mux_n(gb, e_blk_y_eff, ey, cand_ey)
        )

        # Periodic retaliation (staggered mod 8, |dx|<64 and |dy|<64)
        in_rng_x = gb.and_(gb.xnor(edx4[6], edx4[5]), gb.xnor(edx4[5], edx4[4]))
        in_rng_y = gb.and_(gb.xnor(edy4[6], edy4[5]), gb.xnor(edy4[5], edy4[4]))
        is_atk_tick = _eq_const(gb, tick_cnt[:3], E1M1_ENEMY_ATK_TICKS[i])
        atk_i = gb.and_(gb.and_(game_active, e_active), gb.and_(is_atk_tick, gb.and_(in_rng_x, in_rng_y)))
        atk_flags.append(atk_i)

        efire_act = fast_mux_n(gb, atk_i, gb.const_bits(3, 2), _dec2_sat(gb, efire))
        efire_step0 = fast_mux_n(
            gb, in_rst, gb.const_bits(0, 2), fast_mux_n(gb, game_active, efire_act, efire)
        )
        next_e_state[f"e{i}_fire"] = fast_mux_n(gb, is_step0, efire_step0, efire)

        # Pipelined step 1..15 dx4/dy4 + shared nbr9 + 2-stage hitscan eval latches
        new_dx4 = fast_sub_n(gb, ex[2:8] + [gb.const0], px[2:8] + [gb.const0])
        new_dy4 = fast_sub_n(gb, ey[2:8] + [gb.const0], py[2:8] + [gb.const0])
        next_e_state[f"e{i}_dx4"] = fast_mux_n(
            gb,
            is_step0,
            fast_mux_n(gb, in_rst, gb.const_bits(init[f"e{i}_dx4"], 7), edx4),
            new_dx4,
        )
        next_e_state[f"e{i}_dy4"] = fast_mux_n(
            gb,
            is_step0,
            fast_mux_n(gb, in_rst, gb.const_bits(init[f"e{i}_dy4"], 7), edy4),
            new_dy4,
        )
        next_e_state[f"e{i}_aim_ok"] = [
            fast_mux(
                gb,
                is_step0,
                fast_mux(gb, in_rst, gb.const1 if init[f"e{i}_aim_ok"] else gb.const0, aim_ok),
                fast_mux(gb, eval_sl, eval_aim_ok, aim_ok),
            )
        ]
        next_e_state[f"e{i}_approx_dist"] = fast_mux_n(
            gb,
            is_step0,
            fast_mux_n(gb, in_rst, gb.const_bits(init[f"e{i}_approx_dist"], 4), approx_dist),
            fast_mux_n(gb, eval_sl, eval_approx_dist, approx_dist),
        )
        next_e_state[f"e{i}_nbr9"] = fast_mux_n(
            gb,
            is_step0,
            fast_mux_n(gb, in_rst, gb.const_bits(init[f"e{i}_nbr9"], 9), enbr9),
            fast_mux_n(gb, nbr_sl, shared_nbr9, enbr9),
        )

    # Kills counter (5-input LUT: level-0 kills[0..1] at leaves, died0..2 at root)
    kills_lut_tab = [
        ((k + ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1)) & 3)
        for m in range(8)
        for k in range(4)
    ]
    kills_inc = fast_lut(gb, [kills[0], kills[1], died_flags[0], died_flags[1], died_flags[2]], kills_lut_tab, 2)
    kills_step0 = fast_mux_n(gb, in_rst, gb.const_bits(0, 2), kills_inc)
    next_kills = fast_mux_n(gb, is_step0, kills_step0, kills)

    # Parallel level-0 player_hp adjustment
    dmg_4 = gb.or_(atk_flags[0], atk_flags[1])
    dmg_8 = atk_flags[2]
    any_atk = gb.or_(dmg_4, dmg_8)

    hp_ge_75 = gb.ge_u_n(player_hp, gb.const_bits(INIT_HP - MEDKIT_HEAL, 7))
    hp_p25 = fast_mux_n(gb, hp_ge_75, gb.const_bits(100, 7), fast_add_n(gb, player_hp, gb.const_bits(25, 7)))
    hp_p21 = fast_mux_n(gb, hp_ge_75, gb.const_bits(96, 7), fast_add_n(gb, player_hp, gb.const_bits(21, 7)))
    hp_p17 = fast_mux_n(gb, hp_ge_75, gb.const_bits(92, 7), fast_add_n(gb, player_hp, gb.const_bits(17, 7)))

    hp_m4_raw, hp_m4_ok, _ = fast_add_n_carry(gb, player_hp, gb.not_n(gb.const_bits(4, 7)), cin=gb.const1)
    hp_m4 = fast_mux_n(gb, hp_m4_ok, hp_m4_raw, gb.const_bits(0, 7))
    hp_m8_raw, hp_m8_ok, _ = fast_add_n_carry(gb, player_hp, gb.not_n(gb.const_bits(8, 7)), cin=gb.const1)
    hp_m8 = fast_mux_n(gb, hp_m8_ok, hp_m8_raw, gb.const_bits(0, 7))

    hp_nomed = fast_mux_n(gb, dmg_8, hp_m8, fast_mux_n(gb, dmg_4, hp_m4, player_hp))
    hp_withmed = fast_mux_n(gb, dmg_8, hp_p17, fast_mux_n(gb, dmg_4, hp_p21, hp_p25))
    hp_after_dmg = fast_mux_n(gb, pickup_med, hp_withmed, hp_nomed)

    hp_step0 = fast_mux_n(
        gb, in_rst, gb.const_bits(INIT_HP, 7), fast_mux_n(gb, game_active, hp_after_dmg, player_hp)
    )
    next_player_hp = fast_mux_n(gb, is_step0, hp_step0, player_hp)

    hurt_act = fast_mux_n(gb, any_atk, gb.const_bits(3, 2), _dec2_sat(gb, hurt_flash))
    hurt_step0 = fast_mux_n(
        gb, in_rst, gb.const_bits(0, 2), fast_mux_n(gb, game_active, hurt_act, hurt_flash)
    )
    next_hurt_flash = fast_mux_n(gb, is_step0, hurt_step0, hurt_flash)

    tick_inc = fast_add_n(gb, tick_cnt, gb.const_bits(1, 4))
    tick_step0 = fast_mux_n(
        gb, in_rst, gb.const_bits(0, 4), fast_mux_n(gb, game_active, tick_inc, tick_cnt)
    )
    next_tick_cnt = fast_mux_n(gb, is_step0, tick_step0, tick_cnt)

    # =========================================================================
    # 4. Shared 32-Angle Move LUT (`step == 1..15`)
    # =========================================================================
    mdx_lut = fast_lut(gb, ang_sel, [MOVE_DX[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    mdy_lut = fast_lut(gb, ang_sel, [MOVE_DY[a] & 0x7 for a in ang_idx], 3, memo=ang_lut_memo)
    next_mdx = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(init["mdx"], 3), mdx_reg), mdx_lut
    )
    next_mdy = fast_mux_n(
        gb, is_step0, fast_mux_n(gb, in_rst, gb.const_bits(init["mdy"], 3), mdy_reg), mdy_lut
    )

    # =========================================================================
    # 5. Parallel 24-Column Textured 16x16 Raycaster (`step == 1..15`)
    # =========================================================================
    rdx_tab, rdy_tab = (
        (E1M1_RAY_DX_24, E1M1_RAY_DY_24)
        if num_cols == DEFAULT_NUM_COLS
        else build_e1m1_ray_tables(num_cols)
    )
    d0x, d0y = w.door0_tile
    d1x, d1y = w.door1_tile

    next_rx_all: list[int] = []
    next_ry_all: list[int] = []
    next_prev_tx0_all: list[int] = []
    next_dist_all: list[int] = []
    next_tex_all: list[int] = []
    next_u_all: list[int] = []
    next_shade_all: list[int] = []

    next_out_dist_all: list[int] = []
    next_out_tex_all: list[int] = []
    next_out_u_all: list[int] = []
    next_out_shade_all: list[int] = []

    for c in range(num_cols):
        rx_c = rx_all[c * 8 : (c + 1) * 8]
        ry_c = ry_all[c * 8 : (c + 1) * 8]
        ptx0_c = prev_tx0_all[c]
        dist_c = dist_all[c * 4 : (c + 1) * 4]
        tex_c = tex_all[c * 3 : (c + 1) * 3]
        u_c = u_all[c * 4 : (c + 1) * 4]
        shade_c = shade_all[c]

        out_dist_c = out_dist_all[c * 4 : (c + 1) * 4]
        out_tex_c = out_tex_all[c * 3 : (c + 1) * 3]
        out_u_c = out_u_all[c * 4 : (c + 1) * 4]
        out_shade_c = out_shade_all[c]

        tx_c = rx_c[4:8]
        ty_c = ry_c[4:8]

        bits_c = tx_c + ty_c
        sel_c = [bits_c[k] for k in _MAP_LUT_PERM]
        raw_tex_c = fast_lut(gb, sel_c, map_tex_tab, 3)

        # Door0 (BIGDOOR2=5) and Door1 (BIGDOOR4=6) are unique in the 16x16 map,
        # so decoding them from 3-bit raw_tex saves 48 8-bit comparators and ~300 peak cells!
        t0, t1, t2 = raw_tex_c[0], raw_tex_c[1], raw_tex_c[2]
        t0_b, t1_b = gb.not_(t0), gb.not_(t1)
        is_d0 = gb.and_(gb.and_(t2, t1_b), gb.and_(t0, door0_open))
        is_d1 = gb.and_(gb.and_(t2, t1), gb.and_(t0_b, door1_open))
        hide_door_c = gb.or_(is_d0, is_d1)

        raw_hit_bar_c = gb.nor(raw_tex_c[0], gb.or_(raw_tex_c[1], raw_tex_c[2]))
        not_done_c = gb.nor(tex_c[0], gb.or_(tex_c[1], tex_c[2]))
        not_done_bar_c = gb.not_(not_done_c)
        nd_nohide_bar_c = gb.or_(not_done_bar_c, hide_door_c)
        first_hit_c = gb.nor(nd_nohide_bar_c, raw_hit_bar_c)
        first_hit_bar_c = gb.not_(first_hit_c)

        shade_now_c = gb.xor(rx_c[4], ptx0_c)
        shade_now_bar_c = gb.not_(shade_now_c)
        u_now_c = [fast_mux_dual(gb, shade_now_c, shade_now_bar_c, ry_c[b], rx_c[b]) for b in range(4)]

        rdx_c = fast_lut(gb, ang_sel, [rdx_tab[c][a] & 0x1F for a in ang_idx], 5, memo=ang_lut_memo)
        rdy_c = fast_lut(gb, ang_sel, [rdy_tab[c][a] & 0x1F for a in ang_idx], 5, memo=ang_lut_memo)
        rx_adv = lean_add_u8_s5(gb, rx_c, rdx_c)
        ry_adv = lean_add_u8_s5(gb, ry_c, rdy_c)

        dist_march = [gb.nor(gb.not_(dist_c[b]), gb.nor(first_hit_bar_c, step[b])) for b in range(4)]
        tex_march_bar = [gb.nor(tex_c[b], gb.nor(nd_nohide_bar_c, gb.not_(raw_tex_c[b]))) for b in range(3)]
        tex_march = [gb.not_(tex_march_bar[b]) for b in range(3)]
        u_march_bar = [gb.nor(u_c[b], gb.nor(first_hit_bar_c, gb.not_(u_now_c[b]))) for b in range(4)]
        u_march = [gb.not_(u_march_bar[b]) for b in range(4)]
        shade_march_bar = gb.nor(shade_c, gb.nor(first_hit_bar_c, shade_now_bar_c))
        shade_march = gb.not_(shade_march_bar)

        next_rx_all.extend(fast_mux_n(gb, is_step0, px_step0, rx_adv))
        next_ry_all.extend(fast_mux_n(gb, is_step0, py_step0, ry_adv))
        next_prev_tx0_all.append(fast_mux(gb, is_step0, px_step0[4], rx_c[4]))
        next_dist_all.extend([gb.or_(is_step0, dist_march[b]) for b in range(4)])
        next_tex_all.extend([gb.nor(is_step0, tex_march_bar[b]) for b in range(3)])
        next_u_all.extend([gb.nor(is_step0, u_march_bar[b]) for b in range(4)])
        next_shade_all.append(gb.nor(is_step0, shade_march_bar))

        next_out_dist_all.extend(fast_mux_n(gb, is_step15, dist_march, out_dist_c))
        next_out_tex_all.extend(fast_mux_n(gb, is_step15, tex_march, out_tex_c))
        next_out_u_all.extend(fast_mux_n(gb, is_step15, u_march, out_u_c))
        next_out_shade_all.append(fast_mux(gb, is_step15, shade_march, out_shade_c))

    next_out_px = fast_mux_n(gb, is_step15, px, out_px)
    next_out_py = fast_mux_n(gb, is_step15, py, out_py)
    next_out_ang = fast_mux_n(gb, is_step15, ang, out_ang)

    next_state_map: dict[str, list[int]] = {
        "step": next_step,
        "px": next_px,
        "py": next_py,
        "ang": next_ang,
        "mdx": next_mdx,
        "mdy": next_mdy,
        "hit_fctrl": next_hit_fctrl,
        "sh_fwd": next_sh_fwd,
        "sh_perp": next_sh_perp,
        "p_nbr9": next_p_nbr9,
        "out_px": next_out_px,
        "out_py": next_out_py,
        "out_ang": next_out_ang,
        "player_hp": next_player_hp,
        "player_ammo": next_player_ammo,
        "fire_anim": next_fire_anim,
        "hurt_flash": next_hurt_flash,
        "door0_open": next_door0_open,
        "door1_open": next_door1_open,
        "medkit_taken": next_medkit_taken,
        "level_win": next_level_win,
        "kills": next_kills,
        "tick_cnt": next_tick_cnt,
        "rx": next_rx_all,
        "ry": next_ry_all,
        "prev_tx0": next_prev_tx0_all,
        "dist": next_dist_all,
        "tex": next_tex_all,
        "u": next_u_all,
        "shade": next_shade_all,
        "out_dist": next_out_dist_all,
        "out_tex": next_out_tex_all,
        "out_u": next_out_u_all,
        "out_shade": next_out_shade_all,
        **next_e_state,
    }

    output_signals: dict[str, list[int]] = {
        "out_dist": next_out_dist_all,
        "out_tex": next_out_tex_all,
        "out_u": next_out_u_all,
        "out_shade": next_out_shade_all,
        "out_px": next_out_px,
        "out_py": next_out_py,
        "out_ang": next_out_ang,
        "player_hp": next_player_hp,
        "player_ammo": next_player_ammo,
        "fire_anim": next_fire_anim,
        "hurt_flash": next_hurt_flash,
        "door0_open": next_door0_open,
        "door1_open": next_door1_open,
        "medkit_taken": next_medkit_taken,
        "level_win": next_level_win,
        "kills": next_kills,
        "tick_cnt": next_tick_cnt,
        "step": next_step,
    }
    for i in range(3):
        for field in ("x", "y", "hp", "hurt", "fire"):
            k = f"e{i}_{field}"
            output_signals[k] = next_e_state[k]

    init_output_values = {k: init[k] for k in output_signals}

    return gb.build(
        next_state_map=next_state_map,
        output_signals=output_signals,
        init_output_values=init_output_values,
        prune=True,
    )


def compile_e1m1_to_h264(
    world: E1M1World | None = None,
    num_cols: int = DEFAULT_NUM_COLS,
    width: int = 640,
    height: int = 432,
    loop_frames: int | None = None,
) -> VerilogH264Program:
    """Compile the real DOOM1.WAD E1M1: Hangar engine into a 2-frame DPB H.264 bitstream program."""
    netlist = build_e1m1_netlist(world=world, num_cols=num_cols)
    return compile_verilog_to_h264(
        netlist,
        width=width,
        height=height,
        loop_frames=loop_frames,
    )
