"""Classic Conway's Game of Life patterns (Glider, Gosper Glider Gun, Pulsar, LWSS)."""
from __future__ import annotations

import numpy as np

from .engine import LIFE_ALIVE, LIFE_DEAD


def blank_grid(w: int, h: int) -> np.ndarray:
    """Create an empty (h, w) Game of Life grid filled with LIFE_DEAD."""
    return np.full((h, w), LIFE_DEAD, dtype=np.uint8)


def _stamp_ascii(grid: np.ndarray, x: int, y: int, lines: list[str]) -> None:
    for dy, row in enumerate(lines):
        for dx, ch in enumerate(row):
            if ch != ".":
                grid[y + dy, x + dx] = LIFE_ALIVE


def add_glider(grid: np.ndarray, x: int, y: int) -> None:
    """Place a 3x3 glider travelling down-right (+x, +y) at top-left (x, y)."""
    _stamp_ascii(
        grid,
        x,
        y,
        [
            ".O.",
            "..O",
            "OOO",
        ],
    )


def add_gosper_glider_gun(grid: np.ndarray, x: int, y: int) -> None:
    """Place a 36x9 period-30 Gosper Glider Gun at top-left (x, y) firing down-right."""
    _stamp_ascii(
        grid,
        x,
        y,
        [
            "........................O...........",
            "......................O.O...........",
            "............OO......OO............OO",
            "...........O...O....OO............OO",
            "OO........O.....O...OO..............",
            "OO........O...O.OO....O.O...........",
            "..........O.....O.......O...........",
            "...........O...O....................",
            "............OO......................",
        ],
    )


def add_pulsar(grid: np.ndarray, x: int, y: int) -> None:
    """Place a 13x13 period-3 Pulsar oscillator at top-left (x, y)."""
    _stamp_ascii(
        grid,
        x,
        y,
        [
            "..OOO...OOO..",
            ".............",
            "O....O.O....O",
            "O....O.O....O",
            "O....O.O....O",
            "..OOO...OOO..",
            ".............",
            "..OOO...OOO..",
            "O....O.O....O",
            "O....O.O....O",
            "O....O.O....O",
            ".............",
            "..OOO...OOO..",
        ],
    )


def add_lwss(grid: np.ndarray, x: int, y: int) -> None:
    """Place a 5x4 Lightweight Spaceship travelling right (+x) at top-left (x, y)."""
    _stamp_ascii(
        grid,
        x,
        y,
        [
            ".OOOO",
            "O...O",
            "....O",
            "O..O.",
        ],
    )


def make_hdmi_life_world(w: int = 80, h: int = 48) -> np.ndarray:
    """Build a showcase Game of Life world with a Gosper Glider Gun and Pulsar oscillator.

    Placed with generous margin inside the 1-cell dead border so the Gosper Glider Gun
    emits multiple gliders cleanly across the screen for 100+ generations without colliding
    with the Pulsar or the clamped edges.
    """
    if w < 72 or h < 36:
        raise ValueError(f"make_hdmi_life_world requires at least 72x36 grid, got {w}x{h}")
    g = blank_grid(w, h)
    # Gosper Glider Gun in upper-left, firing gliders diagonally down-right
    add_gosper_glider_gun(g, 2, 2)
    # Period-3 Pulsar in upper-right, well clear of the down-right glider stream
    add_pulsar(g, w - 18, 4)
    return g
