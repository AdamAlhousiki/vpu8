"""Sample Wireworld circuits (clock generator, diode, XOR gate, binary counter)."""
from __future__ import annotations

import numpy as np

from .engine import WW_COPPER, WW_EMPTY, WW_HEAD, WW_TAIL


def blank_grid(w: int, h: int) -> np.ndarray:
    return np.full((h, w), WW_EMPTY, dtype=np.uint8)


def draw_wire_h(grid: np.ndarray, x0: int, x1: int, y: int) -> None:
    lo, hi = min(x0, x1), max(x0, x1)
    grid[y, lo : hi + 1] = WW_COPPER


def draw_wire_v(grid: np.ndarray, x: int, y0: int, y1: int) -> None:
    lo, hi = min(y0, y1), max(y0, y1)
    grid[lo : hi + 1, x] = WW_COPPER


def add_clock_loop(grid: np.ndarray, x: int, y: int, width: int = 6, height: int = 3) -> None:
    """Place a rectangular copper clock loop with one circulating electron (head+tail)."""
    draw_wire_h(grid, x + 1, x + width - 2, y)
    draw_wire_h(grid, x + 1, x + width - 2, y + height - 1)
    draw_wire_v(grid, x, y + 1, y + height - 2)
    draw_wire_v(grid, x + width - 1, y + 1, y + height - 2)
    grid[y, x + 1] = WW_TAIL
    grid[y, x + 2] = WW_HEAD


def add_diode(grid: np.ndarray, x: int, y: int, forward: bool = True) -> None:
    """Place a 3x3 Wireworld diode along horizontal wire at (x..x+2, y-1..y+1)."""
    # Standard forward diode (left -> right):
    #   C C
    # C C . C
    #   C C
    grid[y - 1 : y + 2, x : x + 3] = WW_EMPTY
    if forward:
        grid[y, x] = WW_COPPER
        grid[y - 1, x + 1] = WW_COPPER
        grid[y, x + 1] = WW_COPPER
        grid[y + 1, x + 1] = WW_COPPER
        grid[y - 1, x + 2] = WW_COPPER
        grid[y + 1, x + 2] = WW_COPPER
    else:
        grid[y - 1, x] = WW_COPPER
        grid[y + 1, x] = WW_COPPER
        grid[y - 1, x + 1] = WW_COPPER
        grid[y, x + 1] = WW_COPPER
        grid[y + 1, x + 1] = WW_COPPER
        grid[y, x + 2] = WW_COPPER


def demo_circuit(w: int = 32, h: int = 16) -> np.ndarray:
    """Build a visual Wireworld demo with clocks, forward/reverse diodes, and an XOR."""
    g = blank_grid(w, h)
    # Top clock driving a long wire with a forward diode (passes electrons)
    add_clock_loop(g, 1, 1, width=6, height=3)
    draw_wire_h(g, 7, 14, 2)
    add_diode(g, 15, 2, forward=True)
    draw_wire_h(g, 18, w - 2, 2)

    # Second clock driving a reverse diode (blocks electrons)
    add_clock_loop(g, 1, 6, width=6, height=3)
    draw_wire_h(g, 7, 14, 7)
    add_diode(g, 15, 7, forward=False)
    draw_wire_h(g, 18, w - 2, 7)

    # Two out-of-phase clocks feeding an XOR gate
    add_clock_loop(g, 1, 11, width=6, height=3)
    draw_wire_h(g, 7, 14, 12)
    draw_wire_h(g, 14, 20, 12)
    return g
