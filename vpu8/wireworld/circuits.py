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


def add_xor_gate(grid: np.ndarray, x: int, y: int) -> None:
    """Place a leak-free 7x7 Wireworld XOR gate centered vertically at row `y` (cols `x..x+6`).

    Inputs arrive from the left at `(x, y - 3)` and `(x, y + 3)`.
    Output exits to the right at `(x + 6, y)`.
    Passes single pulses (`1^0=1`, `0^1=1`) with zero back-leakage and cancels
    simultaneous pulses (`1^1=0`).
    """
    pattern = (
        "CC.....",
        "..C....",
        ".CCCC..",
        ".C..CCC",
        ".CCCC..",
        "..C....",
        "CC.....",
    )
    grid[y - 3 : y + 4, x : x + 7] = WW_EMPTY
    for dy, row in enumerate(pattern):
        for dx, ch in enumerate(row):
            if ch == "C":
                grid[y - 3 + dy, x + dx] = WW_COPPER


def make_showcase_circuit(w: int = 64, h: int = 32) -> np.ndarray:
    """Build a 3-lane Wireworld showcase circuit with diodes and a live XOR gate.

    - Top lane (y=4): Fast period-10 clock -> Forward diode -> highway (passes pulses).
    - Middle lane (y=11): Period-10 clock -> Reverse diode -> highway (blocks pulses).
    - Bottom lane (y=19, 25 -> y=22): Period-12 and period-18 clocks feeding a real
      Wireworld XOR gate so single pulses pass (`1^0=1`, `0^1=1`) and simultaneous
      arrivals every 36 ticks cancel (`1^1=0`).
    """
    if w < 36 or h < 28:
        raise ValueError(f"make_showcase_circuit requires at least 36x28 grid, got {w}x{h}")
    g = blank_grid(w, h)

    # Top lane: fast clock (period 10) -> forward diode -> highway
    add_clock_loop(g, 2, 3, width=6, height=3)
    draw_wire_h(g, 8, 21, 4)
    add_diode(g, 22, 4, forward=True)
    draw_wire_h(g, 25, w - 3, 4)

    # Middle lane: clock (period 10) -> reverse diode (blocks all pulses)
    add_clock_loop(g, 2, 10, width=6, height=3)
    draw_wire_h(g, 8, 21, 11)
    add_diode(g, 22, 11, forward=False)
    draw_wire_h(g, 25, w - 3, 11)

    # Bottom lane: period-12 clock (y=19) and period-18 clock (y=25) -> XOR gate (y=22)
    add_clock_loop(g, 2, 18, width=7, height=3)
    draw_wire_h(g, 9, 21, 19)
    add_clock_loop(g, 2, 24, width=10, height=3)
    draw_wire_h(g, 12, 21, 25)
    add_xor_gate(g, 22, 22)
    draw_wire_h(g, 29, w - 3, 22)

    return g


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
