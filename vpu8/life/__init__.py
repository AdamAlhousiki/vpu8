"""Conway's Game of Life GPU compiler & classic patterns."""
from .engine import LIFE_ALIVE, LIFE_DEAD, LifeProgram, build_life_program, life_step_ref
from .patterns import (
    add_glider,
    add_gosper_glider_gun,
    add_lwss,
    add_pulsar,
    blank_grid,
    make_hdmi_life_world,
)

__all__ = [
    "LIFE_ALIVE",
    "LIFE_DEAD",
    "LifeProgram",
    "add_glider",
    "add_gosper_glider_gun",
    "add_lwss",
    "add_pulsar",
    "blank_grid",
    "build_life_program",
    "life_step_ref",
    "make_hdmi_life_world",
]
