"""VPU-8 programmable SUBLEQ computer inside H.264 video silicon."""
from .cluster import VPU8ClusterProgram, compile_vpu8_cluster
from .floorplan import VPU8Program, compile_vpu8_program
from .netlist import VPU8Netlist, build_vpu8_netlist
from .subleq import (
    SubleqBuilder,
    make_counter_program,
    make_decrypt_program,
    make_fibonacci_program,
    make_mini_fib_program,
    run_subleq,
    subleq_step,
)

__all__ = [
    "SubleqBuilder",
    "VPU8ClusterProgram",
    "VPU8Netlist",
    "VPU8Program",
    "build_vpu8_netlist",
    "compile_vpu8_cluster",
    "compile_vpu8_program",
    "make_counter_program",
    "make_decrypt_program",
    "make_fibonacci_program",
    "make_mini_fib_program",
    "run_subleq",
    "subleq_step",
]
