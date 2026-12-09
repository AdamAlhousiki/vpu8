"""Resonant Bit-Serial 32-Bit RISC-V (RV32E) Processor compiled to 640x480 H.264."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vpu8.cpu.netlist import GateOp
from vpu8.h264 import (
    MacroblockSpec,
    PPSConfig,
    PRED_BI,
    PRED_L0,
    PredWeightTable,
    SLICE_B,
    SPSConfig,
    SliceSpec,
    Sub8x8Pred,
    build_stream,
    encode_frame_slices,
    encode_idr_ipcm_frame,
    ref_mod_offsets,
    weight_entry,
)

# One-hot FSM state indices
S_FETCH = 0
S_WAIT0_EXEC = 1
S_EXEC = 2
S_SHIFT = 3
S_MEM_WAIT = 4
S_WAIT0_WB = 5
S_WB = 6
S_HALT = 7

STATE_NAMES = (
    "FETCH",
    "WAIT0_EXEC",
    "EXEC",
    "SHIFT",
    "MEM_WAIT",
    "WAIT0_WB",
    "WB",
    "HALT",
)


class RV32GateBuilder:
    """Pure NOT/NOR gate builder with CSE, double-negation folding, and constant folding."""

    def __init__(self, num_state_bits: int, const1_state_idx: int) -> None:
        self.num_state_bits = num_state_bits
        self.nodes: list[GateOp] = []
        self.state_pos: list[int] = []
        self.state_neg: list[int] = []
        self._not_cache: dict[int, int] = {}
        self._nor_cache: dict[tuple[int, int], int] = {}

        for s in range(num_state_bits):
            idx = len(self.nodes)
            self.nodes.append(GateOp(op="STATE_INIT", state_idx=s))
            self.state_pos.append(idx)

        for s in range(num_state_bits):
            idx = len(self.nodes)
            self.nodes.append(GateOp(op="NOT", a=self.state_pos[s]))
            self.state_neg.append(idx)
            self._not_cache[self.state_pos[s]] = idx
            self._not_cache[idx] = self.state_pos[s]

        self.const1: int = self.state_pos[const1_state_idx]
        self.const0: int = self.state_neg[const1_state_idx]

    def not_(self, a: int) -> int:
        if a in self._not_cache:
            return self._not_cache[a]
        op = self.nodes[a]
        if op.op == "NOT":
            return op.a
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOT", a=a))
        self._not_cache[a] = idx
        self._not_cache[idx] = a
        return idx

    def nor(self, a: int, b: int) -> int:
        if a == self.const1 or b == self.const1:
            return self.const0
        if a == self.const0:
            return self.not_(b)
        if b == self.const0:
            return self.not_(a)
        if a == b:
            return self.not_(a)
        if self._not_cache.get(a) == b:
            return self.const0
        key = (a, b) if a < b else (b, a)
        hit = self._nor_cache.get(key)
        if hit is not None:
            return hit
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOR", a=key[0], b=key[1]))
        self._nor_cache[key] = idx
        return idx

    def or_(self, a: int, b: int) -> int:
        if a == self.const1 or b == self.const1:
            return self.const1
        if a == self.const0:
            return b
        if b == self.const0:
            return a
        if a == b:
            return a
        if self._not_cache.get(a) == b:
            return self.const1
        return self.not_(self.nor(a, b))

    def and_(self, a: int, b: int) -> int:
        if a == self.const0 or b == self.const0:
            return self.const0
        if a == self.const1:
            return b
        if b == self.const1:
            return a
        if a == b:
            return a
        if self._not_cache.get(a) == b:
            return self.const0
        return self.nor(self.not_(a), self.not_(b))

    def xor(self, a: int, b: int) -> int:
        if a == self.const0:
            return b
        if b == self.const0:
            return a
        if a == self.const1:
            return self.not_(b)
        if b == self.const1:
            return self.not_(a)
        if a == b:
            return self.const0
        if self._not_cache.get(a) == b:
            return self.const1
        u = self.nor(a, b)
        v = self.and_(a, b)
        return self.nor(u, v)

    def xnor(self, a: int, b: int) -> int:
        return self.not_(self.xor(a, b))

    def mux(self, sel: int, if1: int, if0: int) -> int:
        if sel == self.const1:
            return if1
        if sel == self.const0:
            return if0
        if if1 == if0:
            return if1
        if if1 == self.const1 and if0 == self.const0:
            return sel
        if if1 == self.const0 and if0 == self.const1:
            return self.not_(sel)
        if if1 == self.const0:
            return self.nor(sel, self.not_(if0))
        if if0 == self.const0:
            return self.and_(sel, if1)
        if if1 == self.const1:
            return self.or_(sel, if0)
        if if0 == self.const1:
            return self.or_(self.not_(sel), if1)
        p1 = self.and_(sel, if1)
        p0 = self.nor(sel, self.not_(if0))
        return self.or_(p1, p0)

    def or_tree(self, bits: list[int]) -> int:
        if not bits:
            return self.const0
        cur = list(bits)
        while len(cur) > 1:
            nxt: list[int] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.or_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def and_tree(self, bits: list[int]) -> int:
        if not bits:
            return self.const1
        cur = list(bits)
        while len(cur) > 1:
            nxt: list[int] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.and_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def decode_one_hot(self, bits: list[int]) -> list[int]:
        """Balanced 1-of-(2^k) decoder for k in 1..5."""
        k = len(bits)
        if k == 1:
            return [self.not_(bits[0]), bits[0]]
        if k == 2:
            b0, b1 = bits
            nb0, nb1 = self.not_(b0), self.not_(b1)
            return [
                self.and_(nb0, nb1),
                self.and_(b0, nb1),
                self.and_(nb0, b1),
                self.and_(b0, b1),
            ]
        mid = k // 2
        lo = self.decode_one_hot(bits[:mid])
        hi = self.decode_one_hot(bits[mid:])
        out: list[int] = []
        for h in hi:
            for l in lo:
                out.append(self.and_(h, l))
        return out

    def inc_with_carry(self, bits: list[int]) -> tuple[list[int], int]:
        out: list[int] = [self.not_(bits[0])]
        c = bits[0]
        for i in range(1, len(bits)):
            out.append(self.xor(bits[i], c))
            c = self.and_(bits[i], c)
        return out, c

    def dec(self, bits: list[int]) -> list[int]:
        """Decrement k-bit little-endian vector by 1 mod 2^k."""
        out: list[int] = [self.not_(bits[0])]
        br = self.not_(bits[0])
        for i in range(1, len(bits)):
            out.append(self.xor(bits[i], br))
            if i + 1 < len(bits):
                br = self.and_(self.not_(bits[i]), br)
        return out

    def add_ripple(self, a: list[int], b: list[int]) -> list[int]:
        out: list[int] = []
        c = self.const0
        for i in range(len(a)):
            axb = self.xor(a[i], b[i])
            out.append(self.xor(axb, c))
            if i + 1 < len(a):
                c = self.or_(self.and_(a[i], b[i]), self.and_(c, axb))
        return out

    def eq_vec(self, a: list[int], b: list[int]) -> int:
        return self.and_tree([self.xnor(ai, bi) for ai, bi in zip(a, b)])

    def full_adder(self, a: int, b: int, cin: int) -> tuple[int, int]:
        axb = self.xor(a, b)
        s = self.xor(axb, cin)
        cout = self.or_(self.and_(a, b), self.and_(cin, axb))
        return s, cout


@dataclass
class RV32Netlist:
    num_words: int
    state_layout: dict[str, list[int]]
    nodes: list[GateOp]
    next_state_nodes: list[int]
    rotate_override: dict[int, int]

    @property
    def num_state_bits(self) -> int:
        return len(self.next_state_nodes)

    @property
    def num_comb_gates(self) -> int:
        """Number of combinational NOT/NOR gates (excluding STATE_INIT and canonical state_neg)."""
        return len(self.nodes) - 2 * self.num_state_bits

    @property
    def tape_rotate_override(self) -> dict[int, int]:
        return self.rotate_override

    def make_initial_state(self, program_words: list[int]) -> list[int]:
        if len(program_words) != self.num_words:
            raise ValueError(f"Expected {self.num_words} words, got {len(program_words)}")
        bits = [0] * self.num_state_bits
        for w, val in enumerate(program_words):
            for b, s_idx in enumerate(self.state_layout[f"RAM_{w}"]):
                bits[s_idx] = (val >> b) & 1
        bits[self.state_layout["STATE"][S_FETCH]] = 1
        bits[self.state_layout["CONST1"][0]] = 1
        return bits

    def eval_tick(self, state_bits: list[int]) -> list[int]:
        """Pure gate-level evaluation of 1 clock tick."""
        vals = [0] * len(self.nodes)
        for i, op in enumerate(self.nodes):
            if op.op == "STATE_INIT":
                vals[i] = state_bits[op.state_idx]
            elif op.op == "NOT":
                vals[i] = 1 - vals[op.a]
            elif op.op == "NOR":
                vals[i] = 1 if (vals[op.a] == 0 and vals[op.b] == 0) else 0
            else:
                raise ValueError(op.op)
        return [vals[n] for n in self.next_state_nodes]

    def decode_state(self, state_bits: list[int]) -> tuple[list[int], list[int], dict[str, int]]:
        """Un-rotate RAM and X1..X15 using T and return (ram_words, regs_16, meta_dict)."""
        def read_reg(name: str) -> int:
            v = 0
            for b, s_idx in enumerate(self.state_layout[name]):
                if state_bits[s_idx]:
                    v |= 1 << b
            return v

        t = read_reg("T")
        pc_w = read_reg("PC_W")
        ir = read_reg("IR")
        state_oh = read_reg("STATE")
        halted = read_reg("HALTED")
        aux5 = read_reg("AUX5")
        mem_buf = read_reg("MEM_BUF")

        n = self.num_words
        ram = [0] * n
        for w in range(n):
            val = read_reg(f"RAM_{w}")
            ram[(t + w) % n] = val

        regs = [0] * 16
        for r in range(1, 16):
            v = 0
            for b, s_idx in enumerate(self.state_layout[f"X{r}"]):
                if state_bits[s_idx]:
                    v |= 1 << ((t + b) & 31)
            regs[r] = v

        meta = {
            "PC": pc_w << 2,
            "PC_W": pc_w,
            "IR": ir,
            "T": t,
            "STATE": state_oh,
            "HALTED": halted,
            "AUX5": aux5,
            "MEM_BUF": mem_buf,
        }
        return ram, regs, meta


def _prune_netlist(
    num_state: int,
    nodes: list[GateOp],
    next_state: list[int],
    rotate_override: dict[int, int],
) -> tuple[list[GateOp], list[int]]:
    """Keep all STATE_INIT (0..N-1), canonical state_neg (N..2N-1), and reachable combinational nodes."""
    keep = [False] * len(nodes)
    for i in range(2 * num_state):
        keep[i] = True

    stack: list[int] = []
    for s in range(num_state):
        if s not in rotate_override:
            nid = next_state[s]
            if not keep[nid]:
                keep[nid] = True
                stack.append(nid)

    while stack:
        nid = stack.pop()
        op = nodes[nid]
        for inp in (op.a, op.b):
            if inp >= 0 and not keep[inp]:
                keep[inp] = True
                stack.append(inp)

    old_to_new: dict[int, int] = {}
    new_nodes: list[GateOp] = []
    for old_id, op in enumerate(nodes):
        if not keep[old_id]:
            continue
        new_id = len(new_nodes)
        old_to_new[old_id] = new_id
        if op.op == "STATE_INIT":
            new_nodes.append(op)
        elif op.op == "NOT":
            new_nodes.append(GateOp(op="NOT", a=old_to_new[op.a]))
        elif op.op == "NOR":
            new_nodes.append(GateOp(op="NOR", a=old_to_new[op.a], b=old_to_new[op.b]))
        else:
            raise ValueError(op.op)

    new_next = [old_to_new[n] for n in next_state]
    return new_nodes, new_next


def build_rv32_netlist(num_words: int = 32) -> RV32Netlist:
    """Build the pure NOT/NOR gate-level netlist for the resonant bit-serial RV32E processor."""
    if num_words != 32:
        raise ValueError("Resonant period-32 RV32E core requires num_words=32 (128 bytes RAM)")

    layout: dict[str, list[int]] = {}
    idx = 0

    def alloc_reg(name: str, width: int) -> list[int]:
        nonlocal idx
        bits = list(range(idx, idx + width))
        layout[name] = bits
        idx += width
        return bits

    # 1. Unified 32 x 32-bit RAM (1,024 bits)
    ram_bits = [alloc_reg(f"RAM_{w}", 32) for w in range(num_words)]
    # 2. 15 x 32-bit RISC-V registers X1..X15 (480 bits; x0 hardwired to 0)
    x_bits = [alloc_reg(f"X{r}", 32) for r in range(1, 16)]
    # 3. Core registers
    ir_bits = alloc_reg("IR", 32)
    mem_buf_bits = alloc_reg("MEM_BUF", 32)
    t_bits = alloc_reg("T", 5)
    pc_w_bits = alloc_reg("PC_W", 5)
    aux5_bits = alloc_reg("AUX5", 5)
    carry_bit = alloc_reg("CARRY", 1)[0]
    eq_acc_bit = alloc_reg("EQ_ACC", 1)[0]
    halted_bit = alloc_reg("HALTED", 1)[0]
    state_bits = alloc_reg("STATE", 8)
    const1_bit = alloc_reg("CONST1", 1)[0]

    gb = RV32GateBuilder(idx, const1_state_idx=const1_bit)
    P = gb.state_pos

    ram0 = [P[i] for i in ram_bits[0]]
    x_lsb = [P[x_bits[r - 1][0]] for r in range(1, 16)]  # X1[0] .. X15[0]
    ir = [P[i] for i in ir_bits]
    mem_buf = [P[i] for i in mem_buf_bits]
    t_reg = [P[i] for i in t_bits]
    pc_w = [P[i] for i in pc_w_bits]
    aux5 = [P[i] for i in aux5_bits]
    carry = P[carry_bit]
    eq_acc = P[eq_acc_bit]
    halted = P[halted_bit]
    st = [P[i] for i in state_bits]
    s_fetch, s_wait0_exec, s_exec, s_shift, s_mem_wait, s_wait0_wb, s_wb, s_halt = st

    # ------------------------------------------------------------------
    # Period-32 Resonant Counter T & One-Hot Decode
    # ------------------------------------------------------------------
    t_next, _ = gb.inc_with_carry(t_reg)
    t_oh = gb.decode_one_hot(t_reg)  # 32 one-hot lines: t_oh[0] .. t_oh[31]
    t_is_0 = t_oh[0]
    t_is_31 = t_oh[31]

    # T >= 11: bits 11..31 = (T >= 16) | (T[3] & (T[2] | (T[1] & T[0])))
    t_ge_11 = gb.or_(
        t_reg[4],
        gb.and_(t_reg[3], gb.or_(t_reg[2], gb.and_(t_reg[1], t_reg[0]))),
    )

    # ------------------------------------------------------------------
    # Opcode & Instruction Field Decoding (from IR)
    # ------------------------------------------------------------------
    # Decode IR[6:2] (op5 = opcode >> 2)
    op2, op3, op4, op5, op6 = ir[2], ir[3], ir[4], ir[5], ir[6]
    nop2, nop3, nop4, nop5, nop6 = (
        gb.not_(op2), gb.not_(op3), gb.not_(op4), gb.not_(op5), gb.not_(op6)
    )
    # 2-bit & 3-bit shared predecodes for IR[6:2]
    is_lui    = gb.and_tree([nop6,  op5,  op4, nop3,  op2])  # 0x37 (01101)
    is_auipc  = gb.and_tree([nop6, nop5,  op4, nop3,  op2])  # 0x17 (00101)
    is_jal    = gb.and_tree([ op6,  op5, nop4,  op3,  op2])  # 0x6F (11011)
    is_jalr   = gb.and_tree([ op6,  op5, nop4, nop3,  op2])  # 0x67 (11001)
    is_branch = gb.and_tree([ op6,  op5, nop4, nop3, nop2])  # 0x63 (11000)
    is_load   = gb.and_tree([nop6, nop5, nop4, nop3, nop2])  # 0x03 (00000)
    is_store  = gb.and_tree([nop6,  op5, nop4, nop3, nop2])  # 0x23 (01000)
    is_op_imm = gb.and_tree([nop6, nop5,  op4, nop3, nop2])  # 0x13 (00100)
    is_op_reg = gb.and_tree([nop6,  op5,  op4, nop3, nop2])  # 0x33 (01100)

    is_u_type = gb.or_(is_lui, is_auipc)
    is_alu_op = gb.or_(is_op_imm, is_op_reg)
    is_jal_any = gb.or_(is_jal, is_jalr)
    is_mem = gb.or_(is_load, is_store)

    # funct3 = IR[14:12]
    f3_oh = gb.decode_one_hot([ir[12], ir[13], ir[14]])
    f3_0, f3_1, f3_2, f3_3, f3_4, f3_5, f3_6, f3_7 = f3_oh
    f7_5 = ir[30]

    is_shift = gb.and_(is_alu_op, gb.or_(f3_1, f3_5))
    is_shift_left = f3_1
    is_sra = gb.and_(f3_5, f7_5)
    is_slt_any = gb.and_(is_alu_op, gb.or_(f3_2, f3_3))
    is_xor = gb.and_(is_alu_op, f3_4)
    is_or  = gb.and_(is_alu_op, f3_6)
    is_and = gb.and_(is_alu_op, f3_7)
    is_sub_alu = gb.or_tree([
        gb.and_tree([is_op_reg, f3_0, f7_5]),
        is_slt_any,
        is_branch,
    ])
    use_imm = gb.or_tree([is_op_imm, is_load, is_store, is_u_type, is_jalr])
    writes_rd_in_exec = gb.or_tree([
        is_u_type,
        is_jal_any,
        gb.and_(is_alu_op, gb.nor(is_shift, is_slt_any)),
    ])

    # System instruction detection on RAM_0 during FETCH (opcode 0x73 -> op5 = 11100)
    fetched_is_sys = gb.and_tree([
        ram0[6], ram0[5], ram0[4], gb.not_(ram0[3]), gb.not_(ram0[2])
    ])

    # ------------------------------------------------------------------
    # Register File Read Muxes (x0 hardwired 0; x1..x15 from X[r][0])
    # ------------------------------------------------------------------
    rs1_oh = gb.decode_one_hot(ir[15:19])  # RV32E: 4-bit register index
    rs2_oh = gb.decode_one_hot(ir[20:24])
    rd_oh = gb.decode_one_hot(ir[7:11])

    rs1_bit = gb.or_tree([gb.and_(rs1_oh[r], x_lsb[r - 1]) for r in range(1, 16)])
    rs2_bit = gb.or_tree([gb.and_(rs2_oh[r], x_lsb[r - 1]) for r in range(1, 16)])

    # ------------------------------------------------------------------
    # Bit-Serial Immediate Generator at bit index T (I / S / U formats)
    # ------------------------------------------------------------------
    use_imm_u = is_u_type
    use_imm_i = gb.or_tree([is_op_imm, is_load, is_jalr])
    use_imm_s = is_store
    use_rs2 = gb.or_(is_op_reg, is_branch)

    # Low 5 bits: S-type uses IR[7:11], I-type uses IR[20:24]
    imm_is_lo_i = gb.or_tree([gb.and_(t_oh[b], ir[20 + b]) for b in range(5)])
    imm_is_lo_s = gb.or_tree([gb.and_(t_oh[b], ir[7 + b]) for b in range(5)])
    imm_is_hi = gb.or_tree(
        [gb.and_(t_oh[b], ir[20 + b]) for b in range(5, 11)]
        + [gb.and_(t_ge_11, ir[31])]
    )
    imm_i_bit = gb.or_(imm_is_lo_i, imm_is_hi)
    imm_s_bit = gb.or_(imm_is_lo_s, imm_is_hi)
    imm_u_bit = gb.or_tree([gb.and_(t_oh[b], ir[b]) for b in range(12, 32)])

    # ------------------------------------------------------------------
    # PC & PC+4 Bit-Serial Readout + 5-bit Parallel Target Adders
    # ------------------------------------------------------------------
    pc_w_inc, pc_w_inc_carry = gb.inc_with_carry(pc_w)

    # pc_bit(T): PC = {25'b0, PC_W[4:0], 2'b00}
    pc_bit = gb.or_tree([gb.and_(t_oh[2 + i], pc_w[i]) for i in range(5)])
    # pc_plus4_bit(T): PC + 4 = {24'b0, pc_w_inc_carry, pc_w_inc[4:0], 2'b00}
    pc_plus4_bit = gb.or_tree(
        [gb.and_(t_oh[2 + i], pc_w_inc[i]) for i in range(5)]
        + [gb.and_(t_oh[7], pc_w_inc_carry)]
    )

    # 5-bit parallel adder for BRANCH (imm_b[6:2]) and JAL (imm_j[6:2])
    imm_b_w = [ir[9], ir[10], ir[11], ir[25], ir[26]]
    imm_j_w = [ir[22], ir[23], ir[24], ir[25], ir[26]]
    imm_bj_w = [gb.mux(is_jal, imm_j_w[i], imm_b_w[i]) for i in range(5)]
    pc_w_bj = gb.add_ripple(pc_w, imm_bj_w)

    # ------------------------------------------------------------------
    # 1-Bit Serial 32-Bit ALU & Comparison Flags
    # ------------------------------------------------------------------
    # alu_a = AUIPC ? pc_bit : (LUI ? 0 : rs1_bit)
    alu_a = gb.or_(
        gb.and_(is_auipc, pc_bit),
        gb.and_(gb.nor(is_auipc, is_lui), rs1_bit),
    )
    # Mutually-exclusive 4-way one-hot select for alu_b (shallow depth)
    alu_b = gb.or_tree([
        gb.and_(use_rs2, rs2_bit),
        gb.and_(use_imm_i, imm_i_bit),
        gb.and_(use_imm_s, imm_s_bit),
        gb.and_(use_imm_u, imm_u_bit),
    ])
    b_eff = gb.xor(alu_b, is_sub_alu)
    cin = gb.mux(t_is_0, is_sub_alu, carry)
    sum_bit, cout = gb.full_adder(alu_a, b_eff, cin)

    # Exact 32-bit EQ / LT / LTU flags (valid at T == 31)
    ab_diff = gb.xor(rs1_bit, alu_b)
    eq_in = gb.mux(t_is_0, gb.const1, eq_acc)
    eq_next = gb.and_(eq_in, gb.not_(ab_diff))

    ltu_final = gb.not_(cout)
    # lt_final = ab_diff ? rs1_bit : ~cout; ~lt_final = ab_diff ? ~rs1_bit : cout
    lt_diff_part = gb.and_(ab_diff, rs1_bit)
    ge_diff_part = gb.and_(ab_diff, gb.not_(rs1_bit))
    ab_same = gb.not_(ab_diff)
    lt_final = gb.or_(lt_diff_part, gb.and_(ab_same, ltu_final))
    ge_final = gb.or_(ge_diff_part, gb.and_(ab_same, cout))
    slt_res = gb.or_(gb.and_(f3_3, ltu_final), gb.and_(gb.not_(f3_3), lt_final))

    # Parallel 6-way branch condition (one-hot funct3, minimal depth after cout)
    br_eq_or_ne = gb.or_(gb.and_(f3_0, eq_next), gb.and_(f3_1, gb.not_(eq_next)))
    br_lt_ge = gb.or_(gb.and_(f3_4, lt_final), gb.and_(f3_5, ge_final))
    br_ltu_geu = gb.or_(gb.and_(f3_6, ltu_final), gb.and_(f3_7, cout))
    br_cond = gb.or_tree([br_eq_or_ne, br_lt_ge, br_ltu_geu])
    take_branch = gb.and_(is_branch, br_cond)

    # Parallel 1-hot writeback bit during S_EXEC vs S_WB
    logic_xor = gb.xor(rs1_bit, alu_b)
    logic_or  = gb.or_(rs1_bit, alu_b)
    logic_and = gb.and_(rs1_bit, alu_b)
    is_sum_wb = gb.not_(gb.or_tree([is_and, is_or, is_xor, is_jal_any]))
    non_sum_wb = gb.or_tree([
        gb.and_(is_and, logic_and),
        gb.and_(is_or, logic_or),
        gb.and_(is_xor, logic_xor),
        gb.and_(is_jal_any, pc_plus4_bit),
    ])
    exec_wb_bit = gb.or_(gb.and_(is_sum_wb, sum_bit), non_sum_wb)
    wb_bit = gb.or_(gb.and_(s_wb, mem_buf[0]), gb.and_(s_exec, exec_wb_bit))

    # ------------------------------------------------------------------
    # FSM Conditions & Control Strobes
    # ------------------------------------------------------------------
    t_eq_pc_w = gb.eq_vec(t_reg, pc_w)
    t_eq_aux5 = gb.eq_vec(t_reg, aux5)
    aux5_is_zero = gb.not_(gb.or_tree(aux5))
    aux5_is_one = gb.and_tree([
        aux5[0], gb.not_(aux5[1]), gb.not_(aux5[2]), gb.not_(aux5[3]), gb.not_(aux5[4])
    ])

    fetch_hit = gb.and_(s_fetch, t_eq_pc_w)
    fetch_ok = gb.and_(fetch_hit, gb.not_(fetched_is_sys))
    fetch_halt = gb.and_(fetch_hit, fetched_is_sys)

    exec_done = gb.and_(s_exec, t_is_31)
    shift_done = gb.and_(s_shift, aux5_is_one)
    mem_hit = gb.and_(s_mem_wait, t_eq_aux5)
    do_sw = gb.and_(mem_hit, is_store)
    do_lw_latch = gb.and_(mem_hit, is_load)
    wb_done = gb.and_(s_wb, t_is_31)

    do_reg_wb = gb.or_(gb.and_(s_exec, writes_rd_in_exec), s_wb)

    # ------------------------------------------------------------------
    # One-Hot FSM Next State
    # ------------------------------------------------------------------
    exec_to_slt_wb = gb.and_(exec_done, is_slt_any)
    exec_to_shift_wb = gb.and_tree([exec_done, is_shift, aux5_is_zero])
    exec_to_shift = gb.and_tree([exec_done, is_shift, gb.not_(aux5_is_zero)])
    exec_to_mem = gb.and_(exec_done, is_mem)
    exec_to_fetch = gb.and_(exec_done, gb.not_(gb.or_tree([is_slt_any, is_shift, is_mem])))

    s_fetch_next = gb.or_tree([
        gb.and_(s_fetch, gb.not_(fetch_hit)),
        exec_to_fetch,
        do_sw,
        wb_done,
    ])
    s_wait0_exec_next = gb.or_tree([
        gb.and_(fetch_ok, gb.not_(t_is_31)),
        gb.and_(s_wait0_exec, gb.not_(t_is_31)),
    ])
    s_exec_next = gb.or_tree([
        gb.and_(fetch_ok, t_is_31),
        gb.and_(s_wait0_exec, t_is_31),
        gb.and_(s_exec, gb.not_(t_is_31)),
    ])
    s_shift_next = gb.or_tree([
        exec_to_shift,
        gb.and_(s_shift, gb.not_(aux5_is_one)),
    ])
    s_mem_wait_next = gb.or_tree([
        exec_to_mem,
        gb.and_(s_mem_wait, gb.not_(t_eq_aux5)),
    ])
    s_wait0_wb_next = gb.or_tree([
        gb.and_(shift_done, gb.not_(t_is_31)),
        gb.and_(do_lw_latch, gb.not_(t_is_31)),
        gb.and_(s_wait0_wb, gb.not_(t_is_31)),
    ])
    s_wb_next = gb.or_tree([
        exec_to_slt_wb,
        exec_to_shift_wb,
        gb.and_(shift_done, t_is_31),
        gb.and_(do_lw_latch, t_is_31),
        gb.and_(s_wait0_wb, t_is_31),
        gb.and_(s_wb, gb.not_(t_is_31)),
    ])
    s_halt_next = gb.or_(s_halt, fetch_halt)

    # ------------------------------------------------------------------
    # Assemble Next-State Vector & Free Motion-Vector Rotation Overrides
    # ------------------------------------------------------------------
    next_state = [0] * idx
    rotate_override: dict[int, int] = {}

    # 1. RAM[0..30] <= RAM[1..31] (FREE motion vectors, ZERO NOR gates!)
    for w in range(num_words - 1):
        for b in range(32):
            dst_s = ram_bits[w][b]
            src_s = ram_bits[w + 1][b]
            next_state[dst_s] = P[src_s]
            rotate_override[dst_s] = src_s

    # RAM[31] <= do_sw ? MEM_BUF : RAM[0]
    for b in range(32):
        next_state[ram_bits[num_words - 1][b]] = gb.mux(do_sw, mem_buf[b], ram0[b])

    # 2. X1..X15[0..30] <= X1..X15[1..31] (FREE motion vectors, ZERO NOR gates!)
    for r in range(1, 16):
        rbits = x_bits[r - 1]
        for b in range(31):
            dst_s = rbits[b]
            src_s = rbits[b + 1]
            next_state[dst_s] = P[src_s]
            rotate_override[dst_s] = src_s
        wb_r = gb.and_(do_reg_wb, rd_oh[r])
        next_state[rbits[31]] = gb.mux(wb_r, wb_bit, P[rbits[0]])

    # 3. IR <= fetch_hit ? RAM[0] : IR
    for b in range(32):
        next_state[ir_bits[b]] = gb.mux(fetch_hit, ram0[b], ir[b])

    # 4. MEM_BUF next state (parallel 1-hot mux for shallow depth)
    mb_shift_left = gb.and_(s_shift, is_shift_left)
    mb_shift_right = gb.or_tree([
        gb.and_(s_shift, gb.not_(is_shift_left)),
        s_wb,
        gb.and_(s_exec, gb.or_(is_store, is_shift)),
    ])
    mb_hold = gb.not_(gb.or_tree([mb_shift_right, mb_shift_left, exec_to_slt_wb, do_lw_latch]))
    mb_sr_in31 = gb.or_tree([
        gb.and_tree([s_shift, is_sra, mem_buf[31]]),
        gb.and_tree([s_exec, is_store, rs2_bit]),
        gb.and_tree([s_exec, is_shift, rs1_bit]),
    ])

    for b in range(32):
        sr_src = mem_buf[b + 1] if b < 31 else mb_sr_in31
        sl_src = mem_buf[b - 1] if b > 0 else gb.const0
        terms = [
            gb.and_(mb_hold, mem_buf[b]),
            gb.and_(mb_shift_right, sr_src),
            gb.and_(mb_shift_left, sl_src),
            gb.and_(do_lw_latch, ram0[b]),
        ]
        if b == 0:
            terms.append(gb.and_(exec_to_slt_wb, slt_res))
        next_state[mem_buf_bits[b]] = gb.or_tree(terms)

    # 5. T <= (T + 1) & 31
    for b in range(5):
        next_state[t_bits[b]] = t_next[b]

    # 6. PC_W: compute non-branch next PC in parallel, mux branch target at final stage
    do_take_br = gb.and_(exec_done, take_branch)
    for b in range(5):
        pc_non_br = gb.mux(is_jalr, aux5[b], gb.mux(is_jal, pc_w_bj[b], pc_w_inc[b]))
        pc_base = gb.mux(exec_done, pc_non_br, pc_w[b])
        next_state[pc_w_bits[b]] = gb.mux(do_take_br, pc_w_bj[b], pc_base)

    # 7. AUX5: captures shamt (T=0..4) or mem/jalr word addr (T=2..6) in S_EXEC, decrements in S_SHIFT
    aux5_dec = gb.dec(aux5)
    cap_shamt_en = gb.and_(s_exec, is_shift)
    cap_addr_en = gb.and_(s_exec, gb.or_(is_mem, is_jalr))
    for k in range(5):
        val = aux5[k]
        val = gb.mux(s_shift, aux5_dec[k], val)
        val = gb.mux(gb.and_(cap_shamt_en, t_oh[k]), alu_b, val)
        val = gb.mux(gb.and_(cap_addr_en, t_oh[k + 2]), sum_bit, val)
        next_state[aux5_bits[k]] = val

    # 8. Flags, FSM, CONST1
    next_state[carry_bit] = cout
    next_state[eq_acc_bit] = eq_next
    next_state[halted_bit] = gb.or_(halted, fetch_halt)
    for k, sn in enumerate((
        s_fetch_next,
        s_wait0_exec_next,
        s_exec_next,
        s_shift_next,
        s_mem_wait_next,
        s_wait0_wb_next,
        s_wb_next,
        s_halt_next,
    )):
        next_state[state_bits[k]] = sn
    next_state[const1_bit] = gb.const1

    pruned_nodes, pruned_next = _prune_netlist(idx, gb.nodes, next_state, rotate_override)

    return RV32Netlist(
        num_words=num_words,
        state_layout=layout,
        nodes=pruned_nodes,
        next_state_nodes=pruned_next,
        rotate_override=rotate_override,
    )


# ---------------------------------------------------------------------------
# 640x480 H.264 2-Frame DPB Compiler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RV32Program:
    netlist: RV32Netlist
    sps: SPSConfig
    pps: PPSConfig
    width: int
    height: int
    cell_size: int  # 8 pixels
    loop_frames: int
    max_comb_level: int
    peak_cells: int
    total_cells: int
    loop_bytes: bytes
    state_coords: dict[int, tuple[int, int]]  # state_idx -> (gx, gy) in 8x8 cell coords

    def boot_frame(self, program_words: list[int], color_tint: bool = True) -> bytes:
        """Render initial RV32E RAM + registers into Frame 0 I_PCM (black=0, gray=127)."""
        bits = self.netlist.make_initial_state(program_words)
        y = np.zeros((self.height, self.width), dtype=np.uint8)
        for s_idx, bit in enumerate(bits):
            gx, gy = self.state_coords[s_idx]
            y[gy * 8 : (gy + 1) * 8, gx * 8 : (gx + 1) * 8] = 127 if bit else 0

        cb = None
        cr = None
        if color_tint:
            cb = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8)
            cr = np.full((self.height // 2, self.width // 2), 128, dtype=np.uint8)
            for name, s_list in self.netlist.state_layout.items():
                if name.startswith("RAM_"):
                    c_cb, c_cr = (146, 112)   # cyan-ish: unified RAM
                elif name.startswith("X"):
                    c_cb, c_cr = (106, 148)   # amber-ish: RV32E register file
                else:
                    c_cb, c_cr = (118, 114)   # emerald-ish: PC / IR / FSM / ALU state
                for s_idx in s_list:
                    gx, gy = self.state_coords[s_idx]
                    cb[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cb
                    cr[gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = c_cr

        return encode_idr_ipcm_frame(self.sps, y, cb_plane=cb, cr_plane=cr, frame_num=0, poc_lsb=0)

    def full_stream(self, program_words: list[int], ticks: int, color_tint: bool = True) -> bytes:
        return build_stream(
            self.sps,
            self.pps,
            [self.boot_frame(program_words, color_tint=color_tint)],
        ) + (self.loop_bytes * ticks)

    def read_state_from_y(self, y: np.ndarray) -> tuple[list[int], list[int], dict[str, int]]:
        """Decode un-rotated 32-word RAM, 16 RV32E registers, and meta dict from a decoded Y plane."""
        bits = [0] * self.netlist.num_state_bits
        for s_idx in range(self.netlist.num_state_bits):
            gx, gy = self.state_coords[s_idx]
            if int(y[gy * 8 + 4, gx * 8 + 4]) >= 64:
                bits[s_idx] = 1
        return self.netlist.decode_state(bits)


def _schedule_rv32_cells(
    netlist: RV32Netlist,
    width: int,
    height: int,
    loop_frames: int | None = None,
) -> tuple[
    dict[int, tuple[int, int]],
    list[dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]]],
    int,
    int,
    int,
    int,
]:
    """Schedule RV32Netlist onto 8x8 cells using 2-frame DPB ping-pong scheduling."""
    if width % 16 != 0 or (height % 16 != 0 and (width, height) != (1920, 1080)):
        raise ValueError("Width/height must be multiples of 16 (or 1920x1080)")

    w8 = width // 8
    h8 = (height + 15) // 16 * 2
    total_cells = w8 * h8
    num_state = netlist.num_state_bits

    if num_state >= total_cells:
        raise ValueError(f"Frame {width}x{height} ({total_cells} cells) too small for {num_state} state bits")

    state_coords: dict[int, tuple[int, int]] = {}
    for s_idx in range(num_state):
        state_coords[s_idx] = (s_idx % w8, s_idx // w8)

    # Canonical state_neg sits at node IDs num_state .. 2*num_state - 1
    state_neg_to_s: dict[int, int] = {}
    for s_idx in range(num_state):
        nid = num_state + s_idx
        op = netlist.nodes[nid]
        assert op.op == "NOT" and netlist.nodes[op.a].op == "STATE_INIT" and netlist.nodes[op.a].state_idx == s_idx
        state_neg_to_s[nid] = s_idx

    scratch_start_cell = ((num_state + w8 - 1) // w8) * w8

    # ASAP levels
    level: dict[int, int] = {}
    for nid, op in enumerate(netlist.nodes):
        if op.op == "STATE_INIT":
            level[nid] = 0
        elif nid in state_neg_to_s:
            level[nid] = 1
        elif op.op == "NOT":
            level[nid] = level[op.a] + 1
        elif op.op == "NOR":
            level[nid] = max(level[op.a], level[op.b]) + 1
        else:
            raise ValueError(op.op)

    non_rot_states = [s for s in range(num_state) if s not in netlist.rotate_override]
    max_comb_level = max(level[netlist.next_state_nodes[s]] for s in non_rot_states)
    min_k = max_comb_level + 2
    K = ((min_k + 15) // 16) * 16
    if loop_frames is not None:
        if loop_frames < min_k or loop_frames % 16 != 0:
            raise ValueError(f"loop_frames={loop_frames} must be multiple of 16 and >= {min_k}")
        K = loop_frames

    def is_persistent_state(nid: int) -> bool:
        return nid < 2 * num_state

    gates_at_frame: dict[int, list[int]] = {f: [] for f in range(1, K)}
    for nid in range(2 * num_state, len(netlist.nodes)):
        gates_at_frame[level[nid]].append(nid)

    max_use: dict[int, int] = {}
    for nid in range(2 * num_state, len(netlist.nodes)):
        op = netlist.nodes[nid]
        f_g = level[nid]
        for inp in (op.a, op.b):
            if inp >= 2 * num_state:
                max_use[inp] = max(max_use.get(inp, 0), f_g)
    for s in non_rot_states:
        ns = netlist.next_state_nodes[s]
        if ns >= 2 * num_state:
            max_use[ns] = max(max_use.get(ns, 0), K - 1)

    frame_cells: list[dict[tuple[int, int], tuple[int, int, tuple[int, int], int, tuple[int, int]]]] = [
        {} for _ in range(K + 1)
    ]
    wire_hist: dict[tuple[int, int], tuple[int, tuple[int, int]]] = {}
    latest_wire_f: dict[int, int] = {}

    def resolve_wire(f: int, nid: int, want_parity: int) -> tuple[int, tuple[int, int]]:
        if nid < num_state:
            gx, gy = state_coords[nid]
            want_odd = want_parity & 1
            if ((f - 1) & 1) == want_odd:
                return 1, (gx, gy)
            assert f >= 2 and ((f - 2) & 1) == want_odd
            return 2, (gx, gy)
        if nid < 2 * num_state:
            s_idx = state_neg_to_s[nid]
            gx, gy = state_coords[s_idx]
            want_odd = (want_parity ^ 1) & 1
            if ((f - 1) & 1) == want_odd:
                return 1, (gx, gy)
            assert f >= 2 and ((f - 2) & 1) == want_odd
            return 2, (gx, gy)

        for age in (1, 2):
            if (nid, f - age) in wire_hist:
                par, xy = wire_hist[(nid, f - age)]
                if par == want_parity:
                    return age, xy
        raise AssertionError(f"Wire {nid} (want_parity={want_parity}) not available at frame {f}")

    peak_cells = num_state
    for f in range(1, K):
        cell_cursor = scratch_start_cell

        def alloc_cell() -> tuple[int, int]:
            nonlocal cell_cursor
            if cell_cursor >= total_cells:
                raise RuntimeError(
                    f"Out of scratch cells at frame {f} ({cell_cursor}/{total_cells}) for {width}x{height}"
                )
            cx = cell_cursor % w8
            cy = cell_cursor // w8
            cell_cursor += 1
            return cx, cy

        for s_idx in range(num_state):
            dst_xy = state_coords[s_idx]
            frame_cells[f][dst_xy] = (PRED_L0, 1, dst_xy, 1, dst_xy)

        # Propagate live wires from f - 1
        for nid, lf in list(latest_wire_f.items()):
            if lf == f - 1 and f <= max_use.get(nid, 0):
                par, xy = wire_hist[(nid, lf)]
                dst_xy = alloc_cell()
                frame_cells[f][dst_xy] = (PRED_L0, 1, xy, 1, xy)
                wire_hist[(nid, f)] = (1 - par, dst_xy)
                latest_wire_f[nid] = f

        # Emit gates at ASAP frame f
        for nid in gates_at_frame[f]:
            op = netlist.nodes[nid]
            dst_xy = alloc_cell()
            if op.op == "NOT":
                a0, xy0 = resolve_wire(f, op.a, 0)
                frame_cells[f][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)
            else:
                a0, xy0 = resolve_wire(f, op.a, 0)
                a1, xy1 = resolve_wire(f, op.b, 0)
                frame_cells[f][dst_xy] = (PRED_BI, a0, xy0, a1, xy1)
            if max_use.get(nid, 0) >= f + 1:
                wire_hist[(nid, f)] = (0, dst_xy)
                latest_wire_f[nid] = f

        used_now = num_state + (cell_cursor - scratch_start_cell)
        if used_now > peak_cells:
            peak_cells = used_now

    # Frame K (even): latch updated next-state values (free MV rotate for rotate_override!)
    for s_idx in range(num_state):
        dst_xy = state_coords[s_idx]
        if s_idx in netlist.rotate_override:
            src_xy = state_coords[netlist.rotate_override[s_idx]]
            frame_cells[K][dst_xy] = (PRED_L0, 1, src_xy, 1, src_xy)
        else:
            ns = netlist.next_state_nodes[s_idx]
            a0, xy0 = resolve_wire(K, ns, 1)
            frame_cells[K][dst_xy] = (PRED_L0, a0, xy0, a0, xy0)

    return state_coords, frame_cells, K, max_comb_level, peak_cells, total_cells


def compile_rv32_to_h264(
    netlist: RV32Netlist,
    width: int = 640,
    height: int = 480,
    loop_frames: int | None = None,
) -> RV32Program:
    """Compile the RV32E netlist into a static looping 640x480 Main Profile L4.1 H.264 stream."""
    state_coords, frame_cells, K, max_comb_level, peak_cells, total_cells = _schedule_rv32_cells(
        netlist, width=width, height=height, loop_frames=loop_frames
    )

    sps = SPSConfig(width=width, height=height, max_num_ref_frames=2, level_idc=41)
    pps = PPSConfig(num_ref_idx_l0_default_active_minus1=1, num_ref_idx_l1_default_active_minus1=1)
    mb_w, mb_h = sps.mb_width, sps.mb_height

    frames_bytes: list[bytes] = []
    for f in range(1, K + 1):
        fn = f % 16
        cells = frame_cells[f]
        mbs: list[MacroblockSpec] = []
        n_refs = 1 if f == 1 else 2
        mods = ref_mod_offsets([1]) if f == 1 else ref_mod_offsets([1, 2])
        pwt = PredWeightTable(
            luma_log2_weight_denom=0,
            chroma_log2_weight_denom=0,
            l0=[weight_entry(-2, 127)] * n_refs,
            l1=[weight_entry(-2, 127)] * n_refs,
        )
        part_coords = ((0, 0), (1, 0), (0, 1), (1, 1))
        for my in range(mb_h):
            for mx in range(mb_w):
                parts: list[Sub8x8Pred] = []
                for px_off, py_off in part_coords:
                    gx = mx * 2 + px_off
                    gy = my * 2 + py_off
                    if (gx, gy) in cells:
                        mode, a0, (sx0, sy0), a1, (sx1, sy1) = cells[(gx, gy)]
                        mv0 = ((sx0 - gx) * 32, (sy0 - gy) * 32)
                        mv1 = ((sx1 - gx) * 32, (sy1 - gy) * 32)
                        parts.append(
                            Sub8x8Pred(mode=mode, ref_l0=a0 - 1, mv_l0=mv0, ref_l1=a1 - 1, mv_l1=mv1)
                        )
                    else:
                        parts.append(Sub8x8Pred(mode=PRED_L0, ref_l0=0, mv_l0=(0, 0)))
                mbs.append(MacroblockSpec(kind="B_8x8", parts=tuple(parts)))  # type: ignore[arg-type]

        sl = SliceSpec(
            first_mb=0,
            slice_type=SLICE_B,
            mbs=mbs,
            num_ref_l0=n_refs,
            num_ref_l1=n_refs,
            ref_pic_list_mod_l0=mods,
            ref_pic_list_mod_l1=mods,
            pred_weight_table=pwt,
        )
        frames_bytes.append(encode_frame_slices(sps, pps, [sl], frame_num=fn, poc_lsb=fn, nal_ref_idc=2))

    return RV32Program(
        netlist=netlist,
        sps=sps,
        pps=pps,
        width=width,
        height=height,
        cell_size=8,
        loop_frames=K,
        max_comb_level=max_comb_level,
        peak_cells=peak_cells,
        total_cells=total_cells,
        loop_bytes=b"".join(frames_bytes),
        state_coords=state_coords,
    )
