"""NOR/NOT gate-level compiler for VPU-8 SUBLEQ processor with 2-frame DPB scheduling."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateOp:
    op: str  # "STATE_INIT", "NOT", "NOR"
    a: int = -1
    b: int = -1
    state_idx: int = -1  # non-negative if this node corresponds to a persistent state bit


class GateBuilder:
    """Builds a pure NOT/NOR combinational + state-transition netlist for 1 VPU-8 tick."""

    def __init__(self, num_state_bits: int) -> None:
        self.num_state_bits = num_state_bits
        self.nodes: list[GateOp] = []
        self.state_pos: list[int] = []
        self.state_neg: list[int] = []
        for s in range(num_state_bits):
            idx = len(self.nodes)
            self.nodes.append(GateOp(op="STATE_INIT", state_idx=s))
            self.state_pos.append(idx)
        # Level 1 negations are available for all state bits
        for s in range(num_state_bits):
            neg = self.not_(self.state_pos[s])
            self.state_neg.append(neg)
        self.const0: int | None = None
        self.const1: int | None = None

    def not_(self, a: int) -> int:
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOT", a=a))
        return idx

    def nor(self, a: int, b: int) -> int:
        if a == b:
            return self.not_(a)
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOR", a=a, b=b))
        return idx

    def or_(self, a: int, b: int) -> int:
        return self.not_(self.nor(a, b))

    def and_(self, a: int, b: int) -> int:
        return self.nor(self.not_(a), self.not_(b))

    def and_from_neg(self, neg_a: int, neg_b: int) -> int:
        return self.nor(neg_a, neg_b)

    def nand(self, a: int, b: int) -> int:
        return self.not_(self.and_(a, b))

    def xor(self, a: int, b: int) -> int:
        # a^b = (a & ~b) | (~a & b) = ~((~a | b) & (a | ~b)) ... using NOR:
        # u = NOR(a, b), v = NOR(~a, ~b) (= a&b), xor = NOR(u, v) !! Wait:
        # NOR(NOR(a,b), a&b) = ~( ~(a|b) | (a&b) ) = (a|b) & ~(a&b) = a^b!!
        u = self.nor(a, b)
        v = self.and_(a, b)
        return self.nor(u, v)

    def xnor(self, a: int, b: int) -> int:
        u = self.nor(a, b)      # ~a & ~b
        v = self.and_(a, b)     # a & b
        return self.or_(u, v)

    def mux(self, sel: int, if1: int, if0: int) -> int:
        # (sel & if1) | (~sel & if0)
        p1 = self.and_(sel, if1)
        p0 = self.nor(sel, self.not_(if0))
        return self.or_(p1, p0)

    def or_tree(self, bits: list[int]) -> int:
        cur = list(bits)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.or_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def and_tree(self, bits: list[int]) -> int:
        cur = list(bits)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.and_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def ripple_inc(self, bits: list[int]) -> list[int]:
        """Increment k-bit little-endian vector by 1 mod 2^k."""
        out: list[int] = []
        # Half-adder chain: bit 0 flips, carry = bit 0; bit i = bits[i] ^ carry, carry = bits[i] & carry
        out.append(self.not_(bits[0]))
        c = bits[0]
        for i in range(1, len(bits)):
            out.append(self.xor(bits[i], c))
            if i + 1 < len(bits):
                c = self.and_(bits[i], c)
        return out

    def add8(self, a: list[int], b: list[int], cin_is_one: bool = False) -> list[int]:
        """8-bit adder using 4+4 carry-select / Brent-Kung style for low depth."""
        # Prefix carry-lookahead (Kogge-Stone) for 8 bits:
        p = [self.xor(a[i], b[i]) for i in range(8)]
        g = [self.and_(a[i], b[i]) for i in range(8)]
        if cin_is_one:
            # Bit 0 incoming carry is 1 => g0_eff = g[0] | p[0], p0_eff = 0
            g[0] = self.or_(g[0], p[0])

        # Kogge-Stone stages d = 1, 2, 4
        G = list(g)
        P = list(p)
        for d in (1, 2, 4):
            nG = list(G)
            nP = list(P)
            for i in range(d, 8):
                nG[i] = self.or_(G[i], self.and_(P[i], G[i - d]))
                if i - d > 0:
                    nP[i] = self.and_(P[i], P[i - d])
            G, P = nG, nP

        # G[i] is now carry-out of bit i
        sums = [self.not_(p[0]) if cin_is_one else p[0]]
        for i in range(1, 8):
            sums.append(self.xor(p[i], G[i - 1]))
        return sums


@dataclass
class VPU8Netlist:
    mem_size: int
    t_bits: int
    state_layout: dict[str, list[int]]  # name -> list of state bit indices (LSB first)
    nodes: list[GateOp]
    next_state_nodes: list[int]         # length == num_state_bits
    tape_rotate_override: dict[int, int]  # state_idx -> source state_idx for non-head tape bytes

    def eval_tick(self, state_bits: list[int]) -> list[int]:
        """Pure gate-level evaluation of 1 tick (for fast verification before H.264 compilation)."""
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


def build_vpu8_netlist(mem_size: int = 128) -> VPU8Netlist:
    """Construct the complete NOR/NOT netlist for VPU-8 SUBLEQ."""
    if mem_size <= 0 or (mem_size & (mem_size - 1)) != 0 or mem_size > 256:
        raise ValueError("mem_size must be a power of 2 in 2..256")
    t_bits = (mem_size - 1).bit_length()

    layout: dict[str, list[int]] = {}
    idx = 0

    def alloc_reg(name: str, width: int) -> list[int]:
        nonlocal idx
        bits = list(range(idx, idx + width))
        layout[name] = bits
        idx += width
        return bits

    # Tape: mem_size * 8 bits (LSB first per byte)
    tape_bits = [alloc_reg(f"TAPE_{i}", 8) for i in range(mem_size)]
    pc_bits = alloc_reg("PC", 8)
    a_bits = alloc_reg("A", 8)
    b_bits = alloc_reg("B", 8)
    c_bits = alloc_reg("C", 8)
    vala_bits = alloc_reg("ValA", 8)
    t_bits_reg = alloc_reg("T", t_bits)
    s_bits = alloc_reg("S", 5)  # one-hot: S0=FETCH_A, S1=FETCH_B, S2=FETCH_C, S3=READ_A, S4=EXEC_WRITE_B

    gb = GateBuilder(idx)
    P = gb.state_pos
    head = [P[i] for i in tape_bits[0]]
    pc = [P[i] for i in pc_bits]
    a_reg = [P[i] for i in a_bits]
    b_reg = [P[i] for i in b_bits]
    c_reg = [P[i] for i in c_bits]
    vala = [P[i] for i in vala_bits]
    t_reg = [P[i] for i in t_bits_reg]
    s0, s1, s2, s3, s4 = [P[i] for i in s_bits]

    # is_fetch = S0 | S1 | S2 = ~(S3 | S4) because S0..S4 is one-hot
    is_fetch = gb.nor(s3, s4)

    # addr_sel[0..t_bits-1] = (is_fetch & PC) | (S3 & A) | (S4 & B)
    addr_sel: list[int] = []
    for i in range(t_bits):
        p_pc = gb.and_(is_fetch, pc[i])
        p_a = gb.and_(s3, a_reg[i])
        p_b = gb.and_(s4, b_reg[i])
        addr_sel.append(gb.or_(gb.or_(p_pc, p_a), p_b))

    # hit = (T == addr_sel)
    eq_bits = [gb.xnor(t_reg[i], addr_sel[i]) for i in range(t_bits)]
    hit = gb.and_tree(eq_bits)

    # Increment T and PC
    t_next = gb.ripple_inc(t_reg)
    pc_inc = gb.ripple_inc(pc)

    # Subtractor: Sub_Res = TAPE[0] - ValA = TAPE[0] + (~ValA) + 1
    not_vala = [gb.state_neg[i] for i in vala_bits]
    sub_res = gb.add8(head, not_vala, cin_is_one=True)

    # le_zero = (sub_res == 0) | sub_res[7]
    any_nonzero = gb.or_tree(sub_res)
    is_zero = gb.not_(any_nonzero)
    le_zero = gb.or_(is_zero, sub_res[7])

    # Control signals
    hit_s0 = gb.and_(hit, s0)
    hit_s1 = gb.and_(hit, s1)
    hit_s2 = gb.and_(hit, s2)
    hit_s3 = gb.and_(hit, s3)
    hit_s4 = gb.and_(hit, s4)
    do_pc_inc = gb.and_(hit, is_fetch)
    do_branch = gb.and_(hit_s4, le_zero)

    # Next register values
    next_state = [0] * idx

    # TAPE[0..mem_size-2] <= TAPE[1..mem_size-1]; TAPE[mem_size-1] <= MUX(hit_s4, sub_res, head)
    tape_rotate_override: dict[int, int] = {}
    for w in range(mem_size - 1):
        for bit in range(8):
            dst_s = tape_bits[w][bit]
            src_s = tape_bits[w + 1][bit]
            next_state[dst_s] = P[src_s]
            tape_rotate_override[dst_s] = src_s

    for bit in range(8):
        next_state[tape_bits[mem_size - 1][bit]] = gb.mux(hit_s4, sub_res[bit], head[bit])

    for bit in range(8):
        next_state[a_bits[bit]] = gb.mux(hit_s0, head[bit], a_reg[bit])
        next_state[b_bits[bit]] = gb.mux(hit_s1, head[bit], b_reg[bit])
        next_state[c_bits[bit]] = gb.mux(hit_s2, head[bit], c_reg[bit])
        next_state[vala_bits[bit]] = gb.mux(hit_s3, head[bit], vala[bit])
        pc_after_inc = gb.mux(do_pc_inc, pc_inc[bit], pc[bit])
        next_state[pc_bits[bit]] = gb.mux(do_branch, c_reg[bit], pc_after_inc)

    for bit in range(t_bits):
        next_state[t_bits_reg[bit]] = t_next[bit]

    # One-hot FSM S0..S4 rotates on hit: S_next[k] = MUX(hit, S[(k-1)%5], S[k])
    s_list = [s0, s1, s2, s3, s4]
    for k in range(5):
        next_state[s_bits[k]] = gb.mux(hit, s_list[(k - 1) % 5], s_list[k])

    return VPU8Netlist(
        mem_size=mem_size,
        t_bits=t_bits,
        state_layout=layout,
        nodes=gb.nodes,
        next_state_nodes=next_state,
        tape_rotate_override=tape_rotate_override,
    )
