"""General sequential NOT/NOR gate-level netlist and synthesis helpers for H.264 silicon."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GateOp:
    """Single node in a pure sequential NOT/NOR netlist.

    Node kinds:
      - "STATE_INIT": persistent register flip-flop bit (indexed by `state_idx`)
      - "INPUT_PIN": external live input bit injected via Frame 1 I_PCM (indexed by `pin_idx`)
      - "NOT": unary NOT of node `a`
      - "NOR": binary NOR of nodes `a` and `b`
    """

    op: str
    a: int = -1
    b: int = -1
    state_idx: int = -1
    pin_idx: int = -1


@dataclass
class CircuitNetlist:
    """General-purpose sequential NOT/NOR circuit netlist."""

    name: str
    nodes: list[GateOp]
    state_signals: dict[str, list[int]]      # reg name -> state_idx list (LSB first)
    input_signals: dict[str, list[int]]      # input port name -> pin_idx list (LSB first)
    output_signals: dict[str, list[int]]     # output port name -> node IDs (LSB first)
    next_state_nodes: list[int]              # length == num_state_bits
    init_bits: list[int]                     # length == num_state_bits (0 or 1)
    init_output_values: dict[str, int] = field(default_factory=dict)
    const1_state_idx: int = 0

    @property
    def num_state_bits(self) -> int:
        return len(self.next_state_nodes)

    @property
    def num_inputs(self) -> int:
        return sum(len(v) for v in self.input_signals.values())

    @property
    def num_gates(self) -> int:
        return sum(1 for n in self.nodes if n.op in ("NOT", "NOR"))

    def gate_counts(self) -> dict[str, int]:
        counts = {"STATE_INIT": 0, "INPUT_PIN": 0, "NOT": 0, "NOR": 0}
        for n in self.nodes:
            counts[n.op] = counts.get(n.op, 0) + 1
        return counts

    def pack_inputs(self, input_values: dict[str, int] | list[int] | None) -> list[int]:
        """Convert named input dict or flat bit list into a list of length num_inputs."""
        if input_values is None:
            return [0] * self.num_inputs
        if isinstance(input_values, list):
            if len(input_values) != self.num_inputs:
                raise ValueError(f"Expected {self.num_inputs} input bits, got {len(input_values)}")
            return [1 if b else 0 for b in input_values]
        bits = [0] * self.num_inputs
        for port, pin_ids in self.input_signals.items():
            val = int(input_values.get(port, 0))
            for bit_i, p_idx in enumerate(pin_ids):
                bits[p_idx] = (val >> bit_i) & 1
        return bits

    def decode_state(self, state_bits: list[int]) -> dict[str, int]:
        """Decode state_bits into {reg_name: int_value} (excluding internal __const1__)."""
        out: dict[str, int] = {}
        for name, s_list in self.state_signals.items():
            if name == "__const1__":
                continue
            v = 0
            for i, s_idx in enumerate(s_list):
                if state_bits[s_idx]:
                    v |= 1 << i
            out[name] = v
        return out

    def eval_tick(
        self,
        state_bits: list[int],
        input_bits: dict[str, int] | list[int] | None = None,
    ) -> tuple[list[int], dict[str, int]]:
        """Pure-Python gate-level evaluation of 1 clock tick.

        Returns (next_state_bits, output_values).
        """
        in_bits = self.pack_inputs(input_bits)
        vals = [0] * len(self.nodes)
        for i, op in enumerate(self.nodes):
            if op.op == "STATE_INIT":
                vals[i] = 1 if state_bits[op.state_idx] else 0
            elif op.op == "INPUT_PIN":
                vals[i] = 1 if in_bits[op.pin_idx] else 0
            elif op.op == "NOT":
                vals[i] = 1 - vals[op.a]
            elif op.op == "NOR":
                vals[i] = 1 if (vals[op.a] == 0 and vals[op.b] == 0) else 0
            else:
                raise ValueError(f"Unknown GateOp: {op.op}")

        next_state = [vals[n] for n in self.next_state_nodes]
        outputs: dict[str, int] = {}
        for port, node_ids in self.output_signals.items():
            v = 0
            for bit_i, nid in enumerate(node_ids):
                if vals[nid]:
                    v |= 1 << bit_i
            outputs[port] = v
        return next_state, outputs


class GateBuilder:
    """Sequential NOT/NOR gate builder with constant folding, double-NOT elimination, and CSE."""

    def __init__(self, name: str = "top") -> None:
        self.name = name
        self.nodes: list[GateOp] = []
        self.state_signals: dict[str, list[int]] = {}
        self.input_signals: dict[str, list[int]] = {}
        self.state_pos: list[int] = []
        self.input_pos: list[int] = []
        self.init_bits: list[int] = []

        self._not_cache: dict[int, int] = {}
        self._nor_cache: dict[tuple[int, int], int] = {}

        # Dedicated state bit 0 = __const1__ initialized to 1 (next_state = itself).
        # Its canonical negation is const0 (always available in the 2-frame DPB!).
        c1_bits = self.add_state("__const1__", 1, init_val=1)
        self.const1: int = c1_bits[0]
        self.const0: int = self._raw_not(self.const1)
        self._not_cache[self.const1] = self.const0
        self._not_cache[self.const0] = self.const1

    def _raw_not(self, a: int) -> int:
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOT", a=a))
        return idx

    def add_state(self, name: str, width: int, init_val: int = 0) -> list[int]:
        """Allocate `width` persistent state flip-flop bits (LSB first) and return their node IDs."""
        if name in self.state_signals:
            raise ValueError(f"Duplicate state signal {name}")
        s_indices: list[int] = []
        node_ids: list[int] = []
        for i in range(width):
            s_idx = len(self.state_pos)
            nid = len(self.nodes)
            self.nodes.append(GateOp(op="STATE_INIT", state_idx=s_idx))
            self.state_pos.append(nid)
            self.init_bits.append((init_val >> i) & 1)
            s_indices.append(s_idx)
            node_ids.append(nid)
        self.state_signals[name] = s_indices
        return node_ids

    def add_input(self, name: str, width: int) -> list[int]:
        """Allocate `width` live input pins (LSB first) and return their node IDs."""
        if name in self.input_signals:
            raise ValueError(f"Duplicate input signal {name}")
        p_indices: list[int] = []
        node_ids: list[int] = []
        for _ in range(width):
            p_idx = len(self.input_pos)
            nid = len(self.nodes)
            self.nodes.append(GateOp(op="INPUT_PIN", pin_idx=p_idx))
            self.input_pos.append(nid)
            p_indices.append(p_idx)
            node_ids.append(nid)
        self.input_signals[name] = p_indices
        return node_ids

    def const_bits(self, value: int, width: int) -> list[int]:
        """Return a `width`-bit constant vector (LSB first)."""
        return [self.const1 if ((value >> i) & 1) else self.const0 for i in range(width)]

    # --- Primitive gates with constant folding + CSE ---

    def not_(self, a: int) -> int:
        if a == self.const0:
            return self.const1
        if a == self.const1:
            return self.const0
        if a in self._not_cache:
            return self._not_cache[a]
        # Double-negation elimination: NOT(NOT(x)) == x
        op_a = self.nodes[a]
        if op_a.op == "NOT":
            return op_a.a
        idx = self._raw_not(a)
        self._not_cache[a] = idx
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
        # Complementary inputs: NOR(x, ~x) == 0
        if (self.nodes[a].op == "NOT" and self.nodes[a].a == b) or (
            self.nodes[b].op == "NOT" and self.nodes[b].a == a
        ):
            return self.const0
        if a > b:
            a, b = b, a
        key = (a, b)
        if key in self._nor_cache:
            return self._nor_cache[key]
        idx = len(self.nodes)
        self.nodes.append(GateOp(op="NOR", a=a, b=b))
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
        if (self.nodes[a].op == "NOT" and self.nodes[a].a == b) or (
            self.nodes[b].op == "NOT" and self.nodes[b].a == a
        ):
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
        if (self.nodes[a].op == "NOT" and self.nodes[a].a == b) or (
            self.nodes[b].op == "NOT" and self.nodes[b].a == a
        ):
            return self.const0
        return self.nor(self.not_(a), self.not_(b))

    def nand(self, a: int, b: int) -> int:
        return self.not_(self.and_(a, b))

    def xor(self, a: int, b: int) -> int:
        if a == b:
            return self.const0
        if a == self.const0:
            return b
        if b == self.const0:
            return a
        if a == self.const1:
            return self.not_(b)
        if b == self.const1:
            return self.not_(a)
        if (self.nodes[a].op == "NOT" and self.nodes[a].a == b) or (
            self.nodes[b].op == "NOT" and self.nodes[b].a == a
        ):
            return self.const1
        u = self.nor(a, b)
        v = self.and_(a, b)
        return self.nor(u, v)

    def xnor(self, a: int, b: int) -> int:
        if a == b:
            return self.const1
        if a == self.const0:
            return self.not_(b)
        if b == self.const0:
            return self.not_(a)
        if a == self.const1:
            return b
        if b == self.const1:
            return a
        if (self.nodes[a].op == "NOT" and self.nodes[a].a == b) or (
            self.nodes[b].op == "NOT" and self.nodes[b].a == a
        ):
            return self.const0
        u = self.nor(a, b)
        v = self.and_(a, b)
        return self.or_(u, v)

    def mux(self, sel: int, if1: int, if0: int) -> int:
        if if1 == if0:
            return if1
        if sel == self.const1:
            return if1
        if sel == self.const0:
            return if0
        if if1 == self.const1 and if0 == self.const0:
            return sel
        if if1 == self.const0 and if0 == self.const1:
            return self.not_(sel)
        if if1 == self.const1:
            return self.or_(sel, if0)
        if if0 == self.const0:
            return self.and_(sel, if1)
        if if1 == self.const0:
            return self.nor(sel, self.not_(if0))
        if if0 == self.const1:
            return self.or_(self.not_(sel), if1)
        p1 = self.and_(sel, if1)
        p0 = self.nor(sel, self.not_(if0))
        return self.or_(p1, p0)

    # --- Multi-bit vector helpers (LSB first) ---

    def fit_width(self, bits: list[int], width: int) -> list[int]:
        if len(bits) == width:
            return list(bits)
        if len(bits) > width:
            return list(bits[:width])
        return list(bits) + [self.const0] * (width - len(bits))

    def not_n(self, a: list[int]) -> list[int]:
        return [self.not_(b) for b in a]

    def and_n(self, a: list[int], b: list[int]) -> list[int]:
        w = max(len(a), len(b))
        aa, bb = self.fit_width(a, w), self.fit_width(b, w)
        return [self.and_(aa[i], bb[i]) for i in range(w)]

    def or_n(self, a: list[int], b: list[int]) -> list[int]:
        w = max(len(a), len(b))
        aa, bb = self.fit_width(a, w), self.fit_width(b, w)
        return [self.or_(aa[i], bb[i]) for i in range(w)]

    def xor_n(self, a: list[int], b: list[int]) -> list[int]:
        w = max(len(a), len(b))
        aa, bb = self.fit_width(a, w), self.fit_width(b, w)
        return [self.xor(aa[i], bb[i]) for i in range(w)]

    def mux_n(self, sel: int, if1: list[int], if0: list[int]) -> list[int]:
        w = max(len(if1), len(if0))
        a1, a0 = self.fit_width(if1, w), self.fit_width(if0, w)
        return [self.mux(sel, a1[i], a0[i]) for i in range(w)]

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

    def xor_tree(self, bits: list[int]) -> int:
        if not bits:
            return self.const0
        cur = list(bits)
        while len(cur) > 1:
            nxt: list[int] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.xor(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def add_n(self, a: list[int], b: list[int], cin: int | None = None) -> list[int]:
        """N-bit unsigned adder using Kogge-Stone prefix carry-lookahead (low depth)."""
        w = max(len(a), len(b))
        if w == 0:
            return []
        aa = self.fit_width(a, w)
        bb = self.fit_width(b, w)
        c0 = self.const0 if cin is None else cin

        p = [self.xor(aa[i], bb[i]) for i in range(w)]
        g = [self.and_(aa[i], bb[i]) for i in range(w)]

        # Incorporate cin into bit 0: carry out of bit 0 is g[0] | (p[0] & c0)
        G = list(g)
        P = list(p)
        G[0] = self.or_(g[0], self.and_(p[0], c0))

        # Kogge-Stone prefix stages d = 1, 2, 4, ...
        d = 1
        while d < w:
            nG = list(G)
            nP = list(P)
            for i in range(d, w):
                nG[i] = self.or_(G[i], self.and_(P[i], G[i - d]))
                if i - d > 0:
                    nP[i] = self.and_(P[i], P[i - d])
            G, P = nG, nP
            d <<= 1

        sums = [self.xor(p[0], c0)]
        for i in range(1, w):
            sums.append(self.xor(p[i], G[i - 1]))
        return sums

    def sub_n(self, a: list[int], b: list[int]) -> list[int]:
        """N-bit unsigned subtractor: a - b = a + (~b) + 1."""
        w = max(len(a), len(b))
        aa = self.fit_width(a, w)
        bb = self.fit_width(b, w)
        return self.add_n(aa, self.not_n(bb), cin=self.const1)

    def eq_n(self, a: list[int], b: list[int]) -> int:
        w = max(len(a), len(b))
        aa = self.fit_width(a, w)
        bb = self.fit_width(b, w)
        return self.and_tree([self.xnor(aa[i], bb[i]) for i in range(w)])

    def neq_n(self, a: list[int], b: list[int]) -> int:
        w = max(len(a), len(b))
        aa = self.fit_width(a, w)
        bb = self.fit_width(b, w)
        return self.or_tree([self.xor(aa[i], bb[i]) for i in range(w)])

    def lt_u_n(self, a: list[int], b: list[int]) -> int:
        """Unsigned a < b using balanced O(log N)-depth comparator tree."""
        w = max(len(a), len(b))
        if w == 0:
            return self.const0
        aa = self.fit_width(a, w)
        bb = self.fit_width(b, w)

        # Leaf tuples: (lt_bit, eq_bit) from LSB to MSB
        cur: list[tuple[int, int]] = [
            (self.nor(aa[i], self.not_(bb[i])), self.xnor(aa[i], bb[i]))
            for i in range(w)
        ]
        while len(cur) > 1:
            nxt: list[tuple[int, int]] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    lt_lo, eq_lo = cur[i]
                    lt_hi, eq_hi = cur[i + 1]
                    lt = self.or_(lt_hi, self.and_(eq_hi, lt_lo))
                    eq = self.and_(eq_hi, eq_lo)
                    nxt.append((lt, eq))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0][0]

    def le_u_n(self, a: list[int], b: list[int]) -> int:
        """Unsigned a <= b == ~(b < a)."""
        return self.not_(self.lt_u_n(b, a))

    def gt_u_n(self, a: list[int], b: list[int]) -> int:
        """Unsigned a > b == (b < a)."""
        return self.lt_u_n(b, a)

    def ge_u_n(self, a: list[int], b: list[int]) -> int:
        """Unsigned a >= b == ~(a < b)."""
        return self.not_(self.lt_u_n(a, b))

    def shift_left_const(self, a: list[int], amount: int) -> list[int]:
        w = len(a)
        if amount <= 0:
            return list(a)
        if amount >= w:
            return [self.const0] * w
        return [self.const0] * amount + list(a[: w - amount])

    def shift_right_const(self, a: list[int], amount: int) -> list[int]:
        w = len(a)
        if amount <= 0:
            return list(a)
        if amount >= w:
            return [self.const0] * w
        return list(a[amount:]) + [self.const0] * amount

    def shift_left_var(self, a: list[int], sh: list[int]) -> list[int]:
        cur = list(a)
        for bit_i, s_bit in enumerate(sh):
            step = 1 << bit_i
            if step >= len(cur):
                shifted = [self.const0] * len(cur)
            else:
                shifted = self.shift_left_const(cur, step)
            cur = self.mux_n(s_bit, shifted, cur)
        return cur

    def shift_right_var(self, a: list[int], sh: list[int]) -> list[int]:
        cur = list(a)
        for bit_i, s_bit in enumerate(sh):
            step = 1 << bit_i
            if step >= len(cur):
                shifted = [self.const0] * len(cur)
            else:
                shifted = self.shift_right_const(cur, step)
            cur = self.mux_n(s_bit, shifted, cur)
        return cur

    def build(
        self,
        next_state_map: dict[str, list[int]],
        output_signals: dict[str, list[int]],
        init_output_values: dict[str, int] | None = None,
        prune: bool = True,
    ) -> CircuitNetlist:
        """Finalize and optionally dead-code-prune into a CircuitNetlist."""
        num_state = len(self.state_pos)
        next_state_nodes = list(self.state_pos)  # default: hold value (including __const1__)
        for name, s_indices in self.state_signals.items():
            if name == "__const1__":
                next_state_nodes[s_indices[0]] = self.const1
                continue
            if name in next_state_map:
                ns_bits = self.fit_width(next_state_map[name], len(s_indices))
                for s_idx, nid in zip(s_indices, ns_bits):
                    next_state_nodes[s_idx] = nid

        nodes = list(self.nodes)
        out_sigs = {k: list(v) for k, v in output_signals.items()}

        if prune:
            keep = set(self.state_pos) | set(self.input_pos) | {self.const0}
            stack: list[int] = list(next_state_nodes)
            for nlist in out_sigs.values():
                stack.extend(nlist)
            while stack:
                nid = stack.pop()
                if nid in keep:
                    continue
                keep.add(nid)
                op = nodes[nid]
                if op.a >= 0:
                    stack.append(op.a)
                if op.b >= 0:
                    stack.append(op.b)

            remap: dict[int, int] = {}
            new_nodes: list[GateOp] = []
            for old_id, op in enumerate(nodes):
                if old_id not in keep:
                    continue
                new_id = len(new_nodes)
                remap[old_id] = new_id
                new_nodes.append(
                    GateOp(
                        op=op.op,
                        a=remap[op.a] if op.a >= 0 else -1,
                        b=remap[op.b] if op.b >= 0 else -1,
                        state_idx=op.state_idx,
                        pin_idx=op.pin_idx,
                    )
                )
            nodes = new_nodes
            next_state_nodes = [remap[n] for n in next_state_nodes]
            out_sigs = {k: [remap[n] for n in v] for k, v in out_sigs.items()}

        return CircuitNetlist(
            name=self.name,
            nodes=nodes,
            state_signals={k: list(v) for k, v in self.state_signals.items()},
            input_signals={k: list(v) for k, v in self.input_signals.items()},
            output_signals=out_sigs,
            next_state_nodes=next_state_nodes,
            init_bits=list(self.init_bits),
            init_output_values=dict(init_output_values) if init_output_values else {},
            const1_state_idx=0,
        )
