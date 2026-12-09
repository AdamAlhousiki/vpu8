"""Zero-dependency synthesizable Verilog RTL parser and NOR/NOT elaborator."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from .netlist import CircuitNetlist, GateBuilder


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_TOKEN_SPEC = [
    ("COMMENT_LINE", r"//[^\n]*"),
    ("COMMENT_BLK", r"/\*[\s\S]*?\*/"),
    ("WS", r"[ \t\r\n]+"),
    ("SIZED_NUM", r"\d+\s*'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ]+"),
    ("UNSIZED_BASE", r"'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ]+"),
    ("TICK_BIT", r"'[01]"),
    ("DEC_NUM", r"\d[\d_]*"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_$]*"),
    ("OP3", r"<<<|>>>"),
    ("OP2", r"<=|>=|==|!=|&&|\|\||<<|>>|~\^|\^~"),
    ("OP1", r"[+\-&|^~!<>=?:(){}\[\],;@*]"),
]
_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))

_KEYWORDS = {
    "module",
    "endmodule",
    "input",
    "output",
    "inout",
    "wire",
    "reg",
    "logic",
    "localparam",
    "parameter",
    "assign",
    "always",
    "posedge",
    "negedge",
    "begin",
    "end",
    "if",
    "else",
    "case",
    "endcase",
    "default",
    "initial",
    "or",
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    n = len(source)
    while pos < n:
        m = _TOKEN_RE.match(source, pos)
        if not m:
            snippet = source[pos : pos + 20].replace("\n", "\\n")
            raise SyntaxError(f"Unexpected Verilog character at offset {pos}: {snippet!r}")
        kind = m.lastgroup
        assert kind is not None
        val = m.group()
        pos = m.end()
        if kind in ("WS", "COMMENT_LINE", "COMMENT_BLK"):
            continue
        if kind == "IDENT" and val in _KEYWORDS:
            tokens.append(Token("KW", val, m.start()))
        elif kind in ("OP1", "OP2", "OP3"):
            tokens.append(Token("OP", val, m.start()))
        else:
            tokens.append(Token(kind, val, m.start()))
    tokens.append(Token("EOF", "", n))
    return tokens


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumLit:
    value: int
    width: int | None  # None if unsized
    fill_ones: bool = False  # True for `'1`


@dataclass(frozen=True)
class Ident:
    name: str


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: object


@dataclass(frozen=True)
class BinOp:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class Ternary:
    cond: object
    if_true: object
    if_false: object


@dataclass(frozen=True)
class IndexExpr:
    target: object
    index: object


@dataclass(frozen=True)
class SliceExpr:
    target: object
    hi: object
    lo: object


@dataclass(frozen=True)
class ConcatExpr:
    parts: list[object]  # MSB first (Verilog order)


@dataclass(frozen=True)
class RepeatExpr:
    count: object
    expr: object


@dataclass(frozen=True)
class BlockStmt:
    stmts: list[object]


@dataclass(frozen=True)
class AssignStmt:
    lhs: object
    rhs: object
    nonblocking: bool


@dataclass(frozen=True)
class IfStmt:
    cond: object
    then_stmt: object
    else_stmt: object | None


@dataclass(frozen=True)
class CaseStmt:
    expr: object
    items: list[tuple[list[object], object]]  # ([match_exprs], stmt)
    default_stmt: object | None


@dataclass
class SignalDecl:
    name: str
    direction: str | None = None  # "input", "output", None
    is_reg: bool = False
    range_expr: tuple[object, object] | None = None  # (msb_expr, lsb_expr)
    init_expr: object | None = None


@dataclass
class ModuleAST:
    name: str
    port_order: list[str] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)
    signals: dict[str, SignalDecl] = field(default_factory=dict)
    assigns: list[tuple[object, object]] = field(default_factory=list)
    initials: list[object] = field(default_factory=list)
    always_seq: list[tuple[str, object]] = field(default_factory=list)  # (clk_name, stmt)
    always_comb: list[object] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class VerilogParser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.i + offset
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def at(self, kind: str, value: str | None = None) -> bool:
        t = self.peek()
        if t.kind != kind:
            return False
        return value is None or t.value == value

    def eat(self, kind: str, value: str | None = None) -> Token:
        t = self.peek()
        if t.kind != kind or (value is not None and t.value != value):
            exp = f"{kind}({value})" if value else kind
            raise SyntaxError(f"Expected {exp}, got {t.kind}({t.value!r}) at offset {t.pos}")
        self.i += 1
        return t

    def match(self, kind: str, value: str | None = None) -> bool:
        if self.at(kind, value):
            self.i += 1
            return True
        return False

    def parse_module(self) -> ModuleAST:
        self.eat("KW", "module")
        name = self.eat("IDENT").value
        mod = ModuleAST(name=name)

        # Optional parameter header #( parameter ... )
        if self.at("OP", "#"):
            raise SyntaxError("Module #() parameter port list not needed; use localparam inside module")

        # Port list ( ... )
        if self.match("OP", "("):
            if not self.at("OP", ")"):
                cur_dir: str | None = None
                cur_reg = False
                cur_range: tuple[object, object] | None = None
                while True:
                    if self.at("KW", "input") or self.at("KW", "output"):
                        cur_dir = self.eat("KW").value
                        cur_reg = False
                        if self.match("KW", "reg") or self.match("KW", "logic"):
                            cur_reg = True
                        elif self.match("KW", "wire"):
                            cur_reg = False
                        cur_range = self.parse_opt_range()
                    elif self.match("KW", "reg") or self.match("KW", "logic"):
                        cur_reg = True
                        cur_range = self.parse_opt_range()
                    elif self.match("KW", "wire"):
                        cur_reg = False
                        cur_range = self.parse_opt_range()

                    pname = self.eat("IDENT").value
                    init_expr = None
                    if self.match("OP", "="):
                        init_expr = self.parse_expr()
                    mod.port_order.append(pname)
                    if cur_dir is not None:
                        mod.signals[pname] = SignalDecl(
                            name=pname,
                            direction=cur_dir,
                            is_reg=cur_reg,
                            range_expr=cur_range,
                            init_expr=init_expr,
                        )
                    if not self.match("OP", ","):
                        break
            self.eat("OP", ")")
        self.eat("OP", ";")

        # Body items
        while not self.at("KW", "endmodule") and not self.at("EOF"):
            self._parse_module_item(mod)
        self.eat("KW", "endmodule")
        return mod

    def parse_opt_range(self) -> tuple[object, object] | None:
        if not self.match("OP", "["):
            return None
        msb = self.parse_expr()
        self.eat("OP", ":")
        lsb = self.parse_expr()
        self.eat("OP", "]")
        return (msb, lsb)

    def _parse_module_item(self, mod: ModuleAST) -> None:
        t = self.peek()
        if t.kind == "KW" and t.value in ("localparam", "parameter"):
            self.eat("KW")
            _ = self.parse_opt_range()
            while True:
                pname = self.eat("IDENT").value
                self.eat("OP", "=")
                mod.params[pname] = self.parse_expr()
                if not self.match("OP", ","):
                    break
            self.eat("OP", ";")
            return

        if t.kind == "KW" and t.value in ("input", "output", "wire", "reg", "logic"):
            direction: str | None = None
            is_reg = False
            if t.value in ("input", "output"):
                direction = self.eat("KW").value
                if self.match("KW", "reg") or self.match("KW", "logic"):
                    is_reg = True
                elif self.match("KW", "wire"):
                    is_reg = False
            else:
                kw = self.eat("KW").value
                is_reg = kw in ("reg", "logic")

            rng = self.parse_opt_range()
            while True:
                sname = self.eat("IDENT").value
                init_expr = None
                if self.match("OP", "="):
                    init_expr = self.parse_expr()

                if sname in mod.signals:
                    decl = mod.signals[sname]
                    if direction is not None:
                        decl.direction = direction
                    if is_reg:
                        decl.is_reg = True
                    if rng is not None:
                        decl.range_expr = rng
                    if init_expr is not None:
                        decl.init_expr = init_expr
                else:
                    mod.signals[sname] = SignalDecl(
                        name=sname,
                        direction=direction,
                        is_reg=is_reg,
                        range_expr=rng,
                        init_expr=init_expr if is_reg else None,
                    )
                    if not is_reg and init_expr is not None:
                        mod.assigns.append((Ident(sname), init_expr))

                if not self.match("OP", ","):
                    break
            self.eat("OP", ";")
            return

        if t.kind == "KW" and t.value == "assign":
            self.eat("KW", "assign")
            lhs = self.parse_lhs()
            self.eat("OP", "=")
            rhs = self.parse_expr()
            self.eat("OP", ";")
            mod.assigns.append((lhs, rhs))
            return

        if t.kind == "KW" and t.value == "initial":
            self.eat("KW", "initial")
            mod.initials.append(self.parse_stmt())
            return

        if t.kind == "KW" and t.value == "always":
            self.eat("KW", "always")
            self.eat("OP", "@")
            if self.match("OP", "*"):
                stmt = self.parse_stmt()
                mod.always_comb.append(stmt)
                return
            self.eat("OP", "(")
            if self.match("OP", "*"):
                self.eat("OP", ")")
                stmt = self.parse_stmt()
                mod.always_comb.append(stmt)
                return
            if self.match("KW", "posedge"):
                clk_name = self.eat("IDENT").value
                # Ignore optional async reset in sensitivity list if present? Not needed; expect ')'
                self.eat("OP", ")")
                stmt = self.parse_stmt()
                mod.always_seq.append((clk_name, stmt))
                return
            # Sensitivity list like @(a or b or c) -> combinational
            while not self.at("OP", ")") and not self.at("EOF"):
                self.i += 1
            self.eat("OP", ")")
            stmt = self.parse_stmt()
            mod.always_comb.append(stmt)
            return

        raise SyntaxError(f"Unexpected module item token {t.kind}({t.value!r}) at offset {t.pos}")

    def parse_stmt(self) -> object:
        if self.match("KW", "begin"):
            # Optional block label `: label`
            if self.match("OP", ":"):
                self.eat("IDENT")
            stmts: list[object] = []
            while not self.at("KW", "end") and not self.at("EOF"):
                stmts.append(self.parse_stmt())
            self.eat("KW", "end")
            return BlockStmt(stmts)

        if self.match("KW", "if"):
            self.eat("OP", "(")
            cond = self.parse_expr()
            self.eat("OP", ")")
            then_s = self.parse_stmt()
            else_s = None
            if self.match("KW", "else"):
                else_s = self.parse_stmt()
            return IfStmt(cond, then_s, else_s)

        if self.match("KW", "case"):
            self.eat("OP", "(")
            expr = self.parse_expr()
            self.eat("OP", ")")
            items: list[tuple[list[object], object]] = []
            default_stmt: object | None = None
            while not self.at("KW", "endcase") and not self.at("EOF"):
                if self.match("KW", "default"):
                    self.match("OP", ":")
                    default_stmt = self.parse_stmt()
                else:
                    match_exprs = [self.parse_expr()]
                    while self.match("OP", ","):
                        match_exprs.append(self.parse_expr())
                    self.eat("OP", ":")
                    body = self.parse_stmt()
                    items.append((match_exprs, body))
            self.eat("KW", "endcase")
            return CaseStmt(expr, items, default_stmt)

        if self.match("OP", ";"):
            return BlockStmt([])

        # Assignment statement: lhs <= rhs; or lhs = rhs;
        lhs = self.parse_lhs()
        if self.match("OP", "<="):
            nonblocking = True
        elif self.match("OP", "="):
            nonblocking = False
        else:
            t = self.peek()
            raise SyntaxError(f"Expected '=' or '<=' in assignment, got {t.value!r} at offset {t.pos}")
        rhs = self.parse_expr()
        self.eat("OP", ";")
        return AssignStmt(lhs, rhs, nonblocking)

    def parse_lhs(self) -> object:
        if self.match("OP", "{"):
            parts = [self.parse_lhs()]
            while self.match("OP", ","):
                parts.append(self.parse_lhs())
            self.eat("OP", "}")
            return ConcatExpr(parts)
        name = self.eat("IDENT").value
        node: object = Ident(name)
        if self.match("OP", "["):
            first = self.parse_expr()
            if self.match("OP", ":"):
                second = self.parse_expr()
                self.eat("OP", "]")
                return SliceExpr(node, first, second)
            self.eat("OP", "]")
            return IndexExpr(node, first)
        return node

    # --- Expressions (precedence climbing) ---

    def parse_expr(self) -> object:
        return self.parse_ternary()

    def parse_ternary(self) -> object:
        cond = self.parse_log_or()
        if self.match("OP", "?"):
            t_br = self.parse_expr()
            self.eat("OP", ":")
            f_br = self.parse_ternary()
            return Ternary(cond, t_br, f_br)
        return cond

    def parse_log_or(self) -> object:
        left = self.parse_log_and()
        while self.match("OP", "||"):
            left = BinOp("||", left, self.parse_log_and())
        return left

    def parse_log_and(self) -> object:
        left = self.parse_bit_or()
        while self.match("OP", "&&"):
            left = BinOp("&&", left, self.parse_bit_or())
        return left

    def parse_bit_or(self) -> object:
        left = self.parse_bit_xor()
        while self.match("OP", "|"):
            left = BinOp("|", left, self.parse_bit_xor())
        return left

    def parse_bit_xor(self) -> object:
        left = self.parse_bit_and()
        while self.at("OP", "^") or self.at("OP", "~^") or self.at("OP", "^~"):
            op = self.eat("OP").value
            left = BinOp(op, left, self.parse_bit_and())
        return left

    def parse_bit_and(self) -> object:
        left = self.parse_eq()
        while self.match("OP", "&"):
            left = BinOp("&", left, self.parse_eq())
        return left

    def parse_eq(self) -> object:
        left = self.parse_rel()
        while self.at("OP", "==") or self.at("OP", "!="):
            op = self.eat("OP").value
            left = BinOp(op, left, self.parse_rel())
        return left

    def parse_rel(self) -> object:
        left = self.parse_shift()
        while self.at("OP", "<") or self.at("OP", "<=") or self.at("OP", ">") or self.at("OP", ">="):
            op = self.eat("OP").value
            left = BinOp(op, left, self.parse_shift())
        return left

    def parse_shift(self) -> object:
        left = self.parse_add()
        while self.at("OP", "<<") or self.at("OP", ">>") or self.at("OP", "<<<") or self.at("OP", ">>>"):
            op = self.eat("OP").value
            left = BinOp(op, left, self.parse_add())
        return left

    def parse_add(self) -> object:
        left = self.parse_unary()
        while self.at("OP", "+") or self.at("OP", "-"):
            op = self.eat("OP").value
            left = BinOp(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> object:
        if self.at("OP") and self.peek().value in ("~", "!", "-", "+", "&", "|", "^"):
            op = self.eat("OP").value
            return UnaryOp(op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> object:
        node = self.parse_primary()
        while self.match("OP", "["):
            first = self.parse_expr()
            if self.match("OP", ":"):
                second = self.parse_expr()
                self.eat("OP", "]")
                node = SliceExpr(node, first, second)
            else:
                self.eat("OP", "]")
                node = IndexExpr(node, first)
        return node

    def parse_primary(self) -> object:
        t = self.peek()
        if t.kind == "DEC_NUM":
            self.i += 1
            return NumLit(value=int(t.value.replace("_", ""), 10), width=None)
        if t.kind == "TICK_BIT":
            self.i += 1
            if t.value == "'0":
                return NumLit(value=0, width=None, fill_ones=False)
            return NumLit(value=1, width=None, fill_ones=True)
        if t.kind in ("SIZED_NUM", "UNSIZED_BASE"):
            self.i += 1
            return _parse_based_literal(t.value)
        if t.kind == "IDENT":
            self.i += 1
            return Ident(t.value)
        if self.match("OP", "("):
            expr = self.parse_expr()
            self.eat("OP", ")")
            return expr
        if self.match("OP", "{"):
            first = self.parse_expr()
            if self.match("OP", "{"):
                # Replication: {count{expr, ...}}
                inner = [self.parse_expr()]
                while self.match("OP", ","):
                    inner.append(self.parse_expr())
                self.eat("OP", "}")
                self.eat("OP", "}")
                rep_expr = inner[0] if len(inner) == 1 else ConcatExpr(inner)
                return RepeatExpr(count=first, expr=rep_expr)
            parts = [first]
            while self.match("OP", ","):
                parts.append(self.parse_expr())
            self.eat("OP", "}")
            return ConcatExpr(parts)
        raise SyntaxError(f"Unexpected token in expression: {t.kind}({t.value!r}) at offset {t.pos}")


def _parse_based_literal(text: str) -> NumLit:
    parts = text.split("'", 1)
    width = int(parts[0].strip(), 10) if parts[0].strip() else None
    body = parts[1].replace("_", "")
    if body[0] in ("s", "S"):
        body = body[1:]
    base_ch = body[0].lower()
    digits = body[1:].lower().replace("x", "0").replace("z", "0")
    base = {"b": 2, "o": 8, "d": 10, "h": 16}[base_ch]
    val = int(digits, base)
    if width is not None:
        val &= (1 << width) - 1
    return NumLit(value=val, width=width)


# ---------------------------------------------------------------------------
# Elaborator (AST -> CircuitNetlist)
# ---------------------------------------------------------------------------


def _collect_assigned_names(stmt: object, out: set[str]) -> None:
    if isinstance(stmt, BlockStmt):
        for s in stmt.stmts:
            _collect_assigned_names(s, out)
    elif isinstance(stmt, IfStmt):
        _collect_assigned_names(stmt.then_stmt, out)
        if stmt.else_stmt is not None:
            _collect_assigned_names(stmt.else_stmt, out)
    elif isinstance(stmt, CaseStmt):
        for _, body in stmt.items:
            _collect_assigned_names(body, out)
        if stmt.default_stmt is not None:
            _collect_assigned_names(stmt.default_stmt, out)
    elif isinstance(stmt, AssignStmt):
        _collect_lhs_names(stmt.lhs, out)


def _collect_lhs_names(lhs: object, out: set[str]) -> None:
    if isinstance(lhs, Ident):
        out.add(lhs.name)
    elif isinstance(lhs, (IndexExpr, SliceExpr)):
        _collect_lhs_names(lhs.target, out)
    elif isinstance(lhs, ConcatExpr):
        for p in lhs.parts:
            _collect_lhs_names(p, out)


def _eval_const(expr: object, params: dict[str, int]) -> int:
    if isinstance(expr, NumLit):
        return expr.value
    if isinstance(expr, Ident):
        if expr.name not in params:
            raise ValueError(f"Non-constant identifier {expr.name!r} in constant expression")
        return params[expr.name]
    if isinstance(expr, UnaryOp):
        v = _eval_const(expr.operand, params)
        if expr.op == "+":
            return v
        if expr.op == "-":
            return -v
        if expr.op == "~":
            return ~v
        if expr.op == "!":
            return 0 if v else 1
        raise ValueError(f"Unsupported unary op {expr.op} in const expr")
    if isinstance(expr, BinOp):
        a = _eval_const(expr.left, params)
        b = _eval_const(expr.right, params)
        ops = {
            "+": lambda x, y: x + y,
            "-": lambda x, y: x - y,
            "&": lambda x, y: x & y,
            "|": lambda x, y: x | y,
            "^": lambda x, y: x ^ y,
            "<<": lambda x, y: x << y,
            ">>": lambda x, y: x >> y,
            "==": lambda x, y: int(x == y),
            "!=": lambda x, y: int(x != y),
            "<": lambda x, y: int(x < y),
            "<=": lambda x, y: int(x <= y),
            ">": lambda x, y: int(x > y),
            ">=": lambda x, y: int(x >= y),
            "&&": lambda x, y: int(bool(x) and bool(y)),
            "||": lambda x, y: int(bool(x) or bool(y)),
        }
        return ops[expr.op](a, b)
    if isinstance(expr, Ternary):
        return _eval_const(expr.if_true if _eval_const(expr.cond, params) else expr.if_false, params)
    raise ValueError(f"Unsupported constant expression: {expr!r}")


def _eval_initial_stmt(stmt: object, params: dict[str, int], init_vals: dict[str, int]) -> None:
    if isinstance(stmt, BlockStmt):
        for s in stmt.stmts:
            _eval_initial_stmt(s, params, init_vals)
    elif isinstance(stmt, AssignStmt):
        if isinstance(stmt.lhs, Ident):
            init_vals[stmt.lhs.name] = _eval_const(stmt.rhs, params)
        else:
            raise ValueError(f"Unsupported LHS in initial block: {stmt.lhs!r}")


class _Elaborator:
    def __init__(self, mod: ModuleAST) -> None:
        self.mod = mod
        self.params: dict[str, int] = {}
        for pname, pexpr in mod.params.items():
            self.params[pname] = _eval_const(pexpr, self.params)

        # Resolve signal ranges (width, lsb)
        self.sig_width: dict[str, int] = {}
        self.sig_lsb: dict[str, int] = {}
        for sname, decl in mod.signals.items():
            if decl.range_expr is None:
                self.sig_width[sname] = 1
                self.sig_lsb[sname] = 0
            else:
                msb = _eval_const(decl.range_expr[0], self.params)
                lsb = _eval_const(decl.range_expr[1], self.params)
                if msb < lsb:
                    raise ValueError(f"Signal {sname} has ascending range [{msb}:{lsb}]; expected [hi:lo]")
                self.sig_width[sname] = msb - lsb + 1
                self.sig_lsb[sname] = lsb

        # Identify clock signal(s)
        self.clk_names: set[str] = {clk for clk, _ in mod.always_seq}
        if "clk" in mod.signals and mod.signals["clk"].direction == "input":
            self.clk_names.add("clk")

        # Distinguish sequential regs vs combinational regs (assigned ONLY in always @(*))
        seq_assigned: set[str] = set()
        for _, stmt in mod.always_seq:
            _collect_assigned_names(stmt, seq_assigned)
        comb_assigned: set[str] = set()
        for stmt in mod.always_comb:
            _collect_assigned_names(stmt, comb_assigned)

        self.seq_regs: list[str] = []
        self.comb_regs: set[str] = set()
        for sname, decl in mod.signals.items():
            if decl.is_reg:
                if sname in comb_assigned and sname not in seq_assigned:
                    self.comb_regs.add(sname)
                else:
                    self.seq_regs.append(sname)

        # Initial values for sequential regs
        self.init_vals: dict[str, int] = {}
        for sname in self.seq_regs:
            decl = mod.signals[sname]
            if decl.init_expr is not None:
                self.init_vals[sname] = _eval_const(decl.init_expr, self.params)
            else:
                self.init_vals[sname] = 0
        for init_stmt in mod.initials:
            _eval_initial_stmt(init_stmt, self.params, self.init_vals)

    def _to_bool(self, gb: GateBuilder, bits: list[int]) -> int:
        if len(bits) == 1:
            return bits[0]
        return gb.or_tree(bits)

    def _eval_expr(
        self,
        gb: GateBuilder,
        expr: object,
        env: dict[str, list[int]],
        target_width: int | None = None,
    ) -> list[int]:
        if isinstance(expr, NumLit):
            if expr.fill_ones:
                w = target_width if target_width is not None else 1
                return [gb.const1] * w
            if expr.width is not None:
                return gb.const_bits(expr.value, expr.width)
            min_w = max(1, expr.value.bit_length())
            w = max(min_w, target_width) if target_width is not None else min_w
            return gb.const_bits(expr.value, w)

        if isinstance(expr, Ident):
            if expr.name in self.params:
                val = self.params[expr.name]
                min_w = max(1, val.bit_length())
                w = max(min_w, target_width) if target_width is not None else min_w
                return gb.const_bits(val, w)
            if expr.name not in env:
                raise ValueError(f"Undefined signal {expr.name!r} in Verilog expression")
            return list(env[expr.name])

        if isinstance(expr, IndexExpr):
            base = self._eval_expr(gb, expr.target, env)
            lsb = self.sig_lsb[expr.target.name] if isinstance(expr.target, Ident) and expr.target.name in self.sig_lsb else 0
            try:
                idx = _eval_const(expr.index, self.params) - lsb
                if 0 <= idx < len(base):
                    return [base[idx]]
                return [gb.const0]
            except ValueError:
                idx_bits = self._eval_expr(gb, expr.index, env)
                res = gb.const0
                for k, bit in enumerate(base):
                    k_bits = gb.const_bits(k + lsb, max(len(idx_bits), (k + lsb).bit_length(), 1))
                    eq = gb.eq_n(idx_bits, k_bits)
                    res = gb.mux(eq, bit, res)
                return [res]

        if isinstance(expr, SliceExpr):
            base = self._eval_expr(gb, expr.target, env)
            lsb = self.sig_lsb[expr.target.name] if isinstance(expr.target, Ident) and expr.target.name in self.sig_lsb else 0
            hi = _eval_const(expr.hi, self.params) - lsb
            lo = _eval_const(expr.lo, self.params) - lsb
            if hi < lo:
                raise ValueError(f"Slice [{hi}:{lo}] has hi < lo")
            out: list[int] = []
            for k in range(lo, hi + 1):
                out.append(base[k] if 0 <= k < len(base) else gb.const0)
            return out

        if isinstance(expr, ConcatExpr):
            # Verilog concatenation is MSB-first -> reverse to build LSB-first list
            out: list[int] = []
            for part in reversed(expr.parts):
                out.extend(self._eval_expr(gb, part, env))
            return out

        if isinstance(expr, RepeatExpr):
            cnt = _eval_const(expr.count, self.params)
            inner = self._eval_expr(gb, expr.expr, env)
            return inner * cnt

        if isinstance(expr, UnaryOp):
            op = expr.op
            if op == "!":
                v = self._eval_expr(gb, expr.operand, env)
                return [gb.not_(self._to_bool(gb, v))]
            if op == "~":
                v = self._eval_expr(gb, expr.operand, env, target_width=target_width)
                if target_width is not None:
                    v = gb.fit_width(v, target_width)
                return gb.not_n(v)
            if op == "+":
                return self._eval_expr(gb, expr.operand, env, target_width=target_width)
            if op == "-":
                v = self._eval_expr(gb, expr.operand, env, target_width=target_width)
                w = max(len(v), target_width) if target_width is not None else len(v)
                v = gb.fit_width(v, w)
                return gb.sub_n([gb.const0] * w, v)
            if op == "&":
                return [gb.and_tree(self._eval_expr(gb, expr.operand, env))]
            if op == "|":
                return [gb.or_tree(self._eval_expr(gb, expr.operand, env))]
            if op == "^":
                return [gb.xor_tree(self._eval_expr(gb, expr.operand, env))]
            raise ValueError(f"Unsupported unary operator {op!r}")

        if isinstance(expr, Ternary):
            c = self._to_bool(gb, self._eval_expr(gb, expr.cond, env))
            a = self._eval_expr(gb, expr.if_true, env, target_width=target_width)
            b = self._eval_expr(gb, expr.if_false, env, target_width=target_width)
            w = max(len(a), len(b), target_width or 0)
            return gb.mux_n(c, gb.fit_width(a, w), gb.fit_width(b, w))

        if isinstance(expr, BinOp):
            op = expr.op
            if op == "&&":
                a = self._to_bool(gb, self._eval_expr(gb, expr.left, env))
                b = self._to_bool(gb, self._eval_expr(gb, expr.right, env))
                return [gb.and_(a, b)]
            if op == "||":
                a = self._to_bool(gb, self._eval_expr(gb, expr.left, env))
                b = self._to_bool(gb, self._eval_expr(gb, expr.right, env))
                return [gb.or_(a, b)]
            if op in ("==", "!=", "<", "<=", ">", ">="):
                a = self._eval_expr(gb, expr.left, env)
                b = self._eval_expr(gb, expr.right, env)
                w = max(len(a), len(b))
                a, b = gb.fit_width(a, w), gb.fit_width(b, w)
                if op == "==":
                    return [gb.eq_n(a, b)]
                if op == "!=":
                    return [gb.neq_n(a, b)]
                if op == "<":
                    return [gb.lt_u_n(a, b)]
                if op == "<=":
                    return [gb.le_u_n(a, b)]
                if op == ">":
                    return [gb.gt_u_n(a, b)]
                return [gb.ge_u_n(a, b)]
            if op in ("<<", "<<<", ">>", ">>>"):
                a = self._eval_expr(gb, expr.left, env, target_width=target_width)
                if target_width is not None:
                    a = gb.fit_width(a, max(len(a), target_width))
                try:
                    amt = _eval_const(expr.right, self.params)
                    if op in ("<<", "<<<"):
                        return gb.shift_left_const(a, amt)
                    return gb.shift_right_const(a, amt)
                except ValueError:
                    sh = self._eval_expr(gb, expr.right, env)
                    if op in ("<<", "<<<"):
                        return gb.shift_left_var(a, sh)
                    return gb.shift_right_var(a, sh)

            # Bitwise and arithmetic
            a = self._eval_expr(gb, expr.left, env, target_width=target_width)
            b = self._eval_expr(gb, expr.right, env, target_width=target_width)
            w = max(len(a), len(b), target_width or 0)
            a, b = gb.fit_width(a, w), gb.fit_width(b, w)
            if op == "&":
                return gb.and_n(a, b)
            if op == "|":
                return gb.or_n(a, b)
            if op == "^":
                return gb.xor_n(a, b)
            if op in ("~^", "^~"):
                return [gb.xnor(a[i], b[i]) for i in range(w)]
            if op == "+":
                return gb.add_n(a, b)
            if op == "-":
                return gb.sub_n(a, b)
            raise ValueError(f"Unsupported binary operator {op!r}")

        raise ValueError(f"Unsupported expression AST node: {expr!r}")

    def _assign_lhs(
        self,
        gb: GateBuilder,
        lhs: object,
        rhs_bits: list[int],
        target_env: dict[str, list[int]],
        read_env: dict[str, list[int]],
    ) -> None:
        if isinstance(lhs, Ident):
            w = self.sig_width[lhs.name]
            target_env[lhs.name] = gb.fit_width(rhs_bits, w)
            return

        if isinstance(lhs, IndexExpr):
            assert isinstance(lhs.target, Ident)
            name = lhs.target.name
            lsb = self.sig_lsb[name]
            cur = list(target_env[name])
            bit_val = rhs_bits[0] if rhs_bits else gb.const0
            try:
                idx = _eval_const(lhs.index, self.params) - lsb
                if 0 <= idx < len(cur):
                    cur[idx] = bit_val
            except ValueError:
                idx_bits = self._eval_expr(gb, lhs.index, read_env)
                for k in range(len(cur)):
                    k_bits = gb.const_bits(k + lsb, max(len(idx_bits), (k + lsb).bit_length(), 1))
                    eq = gb.eq_n(idx_bits, k_bits)
                    cur[k] = gb.mux(eq, bit_val, cur[k])
            target_env[name] = cur
            return

        if isinstance(lhs, SliceExpr):
            assert isinstance(lhs.target, Ident)
            name = lhs.target.name
            lsb = self.sig_lsb[name]
            hi = _eval_const(lhs.hi, self.params) - lsb
            lo = _eval_const(lhs.lo, self.params) - lsb
            cur = list(target_env[name])
            sliced_rhs = gb.fit_width(rhs_bits, hi - lo + 1)
            for offset, bit_val in enumerate(sliced_rhs):
                pos = lo + offset
                if 0 <= pos < len(cur):
                    cur[pos] = bit_val
            target_env[name] = cur
            return

        if isinstance(lhs, ConcatExpr):
            # LSB-first slicing from reversed parts
            offset = 0
            for part in reversed(lhs.parts):
                pw = self._lhs_width(part)
                chunk = gb.fit_width(rhs_bits[offset:], pw)
                self._assign_lhs(gb, part, chunk, target_env, read_env)
                offset += pw
            return

        raise ValueError(f"Unsupported LHS: {lhs!r}")

    def _lhs_width(self, lhs: object) -> int:
        if isinstance(lhs, Ident):
            return self.sig_width[lhs.name]
        if isinstance(lhs, IndexExpr):
            return 1
        if isinstance(lhs, SliceExpr):
            return _eval_const(lhs.hi, self.params) - _eval_const(lhs.lo, self.params) + 1
        if isinstance(lhs, ConcatExpr):
            return sum(self._lhs_width(p) for p in lhs.parts)
        raise ValueError(f"Cannot determine width of LHS {lhs!r}")

    def _exec_stmt(
        self,
        gb: GateBuilder,
        stmt: object,
        read_env: dict[str, list[int]],
        write_env: dict[str, list[int]],
        is_comb: bool,
    ) -> None:
        if isinstance(stmt, BlockStmt):
            for s in stmt.stmts:
                self._exec_stmt(gb, s, read_env, write_env, is_comb)
            return

        if isinstance(stmt, AssignStmt):
            rhs_env = write_env if (is_comb or not stmt.nonblocking) else read_env
            tw = self._lhs_width(stmt.lhs)
            rhs_bits = self._eval_expr(gb, stmt.rhs, rhs_env, target_width=tw)
            self._assign_lhs(gb, stmt.lhs, rhs_bits, write_env, rhs_env)
            return

        if isinstance(stmt, IfStmt):
            cond_env = write_env if is_comb else read_env
            cond = self._to_bool(gb, self._eval_expr(gb, stmt.cond, cond_env))
            then_env = {k: list(v) for k, v in write_env.items()}
            else_env = {k: list(v) for k, v in write_env.items()}
            self._exec_stmt(gb, stmt.then_stmt, read_env, then_env, is_comb)
            if stmt.else_stmt is not None:
                self._exec_stmt(gb, stmt.else_stmt, read_env, else_env, is_comb)
            for k in set(then_env.keys()) | set(else_env.keys()):
                tv = then_env.get(k)
                ev = else_env.get(k)
                if tv == ev:
                    if tv is not None:
                        write_env[k] = tv
                else:
                    assert tv is not None and ev is not None
                    write_env[k] = gb.mux_n(cond, tv, ev)
            return

        if isinstance(stmt, CaseStmt):
            # Fast balanced-tree path when all case item expressions are distinct constants
            # (cuts 10-way LUT depth from O(N) to O(log N) and folds constant LUT outputs!).
            cond_env = write_env if is_comb else read_env
            const_items: list[tuple[list[int], object]] = []
            seen_vals: set[int] = set()
            all_distinct_const = len(stmt.items) > 1
            if all_distinct_const:
                for match_exprs, body in stmt.items:
                    vals: list[int] = []
                    for me in match_exprs:
                        try:
                            v = _eval_const(me, self.params)
                        except ValueError:
                            all_distinct_const = False
                            break
                        if v in seen_vals:
                            all_distinct_const = False
                            break
                        seen_vals.add(v)
                        vals.append(v)
                    if not all_distinct_const:
                        break
                    const_items.append((vals, body))

            if all_distinct_const:
                sel_bits = self._eval_expr(gb, stmt.expr, cond_env)
                item_conds: list[int] = []
                item_envs: list[dict[str, list[int]]] = []
                for vals, body in const_items:
                    c_list = [
                        gb.eq_n(sel_bits, gb.const_bits(v, max(len(sel_bits), max(1, v.bit_length()))))
                        for v in vals
                    ]
                    item_conds.append(gb.or_tree(c_list))
                    br_env = {k: list(v) for k, v in write_env.items()}
                    self._exec_stmt(gb, body, read_env, br_env, is_comb)
                    item_envs.append(br_env)

                def_env = {k: list(v) for k, v in write_env.items()}
                if stmt.default_stmt is not None:
                    self._exec_stmt(gb, stmt.default_stmt, read_env, def_env, is_comb)
                any_hit = gb.or_tree(item_conds)
                no_hit = gb.not_(any_hit)

                all_keys = set(def_env.keys())
                for e in item_envs:
                    all_keys |= set(e.keys())
                for k in all_keys:
                    base_v = write_env.get(k)
                    branch_vs = [e[k] for e in item_envs] + [def_env[k]]
                    if all(v == branch_vs[0] for v in branch_vs):
                        write_env[k] = branch_vs[0]
                        continue
                    w = len(branch_vs[0])
                    conds = item_conds + [no_hit]
                    out_bits: list[int] = []
                    for bit_i in range(w):
                        terms = [gb.and_(c, bv[bit_i]) for c, bv in zip(conds, branch_vs)]
                        out_bits.append(gb.or_tree(terms))
                    write_env[k] = out_bits
                return

            # General fallback: desugar case into nested IfStmt chain (bottom-up from default)
            cur: object | None = stmt.default_stmt
            for match_exprs, body in reversed(stmt.items):
                cond: object = BinOp("==", stmt.expr, match_exprs[0])
                for me in match_exprs[1:]:
                    cond = BinOp("||", cond, BinOp("==", stmt.expr, me))
                cur = IfStmt(cond, body, cur)
            if cur is not None:
                self._exec_stmt(gb, cur, read_env, write_env, is_comb)
            return

        raise ValueError(f"Unsupported statement AST node: {stmt!r}")

    def _eval_comb_layer(
        self,
        gb: GateBuilder,
        reg_env: dict[str, list[int]],
        input_env: dict[str, list[int]],
    ) -> dict[str, list[int]]:
        """Evaluate all continuous `assign`s and `always @(*)` blocks over (reg_env, input_env)."""
        env: dict[str, list[int]] = {}
        env.update(reg_env)
        env.update(input_env)

        # Initialize combinational regs to 0 as default before always @(*) runs
        for cname in self.comb_regs:
            env[cname] = [gb.const0] * self.sig_width[cname]

        # Resolve assigns iteratively (supports out-of-order wire declarations)
        pending_assigns = list(self.mod.assigns)
        pending_comb_blocks = list(self.mod.always_comb)

        max_passes = len(pending_assigns) + len(pending_comb_blocks) + 2
        for _ in range(max_passes):
            progressed = False
            next_assigns: list[tuple[object, object]] = []
            for lhs, rhs in pending_assigns:
                try:
                    tw = self._lhs_width(lhs)
                    rhs_bits = self._eval_expr(gb, rhs, env, target_width=tw)
                    # Ensure target exists in env if partial slice
                    if isinstance(lhs, (IndexExpr, SliceExpr)) and isinstance(lhs.target, Ident):
                        if lhs.target.name not in env:
                            env[lhs.target.name] = [gb.const0] * self.sig_width[lhs.target.name]
                    self._assign_lhs(gb, lhs, rhs_bits, env, env)
                    progressed = True
                except ValueError:
                    next_assigns.append((lhs, rhs))
            pending_assigns = next_assigns

            next_blocks: list[object] = []
            for blk in pending_comb_blocks:
                trial_env = {k: list(v) for k, v in env.items()}
                try:
                    self._exec_stmt(gb, blk, trial_env, trial_env, is_comb=True)
                    env = trial_env
                    progressed = True
                except ValueError:
                    next_blocks.append(blk)
            pending_comb_blocks = next_blocks

            if not pending_assigns and not pending_comb_blocks:
                break
            if not progressed:
                # Re-run first failing item to surface the exact error
                if pending_assigns:
                    lhs, rhs = pending_assigns[0]
                    self._eval_expr(gb, rhs, env)
                if pending_comb_blocks:
                    self._exec_stmt(gb, pending_comb_blocks[0], env, env, is_comb=True)
        return env

    def elaborate(self) -> CircuitNetlist:
        gb = GateBuilder(name=self.mod.name)

        # Allocate sequential registers in declaration order
        curr_reg_env: dict[str, list[int]] = {}
        for sname in self.seq_regs:
            w = self.sig_width[sname]
            init_v = self.init_vals.get(sname, 0) & ((1 << w) - 1)
            curr_reg_env[sname] = gb.add_state(sname, w, init_val=init_v)

        # Allocate non-clock inputs in port order (then any body-only inputs)
        input_env: dict[str, list[int]] = {}
        ordered_names = list(self.mod.port_order) + [n for n in self.mod.signals if n not in self.mod.port_order]
        for sname in ordered_names:
            decl = self.mod.signals.get(sname)
            if decl is None or decl.direction != "input" or sname in self.clk_names:
                continue
            if sname not in input_env:
                input_env[sname] = gb.add_input(sname, self.sig_width[sname])

        # 1. Pre-clock combinational environment (used on RHS of always @(posedge clk))
        pre_env = self._eval_comb_layer(gb, curr_reg_env, input_env)

        # 2. Elaborate sequential blocks -> next_reg_env
        next_reg_env: dict[str, list[int]] = {k: list(v) for k, v in curr_reg_env.items()}
        for _, stmt in self.mod.always_seq:
            self._exec_stmt(gb, stmt, pre_env, next_reg_env, is_comb=False)

        # 3. Post-clock combinational environment (so combinational outputs like 7-seg match updated regs)
        post_env = self._eval_comb_layer(gb, next_reg_env, input_env)

        # 4. Collect output ports in port order
        output_signals: dict[str, list[int]] = {}
        for sname in ordered_names:
            decl = self.mod.signals.get(sname)
            if decl is None or decl.direction != "output":
                continue
            if sname in next_reg_env:
                output_signals[sname] = next_reg_env[sname]
            elif sname in post_env:
                output_signals[sname] = post_env[sname]
            else:
                raise ValueError(f"Output port {sname!r} is undriven")

        # 5. Compute initial Frame-0 output values (at t=0 before first tick, with inputs=0)
        init_gb = GateBuilder(name="_init_eval")
        init_reg_env = {
            sname: init_gb.const_bits(self.init_vals.get(sname, 0), self.sig_width[sname])
            for sname in self.seq_regs
        }
        init_in_env = {
            sname: init_gb.const_bits(0, self.sig_width[sname])
            for sname in input_env
        }
        init_comb_env = self._eval_comb_layer(init_gb, init_reg_env, init_in_env)
        init_out_nodes = {
            sname: (init_reg_env[sname] if sname in init_reg_env else init_comb_env[sname])
            for sname in output_signals
        }
        init_nl = init_gb.build({}, init_out_nodes, prune=True)
        _, init_output_values = init_nl.eval_tick(init_nl.init_bits, [])

        return gb.build(
            next_state_map=next_reg_env,
            output_signals=output_signals,
            init_output_values=init_output_values,
            prune=True,
        )


def parse_verilog_to_netlist(source: str) -> CircuitNetlist:
    """Parse synthesizable Verilog RTL source string and synthesize to a pure NOT/NOR CircuitNetlist."""
    tokens = tokenize(source)
    mod = VerilogParser(tokens).parse_module()
    return _Elaborator(mod).elaborate()
