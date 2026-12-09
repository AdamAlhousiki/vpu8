"""RV32E (32-bit RISC-V, 16 registers) ISA, Assembler, Disassembler, Emulator, and Programs."""
from __future__ import annotations

from dataclasses import dataclass

# Official RISC-V 32-bit Opcodes (Unprivileged Spec)
OP_LUI = 0x37
OP_AUIPC = 0x17
OP_JAL = 0x6F
OP_JALR = 0x67
OP_BRANCH = 0x63
OP_LOAD = 0x03
OP_STORE = 0x23
OP_IMM = 0x13
OP_REG = 0x33
OP_SYSTEM = 0x73

INSN_ECALL = 0x00000073
INSN_EBREAK = 0x00100073
INSN_NOP = 0x00000013  # addi x0, x0, 0

MASK32 = 0xFFFFFFFF


def _u32(val: int) -> int:
    return val & MASK32


def _s32(val: int) -> int:
    val &= MASK32
    return val - 0x100000000 if (val & 0x80000000) else val


def _sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    val &= mask
    sign = 1 << (bits - 1)
    return (val ^ sign) - sign


def _check_reg(r: int, name: str = "reg") -> int:
    if not (0 <= r <= 15):
        raise ValueError(f"RV32E {name} must be in 0..15, got x{r}")
    return r


def _check_simm(imm: int, bits: int, align: int = 1) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if imm < lo or imm > hi:
        raise ValueError(f"Signed {bits}-bit immediate out of range [{lo}, {hi}]: {imm}")
    if align > 1 and (imm % align) != 0:
        raise ValueError(f"Immediate {imm} must be aligned to {align} bytes")
    return imm


# ---------------------------------------------------------------------------
# Official RISC-V 32-Bit Binary Instruction Encoders
# ---------------------------------------------------------------------------

def encode_r(opcode: int, rd: int, funct3: int, rs1: int, rs2: int, funct7: int) -> int:
    _check_reg(rd, "rd")
    _check_reg(rs1, "rs1")
    _check_reg(rs2, "rs2")
    return (
        ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def encode_i(opcode: int, rd: int, funct3: int, rs1: int, imm12: int) -> int:
    _check_reg(rd, "rd")
    _check_reg(rs1, "rs1")
    _check_simm(imm12, 12)
    return (
        ((imm12 & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def encode_s(opcode: int, funct3: int, rs1: int, rs2: int, imm12: int) -> int:
    _check_reg(rs1, "rs1")
    _check_reg(rs2, "rs2")
    _check_simm(imm12, 12)
    u = imm12 & 0xFFF
    return (
        (((u >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((u & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def encode_b(opcode: int, funct3: int, rs1: int, rs2: int, offset: int) -> int:
    _check_reg(rs1, "rs1")
    _check_reg(rs2, "rs2")
    _check_simm(offset, 13, align=2)
    u = offset & 0x1FFF
    b12 = (u >> 12) & 1
    b11 = (u >> 11) & 1
    b10_5 = (u >> 5) & 0x3F
    b4_1 = (u >> 1) & 0xF
    return (
        (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | (opcode & 0x7F)
    )


def encode_u(opcode: int, rd: int, imm20: int) -> int:
    _check_reg(rd, "rd")
    if imm20 < -0x80000 or imm20 > 0xFFFFF:
        raise ValueError(f"20-bit upper immediate out of range: {imm20}")
    return (((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (opcode & 0x7F))


def encode_j(opcode: int, rd: int, offset: int) -> int:
    _check_reg(rd, "rd")
    _check_simm(offset, 21, align=2)
    u = offset & 0x1FFFFF
    b20 = (u >> 20) & 1
    b10_1 = (u >> 1) & 0x3FF
    b11 = (u >> 11) & 1
    b19_12 = (u >> 12) & 0xFF
    return (
        (b20 << 31)
        | (b10_1 << 21)
        | (b11 << 20)
        | (b19_12 << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def decode_imm_i(insn: int) -> int:
    return _sext((insn >> 20) & 0xFFF, 12)


def decode_imm_s(insn: int) -> int:
    raw = (((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F)
    return _sext(raw, 12)


def decode_imm_b(insn: int) -> int:
    b12 = (insn >> 31) & 1
    b10_5 = (insn >> 25) & 0x3F
    b4_1 = (insn >> 8) & 0xF
    b11 = (insn >> 7) & 1
    raw = (b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1)
    return _sext(raw, 13)


def decode_imm_u(insn: int) -> int:
    return insn & 0xFFFFF000


def decode_imm_j(insn: int) -> int:
    b20 = (insn >> 31) & 1
    b10_1 = (insn >> 21) & 0x3FF
    b11 = (insn >> 20) & 1
    b19_12 = (insn >> 12) & 0xFF
    raw = (b20 << 20) | (b19_12 << 12) | (b11 << 11) | (b10_1 << 1)
    return _sext(raw, 21)


# ---------------------------------------------------------------------------
# Symbolic RV32E Assembler
# ---------------------------------------------------------------------------

@dataclass
class _Item:
    kind: str  # "word", "branch", "jal", "imm_label"
    data: tuple


class RV32Asm:
    """Symbolic RV32E assembler supporting labels, words, ASCII packing, and pseudo-ops."""

    def __init__(self) -> None:
        self._items: list[_Item] = []
        self._labels: dict[str, int] = {}  # label -> byte address

    @property
    def pc(self) -> int:
        """Current byte offset."""
        return len(self._items) * 4

    @property
    def word_pos(self) -> int:
        """Current word index."""
        return len(self._items)

    def label(self, name: str) -> RV32Asm:
        if name in self._labels:
            raise ValueError(f"Duplicate label: {name}")
        self._labels[name] = self.pc
        return self

    def word(self, val: int) -> RV32Asm:
        self._items.append(_Item("word", (_u32(val),)))
        return self

    def ascii_words(self, text: str | bytes) -> RV32Asm:
        raw = text.encode("ascii") if isinstance(text, str) else bytes(text)
        rem = len(raw) % 4
        if rem:
            raw += b"\x00" * (4 - rem)
        for i in range(0, len(raw), 4):
            w = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16) | (raw[i + 3] << 24)
            self.word(w)
        return self

    # --- U-type ---
    def lui(self, rd: int, imm20: int) -> RV32Asm:
        return self.word(encode_u(OP_LUI, rd, imm20))

    def auipc(self, rd: int, imm20: int) -> RV32Asm:
        return self.word(encode_u(OP_AUIPC, rd, imm20))

    # --- J-type ---
    def jal(self, rd: int, target: int | str) -> RV32Asm:
        _check_reg(rd, "rd")
        if isinstance(target, str):
            self._items.append(_Item("jal", (rd, target)))
            return self
        return self.word(encode_j(OP_JAL, rd, target))

    # --- I-type ---
    def jalr(self, rd: int, rs1: int, imm: int = 0) -> RV32Asm:
        return self.word(encode_i(OP_JALR, rd, 0, rs1, imm))

    def lw(self, rd: int, rs1: int, imm: int | str = 0) -> RV32Asm:
        _check_reg(rd, "rd")
        _check_reg(rs1, "rs1")
        if isinstance(imm, str):
            self._items.append(_Item("imm_label", (OP_LOAD, rd, 2, rs1, imm)))
            return self
        return self.word(encode_i(OP_LOAD, rd, 2, rs1, imm))

    def sw(self, rs2: int, rs1: int, imm: int = 0) -> RV32Asm:
        return self.word(encode_s(OP_STORE, 2, rs1, rs2, imm))

    def addi(self, rd: int, rs1: int, imm: int | str) -> RV32Asm:
        _check_reg(rd, "rd")
        _check_reg(rs1, "rs1")
        if isinstance(imm, str):
            self._items.append(_Item("imm_label", (OP_IMM, rd, 0, rs1, imm)))
            return self
        return self.word(encode_i(OP_IMM, rd, 0, rs1, imm))

    def slti(self, rd: int, rs1: int, imm: int) -> RV32Asm:
        return self.word(encode_i(OP_IMM, rd, 2, rs1, imm))

    def sltiu(self, rd: int, rs1: int, imm: int) -> RV32Asm:
        return self.word(encode_i(OP_IMM, rd, 3, rs1, imm))

    def xori(self, rd: int, rs1: int, imm: int) -> RV32Asm:
        return self.word(encode_i(OP_IMM, rd, 4, rs1, imm))

    def ori(self, rd: int, rs1: int, imm: int) -> RV32Asm:
        return self.word(encode_i(OP_IMM, rd, 6, rs1, imm))

    def andi(self, rd: int, rs1: int, imm: int) -> RV32Asm:
        return self.word(encode_i(OP_IMM, rd, 7, rs1, imm))

    def _shift_imm(self, rd: int, rs1: int, shamt: int, funct3: int, funct7: int) -> RV32Asm:
        if not (0 <= shamt <= 31):
            raise ValueError(f"Shift amount must be in 0..31, got {shamt}")
        return self.word(encode_r(OP_IMM, rd, funct3, rs1, shamt, funct7))

    def slli(self, rd: int, rs1: int, shamt: int) -> RV32Asm:
        return self._shift_imm(rd, rs1, shamt, 1, 0x00)

    def srli(self, rd: int, rs1: int, shamt: int) -> RV32Asm:
        return self._shift_imm(rd, rs1, shamt, 5, 0x00)

    def srai(self, rd: int, rs1: int, shamt: int) -> RV32Asm:
        return self._shift_imm(rd, rs1, shamt, 5, 0x20)

    # --- R-type ---
    def add(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 0, rs1, rs2, 0x00))

    def sub(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 0, rs1, rs2, 0x20))

    def sll(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 1, rs1, rs2, 0x00))

    def slt(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 2, rs1, rs2, 0x00))

    def sltu(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 3, rs1, rs2, 0x00))

    def xor(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 4, rs1, rs2, 0x00))

    def srl(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 5, rs1, rs2, 0x00))

    def sra(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 5, rs1, rs2, 0x20))

    def or_(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 6, rs1, rs2, 0x00))

    def and_(self, rd: int, rs1: int, rs2: int) -> RV32Asm:
        return self.word(encode_r(OP_REG, rd, 7, rs1, rs2, 0x00))

    # --- B-type ---
    def _branch(self, funct3: int, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        _check_reg(rs1, "rs1")
        _check_reg(rs2, "rs2")
        if isinstance(target, str):
            self._items.append(_Item("branch", (funct3, rs1, rs2, target)))
            return self
        return self.word(encode_b(OP_BRANCH, funct3, rs1, rs2, target))

    def beq(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(0, rs1, rs2, target)

    def bne(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(1, rs1, rs2, target)

    def blt(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(4, rs1, rs2, target)

    def bge(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(5, rs1, rs2, target)

    def bltu(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(6, rs1, rs2, target)

    def bgeu(self, rs1: int, rs2: int, target: int | str) -> RV32Asm:
        return self._branch(7, rs1, rs2, target)

    # --- SYSTEM ---
    def ebreak(self) -> RV32Asm:
        return self.word(INSN_EBREAK)

    def ecall(self) -> RV32Asm:
        return self.word(INSN_ECALL)

    # --- Pseudo-instructions ---
    def nop(self) -> RV32Asm:
        return self.addi(0, 0, 0)

    def mv(self, rd: int, rs1: int) -> RV32Asm:
        return self.addi(rd, rs1, 0)

    def j(self, target: int | str) -> RV32Asm:
        return self.jal(0, target)

    def li(self, rd: int, value: int) -> RV32Asm:
        """Load any 32-bit signed or unsigned constant into rd using minimal LUI/ADDI."""
        u = _u32(value)
        s = _s32(u)
        if -2048 <= s <= 2047:
            return self.addi(rd, 0, s)
        lo12 = _sext(u & 0xFFF, 12)
        hi20 = ((u - lo12) >> 12) & 0xFFFFF
        self.lui(rd, hi20)
        if lo12 != 0:
            self.addi(rd, rd, lo12)
        return self

    def assemble(self, num_words: int = 32) -> list[int]:
        """Resolve labels and return a fixed-size list of `num_words` unsigned 32-bit words."""
        if len(self._items) > num_words:
            raise ValueError(f"Program ({len(self._items)} words) exceeds RAM ({num_words} words)")
        out: list[int] = []
        for idx, item in enumerate(self._items):
            pc = idx * 4
            if item.kind == "word":
                out.append(item.data[0])
            elif item.kind == "branch":
                funct3, rs1, rs2, target = item.data
                if target not in self._labels:
                    raise KeyError(f"Undefined label: {target}")
                off = self._labels[target] - pc
                out.append(encode_b(OP_BRANCH, funct3, rs1, rs2, off))
            elif item.kind == "jal":
                rd, target = item.data
                if target not in self._labels:
                    raise KeyError(f"Undefined label: {target}")
                off = self._labels[target] - pc
                out.append(encode_j(OP_JAL, rd, off))
            elif item.kind == "imm_label":
                opcode, rd, funct3, rs1, target = item.data
                if target not in self._labels:
                    raise KeyError(f"Undefined label: {target}")
                out.append(encode_i(opcode, rd, funct3, rs1, self._labels[target]))
            else:
                raise ValueError(f"Unknown asm item kind: {item.kind}")
        out.extend([0] * (num_words - len(out)))
        return out


# ---------------------------------------------------------------------------
# Human-Readable RV32E Disassembler
# ---------------------------------------------------------------------------

def rv32_disasm(insn: int) -> str:
    """Disassemble a 32-bit RISC-V instruction into standard assembly syntax."""
    insn = _u32(insn)
    if insn == INSN_NOP:
        return "nop"
    if insn == INSN_EBREAK:
        return "ebreak"
    if insn == INSN_ECALL:
        return "ecall"

    opcode = insn & 0x7F
    rd = (insn >> 7) & 0x1F
    funct3 = (insn >> 12) & 0x7
    rs1 = (insn >> 15) & 0x1F
    rs2 = (insn >> 20) & 0x1F
    funct7 = (insn >> 25) & 0x7F

    if opcode == OP_LUI:
        return f"lui x{rd}, 0x{(insn >> 12) & 0xFFFFF:x}"
    if opcode == OP_AUIPC:
        return f"auipc x{rd}, 0x{(insn >> 12) & 0xFFFFF:x}"
    if opcode == OP_JAL:
        off = decode_imm_j(insn)
        if rd == 0:
            return f"j {off:+d}"
        return f"jal x{rd}, {off:+d}"
    if opcode == OP_JALR and funct3 == 0:
        imm = decode_imm_i(insn)
        return f"jalr x{rd}, {imm}(x{rs1})"
    if opcode == OP_BRANCH:
        names = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
        if funct3 in names:
            return f"{names[funct3]} x{rs1}, x{rs2}, {decode_imm_b(insn):+d}"
    if opcode == OP_LOAD and funct3 == 2:
        return f"lw x{rd}, {decode_imm_i(insn)}(x{rs1})"
    if opcode == OP_STORE and funct3 == 2:
        return f"sw x{rs2}, {decode_imm_s(insn)}(x{rs1})"
    if opcode == OP_IMM:
        imm = decode_imm_i(insn)
        if funct3 == 0:
            return f"addi x{rd}, x{rs1}, {imm}"
        if funct3 == 2:
            return f"slti x{rd}, x{rs1}, {imm}"
        if funct3 == 3:
            return f"sltiu x{rd}, x{rs1}, {imm}"
        if funct3 == 4:
            return f"xori x{rd}, x{rs1}, {imm}"
        if funct3 == 6:
            return f"ori x{rd}, x{rs1}, {imm}"
        if funct3 == 7:
            return f"andi x{rd}, x{rs1}, {imm}"
        if funct3 == 1 and funct7 == 0x00:
            return f"slli x{rd}, x{rs1}, {rs2}"
        if funct3 == 5 and funct7 == 0x00:
            return f"srli x{rd}, x{rs1}, {rs2}"
        if funct3 == 5 and funct7 == 0x20:
            return f"srai x{rd}, x{rs1}, {rs2}"
    if opcode == OP_REG:
        r_map = {
            (0, 0x00): "add",
            (0, 0x20): "sub",
            (1, 0x00): "sll",
            (2, 0x00): "slt",
            (3, 0x00): "sltu",
            (4, 0x00): "xor",
            (5, 0x00): "srl",
            (5, 0x20): "sra",
            (6, 0x00): "or",
            (7, 0x00): "and",
        }
        if (funct3, funct7) in r_map:
            return f"{r_map[(funct3, funct7)]} x{rd}, x{rs1}, x{rs2}"
    return f".word 0x{insn:08x}"


# ---------------------------------------------------------------------------
# Spec-Exact RV32E Reference Emulator
# ---------------------------------------------------------------------------

def rv32_run(
    words: list[int],
    max_steps: int = 10000,
) -> tuple[list[int], list[int], int, int]:
    """Execute RV32E machine code on unified word-addressed RAM.

    Returns (mem_words, regs_16, pc, steps).
    Stops on EBREAK/ECALL or self-jump (`jal x0, 0`).
    """
    n = len(words)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"RAM word count must be a power of 2, got {n}")
    byte_mask = (n * 4) - 1
    mem = [_u32(w) for w in words]
    regs = [0] * 16
    pc = 0
    steps = 0

    while steps < max_steps:
        insn = mem[(pc >> 2) % n]
        opcode = insn & 0x7F
        rd = (insn >> 7) & 0xF
        funct3 = (insn >> 12) & 0x7
        rs1 = (insn >> 15) & 0xF
        rs2 = (insn >> 20) & 0xF
        funct7 = (insn >> 25) & 0x7F

        if opcode == OP_SYSTEM:
            # EBREAK / ECALL halts cleanly without advancing PC
            break

        next_pc = (pc + 4) & byte_mask
        val_rs1 = regs[rs1]
        val_rs2 = regs[rs2]

        if opcode == OP_LUI:
            if rd != 0:
                regs[rd] = decode_imm_u(insn)
        elif opcode == OP_AUIPC:
            if rd != 0:
                regs[rd] = _u32(pc + decode_imm_u(insn))
        elif opcode == OP_JAL:
            off = decode_imm_j(insn)
            if rd == 0 and off == 0:
                break
            if rd != 0:
                regs[rd] = _u32(pc + 4)
            next_pc = (pc + off) & byte_mask
        elif opcode == OP_JALR:
            if funct3 != 0:
                raise ValueError(f"Invalid JALR funct3={funct3}")
            target = _u32(val_rs1 + decode_imm_i(insn)) & ~1
            if rd != 0:
                regs[rd] = _u32(pc + 4)
            next_pc = target & byte_mask
        elif opcode == OP_BRANCH:
            off = decode_imm_b(insn)
            if funct3 == 0:
                take = val_rs1 == val_rs2
            elif funct3 == 1:
                take = val_rs1 != val_rs2
            elif funct3 == 4:
                take = _s32(val_rs1) < _s32(val_rs2)
            elif funct3 == 5:
                take = _s32(val_rs1) >= _s32(val_rs2)
            elif funct3 == 6:
                take = val_rs1 < val_rs2
            elif funct3 == 7:
                take = val_rs1 >= val_rs2
            else:
                raise ValueError(f"Invalid BRANCH funct3={funct3}")
            if take:
                next_pc = (pc + off) & byte_mask
        elif opcode == OP_LOAD:
            if funct3 != 2:
                raise ValueError(f"Only LW (funct3=2) supported, got funct3={funct3}")
            addr = _u32(val_rs1 + decode_imm_i(insn))
            if rd != 0:
                regs[rd] = mem[(addr >> 2) % n]
        elif opcode == OP_STORE:
            if funct3 != 2:
                raise ValueError(f"Only SW (funct3=2) supported, got funct3={funct3}")
            addr = _u32(val_rs1 + decode_imm_s(insn))
            mem[(addr >> 2) % n] = val_rs2
        elif opcode == OP_IMM:
            imm = decode_imm_i(insn)
            imm_u = _u32(imm)
            shamt = (insn >> 20) & 0x1F
            if funct3 == 0:
                res = _u32(val_rs1 + imm_u)
            elif funct3 == 2:
                res = 1 if _s32(val_rs1) < _s32(imm_u) else 0
            elif funct3 == 3:
                res = 1 if val_rs1 < imm_u else 0
            elif funct3 == 4:
                res = val_rs1 ^ imm_u
            elif funct3 == 6:
                res = val_rs1 | imm_u
            elif funct3 == 7:
                res = val_rs1 & imm_u
            elif funct3 == 1:
                res = _u32(val_rs1 << shamt)
            elif funct3 == 5:
                if funct7 & 0x20:
                    res = _u32(_s32(val_rs1) >> shamt)
                else:
                    res = val_rs1 >> shamt
            else:
                raise ValueError(f"Invalid OP-IMM funct3={funct3}")
            if rd != 0:
                regs[rd] = res
        elif opcode == OP_REG:
            shamt = val_rs2 & 0x1F
            if funct3 == 0:
                res = _u32(val_rs1 - val_rs2) if (funct7 & 0x20) else _u32(val_rs1 + val_rs2)
            elif funct3 == 1:
                res = _u32(val_rs1 << shamt)
            elif funct3 == 2:
                res = 1 if _s32(val_rs1) < _s32(val_rs2) else 0
            elif funct3 == 3:
                res = 1 if val_rs1 < val_rs2 else 0
            elif funct3 == 4:
                res = val_rs1 ^ val_rs2
            elif funct3 == 5:
                if funct7 & 0x20:
                    res = _u32(_s32(val_rs1) >> shamt)
                else:
                    res = val_rs1 >> shamt
            elif funct3 == 6:
                res = val_rs1 | val_rs2
            elif funct3 == 7:
                res = val_rs1 & val_rs2
            else:
                raise ValueError(f"Invalid OP-REG funct3={funct3}")
            if rd != 0:
                regs[rd] = res
        else:
            raise ValueError(f"Unsupported RV32E opcode 0x{opcode:02x} at PC={pc} (insn=0x{insn:08x})")

        regs[0] = 0
        pc = next_pc
        steps += 1

    return mem, regs, pc, steps


def words_to_ascii(words: list[int]) -> str:
    """Unpack little-endian 32-bit words into an ASCII string."""
    raw = bytearray()
    for w in words:
        raw.append(w & 0xFF)
        raw.append((w >> 8) & 0xFF)
        raw.append((w >> 16) & 0xFF)
        raw.append((w >> 24) & 0xFF)
    return raw.decode("ascii")


# ---------------------------------------------------------------------------
# Real 32-Bit RISC-V Machine-Code Programs (each fits inside 32 x 32-bit RAM)
# ---------------------------------------------------------------------------

def make_rv32_decrypt(
    num_words: int = 32,
    plaintext: str = "RISC-V RV32E IN H.264!! ",
    key_init: int = 0x5A3C96F1,
    key_step: int = 0x9E3779B9,
) -> tuple[list[int], int, int]:
    """Build a real 32-bit RISC-V in-place stream cipher decryptor.

    Encrypts `plaintext` (packed 4 ASCII bytes/word, little-endian) with a 32-bit
    rolling XOR + ADD + SRLI keystream:
        cipher_w = plain_w ^ key
        key = (key + key_step) & 0xFFFFFFFF
        key = key ^ (key >> 3)

    Returns (words, buf_word_addr, num_buf_words).
    """
    raw = plaintext.encode("ascii")
    if len(raw) % 4 != 0:
        raw += b" " * (4 - (len(raw) % 4))
    num_buf_words = len(raw) // 4
    plain_words = [
        raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16) | (raw[i + 3] << 24)
        for i in range(0, len(raw), 4)
    ]

    # Encrypt in Python with the exact 32-bit keystream
    cipher_words: list[int] = []
    key = _u32(key_init)
    step = _u32(key_step)
    for pw in plain_words:
        cipher_words.append(_u32(pw ^ key))
        key = _u32(key + step)
        key = _u32(key ^ (key >> 3))

    asm = RV32Asm()
    # x1 = ptr, x2 = end_ptr, x3 = key, x4 = step
    asm.addi(1, 0, "buf")
    asm.addi(2, 0, "buf_end")
    asm.li(3, key_init)
    asm.li(4, key_step)

    asm.label("loop")
    asm.lw(5, 1, 0)          # x5 = mem[ptr]
    asm.xor(5, 5, 3)         # x5 = cipher ^ key
    asm.sw(5, 1, 0)          # mem[ptr] = plain
    asm.add(3, 3, 4)         # key = key + step
    asm.srli(6, 3, 3)        # x6 = key >> 3
    asm.xor(3, 3, 6)         # key = key ^ (key >> 3)
    asm.addi(1, 1, 4)        # ptr += 4
    asm.bne(1, 2, "loop")    # while ptr != end
    asm.ebreak()

    buf_word_addr = asm.word_pos
    asm.label("buf")
    for cw in cipher_words:
        asm.word(cw)
    asm.label("buf_end")

    words = asm.assemble(num_words=num_words)
    return words, buf_word_addr, num_buf_words


def make_rv32_fibonacci(
    num_words: int = 32,
    count: int = 16,
) -> tuple[list[int], int, int]:
    """Build a real 32-bit RISC-V Fibonacci generator writing `count` 32-bit words to RAM.

    For count=16, computes [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]
    (proving genuine >8-bit 32-bit arithmetic) and halts with EBREAK.

    Returns (words, out_word_addr, count).
    """
    if count <= 0 or count > num_words - 11:
        raise ValueError(f"count={count} does not fit in {num_words}-word RAM")

    out_word_addr = num_words - count
    out_byte_addr = out_word_addr * 4
    end_byte_addr = (out_word_addr + count) * 4

    asm = RV32Asm()
    asm.addi(1, 0, out_byte_addr)  # x1 = out_ptr
    asm.addi(2, 0, end_byte_addr)  # x2 = out_end
    asm.addi(3, 0, 1)              # x3 = a = 1
    asm.addi(4, 0, 1)              # x4 = b = 1

    if count % 2 == 0:
        # 2x unrolled: stores 2 Fibonacci numbers per loop iteration (half the cycles!)
        asm.label("loop")
        asm.sw(3, 1, 0)            # mem[ptr + 0] = a
        asm.sw(4, 1, 4)            # mem[ptr + 4] = b
        asm.add(3, 3, 4)           # a = a + b
        asm.add(4, 4, 3)           # b = b + a
        asm.addi(1, 1, 8)          # ptr += 8
        asm.bne(1, 2, "loop")      # while ptr != end
        asm.ebreak()
    else:
        asm.label("loop")
        asm.sw(3, 1, 0)            # mem[ptr] = a
        asm.add(5, 3, 4)           # next = a + b
        asm.mv(3, 4)               # a = b
        asm.mv(4, 5)               # b = next
        asm.addi(1, 1, 4)          # ptr += 4
        asm.bne(1, 2, "loop")
        asm.ebreak()

    assert asm.word_pos <= out_word_addr, f"Code ({asm.word_pos}) overlaps output ({out_word_addr})"
    words = asm.assemble(num_words=num_words)
    return words, out_word_addr, count


def make_rv32_primes(
    num_words: int = 32,
    count: int = 10,
) -> tuple[list[int], int, int]:
    """Build a real 32-bit RISC-V prime finder using repeated-subtraction trial division.

    For count=10, computes [2, 3, 5, 7, 11, 13, 17, 19, 23, 29] into RAM and halts with EBREAK.

    Returns (words, out_word_addr, count).
    """
    if count <= 0 or count > num_words - 22:
        raise ValueError(f"count={count} does not fit in {num_words}-word RAM")

    out_word_addr = num_words - count
    out_byte_addr = out_word_addr * 4
    end_byte_addr = (out_word_addr + count) * 4

    asm = RV32Asm()
    asm.addi(1, 0, out_byte_addr)    # x1 = out_ptr
    asm.addi(2, 0, end_byte_addr)    # x2 = out_end
    asm.addi(3, 0, 2)                # x3 = 2
    asm.sw(3, 1, 0)                  # mem[ptr] = 2 (first prime)
    asm.addi(1, 1, 4)                # ptr += 4
    if count == 1:
        asm.ebreak()
    else:
        asm.addi(3, 0, 3)            # x3 = cand = 3 (test odd candidates)
        asm.label("outer")
        asm.addi(4, 0, 3)            # x4 = d = 3 (test odd divisors)
        asm.label("div_loop")
        asm.add(6, 4, 4)             # x6 = 2 * d
        asm.add(6, 6, 4)             # x6 = 3 * d (odd composite always has odd factor <= cand/3)
        asm.blt(3, 6, "is_prime")    # if cand < 3*d -> prime! (handles cand=3,5,7 too)
        asm.mv(5, 3)                 # x5 = rem = cand
        asm.label("mod_loop")
        asm.sub(5, 5, 4)             # rem -= d
        asm.bge(5, 4, "mod_loop")    # while rem >= d
        asm.beq(5, 0, "not_prime")   # if rem == 0 -> composite
        asm.addi(4, 4, 2)            # d += 2
        asm.j("div_loop")
        asm.label("is_prime")
        asm.sw(3, 1, 0)              # *ptr = cand
        asm.addi(1, 1, 4)            # ptr += 4
        asm.beq(1, 2, "done")        # if ptr == end -> done
        asm.label("not_prime")
        asm.addi(3, 3, 2)            # cand += 2
        asm.j("outer")
        asm.label("done")
        asm.ebreak()

    assert asm.word_pos <= out_word_addr, f"Code ({asm.word_pos}) overlaps output ({out_word_addr})"
    words = asm.assemble(num_words=num_words)
    return words, out_word_addr, count
