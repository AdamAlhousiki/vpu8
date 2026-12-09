"""8-bit SUBLEQ ISA assembler, reference emulator, and demo programs for VPU-8."""
from __future__ import annotations

from dataclasses import dataclass


def subleq_step(mem: list[int], pc: int) -> tuple[int, bool]:
    """Execute one 8-bit SUBLEQ instruction: mem[b] -= mem[a]; if (int8)mem[b] <= 0: pc = c else pc += 3.

    Convention: negative/zero check uses signed 8-bit two's complement:
      val_s8 <= 0  iff  (val == 0) or (val & 0x80) != 0
    Halts if pc >= len(mem) - 2 or next_pc == 255 (or self-jump halt if desired).
    """
    n = len(mem)
    if pc + 2 >= n:
        return pc, True
    a = mem[pc] & 0xFF
    b = mem[pc + 1] & 0xFF
    c = mem[pc + 2] & 0xFF
    if a >= n or b >= n:
        return pc, True
    res = (mem[b] - mem[a]) & 0xFF
    mem[b] = res
    le_zero = (res == 0) or ((res & 0x80) != 0)
    next_pc = c if le_zero else ((pc + 3) & 0xFF)
    halted = (next_pc == 0xFF) or (next_pc == pc and le_zero and a == b)
    return next_pc, halted


def run_subleq(program: list[int], max_steps: int = 1000) -> tuple[list[int], int, int]:
    """Run an 8-bit SUBLEQ memory image from pc=0 until halt or max_steps."""
    mem = [x & 0xFF for x in program]
    pc = 0
    steps = 0
    while steps < max_steps:
        next_pc, halted = subleq_step(mem, pc)
        steps += 1
        pc = next_pc
        if halted:
            break
    return mem, pc, steps


class SubleqBuilder:
    """Tiny symbolic assembler for 8-bit SUBLEQ programs fitting inside N bytes (e.g. N=64)."""

    def __init__(self, mem_size: int = 64) -> None:
        self.mem_size = mem_size
        self.words: list[int | str] = []
        self.labels: dict[str, int] = {}

    def label(self, name: str) -> None:
        self.labels[name] = len(self.words)

    def here(self) -> int:
        return len(self.words)

    def emit_subleq(self, a: int | str, b: int | str, c: int | str | None = None) -> None:
        next_addr = len(self.words) + 3
        self.words.append(a)
        self.words.append(b)
        self.words.append(next_addr if c is None else c)

    def data(self, name: str, val: int = 0) -> int:
        addr = len(self.words)
        self.labels[name] = addr
        self.words.append(val & 0xFF)
        return addr

    def reserve(self, name: str, count: int, init: int = 0) -> int:
        addr = len(self.words)
        self.labels[name] = addr
        for _ in range(count):
            self.words.append(init & 0xFF)
        return addr

    def build(self) -> list[int]:
        if len(self.words) > self.mem_size:
            raise ValueError(f"Program size {len(self.words)} exceeds mem_size {self.mem_size}")
        out = [0] * self.mem_size
        for i, w in enumerate(self.words):
            if isinstance(w, str):
                out[i] = self.labels[w] & 0xFF
            else:
                out[i] = w & 0xFF
        return out


def make_counter_program(mem_size: int = 32, target: int = 5) -> tuple[list[int], int]:
    """Simple SUBLEQ program that increments OUT from 0 to `target` and halts. Returns (image, out_addr)."""
    s = SubleqBuilder(mem_size)
    s.label("loop")
    s.emit_subleq("neg1", "out")       # out += 1
    s.emit_subleq("pos1", "cnt", "halt")  # cnt -= 1; if <=0 halt
    s.emit_subleq("zero", "zero", "loop")
    s.label("halt")
    s.emit_subleq("zero", "zero", "halt")

    s.data("zero", 0)
    s.data("pos1", 1)
    s.data("neg1", 255)  # -1 mod 256
    s.data("cnt", target)
    out_addr = s.data("out", 0)
    return s.build(), out_addr


def make_mini_fib_program(mem_size: int = 64, count: int = 4) -> tuple[list[int], int]:
    """Compact 2-step-unrolled SUBLEQ Fibonacci program fitting cleanly in `mem_size=64`.

    Writes `count` (even, 2..8) Fibonacci numbers `[1, 1, 2, 3, ...]` into `out_buf` and halts.
    Returns (image, out_buf_addr).
    """
    assert count >= 2 and count <= 8 and count % 2 == 0
    s = SubleqBuilder(mem_size)
    s.label("loop")
    s.emit_subleq("tmp", "tmp")           # tmp = 0
    s.emit_subleq("b", "tmp")             # tmp = -b
    s.emit_subleq("tmp", "a")             # a = a + b
    s.emit_subleq("tmp", "tmp")           # tmp = 0
    s.emit_subleq("a", "tmp")             # tmp = -a
    st1 = s.here()
    s.emit_subleq("tmp", "out_buf")       # *p1 = a (out_buf starts 0)
    s.emit_subleq("tmp", "b")             # b = b + a (reuses tmp = -a)
    s.emit_subleq("tmp", "tmp")           # tmp = 0
    s.emit_subleq("b", "tmp")             # tmp = -b
    st2 = s.here()
    s.emit_subleq("tmp", "out_buf_1")     # *p2 = b (out_buf starts 0)
    s.emit_subleq("neg2", st1 + 1)        # p1 += 2
    s.emit_subleq("neg2", st2 + 1)        # p2 += 2
    s.emit_subleq("pos1", "rem", "halt")  # rem -= 1; if <= 0 halt
    s.emit_subleq("zero", "zero", "loop")
    s.label("halt")
    s.emit_subleq("zero", "zero", "halt")

    s.data("zero", 0)
    s.data("pos1", 1)
    s.data("neg2", 254)
    s.data("a", 1)
    s.data("b", 0)
    s.data("tmp", 0)
    s.data("rem", count // 2)
    out_addr = s.reserve("out_buf", count, 0)
    s.labels["out_buf_1"] = out_addr + 1
    return s.build(), out_addr


def make_fibonacci_program(mem_size: int = 128, count: int = 10) -> tuple[list[int], int]:
    """Compile an 8-bit SUBLEQ program computing Fibonacci numbers into an output buffer.

    Computes F = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, ...] (fits in signed 8-bit <= 127 up to 89!).
    Uses self-modifying SUBLEQ to write consecutive bytes into `out_buf[0..count-1]`.
    Returns (image, out_buf_addr).
    """
    assert 1 <= count <= 11  # F(11) = 89 <= 127 (signed 8-bit positive!)
    s = SubleqBuilder(mem_size)

    # Initial state: a = 0, b = 1. Each iteration:
    # 1. Store b to *store_ptr (initially out_buf)
    # 2. c = a + b
    # 3. a = b; b = c
    # 4. store_ptr += 1 (patch both zeroing & storing instructions!)
    # 5. rem -= 1; if <= 0 halt; else loop
    s.label("loop")
    # Clear *ptr: subleq ptr, ptr
    s.label("clr_a")
    clr_a = s.here()
    s.emit_subleq("out_buf", "out_buf")
    # *ptr -= neg_b (=> *ptr = b)
    s.emit_subleq("b", "b") if False else None
    s.emit_subleq("tmp", "tmp")
    s.emit_subleq("b", "tmp")  # tmp = -b
    s.label("add_b")
    add_b = s.here()
    s.emit_subleq("tmp", "out_buf")  # *ptr -= (-b) = b

    # Compute next = a + b (via tmp = -a - b, next = 0 - tmp)
    s.emit_subleq("tmp", "tmp")
    s.emit_subleq("a", "tmp")
    s.emit_subleq("b", "tmp")
    s.emit_subleq("next", "next")
    s.emit_subleq("tmp", "next")  # next = a + b

    # a = b
    s.emit_subleq("a", "a")
    s.emit_subleq("tmp", "tmp")
    s.emit_subleq("b", "tmp")
    s.emit_subleq("a", "tmp") if False else s.emit_subleq("tmp", "a")

    # b = next
    s.emit_subleq("b", "b")
    s.emit_subleq("tmp", "tmp")
    s.emit_subleq("next", "tmp")
    s.emit_subleq("tmp", "b")

    # Advance self-modifying pointers clr_a[0], clr_a[1], add_b[1] by +1
    s.emit_subleq("neg1", clr_a)
    s.emit_subleq("neg1", clr_a + 1)
    s.emit_subleq("neg1", add_b + 1)

    # Decrement loop counter
    s.emit_subleq("pos1", "rem", "halt")
    s.emit_subleq("zero", "zero", "loop")

    s.label("halt")
    s.emit_subleq("zero", "zero", "halt")

    s.data("zero", 0)
    s.data("pos1", 1)
    s.data("neg1", 255)
    s.data("a", 0)
    s.data("b", 1)
    s.data("tmp", 0)
    s.data("next", 0)
    s.data("rem", count)
    out_addr = s.reserve("out_buf", count, 0)
    return s.build(), out_addr


def make_decrypt_program(
    mem_size: int = 64,
    plaintext: str = "DECODED BY H264!",
    key_init: int = 73,
    key_step: int = 29,
) -> tuple[list[int], int, int]:
    """Compile a compact in-place rolling-key additive cipher decryption SUBLEQ program.

    Initializes `buf_addr..buf_addr+msg_len-1` in Frame 0 with ciphertext:
      cipher[i] = (ord(plaintext[i]) + (key_init + i * key_step)) & 0xFF
    Each loop iteration decrypts one byte in-place, advances the rolling key and
    self-modifying buffer pointer, decrements remaining count, and halts when done.

    Returns (image, buf_addr, msg_len).
    """
    msg_len = len(plaintext)
    max_msg_len = min(127, mem_size - 24)
    if msg_len < 1 or msg_len > max_msg_len:
        raise ValueError(f"plaintext length {msg_len} must be in 1..{max_msg_len} for mem_size={mem_size}")
    raw_plain = [ord(ch) for ch in plaintext]
    if any(b < 0 or b > 255 for b in raw_plain):
        raise ValueError("plaintext characters must have code points in 0..255")

    s = SubleqBuilder(mem_size)
    s.label("loop")
    dec_inst = s.here()
    s.emit_subleq("key", "buf")              # *ptr = (*ptr - key) & 0xFF (falls through regardless of sign)
    s.emit_subleq("neg_step", "key")         # key = (key + key_step) & 0xFF
    s.emit_subleq("neg1", dec_inst + 1)      # ptr += 1 (self-modifying)
    s.emit_subleq("pos1", "rem", "halt")     # rem -= 1; if <= 0 halt
    s.emit_subleq("zero", "zero", "loop")
    s.label("halt")
    s.emit_subleq("zero", "zero", "halt")

    s.data("zero", 0)
    s.data("pos1", 1)
    s.data("neg1", 255)                      # -1 mod 256
    s.data("neg_step", (-key_step) & 0xFF)   # -key_step mod 256
    s.data("key", key_init & 0xFF)
    s.data("rem", msg_len)

    buf_addr = s.here()
    s.label("buf")
    for i, p_byte in enumerate(raw_plain):
        cipher_byte = (p_byte + (key_init + i * key_step)) & 0xFF
        s.words.append(cipher_byte)

    return s.build(), buf_addr, msg_len
