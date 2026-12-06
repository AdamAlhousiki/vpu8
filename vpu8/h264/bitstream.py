"""H.264 Annex-B bitstream writer, Exp-Golomb coding, and RBSP/EBSP framing."""
from __future__ import annotations


class BitWriter:
    """MSB-first H.264 bitstream writer supporting u(n), ue(v), and se(v)."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0  # bits currently in _cur (0..7), filled from MSB down

    def write_bits(self, val: int, n: int) -> None:
        if n <= 0:
            return
        val &= (1 << n) - 1
        while n > 0:
            space = 8 - self._nbits
            take = n if n < space else space
            shift = n - take
            chunk = (val >> shift) & ((1 << take) - 1)
            self._cur = (self._cur << take) | chunk
            self._nbits += take
            n -= take
            if self._nbits == 8:
                self._buf.append(self._cur)
                self._cur = 0
                self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self.write_bits(1 if bit else 0, 1)

    def write_ue(self, val: int) -> None:
        """Unsigned Exp-Golomb code ue(v) per ITU-T H.264 section 9.1."""
        if val < 0:
            raise ValueError(f"ue(v) requires non-negative value, got {val}")
        code_num = val + 1
        bit_len = code_num.bit_length()
        leading_zeros = bit_len - 1
        if leading_zeros:
            self.write_bits(0, leading_zeros)
        self.write_bits(code_num, bit_len)

    def write_se(self, val: int) -> None:
        """Signed Exp-Golomb code se(v) per ITU-T H.264 section 9.1.1."""
        if val == 0:
            code_num = 0
        elif val > 0:
            code_num = 2 * val - 1
        else:
            code_num = -2 * val
        self.write_ue(code_num)

    def byte_aligned(self) -> bool:
        return self._nbits == 0

    def align_zero(self) -> None:
        """Pad remaining bits in current byte with 0 (used by I_PCM alignment)."""
        if self._nbits:
            self.write_bits(0, 8 - self._nbits)

    def write_bytes(self, data: bytes | bytearray) -> None:
        """Write raw bytes (must be byte-aligned)."""
        if self._nbits != 0:
            raise RuntimeError("write_bytes called when not byte-aligned")
        self._buf.extend(data)

    def write_rbsp_trailing_bits(self) -> None:
        """Append rbsp_stop_one_bit (1) followed by zero bits to byte boundary."""
        self.write_bit(1)
        self.align_zero()

    def to_rbsp(self) -> bytes:
        if self._nbits != 0:
            raise RuntimeError("BitWriter has partial byte; call write_rbsp_trailing_bits() first")
        return bytes(self._buf)


def rbsp_to_ebsp(rbsp: bytes) -> bytes:
    """Insert 0x03 emulation prevention bytes per ITU-T H.264 section 7.3.1."""
    out = bytearray()
    zeros = 0
    for b in rbsp:
        if zeros >= 2 and b <= 0x03:
            out.append(0x03)
            zeros = 0
        out.append(b)
        if b == 0x00:
            zeros += 1
        else:
            zeros = 0
    return bytes(out)


def ebsp_to_rbsp(ebsp: bytes) -> bytes:
    """Strip 0x03 emulation prevention bytes per ITU-T H.264 section 7.3.1."""
    out = bytearray()
    zeros = 0
    i = 0
    n = len(ebsp)
    while i < n:
        b = ebsp[i]
        if zeros >= 2 and b == 0x03:
            # 0x03 is emulation_prevention_three_byte; next byte must be 0..3
            if i + 1 < n and ebsp[i + 1] <= 0x03:
                i += 1
                zeros = 0
                continue
        out.append(b)
        if b == 0x00:
            zeros += 1
        else:
            zeros = 0
        i += 1
    return bytes(out)


def pack_nal_unit(nal_ref_idc: int, nal_unit_type: int, rbsp: bytes, long_start_code: bool = True) -> bytes:
    """Pack a NAL unit with Annex-B start code and emulation prevention."""
    forbidden_zero_bit = 0
    nal_header = ((forbidden_zero_bit & 1) << 7) | ((nal_ref_idc & 3) << 5) | (nal_unit_type & 0x1F)
    ebsp = rbsp_to_ebsp(bytes([nal_header]) + rbsp)
    start = b"\x00\x00\x00\x01" if long_start_code else b"\x00\x00\x01"
    return start + ebsp


def split_annex_b(stream: bytes) -> list[bytes]:
    """Split an Annex-B byte stream into EBSP NAL units (header byte + payload)."""
    nals: list[bytes] = []
    i = 0
    n = len(stream)
    starts: list[tuple[int, int]] = []  # (start_code_pos, payload_pos)
    while i < n - 2:
        if stream[i] == 0 and stream[i + 1] == 0:
            if i + 3 < n and stream[i + 2] == 0 and stream[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
            elif stream[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
        i += 1
    for idx, (_, pstart) in enumerate(starts):
        pend = starts[idx + 1][0] if idx + 1 < len(starts) else n
        nals.append(stream[pstart:pend])
    return nals
