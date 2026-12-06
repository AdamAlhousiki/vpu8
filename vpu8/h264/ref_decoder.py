"""Spec-exact reference H.264 decoder for the VPU-8 / Wireworld bitstream subset.

Parses actual Annex-B bytes emitted by vpu8.h264 (SPS, PPS, IDR I_PCM slices,
and weighted P/B slices with P_L0_16x16, B_L0/L1/Bi_16x16, and B_8x8) and
executes ITU-T H.264 motion compensation + explicit weighted prediction +
sliding-window DPB management.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bitstream import ebsp_to_rbsp, split_annex_b
from .headers import SLICE_B, SLICE_I, SLICE_P


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bitpos = 0

    def read_bits(self, n: int) -> int:
        val = 0
        for _ in range(n):
            byte_idx = self.bitpos >> 3
            if byte_idx >= len(self.data):
                raise EOFError("BitReader past end of RBSP")
            bit = (self.data[byte_idx] >> (7 - (self.bitpos & 7))) & 1
            val = (val << 1) | bit
            self.bitpos += 1
        return val

    def read_bit(self) -> int:
        return self.read_bits(1)

    def read_ue(self) -> int:
        zeros = 0
        while self.read_bit() == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid Exp-Golomb code")
        if zeros == 0:
            return 0
        return ((1 << zeros) | self.read_bits(zeros)) - 1

    def read_se(self) -> int:
        code = self.read_ue()
        if code == 0:
            return 0
        sign = 1 if (code & 1) else -1
        return sign * ((code + 1) >> 1)

    def read_te(self, max_val: int) -> int:
        if max_val == 0:
            return 0
        if max_val == 1:
            return 1 - self.read_bit()
        return self.read_ue()

    def align(self) -> None:
        rem = self.bitpos & 7
        if rem:
            self.bitpos += 8 - rem

    def read_bytes(self, n: int) -> bytes:
        assert (self.bitpos & 7) == 0
        off = self.bitpos >> 3
        self.bitpos += n * 8
        return self.data[off : off + n]


@dataclass
class DecodedPic:
    y: np.ndarray   # (H, W) uint8
    cb: np.ndarray  # (H//2, W//2) uint8
    cr: np.ndarray  # (H//2, W//2) uint8
    frame_num: int
    pic_num: int
    poc: int
    is_ref: bool


class RefH264Decoder:
    """Reference decoder implementing the exact H.264 math for our subset."""

    def __init__(self) -> None:
        self.sps: dict = {}
        self.pps: dict = {}
        self.dpb: list[DecodedPic] = []
        self.prev_poc_msb = 0
        self.prev_poc_lsb = 0
        self.curr_pic: DecodedPic | None = None

    def decode_stream(self, stream: bytes) -> list[np.ndarray]:
        """Decode an Annex-B stream and return cropped Y planes for all frames."""
        frames_out: list[np.ndarray] = []
        for nal in split_annex_b(stream):
            rbsp = ebsp_to_rbsp(nal)
            nal_header = rbsp[0]
            nal_ref_idc = (nal_header >> 5) & 3
            nal_type = nal_header & 0x1F
            br = BitReader(rbsp[1:])
            if nal_type == 7:
                self._parse_sps(br)
            elif nal_type == 8:
                self._parse_pps(br)
            elif nal_type in (1, 5):
                is_last_mb = self._decode_slice(br, nal_ref_idc, nal_type)
                if is_last_mb:
                    assert self.curr_pic is not None
                    pic = self.curr_pic
                    self.curr_pic = None
                    crop_h = self.sps["height"]
                    crop_w = self.sps["width"]
                    frames_out.append(pic.y[:crop_h, :crop_w].copy())
                    if pic.is_ref:
                        self.dpb.append(pic)
                        max_ref = self.sps["max_num_ref_frames"]
                        if len(self.dpb) > max_ref:
                            self.dpb.pop(0)
            else:
                raise ValueError(f"Unsupported NAL type {nal_type}")
        return frames_out

    def _parse_sps(self, br: BitReader) -> None:
        profile_idc = br.read_bits(8)
        _constraints = br.read_bits(8)
        _level_idc = br.read_bits(8)
        _sps_id = br.read_ue()
        log2_max_frame_num_minus4 = br.read_ue()
        poc_type = br.read_ue()
        assert poc_type == 0
        log2_max_poc_lsb_minus4 = br.read_ue()
        max_num_ref_frames = br.read_ue()
        _gaps = br.read_bit()
        mb_w = br.read_ue() + 1
        mb_h = br.read_ue() + 1
        frame_mbs_only = br.read_bit()
        assert frame_mbs_only == 1
        _direct_8x8 = br.read_bit()
        crop_flag = br.read_bit()
        crop_l = crop_r = crop_t = crop_b = 0
        if crop_flag:
            crop_l = br.read_ue()
            crop_r = br.read_ue()
            crop_t = br.read_ue()
            crop_b = br.read_ue()
        self.sps = {
            "profile_idc": profile_idc,
            "max_frame_num": 1 << (log2_max_frame_num_minus4 + 4),
            "log2_max_frame_num": log2_max_frame_num_minus4 + 4,
            "max_poc_lsb": 1 << (log2_max_poc_lsb_minus4 + 4),
            "log2_max_poc_lsb": log2_max_poc_lsb_minus4 + 4,
            "max_num_ref_frames": max_num_ref_frames,
            "mb_w": mb_w,
            "mb_h": mb_h,
            "width": mb_w * 16 - 2 * (crop_l + crop_r),
            "height": mb_h * 16 - 2 * (crop_t + crop_b),
        }

    def _parse_pps(self, br: BitReader) -> None:
        _pps_id = br.read_ue()
        _sps_id = br.read_ue()
        entropy = br.read_bit()
        assert entropy == 0
        _bfp = br.read_bit()
        nsg = br.read_ue()
        assert nsg == 0
        l0_def = br.read_ue() + 1
        l1_def = br.read_ue() + 1
        wp = br.read_bit()
        wb = br.read_bits(2)
        qp_init = br.read_se()
        _qs = br.read_se()
        _cqp = br.read_se()
        dbf = br.read_bit()
        self.pps = {
            "l0_def": l0_def,
            "l1_def": l1_def,
            "weighted_pred": wp,
            "weighted_bipred": wb,
            "qp_init": qp_init,
            "dbf": dbf,
        }

    def _build_ref_lists(self, slice_type: int, curr_frame_num: int, curr_poc: int, mod_l0, mod_l1, n_l0, n_l1):
        max_fn = self.sps["max_frame_num"]
        for r in self.dpb:
            if r.frame_num > curr_frame_num:
                r.pic_num = r.frame_num - max_fn
            else:
                r.pic_num = r.frame_num

        if slice_type == SLICE_P:
            l0 = sorted(self.dpb, key=lambda p: p.pic_num, reverse=True)
            l1 = []
        else:
            past = sorted([p for p in self.dpb if p.poc < curr_poc], key=lambda p: p.poc, reverse=True)
            future = sorted([p for p in self.dpb if p.poc > curr_poc], key=lambda p: p.poc)
            l0 = past + future
            l1 = future + past
            if len(l1) > 1 and l1 == l0:
                l1[0], l1[1] = l1[1], l1[0]

        def apply_mods(lst: list[DecodedPic], mods, target_len: int) -> list[DecodedPic]:
            out = list(lst)
            pic_num_pred = curr_frame_num
            ref_idx_l = 0
            for idc, val_m1 in mods:
                if idc in (0, 1):
                    diff = val_m1 + 1
                    if idc == 0:
                        pic_num_no_wrap = (
                            pic_num_pred - diff
                            if pic_num_pred - diff >= 0
                            else pic_num_pred - diff + max_fn
                        )
                    else:
                        pic_num_no_wrap = (
                            pic_num_pred + diff
                            if pic_num_pred + diff < max_fn
                            else pic_num_pred + diff - max_fn
                        )
                    pic_num_pred = pic_num_no_wrap
                    pic_num = pic_num_no_wrap - max_fn if pic_num_no_wrap > curr_frame_num else pic_num_no_wrap
                    match = [p for p in self.dpb if p.pic_num == pic_num]
                    if not match:
                        raise ValueError(f"Ref pic_num {pic_num} not in DPB {[p.pic_num for p in self.dpb]}")
                    chosen = match[0]
                    # Insert at ref_idx_l and shift duplicates after
                    if len(out) <= ref_idx_l:
                        out.append(chosen)
                    else:
                        out.insert(ref_idx_l, chosen)
                    n_idx = ref_idx_l + 1
                    for c_idx in range(ref_idx_l + 1, len(out)):
                        if out[c_idx].pic_num != pic_num:
                            out[n_idx] = out[c_idx]
                            n_idx += 1
                    del out[n_idx:]
                    ref_idx_l += 1
            return out[:target_len]

        l0 = apply_mods(l0, mod_l0, n_l0)
        if slice_type == SLICE_B:
            l1 = apply_mods(l1, mod_l1, n_l1)
        return l0, l1

    def _decode_slice(self, br: BitReader, nal_ref_idc: int, nal_type: int) -> bool:
        mb_w = self.sps["mb_w"]
        mb_h = self.sps["mb_h"]
        total_mbs = mb_w * mb_h

        first_mb = br.read_ue()
        slice_type = br.read_ue() % 5
        _pps_id = br.read_ue()
        frame_num = br.read_bits(self.sps["log2_max_frame_num"])
        if nal_type == 5:
            _idr_pic_id = br.read_ue()
            self.dpb.clear()
            self.prev_poc_msb = 0
            self.prev_poc_lsb = 0
        poc_lsb = br.read_bits(self.sps["log2_max_poc_lsb"])

        # Compute POC per 8.2.1.1
        max_poc_lsb = self.sps["max_poc_lsb"]
        if poc_lsb < self.prev_poc_lsb and (self.prev_poc_lsb - poc_lsb) >= (max_poc_lsb // 2):
            poc_msb = self.prev_poc_msb + max_poc_lsb
        elif poc_lsb > self.prev_poc_lsb and (poc_lsb - self.prev_poc_lsb) > (max_poc_lsb // 2):
            poc_msb = self.prev_poc_msb - max_poc_lsb
        else:
            poc_msb = self.prev_poc_msb
        poc = poc_msb + poc_lsb
        if nal_ref_idc != 0:
            self.prev_poc_msb = poc_msb
            self.prev_poc_lsb = poc_lsb

        if slice_type == SLICE_B:
            _direct_spatial = br.read_bit()

        n_l0 = self.pps["l0_def"]
        n_l1 = self.pps["l1_def"]
        mod_l0 = []
        mod_l1 = []
        if slice_type in (SLICE_P, SLICE_B):
            ovr = br.read_bit()
            if ovr:
                n_l0 = br.read_ue() + 1
                if slice_type == SLICE_B:
                    n_l1 = br.read_ue() + 1
            if br.read_bit():
                while True:
                    idc = br.read_ue()
                    if idc == 3:
                        break
                    mod_l0.append((idc, br.read_ue()))
            if slice_type == SLICE_B and br.read_bit():
                while True:
                    idc = br.read_ue()
                    if idc == 3:
                        break
                    mod_l1.append((idc, br.read_ue()))

        luma_wd = 0
        chroma_wd = 0
        w_l0 = [(1 << 0, 0, 1, 0, 1, 0)] * n_l0
        w_l1 = [(1 << 0, 0, 1, 0, 1, 0)] * n_l1
        if (self.pps["weighted_pred"] and slice_type == SLICE_P) or (
            self.pps["weighted_bipred"] == 1 and slice_type == SLICE_B
        ):
            luma_wd = br.read_ue()
            chroma_wd = br.read_ue()

            def read_weights(count: int):
                res = []
                for _ in range(count):
                    lw = 1 << luma_wd
                    lo = 0
                    if br.read_bit():
                        lw = br.read_se()
                        lo = br.read_se()
                    cw0 = cw1 = 1 << chroma_wd
                    co0 = co1 = 0
                    if br.read_bit():
                        cw0 = br.read_se()
                        co0 = br.read_se()
                        cw1 = br.read_se()
                        co1 = br.read_se()
                    res.append((lw, lo, cw0, co0, cw1, co1))
                return res

            w_l0 = read_weights(n_l0)
            if slice_type == SLICE_B:
                w_l1 = read_weights(n_l1)

        if nal_ref_idc != 0:
            if nal_type == 5:
                _no_out = br.read_bit()
                _ltr = br.read_bit()
            else:
                mmco = br.read_bit()
                assert mmco == 0

        _qp_delta = br.read_se()
        if self.pps["dbf"]:
            dbf_idc = br.read_ue()
            assert dbf_idc == 1, "Reference decoder requires deblocking disabled"

        if self.curr_pic is None:
            self.curr_pic = DecodedPic(
                y=np.zeros((mb_h * 16, mb_w * 16), dtype=np.uint8),
                cb=np.zeros((mb_h * 8, mb_w * 8), dtype=np.uint8),
                cr=np.zeros((mb_h * 8, mb_w * 8), dtype=np.uint8),
                frame_num=frame_num,
                pic_num=frame_num,
                poc=poc,
                is_ref=(nal_ref_idc != 0),
            )

        ref_l0, ref_l1 = ([], [])
        if slice_type != SLICE_I:
            ref_l0, ref_l1 = self._build_ref_lists(slice_type, frame_num, poc, mod_l0, mod_l1, n_l0, n_l1)

        from .macroblock import MVGrid

        grid = MVGrid(mb_w, mb_h, first_mb)
        mb_idx = first_mb

        def fetch_luma(pic: DecodedPic, x0: int, y0: int, w: int, h: int, mv: tuple[int, int]) -> np.ndarray:
            dx, dy = mv
            if (dx & 3) != 0 or (dy & 3) != 0:
                raise ValueError(f"Sub-pel MV not supported in ref decoder: {mv}")
            sx = x0 + (dx >> 2)
            sy = y0 + (dy >> 2)
            H, W = pic.y.shape
            if 0 <= sx and sx + w <= W and 0 <= sy and sy + h <= H:
                return pic.y[sy : sy + h, sx : sx + w].astype(np.int32)
            ys = np.clip(np.arange(sy, sy + h), 0, H - 1)[:, None]
            xs = np.clip(np.arange(sx, sx + w), 0, W - 1)[None, :]
            return pic.y[ys, xs].astype(np.int32)

        def fetch_chroma(pic: DecodedPic, cx0: int, cy0: int, w: int, h: int, mv: tuple[int, int]):
            dx, dy = mv
            # 4:2:0 chroma MV is in eighth-pels; integer luma MV (multiple of 4 qpel) -> dx//8, dy//8
            sx = cx0 + (dx >> 3)
            sy = cy0 + (dy >> 3)
            H, W = pic.cb.shape
            if 0 <= sx and sx + w <= W and 0 <= sy and sy + h <= H:
                return pic.cb[sy : sy + h, sx : sx + w].astype(np.int32), pic.cr[sy : sy + h, sx : sx + w].astype(np.int32)
            ys = np.clip(np.arange(sy, sy + h), 0, H - 1)[:, None]
            xs = np.clip(np.arange(sx, sx + w), 0, W - 1)[None, :]
            return pic.cb[ys, xs].astype(np.int32), pic.cr[ys, xs].astype(np.int32)

        def wp_uni(p0: np.ndarray, w: int, o: int, wd: int) -> np.ndarray:
            if wd >= 1:
                val = ((p0 * w + (1 << (wd - 1))) >> wd) + o
            else:
                val = p0 * w + o
            return np.clip(val, 0, 255).astype(np.uint8)

        def wp_bi(p0: np.ndarray, w0: int, o0: int, p1: np.ndarray, w1: int, o1: int, wd: int) -> np.ndarray:
            val = ((p0 * w0 + p1 * w1 + (1 << wd)) >> (wd + 1)) + ((o0 + o1 + 1) >> 1)
            return np.clip(val, 0, 255).astype(np.uint8)

        while mb_idx < total_mbs:
            if slice_type != SLICE_I:
                skip_run = br.read_ue()
                assert skip_run == 0
            mb_type = br.read_ue()
            mb_x = mb_idx % mb_w
            mb_y = mb_idx // mb_w
            grid.curr_mb = mb_idx
            grid.curr_part_done = [False, False, False, False]

            ipcm_code = 25 if slice_type == SLICE_I else (30 if slice_type == SLICE_P else 48)
            if mb_type == ipcm_code:
                br.align()
                luma = np.frombuffer(br.read_bytes(256), dtype=np.uint8).reshape(16, 16)
                cb = np.frombuffer(br.read_bytes(64), dtype=np.uint8).reshape(8, 8)
                cr = np.frombuffer(br.read_bytes(64), dtype=np.uint8).reshape(8, 8)
                self.curr_pic.y[mb_y * 16 : (mb_y + 1) * 16, mb_x * 16 : (mb_x + 1) * 16] = luma
                self.curr_pic.cb[mb_y * 8 : (mb_y + 1) * 8, mb_x * 8 : (mb_x + 1) * 8] = cb
                self.curr_pic.cr[mb_y * 8 : (mb_y + 1) * 8, mb_x * 8 : (mb_x + 1) * 8] = cr
                grid.set_intra_mb(mb_x, mb_y)
                grid.decoded_mb[mb_idx] = True
            elif (slice_type == SLICE_P and mb_type == 0) or (slice_type == SLICE_B and mb_type in (1, 2, 3)):
                use_l0 = slice_type == SLICE_P or mb_type in (1, 3)
                use_l1 = slice_type == SLICE_B and mb_type in (2, 3)
                r0 = br.read_te(n_l0 - 1) if use_l0 else 0
                r1 = br.read_te(n_l1 - 1) if use_l1 else 0
                mv0 = (0, 0)
                mv1 = (0, 0)
                if use_l0:
                    mvp = grid.predict_mv(0, mb_x, mb_y, 0, 0, 4, r0)
                    mv0 = (mvp[0] + br.read_se(), mvp[1] + br.read_se())
                    grid.set_block(0, mb_x, mb_y, 0, 0, 4, 4, r0, mv0)
                if use_l1:
                    mvp = grid.predict_mv(1, mb_x, mb_y, 0, 0, 4, r1)
                    mv1 = (mvp[0] + br.read_se(), mvp[1] + br.read_se())
                    grid.set_block(1, mb_x, mb_y, 0, 0, 4, 4, r1, mv1)
                cbp = br.read_ue()
                assert cbp == 0
                x0, y0 = mb_x * 16, mb_y * 16
                cx0, cy0 = mb_x * 8, mb_y * 8
                if use_l0 and use_l1:
                    p0 = fetch_luma(ref_l0[r0], x0, y0, 16, 16, mv0)
                    p1 = fetch_luma(ref_l1[r1], x0, y0, 16, 16, mv1)
                    self.curr_pic.y[y0 : y0 + 16, x0 : x0 + 16] = wp_bi(
                        p0, w_l0[r0][0], w_l0[r0][1], p1, w_l1[r1][0], w_l1[r1][1], luma_wd
                    )
                    cb0, cr0 = fetch_chroma(ref_l0[r0], cx0, cy0, 8, 8, mv0)
                    cb1, cr1 = fetch_chroma(ref_l1[r1], cx0, cy0, 8, 8, mv1)
                    self.curr_pic.cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_bi(
                        cb0, w_l0[r0][2], w_l0[r0][3], cb1, w_l1[r1][2], w_l1[r1][3], chroma_wd
                    )
                    self.curr_pic.cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_bi(
                        cr0, w_l0[r0][4], w_l0[r0][5], cr1, w_l1[r1][4], w_l1[r1][5], chroma_wd
                    )
                elif use_l0:
                    p0 = fetch_luma(ref_l0[r0], x0, y0, 16, 16, mv0)
                    self.curr_pic.y[y0 : y0 + 16, x0 : x0 + 16] = wp_uni(p0, w_l0[r0][0], w_l0[r0][1], luma_wd)
                    cb0, cr0 = fetch_chroma(ref_l0[r0], cx0, cy0, 8, 8, mv0)
                    self.curr_pic.cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_uni(cb0, w_l0[r0][2], w_l0[r0][3], chroma_wd)
                    self.curr_pic.cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_uni(cr0, w_l0[r0][4], w_l0[r0][5], chroma_wd)
                else:
                    p1 = fetch_luma(ref_l1[r1], x0, y0, 16, 16, mv1)
                    self.curr_pic.y[y0 : y0 + 16, x0 : x0 + 16] = wp_uni(p1, w_l1[r1][0], w_l1[r1][1], luma_wd)
                    cb1, cr1 = fetch_chroma(ref_l1[r1], cx0, cy0, 8, 8, mv1)
                    self.curr_pic.cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_uni(cb1, w_l1[r1][2], w_l1[r1][3], chroma_wd)
                    self.curr_pic.cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = wp_uni(cr1, w_l1[r1][4], w_l1[r1][5], chroma_wd)
                grid.decoded_mb[mb_idx] = True
            elif slice_type == SLICE_B and mb_type == 22:
                sub_types = [br.read_ue() for _ in range(4)]
                r0s = [br.read_te(n_l0 - 1) if st in (1, 3) else 0 for st in sub_types]
                r1s = [br.read_te(n_l1 - 1) if st in (2, 3) else 0 for st in sub_types]
                part_coords = ((0, 0), (2, 0), (0, 2), (2, 2))
                mv0s = [(0, 0)] * 4
                mv1s = [(0, 0)] * 4
                for i, st in enumerate(sub_types):
                    bx, by = part_coords[i]
                    if st in (1, 3):
                        mvp = grid.predict_mv(0, mb_x, mb_y, bx, by, 2, r0s[i])
                        mv0s[i] = (mvp[0] + br.read_se(), mvp[1] + br.read_se())
                        grid.set_block(0, mb_x, mb_y, bx, by, 2, 2, r0s[i], mv0s[i])
                    grid.curr_part_done[i] = True
                grid.curr_part_done = [False, False, False, False]
                for i, st in enumerate(sub_types):
                    bx, by = part_coords[i]
                    if st in (2, 3):
                        mvp = grid.predict_mv(1, mb_x, mb_y, bx, by, 2, r1s[i])
                        mv1s[i] = (mvp[0] + br.read_se(), mvp[1] + br.read_se())
                        grid.set_block(1, mb_x, mb_y, bx, by, 2, 2, r1s[i], mv1s[i])
                    grid.curr_part_done[i] = True
                cbp = br.read_ue()
                assert cbp == 0
                for i, st in enumerate(sub_types):
                    bx, by = part_coords[i]
                    x0 = mb_x * 16 + bx * 4
                    y0 = mb_y * 16 + by * 4
                    cx0 = mb_x * 8 + bx * 2
                    cy0 = mb_y * 8 + by * 2
                    r0, r1 = r0s[i], r1s[i]
                    if st == 3:
                        p0 = fetch_luma(ref_l0[r0], x0, y0, 8, 8, mv0s[i])
                        p1 = fetch_luma(ref_l1[r1], x0, y0, 8, 8, mv1s[i])
                        self.curr_pic.y[y0 : y0 + 8, x0 : x0 + 8] = wp_bi(
                            p0, w_l0[r0][0], w_l0[r0][1], p1, w_l1[r1][0], w_l1[r1][1], luma_wd
                        )
                        cb0, cr0 = fetch_chroma(ref_l0[r0], cx0, cy0, 4, 4, mv0s[i])
                        cb1, cr1 = fetch_chroma(ref_l1[r1], cx0, cy0, 4, 4, mv1s[i])
                        self.curr_pic.cb[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_bi(
                            cb0, w_l0[r0][2], w_l0[r0][3], cb1, w_l1[r1][2], w_l1[r1][3], chroma_wd
                        )
                        self.curr_pic.cr[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_bi(
                            cr0, w_l0[r0][4], w_l0[r0][5], cr1, w_l1[r1][4], w_l1[r1][5], chroma_wd
                        )
                    elif st == 1:
                        p0 = fetch_luma(ref_l0[r0], x0, y0, 8, 8, mv0s[i])
                        self.curr_pic.y[y0 : y0 + 8, x0 : x0 + 8] = wp_uni(p0, w_l0[r0][0], w_l0[r0][1], luma_wd)
                        cb0, cr0 = fetch_chroma(ref_l0[r0], cx0, cy0, 4, 4, mv0s[i])
                        self.curr_pic.cb[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_uni(cb0, w_l0[r0][2], w_l0[r0][3], chroma_wd)
                        self.curr_pic.cr[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_uni(cr0, w_l0[r0][4], w_l0[r0][5], chroma_wd)
                    elif st == 2:
                        p1 = fetch_luma(ref_l1[r1], x0, y0, 8, 8, mv1s[i])
                        self.curr_pic.y[y0 : y0 + 8, x0 : x0 + 8] = wp_uni(p1, w_l1[r1][0], w_l1[r1][1], luma_wd)
                        cb1, cr1 = fetch_chroma(ref_l1[r1], cx0, cy0, 4, 4, mv1s[i])
                        self.curr_pic.cb[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_uni(cb1, w_l1[r1][2], w_l1[r1][3], chroma_wd)
                        self.curr_pic.cr[cy0 : cy0 + 4, cx0 : cx0 + 4] = wp_uni(cr1, w_l1[r1][4], w_l1[r1][5], chroma_wd)
                    else:
                        raise ValueError(f"Unsupported sub_mb_type {st}")
                grid.decoded_mb[mb_idx] = True
            else:
                raise ValueError(f"Unsupported slice_type={slice_type} mb_type={mb_type}")

            mb_idx += 1
            # Check rbsp_trailing_bits (1 bit followed by 0s at end of slice RBSP)
            rem_bits = len(br.data) * 8 - br.bitpos
            if rem_bits <= 8:
                tail = br.data[br.bitpos >> 3] & ((1 << rem_bits) - 1) if rem_bits > 0 else 0
                if rem_bits > 0 and tail == (1 << (rem_bits - 1)):
                    break

        return mb_idx == total_mbs
