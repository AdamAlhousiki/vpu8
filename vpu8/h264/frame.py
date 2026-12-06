"""High-level H.264 frame & slice builders for VPU-8 and Wireworld."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bitstream import BitWriter, pack_nal_unit
from .headers import (
    PPSConfig,
    PredWeightTable,
    RefPicMod,
    RefWeight,
    SLICE_B,
    SLICE_I,
    SLICE_P,
    SPSConfig,
    SliceHeaderConfig,
    encode_pps_nal,
    encode_sps_nal,
    write_slice_header,
)
from .macroblock import MacroblockSpec, encode_macroblocks


@dataclass(frozen=True)
class SliceSpec:
    first_mb: int
    slice_type: int
    mbs: list[MacroblockSpec]
    num_ref_l0: int = 1
    num_ref_l1: int = 1
    ref_pic_list_mod_l0: list[RefPicMod] = ()  # type: ignore[assignment]
    ref_pic_list_mod_l1: list[RefPicMod] = ()  # type: ignore[assignment]
    pred_weight_table: PredWeightTable | None = None


def encode_idr_ipcm_frame(
    sps: SPSConfig,
    y_plane: np.ndarray,
    cb_plane: np.ndarray | None = None,
    cr_plane: np.ndarray | None = None,
    frame_num: int = 0,
    poc_lsb: int = 0,
    idr_pic_id: int = 0,
    pps: PPSConfig | None = None,
) -> bytes:
    """Encode an IDR I-frame using exact lossless I_PCM macroblocks."""
    coded_w = sps.mb_width * 16
    coded_h = sps.mb_height * 16
    y = np.full((coded_h, coded_w), 0, dtype=np.uint8)
    h_in, w_in = y_plane.shape
    y[:h_in, :w_in] = y_plane

    cb = np.full((coded_h // 2, coded_w // 2), 128, dtype=np.uint8)
    cr = np.full((coded_h // 2, coded_w // 2), 128, dtype=np.uint8)
    if cb_plane is not None:
        ch, cw = cb_plane.shape
        cb[:ch, :cw] = cb_plane
    if cr_plane is not None:
        ch, cw = cr_plane.shape
        cr[:ch, :cw] = cr_plane

    mbs: list[MacroblockSpec] = []
    for my in range(sps.mb_height):
        for mx in range(sps.mb_width):
            mbs.append(
                MacroblockSpec(
                    kind="I_PCM",
                    luma=y[my * 16 : (my + 1) * 16, mx * 16 : (mx + 1) * 16],
                    cb=cb[my * 8 : (my + 1) * 8, mx * 8 : (mx + 1) * 8],
                    cr=cr[my * 8 : (my + 1) * 8, mx * 8 : (mx + 1) * 8],
                )
            )

    bw = BitWriter()
    pps_eff = pps if pps is not None else PPSConfig()
    sh = SliceHeaderConfig(
        first_mb_in_slice=0,
        slice_type=SLICE_I,
        frame_num=frame_num,
        pic_order_cnt_lsb=poc_lsb,
        nal_ref_idc=3,
        nal_unit_type=5,
        idr_pic_id=idr_pic_id,
        pps_id=pps_eff.pps_id,
    )
    write_slice_header(bw, sps, pps_eff, sh)
    encode_macroblocks(bw, SLICE_I, sps.mb_width, sps.mb_height, 0, mbs)
    bw.write_rbsp_trailing_bits()
    return pack_nal_unit(nal_ref_idc=3, nal_unit_type=5, rbsp=bw.to_rbsp())


def encode_frame_slices(
    sps: SPSConfig,
    pps: PPSConfig,
    slices: list[SliceSpec],
    frame_num: int,
    poc_lsb: int,
    nal_ref_idc: int = 2,
    nal_unit_type: int = 1,
) -> bytes:
    """Encode a non-IDR frame made of one or more slices."""
    out = bytearray()
    for sl in slices:
        bw = BitWriter()
        sh = SliceHeaderConfig(
            first_mb_in_slice=sl.first_mb,
            slice_type=sl.slice_type,
            frame_num=frame_num,
            pic_order_cnt_lsb=poc_lsb,
            nal_ref_idc=nal_ref_idc,
            nal_unit_type=nal_unit_type,
            pps_id=pps.pps_id,
            num_ref_idx_l0_active=sl.num_ref_l0,
            num_ref_idx_l1_active=sl.num_ref_l1,
            ref_pic_list_mod_l0=list(sl.ref_pic_list_mod_l0),
            ref_pic_list_mod_l1=list(sl.ref_pic_list_mod_l1),
            pred_weight_table=sl.pred_weight_table,
        )
        write_slice_header(bw, sps, pps, sh)
        encode_macroblocks(
            bw,
            sl.slice_type,
            sps.mb_width,
            sps.mb_height,
            sl.first_mb,
            sl.mbs,
            num_ref_l0=sl.num_ref_l0,
            num_ref_l1=sl.num_ref_l1,
        )
        bw.write_rbsp_trailing_bits()
        out.extend(pack_nal_unit(nal_ref_idc=nal_ref_idc, nal_unit_type=nal_unit_type, rbsp=bw.to_rbsp()))
    return bytes(out)


def ref_mod_prev(delta_frame_num: int) -> list[RefPicMod]:
    """Return ref_pic_list_modification pointing L0[0]/L1[0] to CurrPicNum - delta_frame_num."""
    if delta_frame_num <= 0:
        raise ValueError("delta_frame_num must be >= 1")
    return [RefPicMod(idc=0, val_minus1=delta_frame_num - 1)]


def ref_mod_offsets(deltas: list[int], max_frame_num: int = 16) -> list[RefPicMod]:
    """Build a ref_pic_list_modification sequence for a list of positive frame_num deltas."""
    if not deltas:
        return []
    mods: list[RefPicMod] = []
    pred = 0  # relative to CurrPicNum (CurrPicNum - pred mod max_frame_num)
    # Using absolute target offsets relative to CurrPicNum:
    # Target picNum = (CurrPicNum - d) mod max_frame_num.
    # Starting picNumPred = CurrPicNum (delta = 0).
    cur_d = 0
    for d in deltas:
        if d <= 0 or d >= max_frame_num:
            raise ValueError(f"delta {d} out of range 1..{max_frame_num - 1}")
        # Wait: idc=0 subtracts (val_minus1 + 1), idc=1 adds (val_minus1 + 1) mod max_frame_num.
        diff_sub = (d - cur_d) % max_frame_num
        if diff_sub == 0:
            # Repeat same reference frame: add max_frame_num? No, valid idc=0/1 allows abs_diff_pic_num_minus1 in 0..max_frame_num-1.
            # Note: idc=0 with val_minus1 = max_frame_num - 1 subtracts max_frame_num == 0 mod max_frame_num!
            mods.append(RefPicMod(idc=0, val_minus1=max_frame_num - 1))
        else:
            mods.append(RefPicMod(idc=0, val_minus1=diff_sub - 1))
        cur_d = d
    return mods


def build_stream(sps: SPSConfig, pps: PPSConfig, frames: list[bytes]) -> bytes:
    """Concatenate SPS, PPS, and encoded frame NAL units into an Annex-B bitstream."""
    return encode_sps_nal(sps) + encode_pps_nal(pps) + b"".join(frames)


def weight_entry(w: int, o: int, cw: tuple[int, int] | None = None, co: tuple[int, int] = (0, 0)) -> RefWeight:
    return RefWeight(luma_weight=w, luma_offset=o, chroma_weight=cw, chroma_offset=co)
