"""H.264 SPS, PPS, and Slice Header encoders (Main Profile, CAVLC, explicit weighted pred)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .bitstream import BitWriter, pack_nal_unit

SLICE_P = 0
SLICE_B = 1
SLICE_I = 2


@dataclass(frozen=True)
class SPSConfig:
    width: int
    height: int
    max_num_ref_frames: int = 4
    max_dec_frame_buffering: int | None = None
    max_num_reorder_frames: int = 0
    profile_idc: int = 77  # Main profile
    level_idc: int = 41    # Level 4.1 (supports 1080p @ 30fps, DPB >= 4 frames)
    log2_max_frame_num_minus4: int = 0  # MaxFrameNum = 16
    log2_max_poc_lsb_minus4: int = 0    # MaxPicOrderCntLsb = 16
    log2_max_mv_length_horizontal: int = 13  # < 8192 qpel (< 2048 px, Level 4.1)
    log2_max_mv_length_vertical: int = 11    # < 2048 qpel (< 512 px, Level 4.1)
    sps_id: int = 0

    @property
    def mb_width(self) -> int:
        return (self.width + 15) // 16

    @property
    def mb_height(self) -> int:
        return (self.height + 15) // 16


@dataclass(frozen=True)
class PPSConfig:
    pps_id: int = 0
    sps_id: int = 0
    num_ref_idx_l0_default_active_minus1: int = 0
    num_ref_idx_l1_default_active_minus1: int = 0
    weighted_pred_flag: int = 1
    weighted_bipred_idc: int = 1  # Explicit weighted prediction
    pic_init_qp_minus26: int = 0
    deblocking_filter_control_present_flag: int = 1


@dataclass(frozen=True)
class RefWeight:
    luma_weight: int | None = None
    luma_offset: int = 0
    chroma_weight: tuple[int, int] | None = None
    chroma_offset: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class PredWeightTable:
    luma_log2_weight_denom: int = 0
    chroma_log2_weight_denom: int = 0
    l0: list[RefWeight] = field(default_factory=list)
    l1: list[RefWeight] = field(default_factory=list)


@dataclass(frozen=True)
class RefPicMod:
    """One modification_of_pic_nums_idc command (0=sub, 1=add, 2=long-term)."""
    idc: int
    val_minus1: int


@dataclass(frozen=True)
class SliceHeaderConfig:
    first_mb_in_slice: int
    slice_type: int
    frame_num: int
    pic_order_cnt_lsb: int
    nal_ref_idc: int = 3
    nal_unit_type: int = 1  # 5 for IDR, 1 for non-IDR
    idr_pic_id: int = 0
    pps_id: int = 0
    direct_spatial_mv_pred_flag: int = 1
    num_ref_idx_l0_active: int = 1
    num_ref_idx_l1_active: int = 1
    ref_pic_list_mod_l0: list[RefPicMod] = field(default_factory=list)
    ref_pic_list_mod_l1: list[RefPicMod] = field(default_factory=list)
    pred_weight_table: PredWeightTable | None = None
    disable_deblocking_filter_idc: int = 1  # 1 = deblocking disabled
    slice_qp_delta: int = 0


def encode_sps_nal(cfg: SPSConfig) -> bytes:
    """Encode an H.264 SPS NAL unit (Annex-B)."""
    frame_mbs = cfg.mb_width * cfg.mb_height
    buf_frames = cfg.max_dec_frame_buffering if cfg.max_dec_frame_buffering is not None else cfg.max_num_ref_frames
    dpb_frames = max(buf_frames, cfg.max_num_ref_frames)
    if cfg.level_idc == 41:
        if frame_mbs > 8192:
            raise ValueError(f"Frame size {frame_mbs} MBs exceeds Level 4.1 MaxFS=8192")
        if dpb_frames * frame_mbs > 32768:
            raise ValueError(f"DPB {dpb_frames}*{frame_mbs} MBs exceeds Level 4.1 MaxDPB=32768")
    bw = BitWriter()
    bw.write_bits(cfg.profile_idc, 8)
    # constraint_set0..5 + reserved_zero_2bits; constraint_set1=1 for Main profile compat
    bw.write_bits(0x40 if cfg.profile_idc == 77 else 0x00, 8)
    bw.write_bits(cfg.level_idc, 8)
    bw.write_ue(cfg.sps_id)
    bw.write_ue(cfg.log2_max_frame_num_minus4)
    bw.write_ue(0)  # pic_order_cnt_type = 0
    bw.write_ue(cfg.log2_max_poc_lsb_minus4)
    bw.write_ue(cfg.max_num_ref_frames)
    bw.write_bit(0)  # gaps_in_frame_num_value_allowed_flag
    bw.write_ue(cfg.mb_width - 1)
    bw.write_ue(cfg.mb_height - 1)
    bw.write_bit(1)  # frame_mbs_only_flag
    bw.write_bit(1)  # direct_8x8_inference_flag

    coded_w = cfg.mb_width * 16
    coded_h = cfg.mb_height * 16
    if coded_w != cfg.width or coded_h != cfg.height:
        # 4:2:0 cropping units are 2 pixels horizontally and 2 pixels vertically (frame_mbs_only=1)
        assert (coded_w - cfg.width) % 2 == 0 and (coded_h - cfg.height) % 2 == 0
        bw.write_bit(1)  # frame_cropping_flag
        bw.write_ue(0)
        bw.write_ue((coded_w - cfg.width) // 2)
        bw.write_ue(0)
        bw.write_ue((coded_h - cfg.height) // 2)
    else:
        bw.write_bit(0)

    # VUI parameters: set bitstream_restriction_flag=1 with max_num_reorder_frames=0
    bw.write_bit(1)  # vui_parameters_present_flag
    bw.write_bit(0)  # aspect_ratio_info_present_flag
    bw.write_bit(0)  # overscan_info_present_flag
    bw.write_bit(0)  # video_signal_type_present_flag
    bw.write_bit(0)  # chroma_loc_info_present_flag
    bw.write_bit(0)  # timing_info_present_flag
    bw.write_bit(0)  # nal_hrd_parameters_present_flag
    bw.write_bit(0)  # vcl_hrd_parameters_present_flag
    bw.write_bit(0)  # pic_struct_present_flag
    bw.write_bit(1)  # bitstream_restriction_flag
    bw.write_bit(1)  # motion_vectors_over_pic_boundaries_flag
    bw.write_ue(0)   # max_bytes_per_pic_denom
    bw.write_ue(0)   # max_bits_per_mb_denom
    bw.write_ue(cfg.log2_max_mv_length_horizontal)
    bw.write_ue(cfg.log2_max_mv_length_vertical)
    bw.write_ue(cfg.max_num_reorder_frames)
    bw.write_ue(dpb_frames)

    bw.write_rbsp_trailing_bits()
    return pack_nal_unit(nal_ref_idc=3, nal_unit_type=7, rbsp=bw.to_rbsp())


def encode_pps_nal(cfg: PPSConfig) -> bytes:
    """Encode an H.264 PPS NAL unit (Annex-B)."""
    bw = BitWriter()
    bw.write_ue(cfg.pps_id)
    bw.write_ue(cfg.sps_id)
    bw.write_bit(0)  # entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0)  # bottom_field_pic_order_in_frame_present_flag = 0
    bw.write_ue(0)   # num_slice_groups_minus1 = 0
    bw.write_ue(cfg.num_ref_idx_l0_default_active_minus1)
    bw.write_ue(cfg.num_ref_idx_l1_default_active_minus1)
    bw.write_bit(cfg.weighted_pred_flag)
    bw.write_bits(cfg.weighted_bipred_idc, 2)
    bw.write_se(cfg.pic_init_qp_minus26)
    bw.write_se(0)   # pic_init_qs_minus26
    bw.write_se(0)   # chroma_qp_index_offset
    bw.write_bit(cfg.deblocking_filter_control_present_flag)
    bw.write_bit(0)  # constrained_intra_pred_flag
    bw.write_bit(0)  # redundant_pic_cnt_present_flag
    bw.write_rbsp_trailing_bits()
    return pack_nal_unit(nal_ref_idc=3, nal_unit_type=8, rbsp=bw.to_rbsp())


def _write_ref_pic_mod_list(bw: BitWriter, mods: list[RefPicMod]) -> None:
    if not mods:
        bw.write_bit(0)
        return
    bw.write_bit(1)
    for m in mods:
        bw.write_ue(m.idc)
        bw.write_ue(m.val_minus1)
    bw.write_ue(3)  # terminate modification loop


def _write_pred_weight_list(bw: BitWriter, entries: list[RefWeight]) -> None:
    for e in entries:
        if e.luma_weight is not None:
            bw.write_bit(1)
            bw.write_se(e.luma_weight)
            bw.write_se(e.luma_offset)
        else:
            bw.write_bit(0)
        if e.chroma_weight is not None:
            bw.write_bit(1)
            for j in range(2):
                bw.write_se(e.chroma_weight[j])
                bw.write_se(e.chroma_offset[j])
        else:
            bw.write_bit(0)


def write_slice_header(bw: BitWriter, sps: SPSConfig, pps: PPSConfig, sh: SliceHeaderConfig) -> None:
    """Write slice_header() syntax into BitWriter."""
    bw.write_ue(sh.first_mb_in_slice)
    bw.write_ue(sh.slice_type)
    bw.write_ue(sh.pps_id)

    frame_num_bits = sps.log2_max_frame_num_minus4 + 4
    bw.write_bits(sh.frame_num & ((1 << frame_num_bits) - 1), frame_num_bits)

    if sh.nal_unit_type == 5:  # IdrPicFlag
        bw.write_ue(sh.idr_pic_id)

    poc_bits = sps.log2_max_poc_lsb_minus4 + 4
    bw.write_bits(sh.pic_order_cnt_lsb & ((1 << poc_bits) - 1), poc_bits)

    if sh.slice_type == SLICE_B:
        bw.write_bit(sh.direct_spatial_mv_pred_flag)

    if sh.slice_type in (SLICE_P, SLICE_B):
        override = (
            sh.num_ref_idx_l0_active - 1 != pps.num_ref_idx_l0_default_active_minus1
            or (sh.slice_type == SLICE_B and sh.num_ref_idx_l1_active - 1 != pps.num_ref_idx_l1_default_active_minus1)
        )
        bw.write_bit(1 if override else 0)
        if override:
            bw.write_ue(sh.num_ref_idx_l0_active - 1)
            if sh.slice_type == SLICE_B:
                bw.write_ue(sh.num_ref_idx_l1_active - 1)

        # ref_pic_list_modification()
        _write_ref_pic_mod_list(bw, sh.ref_pic_list_mod_l0)
        if sh.slice_type == SLICE_B:
            _write_ref_pic_mod_list(bw, sh.ref_pic_list_mod_l1)

    # pred_weight_table()
    if (pps.weighted_pred_flag and sh.slice_type == SLICE_P) or (
        pps.weighted_bipred_idc == 1 and sh.slice_type == SLICE_B
    ):
        pwt = sh.pred_weight_table
        if pwt is None:
            raise ValueError("pred_weight_table required for weighted P/B slice")
        if len(pwt.l0) != sh.num_ref_idx_l0_active:
            raise ValueError(f"pred_weight_table.l0 length {len(pwt.l0)} != {sh.num_ref_idx_l0_active}")
        if sh.slice_type == SLICE_B and len(pwt.l1) != sh.num_ref_idx_l1_active:
            raise ValueError(f"pred_weight_table.l1 length {len(pwt.l1)} != {sh.num_ref_idx_l1_active}")

        bw.write_ue(pwt.luma_log2_weight_denom)
        bw.write_ue(pwt.chroma_log2_weight_denom)
        _write_pred_weight_list(bw, pwt.l0)
        if sh.slice_type == SLICE_B:
            _write_pred_weight_list(bw, pwt.l1)

    # dec_ref_pic_marking()
    if sh.nal_ref_idc != 0:
        if sh.nal_unit_type == 5:
            bw.write_bit(0)  # no_output_of_prior_pics_flag
            bw.write_bit(0)  # long_term_reference_flag
        else:
            bw.write_bit(0)  # adaptive_ref_pic_marking_mode_flag = 0 (sliding window)

    bw.write_se(sh.slice_qp_delta)

    if pps.deblocking_filter_control_present_flag:
        bw.write_ue(sh.disable_deblocking_filter_idc)
        if sh.disable_deblocking_filter_idc != 1:
            bw.write_se(0)  # slice_alpha_c0_offset_div2
            bw.write_se(0)  # slice_beta_offset_div2
