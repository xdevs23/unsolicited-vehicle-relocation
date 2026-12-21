// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, ComparePredicate, IrErrorKind, ScalarType, ShaderError, WaveSize};

use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_flow_lattice::{SgprOrigin, eval_src32, eval_src64};
use crate::descriptor_flow_vgpr::{
    DescriptorFlowState, const_lane_index, eval_val32, eval_val64, is_exact_sampler_heap_lane,
    is_exact_sampler_heap_origin, origin_contains_sampler_heap, vop_has_dpp_or_sdwa,
    vop_has_modifiers,
};
use crate::descriptor_track::{
    DS_OP_BPERMUTE_B32, DS_OP_SWIZZLE_B32, inst_reads_scalar_range, inst_uses_resource_descriptor,
};
use crate::opcodes::{
    SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_CSELECT_B32,
    SOP2_OP_CSELECT_B64, SOPC_OP_CMP_EQ_I32, SOPC_OP_CMP_EQ_U32, SOPC_OP_CMP_EQ_U64,
    SOPC_OP_CMP_LG_I32, SOPC_OP_CMP_LG_U32, SOPC_OP_CMP_LG_U64, VOP_CNDMASK_B32, VOP_MOV_B32,
    VOP_READFIRSTLANE_B32, VOP_SWAP_B32, VOP2_BASE, VOP3_PERMLANE16_B32, VOP3_PERMLANEX16_B32,
    VOP3_READLANE_B32, VOP3_WRITELANE_B32, VopcKind, decode_vopc_op,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::vgpr_effects::inst_reads_vgpr;

#[derive(Clone, Copy)]
pub(crate) enum CleanHandleOp {
    ScalarMove,
    ScalarCmov32 {
        dst: u8,
        src0: SrcOperand,
    },
    ScalarCmov64 {
        dst: u8,
        src0: SrcOperand,
    },
    ScalarCselect32 {
        dst: u8,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    ScalarCselect64 {
        dst: u8,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    CompareOnly,
    WriteLane {
        vdst: u8,
        src0: SrcOperand,
        lane: u8,
    },
    ReadLane {
        sdst: Option<u8>,
        vsrc: u8,
        lane: u8,
    },
    ReadFirstLane {
        sdst: u8,
        src0: SrcOperand,
    },
    VgprMov {
        vdst: u8,
        src0: SrcOperand,
    },
    VgprCndMask {
        vdst: u8,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    VgprSwap {
        vdst: u8,
        src_v: u8,
    },
}

fn sampler_select_pair_matches(a: &SgprOrigin, b: &SgprOrigin) -> bool {
    if !origin_contains_sampler_heap(a) && !origin_contains_sampler_heap(b) {
        return true;
    }
    is_exact_sampler_heap_origin(a) && a == b
}

const fn sampler_cmp_pair_matches_32(a: &SgprOrigin, b: &SgprOrigin) -> bool {
    if !origin_contains_sampler_heap(a) && !origin_contains_sampler_heap(b) {
        return true;
    }
    is_exact_sampler_heap_lane(a, 0) && is_exact_sampler_heap_lane(b, 0)
}

const fn sampler_cmp_pair_matches_64(
    lo0: &SgprOrigin,
    hi0: &SgprOrigin,
    lo1: &SgprOrigin,
    hi1: &SgprOrigin,
) -> bool {
    let any_sampler = origin_contains_sampler_heap(lo0)
        || origin_contains_sampler_heap(hi0)
        || origin_contains_sampler_heap(lo1)
        || origin_contains_sampler_heap(hi1);
    if !any_sampler {
        return true;
    }
    is_exact_sampler_heap_lane(lo0, 0)
        && is_exact_sampler_heap_lane(lo1, 0)
        && is_exact_sampler_heap_lane(hi0, 1)
        && is_exact_sampler_heap_lane(hi1, 1)
}

fn src_touches_sampler_spill(src: SrcOperand, width: u8, state: &DescriptorFlowState) -> bool {
    let SrcOperand::Vgpr(reg) = src else {
        return false;
    };
    (0..width).any(|lane| state.vgpr_has_sampler_spill(reg.saturating_add(lane)))
}

fn classify_clean_scalar_op(
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
) -> Option<CleanHandleOp> {
    match *kind {
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(_),
            ..
        } => Some(CleanHandleOp::ScalarMove),
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B32,
            sdst: ScalarDst::Sgpr(dst),
            src0,
        } if sampler_select_pair_matches(state.sgpr(dst), &eval_src32(src0, &state.sgprs)) => {
            Some(CleanHandleOp::ScalarCmov32 { dst, src0 })
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B64,
            sdst: ScalarDst::Sgpr(dst),
            src0,
        } => {
            let (lo, hi) = eval_src64(src0, &state.sgprs);
            (sampler_select_pair_matches(state.sgpr(dst), &lo)
                && sampler_select_pair_matches(state.sgpr(dst.saturating_add(1)), &hi))
            .then_some(CleanHandleOp::ScalarCmov64 { dst, src0 })
        }
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B32,
            sdst: ScalarDst::Sgpr(dst),
            src0,
            src1,
        } if sampler_select_pair_matches(
            &eval_src32(src0, &state.sgprs),
            &eval_src32(src1, &state.sgprs),
        ) =>
        {
            Some(CleanHandleOp::ScalarCselect32 { dst, src0, src1 })
        }
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B64,
            sdst: ScalarDst::Sgpr(dst),
            src0,
            src1,
        } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            (sampler_select_pair_matches(&lo0, &lo1) && sampler_select_pair_matches(&hi0, &hi1))
                .then_some(CleanHandleOp::ScalarCselect64 { dst, src0, src1 })
        }
        Gfx10InstKind::Sopc {
            op: SOPC_OP_CMP_EQ_I32 | SOPC_OP_CMP_LG_I32 | SOPC_OP_CMP_EQ_U32 | SOPC_OP_CMP_LG_U32,
            src0,
            src1,
        } if sampler_cmp_pair_matches_32(
            &eval_src32(src0, &state.sgprs),
            &eval_src32(src1, &state.sgprs),
        ) =>
        {
            Some(CleanHandleOp::CompareOnly)
        }
        Gfx10InstKind::Sopc {
            op: SOPC_OP_CMP_EQ_U64 | SOPC_OP_CMP_LG_U64,
            src0,
            src1,
        } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            sampler_cmp_pair_matches_64(&lo0, &hi0, &lo1, &hi1)
                .then_some(CleanHandleOp::CompareOnly)
        }
        _ => None,
    }
}

fn is_clean_vopc_sampler_cmp(
    op: u16,
    src0: SrcOperand,
    src1: SrcOperand,
    state: &DescriptorFlowState,
) -> bool {
    match decode_vopc_op(op.to_le_bytes()[0]) {
        Some(VopcKind::Compare {
            scalar: ScalarType::I32 | ScalarType::U32,
            predicate: ComparePredicate::Eq | ComparePredicate::Ne,
            ..
        }) => {
            !src_touches_sampler_spill(src0, 1, state)
                && !src_touches_sampler_spill(src1, 1, state)
                && sampler_cmp_pair_matches_32(&eval_val32(src0, state), &eval_val32(src1, state))
        }
        Some(VopcKind::Compare {
            scalar: ScalarType::I64 | ScalarType::U64,
            predicate: ComparePredicate::Eq | ComparePredicate::Ne,
            ..
        }) => {
            let (lo0, hi0) = eval_val64(src0, state);
            let (lo1, hi1) = eval_val64(src1, state);
            !src_touches_sampler_spill(src0, 2, state)
                && !src_touches_sampler_spill(src1, 2, state)
                && sampler_cmp_pair_matches_64(&lo0, &hi0, &lo1, &hi1)
        }
        _ => false,
    }
}

fn classify_clean_vop_lane_op(
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> Option<CleanHandleOp> {
    match *kind {
        Gfx10InstKind::Vop {
            op: VOP3_WRITELANE_B32,
            vdst,
            src0,
            src1,
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers)
            && !vop_has_dpp_or_sdwa(src0)
            && !src_touches_sampler_spill(src0, 1, state)
            && !state.vgpr_holds_sampler_in_any_lane(vdst) =>
        {
            const_lane_index(src1, wave_size).map(|lane| CleanHandleOp::WriteLane {
                vdst,
                src0,
                lane,
            })
        }
        Gfx10InstKind::Vop {
            op: VOP3_READLANE_B32,
            sdst,
            src0: SrcOperand::Vgpr(vsrc),
            src1,
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers) => {
            let lane = const_lane_index(src1, wave_size)?;
            match sdst {
                Some(ScalarDst::Sgpr(dst)) => Some(CleanHandleOp::ReadLane {
                    sdst: Some(dst),
                    vsrc,
                    lane,
                }),
                _ if !state.vgpr_holds_sampler_in_any_lane(vsrc)
                    && !origin_contains_sampler_heap(state.spill_lane(vsrc, lane)) =>
                {
                    Some(CleanHandleOp::ReadLane {
                        sdst: None,
                        vsrc,
                        lane,
                    })
                }
                _ => None,
            }
        }
        Gfx10InstKind::Vop {
            op: VOP_READFIRSTLANE_B32,
            sdst: Some(ScalarDst::Sgpr(sdst)),
            src0,
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers)
            && !vop_has_dpp_or_sdwa(src0)
            && !src_touches_sampler_spill(src0, 1, state) =>
        {
            Some(CleanHandleOp::ReadFirstLane { sdst, src0 })
        }
        _ => None,
    }
}

fn classify_clean_vop_op(
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> Option<CleanHandleOp> {
    if let Some(lane_op) = classify_clean_vop_lane_op(kind, state, wave_size) {
        return Some(lane_op);
    }
    match *kind {
        Gfx10InstKind::Vop {
            op: VOP_MOV_B32,
            vdst,
            src0,
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers)
            && !vop_has_dpp_or_sdwa(src0)
            && !src_touches_sampler_spill(src0, 1, state) =>
        {
            Some(CleanHandleOp::VgprMov { vdst, src0 })
        }
        Gfx10InstKind::Vop {
            op: VOP_SWAP_B32,
            vdst,
            src0: SrcOperand::Vgpr(src_v),
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers)
            && !state.vgpr_has_sampler_spill(vdst)
            && !state.vgpr_has_sampler_spill(src_v) =>
        {
            Some(CleanHandleOp::VgprSwap { vdst, src_v })
        }
        Gfx10InstKind::Vop {
            op: VOP_CNDMASK_B32,
            vdst,
            src0,
            src1: Some(src1),
            src2,
            modifiers,
            ..
        } => {
            let mask_reads_sampler = src2.is_some_and(|m| match wave_size {
                WaveSize::Wave32 => origin_contains_sampler_heap(&eval_src32(m, &state.sgprs)),
                WaveSize::Wave64 => {
                    let (lo, hi) = eval_src64(m, &state.sgprs);
                    origin_contains_sampler_heap(&lo) || origin_contains_sampler_heap(&hi)
                }
            });
            (!vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && !mask_reads_sampler
                && !src_touches_sampler_spill(src0, 1, state)
                && !src_touches_sampler_spill(src1, 1, state)
                && sampler_select_pair_matches(&eval_val32(src0, state), &eval_val32(src1, state)))
            .then_some(CleanHandleOp::VgprCndMask { vdst, src0, src1 })
        }
        Gfx10InstKind::Vop {
            op,
            src0,
            src1: Some(src1),
            modifiers,
            ..
        } if op < VOP2_BASE
            && !vop_has_modifiers(modifiers)
            && !vop_has_dpp_or_sdwa(src0)
            && is_clean_vopc_sampler_cmp(op, src0, src1, state) =>
        {
            Some(CleanHandleOp::CompareOnly)
        }
        _ => None,
    }
}

pub(crate) fn classify_clean_handle_op(
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> Option<CleanHandleOp> {
    classify_clean_scalar_op(kind, state).or_else(|| classify_clean_vop_op(kind, state, wave_size))
}

const fn inst_may_read_inactive_vgpr_lanes(kind: &Gfx10InstKind) -> bool {
    match *kind {
        Gfx10InstKind::Vop { op, src0, .. } => {
            matches!(
                op,
                VOP3_READLANE_B32 | VOP3_PERMLANE16_B32 | VOP3_PERMLANEX16_B32
            ) || matches!(src0, SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_))
        }
        Gfx10InstKind::Ds { op, .. } => matches!(op, DS_OP_BPERMUTE_B32 | DS_OP_SWIZZLE_B32),
        _ => false,
    }
}

pub(crate) fn validate_sampler_heap_access(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
    verified_clean_op: Option<CleanHandleOp>,
) -> Result<(), ShaderError> {
    if verified_clean_op
        .or_else(|| classify_clean_handle_op(kind, state, wave_size))
        .is_some()
    {
        return Ok(());
    }
    for (reg_idx, origin) in state.sgprs.iter().enumerate() {
        if !origin_contains_sampler_heap(origin) {
            continue;
        }
        let Ok(reg) = u8::try_from(reg_idx) else {
            continue;
        };
        let reg_end = reg.saturating_add(1);
        if inst_reads_scalar_range(kind, wave_size, reg, reg_end) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            });
        }
        if inst_uses_resource_descriptor(kind, reg, reg_end) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr: reg },
            });
        }
    }
    if inst_may_read_inactive_vgpr_lanes(kind) {
        for vreg in state.any_lane_sampler_vgprs() {
            if inst_reads_vgpr(kind, vreg) {
                return Err(ShaderError::InvalidIr {
                    block,
                    reason: IrErrorKind::ScalarReadOfDescriptorHandle,
                });
            }
        }
        return Ok(());
    }
    for vreg in state.active_vgpr_keys() {
        if origin_contains_sampler_heap(state.vgpr(vreg)) && inst_reads_vgpr(kind, vreg) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            });
        }
    }
    for &(vreg, _) in state.spill_lanes.keys() {
        if state.vgpr_holds_sampler_heap(vreg) && inst_reads_vgpr(kind, vreg) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            });
        }
    }
    Ok(())
}
