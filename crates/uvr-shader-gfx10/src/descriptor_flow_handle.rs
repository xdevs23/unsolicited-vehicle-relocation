// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, ComparePredicate, IrErrorKind, ScalarType, ShaderError, WaveSize};

use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_flow_lattice::{SgprOrigin, eval_src32, eval_src64};
use crate::descriptor_flow_vgpr::{
    DescriptorFlowState, const_lane_index, eval_val32, eval_val64, is_sampler_heap_origin,
    vop_has_dpp_or_sdwa, vop_has_modifiers,
};
use crate::descriptor_track::{inst_reads_scalar_range, inst_uses_resource_descriptor};
use crate::opcodes::{
    SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_CSELECT_B32,
    SOP2_OP_CSELECT_B64, VOP_CNDMASK_B32, VOP_MOV_B32, VOP_READFIRSTLANE_B32, VOP_SWAP_B32,
    VOP2_BASE, VOP3_READLANE_B32, VOP3_WRITELANE_B32, VopcKind, decode_vopc_op,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::vgpr_effects::inst_reads_vgpr;

fn sampler_pair_matches(a: &SgprOrigin, b: &SgprOrigin) -> bool {
    (!is_sampler_heap_origin(a) && !is_sampler_heap_origin(b)) || a == b
}

fn src_touches_sampler_spill(src: SrcOperand, width: u8, state: &DescriptorFlowState) -> bool {
    let SrcOperand::Vgpr(reg) = src else {
        return false;
    };
    (0..width).any(|lane| state.vgpr_has_sampler_spill(reg.saturating_add(lane)))
}

fn is_clean_scalar_handle_op(kind: &Gfx10InstKind, state: &DescriptorFlowState) -> bool {
    match *kind {
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(_),
            ..
        } => true,
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => sampler_pair_matches(state.sgpr(reg), &eval_src32(src0, &state.sgprs)),
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let (lo, hi) = eval_src64(src0, &state.sgprs);
            sampler_pair_matches(state.sgpr(reg), &lo)
                && sampler_pair_matches(state.sgpr(reg.saturating_add(1)), &hi)
        }
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B32,
            sdst: ScalarDst::Sgpr(_),
            src0,
            src1,
        }
        | Gfx10InstKind::Sopc {
            op: 0 | 1 | 6 | 7,
            src0,
            src1,
        } => sampler_pair_matches(
            &eval_src32(src0, &state.sgprs),
            &eval_src32(src1, &state.sgprs),
        ),
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B64,
            sdst: ScalarDst::Sgpr(_),
            src0,
            src1,
        }
        | Gfx10InstKind::Sopc {
            op: 18 | 19,
            src0,
            src1,
        } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            sampler_pair_matches(&lo0, &lo1) && sampler_pair_matches(&hi0, &hi1)
        }
        _ => false,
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
                && sampler_pair_matches(&eval_val32(src0, state), &eval_val32(src1, state))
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
                && sampler_pair_matches(&lo0, &lo1)
                && sampler_pair_matches(&hi0, &hi1)
        }
        _ => false,
    }
}

fn is_clean_vop_handle_op(
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> bool {
    match *kind {
        Gfx10InstKind::Vop {
            op: VOP3_WRITELANE_B32,
            src0,
            src1,
            modifiers,
            ..
        } => {
            !vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && !src_touches_sampler_spill(src0, 1, state)
                && const_lane_index(src1, wave_size).is_some()
        }
        Gfx10InstKind::Vop {
            op: VOP3_READLANE_B32,
            sdst,
            src0: SrcOperand::Vgpr(vsrc),
            src1,
            modifiers,
            ..
        } if !vop_has_modifiers(modifiers) => {
            const_lane_index(src1, wave_size).is_some_and(|lane| {
                matches!(sdst, Some(ScalarDst::Sgpr(_)))
                    || (!is_sampler_heap_origin(state.vgpr(vsrc))
                        && !is_sampler_heap_origin(state.spill_lane(vsrc, lane)))
            })
        }
        Gfx10InstKind::Vop {
            op: VOP_READFIRSTLANE_B32,
            sdst: Some(ScalarDst::Sgpr(_)),
            src0,
            modifiers,
            ..
        }
        | Gfx10InstKind::Vop {
            op: VOP_MOV_B32,
            src0,
            modifiers,
            ..
        } => {
            !vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && !src_touches_sampler_spill(src0, 1, state)
        }
        Gfx10InstKind::Vop {
            op: VOP_SWAP_B32,
            vdst,
            src0: SrcOperand::Vgpr(src_v),
            modifiers,
            ..
        } => {
            !vop_has_modifiers(modifiers)
                && !state.vgpr_has_sampler_spill(vdst)
                && !state.vgpr_has_sampler_spill(src_v)
        }
        Gfx10InstKind::Vop {
            op: VOP_CNDMASK_B32,
            src0,
            src1: Some(src1),
            src2,
            modifiers,
            ..
        } => {
            let mask_reads_sampler = src2.is_some_and(|m| match wave_size {
                WaveSize::Wave32 => is_sampler_heap_origin(&eval_src32(m, &state.sgprs)),
                WaveSize::Wave64 => {
                    let (lo, hi) = eval_src64(m, &state.sgprs);
                    is_sampler_heap_origin(&lo) || is_sampler_heap_origin(&hi)
                }
            });
            !vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && !mask_reads_sampler
                && !src_touches_sampler_spill(src0, 1, state)
                && !src_touches_sampler_spill(src1, 1, state)
                && sampler_pair_matches(&eval_val32(src0, state), &eval_val32(src1, state))
        }
        Gfx10InstKind::Vop {
            op,
            src0,
            src1: Some(src1),
            modifiers,
            ..
        } if op < VOP2_BASE && !vop_has_modifiers(modifiers) && !vop_has_dpp_or_sdwa(src0) => {
            is_clean_vopc_sampler_cmp(op, src0, src1, state)
        }
        _ => false,
    }
}

pub(crate) fn validate_sampler_heap_access(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> Result<(), ShaderError> {
    if is_clean_scalar_handle_op(kind, state) || is_clean_vop_handle_op(kind, state, wave_size) {
        return Ok(());
    }
    for (reg_idx, origin) in state.sgprs.iter().enumerate() {
        if !is_sampler_heap_origin(origin) {
            continue;
        }
        let Ok(reg) = u8::try_from(reg_idx) else {
            continue;
        };
        let reg_end = reg.saturating_add(1);
        if inst_reads_scalar_range(kind, reg, reg_end) {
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
    for &vreg in state.vgprs.keys() {
        if is_sampler_heap_origin(state.vgpr(vreg)) && inst_reads_vgpr(kind, vreg) {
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
