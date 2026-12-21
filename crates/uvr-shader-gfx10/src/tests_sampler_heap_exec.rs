// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrErrorKind, IrOp, SamplerRef, ShaderError};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_ANDN2_WREXEC_B32, SOP1_OP_MOV_B32, SOP1_OP_WQM_B32,
    SOP2_OP_ADD_U32, SOP2_OP_AND_B32, SOP2_OP_CSELECT_B32, SOPC_OP_CMP_EQ_U32,
    SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_CBRANCH_VCCNZ,
    SOPP_OP_ENDPGM, VOP_ADD_NC_U32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, smem, sop1, sopp};
use crate::tests_sampler_heap::{
    sampler_heap_user_layout, smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr,
    v_readfirstlane_b32,
};

pub(crate) const SOP2_OP_OR_B32: u8 = 0x10;
pub(crate) const SOP2_OP_XOR_B32: u8 = 0x12;
pub(crate) const SOP2_OP_ANDN2_B32: u8 = 0x14;
pub(crate) const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;
const VOPC_OP_CMPX_EQ_U32: u8 = 0xD2;
pub(crate) const VOPC_OP_CMP_EQ_U64: u8 = 0xE2;
pub(crate) const SRC_VCC_LO: u8 = 0x6A;
pub(crate) const SRC_EXEC_LO: u8 = 0x7E;
pub(crate) const SRC_ZERO: u8 = 0x80;
pub(crate) const SRC_ONE: u8 = 0x81;
pub(crate) const SRC_NEG1: u8 = 0xC1;

pub(crate) fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

pub(crate) fn vop3_cmp(op: u8, sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op) << 16) | u32::from(sdst & 0x7F);
    let w1 = (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(crate) fn branch_offset(from_next_word: usize, target_word: usize) -> i16 {
    let Ok(from_i) = isize::try_from(from_next_word) else {
        panic!("branch source offset overflows isize");
    };
    let Ok(target_i) = isize::try_from(target_word) else {
        panic!("branch target offset overflows isize");
    };
    match i16::try_from(target_i - from_i) {
        Ok(off) => off,
        Err(err) => panic!("branch delta overflows i16: {err}"),
    }
}

fn v_add_nc_u32_imm(vdst: u8, vsrc1: u8, imm: u8) -> u32 {
    let op = u32::from(VOP_ADD_NC_U32 - 0x100);
    (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(0x80 + imm)
}

fn count_heap_samples(module: &uvr_shader_core::IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| {
            matches!(
                i.op,
                IrOp::ImageSample {
                    sampler: SamplerRef::Heap { .. },
                    ..
                }
            )
        })
        .count()
}

fn build_exec_partitioned_reuse(else_restores_sampler: bool) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x00));
    words.extend_from_slice(&smem_soff(0x02, 32, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_ZERO), 0));
    words.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 40, SRC_VCC_LO));
    for lane in 0..4u8 {
        words.push(v_mov_b32_sgpr(4 + lane, 28 + lane));
    }
    words.push(sop2(SOP2_OP_ANDN2_B32, SRC_EXEC_LO, 40, SRC_EXEC_LO));
    words.push(v_mov_b32_sgpr(4, SRC_ONE));
    words.push(v_add_nc_u32_imm(4, 4, 2));
    if else_restores_sampler {
        for lane in 0..4u8 {
            words.push(v_mov_b32_sgpr(4 + lane, 32 + lane));
        }
    } else {
        for lane in 1..4u8 {
            words.push(v_mov_b32_sgpr(4 + lane, 32 + lane));
        }
    }
    words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 40));
    for lane in 0..4u8 {
        words.push(v_readfirstlane_b32(36 + lane, 4 + lane));
    }
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 36));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

#[test]
fn exec_partitioned_if_else_allows_disjoint_lane_vgpr_reuse_and_rejects_partial_restore() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let ok_words = build_exec_partitioned_reuse(true);
    let Ok(module) = try_lift_fragment(&ok_words, user_sgprs, layout.clone(), None) else {
        panic!("exec-partitioned if/else with full sampler restore must lift");
    };
    assert_eq!(count_heap_samples(&module), 1);

    let bad_words = build_exec_partitioned_reuse(false);
    let err = try_lift_fragment(&bad_words, user_sgprs, layout, None);
    assert!(matches!(
        err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { .. }
                | IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));
}

fn build_paired_128bit_waterfall(combine_with_lo: bool) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    for lane in 0..4u8 {
        words.push(v_mov_b32_sgpr(4 + lane, 28 + lane));
    }
    words.push(sop1(SOP1_OP_MOV_B32, 42, SRC_EXEC_LO));
    words.push(sop1(SOP1_OP_MOV_B32, 40, SRC_EXEC_LO));
    let loop_start = words.len();
    for lane in 0..4u8 {
        words.push(v_readfirstlane_b32(36 + lane, 4 + lane));
    }
    words.push(vopc(VOPC_OP_CMP_EQ_U64, 36, 4));
    words.extend_from_slice(&vop3_cmp(VOPC_OP_CMP_EQ_U64, 44, 38, 0x100 | 6));
    if combine_with_lo {
        words.push(sop2(SOP2_OP_AND_B32, 44, SRC_VCC_LO, 44));
    } else {
        words.push(sop2(SOP2_OP_ADD_U32, 45, 44, SRC_ONE));
    }
    words.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 46, 44));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 36));
    words.push(sop1(SOP1_OP_ANDN2_WREXEC_B32, 42, 42));
    let back = branch_offset(words.len() + 1, loop_start);
    words.push(sopp(SOPP_OP_CBRANCH_EXECNZ, back));
    words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 40));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

#[test]
fn paired_128bit_waterfall_compare_passes_and_unpaired_hi_compare_fails() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let ok_words = build_paired_128bit_waterfall(true);
    let Ok(module) = try_lift_fragment(&ok_words, user_sgprs, layout.clone(), None) else {
        panic!("paired 128-bit waterfall compare must lift");
    };
    assert_eq!(count_heap_samples(&module), 1);

    let bad_words = build_paired_128bit_waterfall(false);
    let err = try_lift_fragment(&bad_words, user_sgprs, layout, None);
    assert!(matches!(
        err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));
}

fn build_correlated_vgpr_guard(skip_flag: u8, overwrite_guard_after_cmp: bool) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 28));
    words.push(v_mov_b32_sgpr(10, skip_flag));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 12, SRC_ZERO));
    words.push(sopp(SOPP_OP_CBRANCH_SCC1, 3));
    words.extend_from_slice(&smem(0x02, 28, 8, 0x40));
    words.push(v_mov_b32_sgpr(10, 13));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_NEG1), 10));
    if overwrite_guard_after_cmp {
        words.push(v_mov_b32_sgpr(10, SRC_ONE));
    }
    words.push(sop2(SOP2_OP_ANDN2_B32, SRC_VCC_LO, SRC_EXEC_LO, SRC_VCC_LO));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 2));
    words.push(sop2(SOP2_OP_ADD_U32, 14, 29, SRC_ONE));
    words.push(v_mov_b32_sgpr(0, 14));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

#[test]
fn correlated_vgpr_guard_prunes_dead_sampler_even_when_guard_vgpr_overwritten() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let ok_words = build_correlated_vgpr_guard(SRC_ZERO, true);
    let Ok(module) = try_lift_fragment(&ok_words, user_sgprs, layout.clone(), None) else {
        panic!("correlated VGPR guard with post-cmp overwrite must lift");
    };
    assert_eq!(count_heap_samples(&module), 1);

    let bad_words = build_correlated_vgpr_guard(SRC_NEG1, true);
    let err = try_lift_fragment(&bad_words, user_sgprs, layout, None);
    assert!(matches!(
        err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));
}

fn build_short_circuit_guard(skip_flag: u8, leak_tmp_in_after: bool) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 28));
    words.push(v_mov_b32_sgpr(13, skip_flag));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 12, SRC_ZERO));
    words.push(sopp(SOPP_OP_CBRANCH_SCC1, 3));
    words.extend_from_slice(&smem(0x02, 28, 8, 0x40));
    words.push(v_mov_b32_sgpr(13, 13));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_NEG1), 13));
    words.push(sop2(SOP2_OP_XOR_B32, 14, SRC_VCC_LO, SRC_NEG1));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 29, SRC_ZERO));
    words.push(sop2(SOP2_OP_CSELECT_B32, 15, SRC_EXEC_LO, SRC_ZERO));
    words.push(sop2(SOP2_OP_OR_B32, 14, 14, 15));
    words.push(sop2(SOP2_OP_AND_B32, SRC_VCC_LO, SRC_EXEC_LO, 14));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 2));
    words.push(sop2(SOP2_OP_ADD_U32, 18, 29, SRC_ONE));
    words.push(v_mov_b32_sgpr(0, 18));
    if leak_tmp_in_after {
        words.push(sop2(SOP2_OP_ADD_U32, 19, 15, SRC_ONE));
        words.push(v_mov_b32_sgpr(1, 19));
    }
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

#[test]
fn fused_short_circuit_guard_annihilates_dead_compare_and_rejects_live_tmp_or_live_path() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let ok_words = build_short_circuit_guard(SRC_ZERO, false);
    let Ok(module) = try_lift_fragment(&ok_words, user_sgprs, layout.clone(), None) else {
        panic!("fused short-circuit guard with dead tmp must lift");
    };
    assert_eq!(count_heap_samples(&module), 1);

    let leak_words = build_short_circuit_guard(SRC_ZERO, true);
    let leak_err = try_lift_fragment(&leak_words, user_sgprs, layout.clone(), None);
    assert!(matches!(
        leak_err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));

    let live_words = build_short_circuit_guard(SRC_NEG1, false);
    let live_err = try_lift_fragment(&live_words, user_sgprs, layout, None);
    assert!(matches!(
        live_err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));
}

fn build_wqm_discard_and_waterfall_then_guard(guard_discard_nonzero: bool) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 92, SRC_EXEC_LO),
        sop1(SOP1_OP_WQM_B32, SRC_EXEC_LO, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
        sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_LO),
        vopc(VOPC_OP_CMPX_EQ_U32, u16::from(SRC_ZERO), 0),
        sop2(SOP2_OP_ANDN2_B32, 92, 92, SRC_EXEC_LO),
    ];
    let exit_branch_idx = words.len();
    if guard_discard_nonzero {
        words.push(sopp(SOPP_OP_CBRANCH_SCC0, 0));
    }
    words.push(sop1(SOP1_OP_WQM_B32, 1, 92));
    words.push(sop2(SOP2_OP_AND_B32, SRC_EXEC_LO, 0, 1));
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(sop1(SOP1_OP_MOV_B32, 42, SRC_EXEC_LO));
    words.push(sop1(SOP1_OP_MOV_B32, 40, SRC_EXEC_LO));
    let loop_start = words.len();
    words.push(vopc(VOPC_OP_CMPX_EQ_U32, u16::from(SRC_ZERO), 1));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 28));
    words.push(sop1(SOP1_OP_ANDN2_WREXEC_B32, 42, 42));
    let back = branch_offset(words.len() + 1, loop_start);
    words.push(sopp(SOPP_OP_CBRANCH_EXECNZ, back));
    words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 40));
    words.push(v_mov_b32_sgpr(13, SRC_ZERO));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 12, SRC_ZERO));
    words.push(sopp(SOPP_OP_CBRANCH_SCC1, 3));
    words.extend_from_slice(&smem(0x02, 28, 8, 0x40));
    words.push(v_mov_b32_sgpr(13, 13));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_NEG1), 13));
    words.push(sop2(SOP2_OP_ANDN2_B32, SRC_VCC_LO, SRC_EXEC_LO, SRC_VCC_LO));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 2));
    words.push(sop2(SOP2_OP_ADD_U32, 18, 29, SRC_ONE));
    words.push(v_mov_b32_sgpr(0, 18));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    let exit_pc_words = words.len();
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    if guard_discard_nonzero {
        let off = branch_offset(exit_branch_idx + 1, exit_pc_words);
        words[exit_branch_idx] = sopp(SOPP_OP_CBRANCH_SCC0, off);
    }
    words
}

#[test]
fn wqm_live_mask_restore_and_waterfall_sibling_preserve_nonzero_exec() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let ok_words = build_wqm_discard_and_waterfall_then_guard(true);
    let Ok(module) = try_lift_fragment(&ok_words, user_sgprs, layout.clone(), None) else {
        panic!("WQM discard restore + waterfall sibling restore + guard must lift");
    };
    assert_eq!(count_heap_samples(&module), 1);

    let unguarded_words = build_wqm_discard_and_waterfall_then_guard(false);
    let err = try_lift_fragment(&unguarded_words, user_sgprs, layout, None);
    assert!(matches!(
        err,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));
}
