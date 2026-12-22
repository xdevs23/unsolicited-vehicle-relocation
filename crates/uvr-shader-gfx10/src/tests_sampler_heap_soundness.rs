// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrErrorKind, IsaLifterSlot, RegisterContract, ShaderError, ShaderStage,
    WaveSize,
};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32,
    SOP2_OP_AND_B32, SOP2_OP_CSELECT_B32, SOPC_OP_CMP_EQ_U32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_VCCNZ, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP3_READLANE_B32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, smem, sop1, sopp, words_to_bytes};
use crate::tests_sampler_heap::{
    sampler_heap_user_layout, smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr,
};
use crate::tests_sampler_heap_exec::{
    SOP2_OP_ANDN2_B32, SOP2_OP_OR_B32, SOP2_OP_XOR_B32, SRC_EXEC_LO, SRC_NEG1, SRC_ONE, SRC_VCC_LO,
    SRC_ZERO, VOPC_OP_CMP_EQ_U32, VOPC_OP_CMP_EQ_U64, branch_offset, vop3_cmp, vopc,
};

const SOP1_OP_OR_SAVEEXEC_B64: u8 = SOP1_OP_AND_SAVEEXEC_B64 + 1;
const VOPC_OP_CMP_NE_U32: u8 = 0xC5;

fn v_cndmask_b32_vop2(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x01u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn v_movreld_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (u32::from(vdst) << 17) | (0x42u32 << 9) | u32::from(src0 & 0x1FF)
}

fn v_readlane_b32(sdst: u8, vsrc: u8, lane: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(VOP3_READLANE_B32) << 16) | u32::from(sdst & 0x7F);
    let w1 = ((0x80 + u32::from(lane)) << 9) | (0x100 | u32::from(vsrc));
    [w0, w1]
}

fn v_add_nc_u32_imm(vdst: u8, vsrc1: u8, imm: u8) -> u32 {
    let op = u32::from(VOP_ADD_NC_U32 - 0x100);
    (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(0x80 + imm)
}

fn assert_scalar_read_rejected(words: &[u32], wave_size: WaveSize, label: &str) {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let res = if wave_size == WaveSize::Wave32 {
        try_lift_fragment(words, user_sgprs, layout, None)
    } else {
        let container = DecodedContainer {
            stage: ShaderStage::Fragment,
            hw_stage: ShaderStage::Fragment,
            bytecode: words_to_bytes(words),
            bindings: Vec::new(),
            register_contract: RegisterContract {
                user_sgpr_count: user_sgprs,
                input_vgpr_count: 2,
                wave_size,
                workgroup_size: [1, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: layout,
            content_digest: [0x77; 32],
        };
        let mut store = LayerStore::new();
        register(&mut store);
        let Ok(lifter) = store.one::<IsaLifterSlot>() else {
            panic!("lifter must register");
        };
        lifter.lift(&container, None)
    };
    assert!(
        matches!(
            res,
            Err(ShaderError::InvalidIr {
                reason: IrErrorKind::ScalarReadOfDescriptorHandle,
                ..
            })
        ),
        "{label} must fail with ScalarReadOfDescriptorHandle, got {res:?}"
    );
}

#[test]
fn cmp128_pairing_rejects_implicit_vcc_read_by_v_cndmask() {
    let build = |insert_cndmask: bool| {
        let mut words = vec![
            sop1(SOP1_OP_MOV_B32, 16, 11),
            sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
        ];
        words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
        words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x00));
        words.extend_from_slice(&smem_soff(0x02, 32, 16, SMEM_SOFFSET_NULL, 0x10));
        for lane in 0..4u8 {
            words.push(v_mov_b32_sgpr(lane, 28 + lane));
            words.push(v_mov_b32_sgpr(4 + lane, 32 + lane));
        }
        words.push(vopc(VOPC_OP_CMP_EQ_U64, 0x100 | 2, 6));
        if insert_cndmask {
            words.push(v_cndmask_b32_vop2(8, u16::from(SRC_ZERO), 1));
        }
        words.extend_from_slice(&vop3_cmp(VOPC_OP_CMP_EQ_U64, 0, 0x100, 0x100 | 4));
        words.push(sop2(SOP2_OP_AND_B32, SRC_VCC_LO, 0, SRC_VCC_LO));
        for lane in 0..4u8 {
            words.push(v_mov_b32_sgpr(lane, SRC_ZERO));
        }
        words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 28));
        words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        words
    };

    let (user_sgprs, layout) = sampler_heap_user_layout();
    assert!(
        try_lift_fragment(&build(false), user_sgprs, layout, None).is_ok(),
        "paired 128-bit compare without intervening VCC read must lift"
    );
    assert_scalar_read_rejected(
        &build(true),
        WaveSize::Wave32,
        "intervening v_cndmask_b32 implicit VCC read",
    );
}

#[test]
fn short_circuit_checks_sampler_taint_at_compare_pc_not_block_entry() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_NEG1), 0));
    words.push(sop2(SOP2_OP_XOR_B32, 14, SRC_VCC_LO, SRC_NEG1));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 29, SRC_ZERO));
    words.push(sop2(SOP2_OP_CSELECT_B32, 15, SRC_EXEC_LO, SRC_ZERO));
    words.push(sop2(SOP2_OP_OR_B32, 14, 14, 15));
    words.push(sop2(SOP2_OP_AND_B32, SRC_VCC_LO, SRC_EXEC_LO, 14));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 1));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_scalar_read_rejected(
        &words,
        WaveSize::Wave32,
        "in-block sampler fetch before short-circuit s_cmp_eq_u32",
    );
}

#[test]
fn short_circuit_invalidates_entry_const_on_v_movreld_from_base_write() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(v_mov_b32_sgpr(13, SRC_ZERO));
    words.push(sopp(SOPP_OP_BRANCH, 0));
    words.push(v_movreld_b32(10, u16::from(SRC_NEG1)));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, u16::from(SRC_NEG1), 13));
    words.push(sop2(SOP2_OP_XOR_B32, 14, SRC_VCC_LO, SRC_NEG1));
    words.push(sopc(SOPC_OP_CMP_EQ_U32, 29, SRC_ZERO));
    words.push(sop2(SOP2_OP_CSELECT_B32, 15, SRC_EXEC_LO, SRC_ZERO));
    words.push(sop2(SOP2_OP_OR_B32, 14, 14, 15));
    words.push(sop2(SOP2_OP_AND_B32, SRC_VCC_LO, SRC_EXEC_LO, 14));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 1));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_scalar_read_rejected(
        &words,
        WaveSize::Wave32,
        "v_movreld_b32 overwriting short-circuit guard VGPR",
    );
}

#[test]
fn readlane_preserves_sampler_taint_from_inactive_lanes() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(v_mov_b32_sgpr(5, 28));
    words.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 40, SRC_VCC_LO));
    words.push(v_mov_b32_sgpr(5, SRC_ZERO));
    words.extend_from_slice(&v_readlane_b32(12, 5, 3));
    words.push(sop2(SOP2_OP_OR_B32, SRC_EXEC_LO, SRC_EXEC_LO, 40));
    words.push(sop2(SOP2_OP_ADD_U32, 13, 12, SRC_ONE));
    words.push(v_mov_b32_sgpr(0, 13));
    words.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_scalar_read_rejected(
        &words,
        WaveSize::Wave32,
        "v_readlane_b32 reading sampler from inactive lane",
    );
}

#[test]
fn restoring_or_flipping_saved_exec_frame_merges_untracked_lanes() {
    for (label, restore_inst) in [
        ("restore_to_frame", sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 40)),
        (
            "flip_or_widen",
            sop2(SOP2_OP_ANDN2_B32, SRC_EXEC_LO, 40, SRC_EXEC_LO),
        ),
    ] {
        let mut words = vec![
            sop1(SOP1_OP_MOV_B32, 16, 11),
            sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
        ];
        words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
        words.push(sop1(SOP1_OP_MOV_B32, 40, SRC_EXEC_LO));
        words.push(v_mov_b32_sgpr(5, 28));
        words.push(sopc(SOPC_OP_CMP_EQ_U32, 9, SRC_ZERO));
        let branch_to_else = words.len();
        words.push(sopp(SOPP_OP_CBRANCH_SCC0, 0));
        words.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 41, SRC_VCC_LO));
        words.push(v_mov_b32_sgpr(5, SRC_ZERO));
        let branch_to_join = words.len();
        words.push(sopp(SOPP_OP_BRANCH, 0));
        let else_target = words.len();
        words.push(v_mov_b32_sgpr(5, SRC_ZERO));
        let join_target = words.len();
        words[branch_to_else] = sopp(
            SOPP_OP_CBRANCH_SCC0,
            branch_offset(branch_to_else + 1, else_target),
        );
        words[branch_to_join] = sopp(
            SOPP_OP_BRANCH,
            branch_offset(branch_to_join + 1, join_target),
        );
        words.push(restore_inst);
        words.push(v_add_nc_u32_imm(6, 5, 1));
        words.extend_from_slice(&exp_mrt(0, [6, 6, 6, 6], true));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        assert_scalar_read_rejected(&words, WaveSize::Wave32, label);
    }
}

#[test]
fn widening_initial_exec_invalidates_entry_vgpr_constant_for_guard_pruning() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, SRC_ZERO),
    ];
    words.extend_from_slice(&smem_soff(0x02, 28, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(v_mov_b32_sgpr(1, SRC_ZERO));
    words.push(sop1(SOP1_OP_OR_SAVEEXEC_B64, 2, SRC_NEG1));
    words.push(vopc(VOPC_OP_CMP_NE_U32, u16::from(SRC_ZERO), 1));
    words.push(sopp(SOPP_OP_CBRANCH_VCCNZ, 1));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.push(sop2(SOP2_OP_ADD_U32, 14, 29, SRC_ONE));
    words.push(v_mov_b32_sgpr(0, 14));
    words.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_scalar_read_rejected(
        &words,
        WaveSize::Wave64,
        "s_or_saveexec_b64 widening initial EXEC must not prune branch",
    );
}
