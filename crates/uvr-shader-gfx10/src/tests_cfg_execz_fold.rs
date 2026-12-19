// SPDX-License-Identifier: MIT

use uvr_shader_core::{DecodeErrorKind, IrOp, ShaderError, WaveSize};

use crate::cfg::build_cfg;
use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_NOT_B64, SOP2_OP_ADD_U32,
    SOP2_OP_AND_B32, SOPP_OP_BARRIER, SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_VCCZ, SOPP_OP_ENDPGM, SOPP_OP_NOP, SOPP_OP_SENDMSG, VOP_ADD_NC_U32,
    VOP_CNDMASK_B32, VOP_MOV_B32, VOP_READFIRSTLANE_B32, VOP2_BASE, VOP3_ADD_CO_U32,
    VOP3_WRITELANE_B32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};
use crate::tests_ir_eval::{as_u32, eval_module, stored, vop1_mov_lit};

const SRC_VCC_LO: u8 = 106;
const SRC_EXEC_LO: u8 = 126;
const SOP1_OP_OR_SAVEEXEC_B64: u8 = SOP1_OP_AND_SAVEEXEC_B64 + 1;
const SOP2_OP_OR_B64: u8 = SOP2_OP_AND_B32 + 3;
const SOP2_OP_XOR_B64: u8 = SOP2_OP_AND_B32 + 5;
const SOP2_OP_ANDN2_B64: u8 = SOP2_OP_AND_B32 + 7;
const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;
const SMEM_OP_LOAD_DWORD: u8 = 0x00;
const SMEM_OP_STORE_DWORD: u8 = 0x10;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn vop2(op: u16, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    let op_off = u32::from(op - VOP2_BASE);
    (op_off << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        u32::from(src0 & 0x1FF) | (u32::from(src1 & 0x1FF) << 9) | (u32::from(src2 & 0x1FF) << 18);
    [w0, w1]
}

fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(sdst & 0x7F) << 8)
        | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF) | (u32::from(src1 & 0x1FF) << 9);
    [w0, w1]
}

fn smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    let w1 = (u32::from(SMEM_SOFFSET_NULL) << 25) | (offset & 0x1F_FFFF);
    [w0, w1]
}

fn decode_and_build_cfg(words: &[u32], wave_size: WaveSize) -> crate::cfg::ControlFlowGraph {
    let bytes = words_to_bytes(words);
    let Ok(program) = decode_program(&bytes, wave_size) else {
        panic!("test program must decode");
    };
    let Ok(cfg) = build_cfg(&program) else {
        panic!("test program CFG must build");
    };
    cfg
}

#[test]
fn folds_simple_forward_execz_over_vector_alu_and_predicated_store() {
    let build_shader = |exec_init: u8| {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 10));
        words.extend_from_slice(&vop1_mov_lit(1, 5));
        words.extend_from_slice(&vop1_mov_lit(2, 99));
        words.extend_from_slice(&mubuf_store_dword(2, 0));
        words.push(sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_LO));
        words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, exec_init));
        words.push(sopp(SOPP_OP_CBRANCH_EXECZ, 3));
        words.push(vop2(VOP_ADD_NC_U32, 0, 1, 256));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 0));
        words.extend_from_slice(&mubuf_store_dword(0, 4));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        words
    };

    let active_words = build_shader(SRC_INLINE_1);
    let cfg = decode_and_build_cfg(&active_words, WaveSize::Wave32);
    assert_eq!(cfg.blocks.len(), 1);
    assert_eq!(cfg.folded_execz_pcs.len(), 1);

    let active_mod = lift_compute(&active_words, WaveSize::Wave32);
    assert_eq!(active_mod.blocks.len(), 1);
    let active_stores = eval_module(&active_mod);
    assert_eq!(as_u32(stored(&active_stores, 0)), 15);
    assert_eq!(as_u32(stored(&active_stores, 4)), 15);

    let inactive_words = build_shader(SRC_INLINE_0);
    let inactive_cfg = decode_and_build_cfg(&inactive_words, WaveSize::Wave32);
    assert_eq!(inactive_cfg.blocks.len(), 1);
    assert_eq!(inactive_cfg.folded_execz_pcs.len(), 1);

    let inactive_mod = lift_compute(&inactive_words, WaveSize::Wave32);
    assert_eq!(inactive_mod.blocks.len(), 1);
    let predicated_stores = inactive_mod.blocks[0]
        .instructions
        .iter()
        .filter(|inst| {
            matches!(
                inst.op,
                IrOp::BufferStore {
                    predicate: Some(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(predicated_stores, 2);
    let inactive_stores = eval_module(&inactive_mod);
    assert_eq!(as_u32(stored(&inactive_stores, 0)), 99);
    assert_eq!(as_u32(stored(&inactive_stores, 4)), 10);
}

#[test]
fn folds_nested_execz_with_inner_saveexec_and_restore() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 7));
    words.extend_from_slice(&vop1_mov_lit(1, 3));
    words.push(sop1(SOP1_OP_MOV_B64, 0, SRC_EXEC_LO));
    words.push(sopp(SOPP_OP_CBRANCH_EXECZ, 6));
    words.push(sop1(SOP1_OP_AND_SAVEEXEC_B64, 2, SRC_VCC_LO));
    words.push(sopp(SOPP_OP_CBRANCH_EXECZ, 3));
    words.push(vop2(VOP_ADD_NC_U32, 0, 1, 256));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 2));
    words.push(sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let cfg = decode_and_build_cfg(&words, WaveSize::Wave64);
    assert_eq!(cfg.blocks.len(), 1);
    assert_eq!(cfg.folded_execz_pcs.len(), 2);

    let module = lift_compute(&words, WaveSize::Wave64);
    assert_eq!(module.blocks.len(), 1);
}

#[test]
fn rejects_fold_when_sgpr_vcc_or_scc_written_in_region_is_live_at_target() {
    let sgpr_words = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        sop1(SOP1_OP_MOV_B32, 4, SRC_INLINE_1),
        vop1(VOP_MOV_B32, 0, 4),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let sgpr_cfg = decode_and_build_cfg(&sgpr_words, WaveSize::Wave32);
    assert!(sgpr_cfg.folded_execz_pcs.is_empty());
    assert!(sgpr_cfg.blocks.len() > 1);

    let vcc_cndmask_words = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        vopc(VOPC_OP_CMP_EQ_U32, 256, 0),
        vop2(VOP_CNDMASK_B32, 1, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let vcc_cndmask_cfg = decode_and_build_cfg(&vcc_cndmask_words, WaveSize::Wave32);
    assert!(vcc_cndmask_cfg.folded_execz_pcs.is_empty());
    assert!(vcc_cndmask_cfg.blocks.len() > 1);

    let vcc_branch_words = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        vopc(VOPC_OP_CMP_EQ_U32, 256, 0),
        sopp(SOPP_OP_CBRANCH_VCCZ, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let vcc_branch_cfg = decode_and_build_cfg(&vcc_branch_words, WaveSize::Wave32);
    assert!(vcc_branch_cfg.folded_execz_pcs.is_empty());

    let scc_branch_words = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        sop2(SOP2_OP_ADD_U32, 8, SRC_INLINE_1, SRC_INLINE_1),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let scc_branch_cfg = decode_and_build_cfg(&scc_branch_words, WaveSize::Wave32);
    assert!(scc_branch_cfg.folded_execz_pcs.is_empty());
    assert!(scc_branch_cfg.blocks.len() > 1);
}

#[test]
fn rejects_fold_when_external_branch_jumps_into_region_interior() {
    let words = [
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        vop2(VOP_ADD_NC_U32, 1, 1, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg = decode_and_build_cfg(&words, WaveSize::Wave32);
    assert!(cfg.folded_execz_pcs.is_empty());
    assert!(cfg.blocks.len() > 1);
}

#[test]
fn rejects_fold_on_non_monotonic_exec_modification() {
    let xor_exec = [
        sop1(SOP1_OP_MOV_B64, 0, SRC_EXEC_LO),
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        sop2(SOP2_OP_XOR_B64, SRC_EXEC_LO, SRC_EXEC_LO, 0),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let xor_cfg = decode_and_build_cfg(&xor_exec, WaveSize::Wave64);
    assert!(xor_cfg.folded_execz_pcs.is_empty());

    let or_outer_exec = [
        sop1(SOP1_OP_MOV_B64, 0, SRC_EXEC_LO),
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        sop2(SOP2_OP_OR_B64, SRC_EXEC_LO, SRC_EXEC_LO, 0),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let outer_or_cfg = decode_and_build_cfg(&or_outer_exec, WaveSize::Wave64);
    assert!(outer_or_cfg.folded_execz_pcs.is_empty());

    let andn2_outer_exec = [
        sop1(SOP1_OP_MOV_B64, 0, SRC_EXEC_LO),
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        sop2(SOP2_OP_ANDN2_B64, SRC_EXEC_LO, 0, SRC_EXEC_LO),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let andn2_cfg = decode_and_build_cfg(&andn2_outer_exec, WaveSize::Wave64);
    assert!(andn2_cfg.folded_execz_pcs.is_empty());

    let or_saveexec = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        sop1(SOP1_OP_OR_SAVEEXEC_B64, 2, SRC_INLINE_1),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let or_saveexec_cfg = decode_and_build_cfg(&or_saveexec, WaveSize::Wave64);
    assert!(or_saveexec_cfg.folded_execz_pcs.is_empty());

    let not_exec = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        sop1(SOP1_OP_NOT_B64, SRC_EXEC_LO, SRC_EXEC_LO),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let not_exec_cfg = decode_and_build_cfg(&not_exec, WaveSize::Wave64);
    assert!(not_exec_cfg.folded_execz_pcs.is_empty());

    let add_co_exec = vop3b(VOP3_ADD_CO_U32, 0, SRC_EXEC_LO, 256, 257);
    let vop3_exec_sdst = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        add_co_exec[0],
        add_co_exec[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let vop3_exec_cfg = decode_and_build_cfg(&vop3_exec_sdst, WaveSize::Wave32);
    assert!(vop3_exec_cfg.folded_execz_pcs.is_empty());
}

#[test]
fn rejects_fold_on_cross_lane_barrier_smem_or_sendmsg_ops() {
    let readfirstlane = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        vop1(VOP_READFIRSTLANE_B32, 2, 256),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_rfl = decode_and_build_cfg(&readfirstlane, WaveSize::Wave32);
    assert!(cfg_rfl.folded_execz_pcs.is_empty());

    let wl = vop3(VOP3_WRITELANE_B32, 0, 0, u16::from(SRC_INLINE_0), 0);
    let writelane = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        wl[0],
        wl[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_wl = decode_and_build_cfg(&writelane, WaveSize::Wave32);
    assert!(cfg_wl.folded_execz_pcs.is_empty());

    let barrier = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        vop2(VOP_ADD_NC_U32, 0, 0, 256),
        sopp(SOPP_OP_BARRIER, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_bar = decode_and_build_cfg(&barrier, WaveSize::Wave32);
    assert!(cfg_bar.folded_execz_pcs.is_empty());

    let load = smem(SMEM_OP_LOAD_DWORD, 4, 0, 0);
    let smem_load = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        load[0],
        load[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_load = decode_and_build_cfg(&smem_load, WaveSize::Wave32);
    assert!(cfg_load.folded_execz_pcs.is_empty());

    let store = smem(SMEM_OP_STORE_DWORD, 4, 0, 0);
    let smem_store = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 2),
        store[0],
        store[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_store = decode_and_build_cfg(&smem_store, WaveSize::Wave32);
    assert!(cfg_store.folded_execz_pcs.is_empty());

    let sendmsg = [
        sopp(SOPP_OP_CBRANCH_EXECZ, 1),
        sopp(SOPP_OP_SENDMSG, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let cfg_sendmsg = decode_and_build_cfg(&sendmsg, WaveSize::Wave32);
    assert!(cfg_sendmsg.folded_execz_pcs.is_empty());
}

#[test]
fn propagates_invalid_branch_target_error_from_execz_fold_scan() {
    let bytes = words_to_bytes(&[sopp(SOPP_OP_CBRANCH_EXECZ, 99), sopp(SOPP_OP_ENDPGM, 0)]);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("invalid-target test program must decode");
    };
    let err = build_cfg(&program);
    assert!(matches!(
        err,
        Err(ShaderError::DecodeFailed {
            offset: 0,
            reason: DecodeErrorKind::InvalidBranchOffset { .. }
        })
    ));
}
