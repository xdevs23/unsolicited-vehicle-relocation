// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, DecodeErrorKind, ShaderError, WaveSize};

use crate::cfg::{CfgTerminator, ControlFlowGraph, build_cfg};
use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64,
    SOP2_OP_ADD_I32, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32, SOP2_OP_SUB_I32, SOP2_OP_SUB_U32,
    SOP2_OP_SUBB_U32, SOPK_OP_ADDK_I32, SOPK_OP_CMPK_LT_U32, SOPK_OP_MOVK_I32,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, SOPP_OP_NOP, VOP_ADD_NC_U32, VOP2_BASE, VOP3_ADD_CO_U32,
    VOP3_READLANE_B32,
};
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp,
};
use crate::tests_inline_samplers::{sopk, words_to_bytes};
use crate::tests_ir_eval::{as_u32, eval_module, stored, vop1_mov_lit};

pub(crate) const SRC_LITERAL_8: u8 = 255;
const SRC_INLINE_NEG_1: u8 = 193;

pub(crate) fn vop2(op: u16, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    let op_off = u32::from(op - VOP2_BASE);
    (op_off << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn smem_load_dword(sdata: u8, sbase: u8) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (u32::from(sdata & 0x7F) << 6) | u32::from(sbase / 2),
        125u32 << 25,
    ]
}

fn vop3b_add_co(vdst: u8, sdst: u8, vsrc0: u8, vsrc1: u8) -> [u32; 2] {
    [
        (0x35u32 << 26)
            | (u32::from(VOP3_ADD_CO_U32) << 16)
            | (u32::from(sdst & 0x7F) << 8)
            | u32::from(vdst),
        ((256u32 + u32::from(vsrc1)) << 9) | (256u32 + u32::from(vsrc0)),
    ]
}

fn vop3_readlane(sdst: u8, vsrc0: u8, lane_src: u8) -> [u32; 2] {
    [
        (0x35u32 << 26) | (u32::from(VOP3_READLANE_B32) << 16) | u32::from(sdst & 0x7F),
        (u32::from(lane_src) << 9) | (256u32 + u32::from(vsrc0)),
    ]
}

pub(crate) fn decode_cfg(words: &[u32]) -> Result<ControlFlowGraph, ShaderError> {
    let bytes = words_to_bytes(words);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("test program must decode");
    };
    build_cfg(&program)
}

pub(crate) fn assert_unresolved(words: &[u32]) {
    assert!(matches!(
        decode_cfg(words),
        Err(ShaderError::DecodeFailed {
            reason: DecodeErrorKind::UnresolvedBranchTarget,
            ..
        })
    ));
}

#[test]
fn resolves_forward_setpc_long_jump_and_skips_dead_code() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 11));
    words.push(sop1(SOP1_OP_GETPC_B64, 0, 0));
    words.push(sop2(SOP2_OP_ADD_U32, 0, 0, SRC_LITERAL_8));
    words.push(28);
    words.push(sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0));
    words.push(sop1(SOP1_OP_SETPC_B64, 0, 0));
    words.extend_from_slice(&vop1_mov_lit(0, 99));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(cfg) = decode_cfg(&words) else {
        panic!("forward s_setpc_b64 CFG must build");
    };
    assert_eq!(cfg.blocks.len(), 2);
    assert_eq!(
        cfg.blocks[0].terminator,
        CfgTerminator::Branch { target: BlockId(1) }
    );
    assert_eq!(cfg.blocks[1].terminator, CfgTerminator::Endpgm);

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_module(&module);
    assert_eq!(as_u32(stored(&stores, 0)), 11);
}

#[test]
fn resolves_backward_setpc_long_jump_loops_with_sub_and_negative_add() {
    let mut sub_loop = Vec::new();
    sub_loop.extend_from_slice(&vop1_mov_lit(0, 0));
    sub_loop.extend_from_slice(&vop1_mov_lit(1, 10));
    sub_loop.push(sopk(SOPK_OP_MOVK_I32, 4, 0));
    let header_pc = sub_loop.len() * 4;
    sub_loop.push(sopk(SOPK_OP_CMPK_LT_U32, 4, 4));
    sub_loop.push(sopp(SOPP_OP_CBRANCH_SCC0, 7));
    sub_loop.push(vop2(VOP_ADD_NC_U32, 0, 1, 256));
    sub_loop.push(sopk(SOPK_OP_ADDK_I32, 4, 1));
    sub_loop.push(sop1(SOP1_OP_GETPC_B64, 6, 0));
    let after_getpc = sub_loop.len() * 4;
    let Ok(back_dist) = u32::try_from(after_getpc - header_pc) else {
        panic!("back distance must fit in u32");
    };
    sub_loop.push(sop2(SOP2_OP_SUB_U32, 6, 6, SRC_LITERAL_8));
    sub_loop.push(back_dist);
    sub_loop.push(sop2(SOP2_OP_SUBB_U32, 7, 7, SRC_INLINE_0));
    sub_loop.push(sop1(SOP1_OP_SETPC_B64, 0, 6));
    sub_loop.extend_from_slice(&mubuf_store_dword(0, 0));
    sub_loop.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(sub_cfg) = decode_cfg(&sub_loop) else {
        panic!("backward sub s_setpc_b64 loop CFG must build");
    };
    assert!(sub_cfg.blocks.iter().any(|b| b.loop_header.is_some()));
    let sub_mod = lift_compute(&sub_loop, WaveSize::Wave32);
    let sub_stores = eval_module(&sub_mod);
    assert_eq!(as_u32(stored(&sub_stores, 0)), 40);

    let mut neg_add_loop = Vec::new();
    neg_add_loop.extend_from_slice(&vop1_mov_lit(0, 0));
    neg_add_loop.extend_from_slice(&vop1_mov_lit(1, 7));
    neg_add_loop.push(sopk(SOPK_OP_MOVK_I32, 4, 0));
    let neg_header_pc = neg_add_loop.len() * 4;
    neg_add_loop.push(sopk(SOPK_OP_CMPK_LT_U32, 4, 3));
    neg_add_loop.push(sopp(SOPP_OP_CBRANCH_SCC0, 7));
    neg_add_loop.push(vop2(VOP_ADD_NC_U32, 0, 1, 256));
    neg_add_loop.push(sopk(SOPK_OP_ADDK_I32, 4, 1));
    neg_add_loop.push(sop1(SOP1_OP_GETPC_B64, 6, 0));
    let neg_after_getpc = neg_add_loop.len() * 4;
    let Ok(neg_back_dist) = u32::try_from(neg_after_getpc - neg_header_pc) else {
        panic!("back distance must fit in u32");
    };
    neg_add_loop.push(sop2(SOP2_OP_ADD_U32, 6, 6, SRC_LITERAL_8));
    neg_add_loop.push(neg_back_dist.wrapping_neg());
    neg_add_loop.push(sop2(SOP2_OP_ADDC_U32, 7, 7, SRC_INLINE_NEG_1));
    neg_add_loop.push(sop1(SOP1_OP_SETPC_B64, 0, 6));
    neg_add_loop.extend_from_slice(&mubuf_store_dword(0, 0));
    neg_add_loop.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(neg_cfg) = decode_cfg(&neg_add_loop) else {
        panic!("backward negative-add s_setpc_b64 loop CFG must build");
    };
    assert!(neg_cfg.blocks.iter().any(|b| b.loop_header.is_some()));
    let neg_mod = lift_compute(&neg_add_loop, WaveSize::Wave32);
    let neg_stores = eval_module(&neg_mod);
    assert_eq!(as_u32(stored(&neg_stores, 0)), 21);
}

#[test]
fn resolves_setpc_through_interleaved_ops_and_mov_b64_copy() {
    let mut words = Vec::new();
    words.push(sop1(SOP1_OP_GETPC_B64, 2, 0));
    let after_getpc = words.len() * 4;
    words.extend_from_slice(&vop1_mov_lit(0, 42));
    words.push(sop1(SOP1_OP_MOV_B32, 10, SRC_INLINE_1));
    words.push(sop2(SOP2_OP_ADD_U32, 2, 2, SRC_LITERAL_8));
    let offset_word_idx = words.len();
    words.push(0);
    words.push(sop1(SOP1_OP_MOV_B32, 11, SRC_INLINE_0));
    words.push(sop2(SOP2_OP_ADDC_U32, 3, 3, SRC_INLINE_0));
    words.push(sop1(SOP1_OP_MOV_B64, 6, 2));
    words.push(sopk(SOPK_OP_MOVK_I32, 2, 0));
    words.push(sop1(SOP1_OP_SETPC_B64, 0, 6));
    words.extend_from_slice(&vop1_mov_lit(0, 999));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let target_pc = words.len() * 4;
    let Ok(delta) = u32::try_from(target_pc - after_getpc) else {
        panic!("delta must fit in u32");
    };
    words[offset_word_idx] = delta;
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_module(&module);
    assert_eq!(as_u32(stored(&stores, 0)), 42);
}

#[test]
fn resolves_setpc_with_signed_arith_offset_construction() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 77));
    words.push(sop1(SOP1_OP_GETPC_B64, 0, 0));
    words.push(sopk(SOPK_OP_MOVK_I32, 4, 20));
    words.push(sop2(SOP2_OP_ADD_I32, 4, 4, SRC_INLINE_0 + 16));
    words.push(sop2(SOP2_OP_SUB_I32, 4, 4, SRC_INLINE_0 + 8));
    words.push(sopk(SOPK_OP_ADDK_I32, 4, 16));
    words.push(sop2(SOP2_OP_ADD_U32, 0, 0, 4));
    words.push(sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0));
    words.push(sop1(SOP1_OP_SETPC_B64, 0, 0));
    words.extend_from_slice(&vop1_mov_lit(0, 999));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.push(sopp(SOPP_OP_NOP, 0));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let stores = eval_module(&module);
    assert_eq!(as_u32(stored(&stores, 0)), 77);
}

#[test]
fn rejects_unresolvable_indirect_setpc_and_join_clobbered_setpc() {
    let unknown_sgpr = [sop1(SOP1_OP_SETPC_B64, 0, 4), sopp(SOPP_OP_ENDPGM, 0)];
    assert!(matches!(
        decode_cfg(&unknown_sgpr),
        Err(ShaderError::DecodeFailed {
            offset: 0,
            reason: DecodeErrorKind::UnresolvedBranchTarget,
        })
    ));

    let join_clobbered = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 16),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&join_clobbered);

    let cross_setpc_join = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 12),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sop1(SOP1_OP_GETPC_B64, 2, 0),
        sop2(SOP2_OP_SUB_U32, 2, 2, SRC_INLINE_0 + 16),
        sop2(SOP2_OP_SUBB_U32, 3, 3, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 2),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&cross_setpc_join);
}

#[test]
fn rejects_unsound_symbolic_setpc_constructions_and_swappc() {
    let abs_const = [
        sop1(SOP1_OP_MOV_B64, 0, SRC_INLINE_0 + 16),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&abs_const);

    let clobbered_hi = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_MOV_B32, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&clobbered_hi);

    let missing_carry = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 12),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&missing_carry);

    let summed_getpc = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_GETPC_B64, 2, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, 2),
        sop2(SOP2_OP_ADDC_U32, 1, 1, 3),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&summed_getpc);

    let swappc_reset = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_SWAPPC_B64, 4, 2),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&swappc_reset);
}

#[test]
fn rejects_setpc_after_smem_vop3b_and_readlane_clobbers() {
    let smem = smem_load_dword(0, 4);
    let smem_clobber = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        smem[0],
        smem[1],
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&smem_clobber);

    let vop3b = vop3b_add_co(0, 0, 1, 2);
    let vop3b_clobber = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        vop3b[0],
        vop3b[1],
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&vop3b_clobber);

    let readlane = vop3_readlane(0, 1, SRC_INLINE_0);
    let readlane_clobber = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        readlane[0],
        readlane[1],
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&readlane_clobber);
}
