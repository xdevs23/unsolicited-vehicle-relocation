// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, DecodeErrorKind, ShaderError, WaveSize};

use crate::cfg::{BranchCondKind, CfgTerminator, build_cfg};
use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_SETPC_B64, SOP2_OP_ADD_U32,
    SOP2_OP_ADDC_U32, SOP2_OP_SUB_U32, SOP2_OP_SUBB_U32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECZ,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, SOPP_OP_NOP, VOP_ADD_NC_U32,
};
use crate::tests_cfg_long_jump::{SRC_LITERAL_8, assert_unresolved, decode_cfg, vop2};
use crate::tests_exec_waterfall::{SRC_INLINE_0, sop1, sop2, sopp};
use crate::tests_inline_samplers::words_to_bytes;

fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17Eu32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

#[test]
fn resets_decoder_scalar_state_at_forward_sopp_join_target() {
    let words = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 32),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
    ];
    let bytes = words_to_bytes(&words);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("stale SGPR across forward SOPP join must not decode trailing padding");
    };
    assert_eq!(program.instructions.len(), 7);
    assert!(matches!(
        build_cfg(&program),
        Err(ShaderError::DecodeFailed {
            offset: 20,
            reason: DecodeErrorKind::UnresolvedBranchTarget,
        })
    ));
}

#[test]
fn resets_decoder_scalar_state_at_forward_setpc_target() {
    let words = [
        sop1(SOP1_OP_GETPC_B64, 2, 0),
        sop2(SOP2_OP_ADD_U32, 2, 2, SRC_INLINE_0 + 24),
        sop2(SOP2_OP_ADDC_U32, 3, 3, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 2),
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 20),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
    ];
    let bytes = words_to_bytes(&words);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("stale SGPR across forward setpc target must not decode trailing padding");
    };
    assert_eq!(program.instructions.len(), 9);
    assert!(matches!(
        build_cfg(&program),
        Err(ShaderError::DecodeFailed {
            offset: 28,
            reason: DecodeErrorKind::UnresolvedBranchTarget,
        })
    ));
}

#[test]
fn rejects_odd_aligned_sgpr_pairs_and_s105() {
    let odd_getpc = [
        sop1(SOP1_OP_GETPC_B64, 1, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 1),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&odd_getpc);

    let odd_dst_invalidates = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_GETPC_B64, 1, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&odd_dst_invalidates);

    let odd_setpc_src = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_MOV_B32, 2, 1),
        sop1(SOP1_OP_MOV_B32, 1, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 1),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&odd_setpc_src);

    let odd_mov_b64_src = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_MOV_B32, 2, 1),
        sop1(SOP1_OP_MOV_B32, 1, 0),
        sop1(SOP1_OP_MOV_B64, 4, 1),
        sop1(SOP1_OP_SETPC_B64, 0, 4),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&odd_mov_b64_src);

    let s105_pair = [
        sop1(SOP1_OP_GETPC_B64, 105, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 105),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&s105_pair);
}

#[test]
fn rejects_scc_clobber_and_checks_carry_operand_forms() {
    let scc_clobber = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 20),
        sopc(0, 4, SRC_INLINE_0),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&scc_clobber);

    let sub_const_minus_base = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_SUB_U32, 0, SRC_INLINE_0 + 16, 0),
        sop2(SOP2_OP_SUBB_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&sub_const_minus_base);

    let commuted_addc = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, SRC_INLINE_0 + 16, 0),
        sop2(SOP2_OP_ADDC_U32, 1, SRC_INLINE_0, 1),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let Ok(cfg) = decode_cfg(&commuted_addc) else {
        panic!("commuted s_addc_u32 Const + BaseHi must resolve");
    };
    assert_eq!(cfg.blocks.len(), 2);
    assert_eq!(cfg.blocks[0].body_end, 3);
    assert_eq!(
        cfg.blocks[0].terminator,
        CfgTerminator::Branch { target: BlockId(1) }
    );
    assert_eq!(cfg.blocks[1].inst_start, 5);
    assert_eq!(cfg.blocks[1].terminator, CfgTerminator::Endpgm);

    let mismatched_carry = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_GETPC_B64, 2, 0),
        sop2(SOP2_OP_ADD_U32, 2, 2, SRC_INLINE_0 + 16),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert_unresolved(&mismatched_carry);
}

#[test]
fn resolves_edge_setpc_targets_entry_self_loop_and_final_instruction() {
    let target_entry = [
        sopp(SOPP_OP_CBRANCH_SCC0, 4),
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_SUB_U32, 0, 0, SRC_INLINE_0 + 8),
        sop2(SOP2_OP_SUBB_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let Ok(entry_cfg) = decode_cfg(&target_entry) else {
        panic!("s_setpc_b64 targeting entry idx 0 must build CFG");
    };
    assert_eq!(entry_cfg.blocks[0].inst_start, 0);
    assert_eq!(entry_cfg.blocks[0].inst_end, 0);
    assert!(entry_cfg.blocks.iter().any(|b| b.loop_header.is_some()));

    let self_loop = [
        sopp(SOPP_OP_CBRANCH_SCC0, 4),
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 8),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let Ok(self_cfg) = decode_cfg(&self_loop) else {
        panic!("self-looping s_setpc_b64 must build CFG");
    };
    let Some(loop_block) = self_cfg
        .blocks
        .iter()
        .find(|b| b.inst_start == 4 && b.inst_end == 5)
    else {
        panic!("self-loop block must exist");
    };
    assert_eq!(loop_block.body_end, 4);
    assert_eq!(
        loop_block.terminator,
        CfgTerminator::Branch {
            target: loop_block.id
        }
    );
    assert!(loop_block.loop_header.is_some());

    let sopp_targeted_self_loop = [
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 8),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert!(matches!(
        decode_cfg(&sopp_targeted_self_loop),
        Err(ShaderError::DecodeFailed {
            offset: 16,
            reason: DecodeErrorKind::UnresolvedBranchTarget,
        })
    ));

    let final_inst = [
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_ENDPGM, 0),
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_SUB_U32, 0, 0, SRC_INLINE_0 + 8),
        sop2(SOP2_OP_SUBB_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
    ];
    let Ok(final_cfg) = decode_cfg(&final_inst) else {
        panic!("s_setpc_b64 as final instruction must build CFG");
    };
    assert_eq!(final_cfg.blocks.len(), 3);
    assert_eq!(final_cfg.blocks[1].inst_start, 2);
    assert_eq!(final_cfg.blocks[1].inst_end, 6);
    assert_eq!(final_cfg.blocks[1].body_end, 5);
    assert_eq!(
        final_cfg.blocks[1].terminator,
        CfgTerminator::Branch { target: BlockId(2) }
    );
    assert_eq!(final_cfg.blocks[2].inst_start, 1);
    assert_eq!(final_cfg.blocks[2].terminator, CfgTerminator::Endpgm);
}

#[test]
fn rejects_out_of_bounds_and_misaligned_setpc_targets() {
    let out_of_bounds = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_LITERAL_8),
        0x1000,
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert!(matches!(
        decode_cfg(&out_of_bounds),
        Err(ShaderError::DecodeFailed {
            reason: DecodeErrorKind::InvalidBranchOffset { .. },
            ..
        })
    ));

    let misaligned = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_INLINE_0 + 2),
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert!(matches!(
        decode_cfg(&misaligned),
        Err(ShaderError::DecodeFailed {
            reason: DecodeErrorKind::InvalidBranchOffset { target_pc: 6 },
            ..
        })
    ));

    let underflow = [
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_SUB_U32, 0, 0, SRC_LITERAL_8),
        64,
        sop2(SOP2_OP_SUBB_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert!(matches!(
        decode_cfg(&underflow),
        Err(ShaderError::DecodeFailed {
            reason: DecodeErrorKind::InvalidBranchOffset { target_pc: -60 },
            ..
        })
    ));
}

#[test]
fn prevents_execz_fold_across_setpc_interior_target() {
    let mut words = Vec::new();
    words.push(sopp(SOPP_OP_CBRANCH_SCC0, 4));
    words.push(sopp(SOPP_OP_CBRANCH_EXECZ, 2));
    words.push(vop2(VOP_ADD_NC_U32, 0, 0, 256));
    let interior_pc = words.len() * 4;
    words.push(vop2(VOP_ADD_NC_U32, 1, 1, 256));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.push(sop1(SOP1_OP_GETPC_B64, 0, 0));
    let after_getpc = words.len() * 4;
    let Ok(back_dist) = u32::try_from(after_getpc - interior_pc) else {
        panic!("back distance must fit in u32");
    };
    words.push(sop2(SOP2_OP_SUB_U32, 0, 0, SRC_LITERAL_8));
    words.push(back_dist);
    words.push(sop2(SOP2_OP_SUBB_U32, 1, 1, SRC_INLINE_0));
    words.push(sop1(SOP1_OP_SETPC_B64, 0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(cfg) = decode_cfg(&words) else {
        panic!("CFG with setpc targeting execz interior must build");
    };
    assert!(cfg.folded_execz_pcs.is_empty());
    let summary: Vec<_> = cfg
        .blocks
        .iter()
        .map(|b| (b.inst_start, b.inst_end, b.body_end, b.terminator))
        .collect();
    assert_eq!(
        summary,
        vec![
            (
                0,
                1,
                0,
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::Scc0,
                    true_target: BlockId(4),
                    false_target: BlockId(1),
                    merge_block: Some(BlockId(5)),
                },
            ),
            (
                1,
                2,
                1,
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::Execz,
                    true_target: BlockId(3),
                    false_target: BlockId(2),
                    merge_block: Some(BlockId(3)),
                },
            ),
            (2, 3, 3, CfgTerminator::Branch { target: BlockId(3) }),
            (0, 0, 0, CfgTerminator::Branch { target: BlockId(5) }),
            (5, 9, 8, CfgTerminator::Branch { target: BlockId(5) }),
            (
                0,
                0,
                0,
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::CfgRouteEq { slot: 0, value: 4 },
                    true_target: BlockId(6),
                    false_target: BlockId(7),
                    merge_block: Some(BlockId(7)),
                },
            ),
            (3, 4, 4, CfgTerminator::Branch { target: BlockId(7) }),
            (4, 5, 4, CfgTerminator::Endpgm),
        ]
    );
}
