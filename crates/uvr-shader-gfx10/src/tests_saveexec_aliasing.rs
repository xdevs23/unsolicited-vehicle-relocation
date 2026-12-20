// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::WaveSize;

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP2_OP_CSELECT_B32,
    SOPP_OP_ENDPGM, VOP_MOV_B32,
};
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};
use crate::tests_ir_eval::{LaneEval, as_u32, eval_module, stored};

const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
const SRC_LITERAL: u8 = 255;

const SOP1_OP_OR_SAVEEXEC_B64: u8 = SOP1_OP_AND_SAVEEXEC_B64 + 1;
const SOP1_OP_ANDN2_SAVEEXEC_B64: u8 = SOP1_OP_AND_SAVEEXEC_B64 + 3;
const SOP1_OP_XOR_SAVEEXEC_B32: u8 = SOP1_OP_AND_SAVEEXEC_B32 + 2;
const SOP1_OP_XNOR_SAVEEXEC_B32: u8 = SOP1_OP_AND_SAVEEXEC_B32 + 7;

struct Saveexec64Outcome {
    saved_sdst: u64,
    new_exec: u64,
    scc: u64,
}

struct Saveexec32Outcome {
    saved_sdst: u32,
    new_exec: u32,
    scc: u64,
}

fn eval_saveexec64(
    op: u8,
    sdst: u8,
    src0: u8,
    old_exec: u64,
    init_sgprs: &[(u8, u32)],
) -> Saveexec64Outcome {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        as_u32(old_exec),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, SRC_LITERAL),
        as_u32(old_exec >> 32),
    ];
    for &(reg, val) in init_sgprs {
        words.push(sop1(SOP1_OP_MOV_B32, reg, SRC_LITERAL));
        words.push(val);
    }
    words.extend_from_slice(&[
        sop1(op, sdst, src0),
        sop2(SOP2_OP_CSELECT_B32, 6, SRC_INLINE_1, SRC_INLINE_0),
        sop1(SOP1_OP_MOV_B32, 4, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B32, 5, SRC_EXEC_HI),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        u32::MAX,
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, SRC_LITERAL),
        u32::MAX,
        vop1(VOP_MOV_B32, 1, u16::from(sdst)),
        vop1(VOP_MOV_B32, 2, u16::from(sdst + 1)),
        vop1(VOP_MOV_B32, 3, 4),
        vop1(VOP_MOV_B32, 4, 5),
        vop1(VOP_MOV_B32, 5, 6),
    ]);
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.extend_from_slice(&mubuf_store_dword(3, 8));
    words.extend_from_slice(&mubuf_store_dword(4, 12));
    words.extend_from_slice(&mubuf_store_dword(5, 16));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave64));
    let sdst_lo = stored(&stores, 0);
    let sdst_hi = stored(&stores, 4);
    let exec_lo = stored(&stores, 8);
    let exec_hi = stored(&stores, 12);
    let scc = stored(&stores, 16);
    Saveexec64Outcome {
        saved_sdst: sdst_lo | (sdst_hi << 32),
        new_exec: exec_lo | (exec_hi << 32),
        scc,
    }
}

fn eval_saveexec32(op: u8, sdst: u8, src0: u8, old_exec: u32, old_src0: u32) -> Saveexec32Outcome {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        old_exec,
        sop1(SOP1_OP_MOV_B32, src0, SRC_LITERAL),
        old_src0,
        sop1(op, sdst, src0),
        sop2(SOP2_OP_CSELECT_B32, 5, SRC_INLINE_1, SRC_INLINE_0),
        sop1(SOP1_OP_MOV_B32, 4, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        u32::MAX,
        vop1(VOP_MOV_B32, 1, u16::from(sdst)),
        vop1(VOP_MOV_B32, 2, 4),
        vop1(VOP_MOV_B32, 3, 5),
    ];
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.extend_from_slice(&mubuf_store_dword(3, 8));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
    Saveexec32Outcome {
        saved_sdst: as_u32(stored(&stores, 0)),
        new_exec: as_u32(stored(&stores, 4)),
        scc: stored(&stores, 8),
    }
}

#[test]
fn saveexec_b64_exact_alias_preserves_src0_before_overwriting_sdst() {
    let cases = [
        (0xF0F0_F0F0_AAAA_5555u64, 0x0FF0_00FF_1234_FFFFu64),
        (0x0000_FFFF_0000_FFFFu64, 0xFFFF_0000_FFFF_0000u64),
    ];
    for (old_exec, old_src) in cases {
        let out = eval_saveexec64(
            SOP1_OP_AND_SAVEEXEC_B64,
            0,
            0,
            old_exec,
            &[(0, as_u32(old_src)), (1, as_u32(old_src >> 32))],
        );
        let expected_exec = old_exec & old_src;
        assert_eq!(out.saved_sdst, old_exec);
        assert_eq!(out.new_exec, expected_exec);
        assert_eq!(out.scc, u64::from(expected_exec != 0));
    }
}

#[test]
fn saveexec_b64_partial_pair_overlap_preserves_pre_instruction_src0() {
    let old_exec = 0xCAFE_BABE_1122_3344u64;
    let s0 = 0x55AA_33CCu32;
    let s1 = 0xF00D_0FF0u32;
    let s2 = 0x8765_4321u32;

    let src0_lo_pair = u64::from(s0) | (u64::from(s1) << 32);
    let out_hi_dst = eval_saveexec64(
        SOP1_OP_AND_SAVEEXEC_B64,
        1,
        0,
        old_exec,
        &[(0, s0), (1, s1), (2, s2)],
    );
    let expected_hi_dst = old_exec & src0_lo_pair;
    assert_eq!(out_hi_dst.saved_sdst, old_exec);
    assert_eq!(out_hi_dst.new_exec, expected_hi_dst);
    assert_eq!(out_hi_dst.scc, u64::from(expected_hi_dst != 0));

    let src0_hi_pair = u64::from(s1) | (u64::from(s2) << 32);
    let out_lo_dst = eval_saveexec64(
        SOP1_OP_AND_SAVEEXEC_B64,
        0,
        1,
        old_exec,
        &[(0, s0), (1, s1), (2, s2)],
    );
    let expected_lo_dst = old_exec & src0_hi_pair;
    assert_eq!(out_lo_dst.saved_sdst, old_exec);
    assert_eq!(out_lo_dst.new_exec, expected_lo_dst);
    assert_eq!(out_lo_dst.scc, u64::from(expected_lo_dst != 0));
}

#[test]
fn saveexec_b32_exact_alias_preserves_src0_before_overwriting_sdst() {
    let cases = [
        (0xF0F0_55AAu32, 0x0FF0_FF00u32),
        (0x0000_FFFFu32, 0xFFFF_0000u32),
    ];
    for (old_exec, old_src) in cases {
        let out = eval_saveexec32(SOP1_OP_AND_SAVEEXEC_B32, 0, 0, old_exec, old_src);
        let expected_exec = old_exec & old_src;
        assert_eq!(out.saved_sdst, old_exec);
        assert_eq!(out.new_exec, expected_exec);
        assert_eq!(out.scc, u64::from(expected_exec != 0));
    }
}

#[test]
fn saveexec_non_and_variants_exact_alias_use_pre_instruction_src0() {
    let old_exec64 = 0x0F0F_0F0F_AAAA_5555u64;
    let old_src64 = 0x3333_CCCC_F0F0_0F0Fu64;
    for (op, expected_exec) in [
        (SOP1_OP_ANDN2_SAVEEXEC_B64, old_src64 & !old_exec64),
        (SOP1_OP_OR_SAVEEXEC_B64, old_src64 | old_exec64),
    ] {
        let out = eval_saveexec64(
            op,
            0,
            0,
            old_exec64,
            &[(0, as_u32(old_src64)), (1, as_u32(old_src64 >> 32))],
        );
        assert_eq!(out.saved_sdst, old_exec64, "opcode {op:#04x}");
        assert_eq!(out.new_exec, expected_exec, "opcode {op:#04x}");
        assert_eq!(out.scc, u64::from(expected_exec != 0), "opcode {op:#04x}");
    }

    let old_exec32 = 0xF0F0_1234u32;
    let old_src32 = 0x0FF0_5678u32;
    for (op, expected_exec) in [
        (SOP1_OP_XOR_SAVEEXEC_B32, old_src32 ^ old_exec32),
        (SOP1_OP_XNOR_SAVEEXEC_B32, !(old_src32 ^ old_exec32)),
    ] {
        let out = eval_saveexec32(op, 0, 0, old_exec32, old_src32);
        assert_eq!(out.saved_sdst, old_exec32, "opcode {op:#04x}");
        assert_eq!(out.new_exec, expected_exec, "opcode {op:#04x}");
        assert_eq!(out.scc, u64::from(expected_exec != 0), "opcode {op:#04x}");
    }
}

#[test]
fn saveexec_b64_exact_alias_gates_guarded_store_per_lane() {
    let old_exec = 0x0000_0000_0000_000Fu64;
    let branch_mask = 0x0000_0000_0000_000Au64;
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        as_u32(old_exec),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, SRC_LITERAL),
        as_u32(old_exec >> 32),
        sop1(SOP1_OP_MOV_B32, 0, SRC_LITERAL),
        as_u32(branch_mask),
        sop1(SOP1_OP_MOV_B32, 1, SRC_LITERAL),
        as_u32(branch_mask >> 32),
        sop1(SOP1_OP_AND_SAVEEXEC_B64, 0, 0),
        vop1(VOP_MOV_B32, 1, u16::from(SRC_INLINE_1)),
    ];
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave64);
    for lane_id in 0..4u32 {
        let mut lane = LaneEval::new(module.entry_block, lane_id);
        let mut shared = BTreeMap::new();
        lane.run(&module, &mut shared);
        let expected_active = ((old_exec & branch_mask) >> lane_id) & 1 != 0;
        assert_eq!(
            lane.stores().contains_key(&0),
            expected_active,
            "lane {lane_id} store predicate mismatch"
        );
    }
}
