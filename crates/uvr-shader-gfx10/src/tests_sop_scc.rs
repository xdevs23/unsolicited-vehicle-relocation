// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrModule, IrOp, IrType, ScalarType, ValueId, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_I32, SOP2_OP_CSELECT_B32, SOP2_OP_MAX_I32, SOP2_OP_MAX_U32,
    SOP2_OP_MIN_I32, SOP2_OP_MIN_U32, SOP2_OP_MUL_HI_I32, SOP2_OP_MUL_HI_U32, SOP2_OP_MUL_I32,
    SOP2_OP_SUB_I32, SOPK_OP_ADDK_I32, SOPK_OP_MULK_I32, SOPP_OP_ENDPGM, VOP_MOV_B32,
};
use crate::operand::SRC_LITERAL;
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};

const SRC_LIT_U8: u8 = 255;
const SOPC_OP_CMP_EQ_U32: u8 = 6;

fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17Eu32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

fn sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0xBu32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn as_i32(bits: u64) -> i32 {
    i32::from_le_bytes(as_u32(bits).to_le_bytes())
}

fn eval_cmp_ord<T: Ord + Copy>(pred: ComparePredicate, a: T, b: T) -> bool {
    match pred {
        ComparePredicate::Eq => a == b,
        ComparePredicate::Ne => a != b,
        ComparePredicate::Lt => a < b,
        ComparePredicate::Gt => a > b,
        other => panic!("unexpected compare predicate {other:?}"),
    }
}

fn eval_result_and_scc(module: &IrModule) -> (u32, bool) {
    for block in &module.blocks {
        for inst in &block.instructions {
            assert!(!matches!(
                inst.result_type,
                IrType::Scalar(ScalarType::I64 | ScalarType::U64)
                    | IrType::Vector {
                        scalar: ScalarType::I64 | ScalarType::U64,
                        ..
                    }
            ));
        }
    }
    let mut vals: BTreeMap<ValueId, (IrType, u64)> = BTreeMap::new();
    let mut stores: BTreeMap<u32, u32> = BTreeMap::new();
    for inst in &module.blocks[0].instructions {
        let get = |id| match vals.get(&id).copied() {
            Some(v) => v,
            None => panic!("missing SSA value {id:?}"),
        };
        if let IrOp::BufferStore {
            byte_offset, value, ..
        } = inst.op
        {
            stores.extend([(as_u32(get(byte_offset).1), as_u32(get(value).1))]);
            continue;
        }
        let Some(res_id) = inst.result else { continue };
        let out = match inst.op {
            IrOp::Const { bits } => bits,
            IrOp::Bitcast { value } => get(value).1,
            IrOp::Binary { op, lhs, rhs } => {
                let signed = inst.result_type == IrType::Scalar(ScalarType::I32);
                let (l, r) = (as_u32(get(lhs).1), as_u32(get(rhs).1));
                let (li, ri) = (as_i32(get(lhs).1), as_i32(get(rhs).1));
                let res = match op {
                    BinaryOp::Add => l.wrapping_add(r),
                    BinaryOp::Sub => l.wrapping_sub(r),
                    BinaryOp::Mul => l.wrapping_mul(r),
                    BinaryOp::MulHigh if signed => {
                        as_u32(((i64::from(li) * i64::from(ri)) >> 32).cast_unsigned())
                    }
                    BinaryOp::MulHigh => as_u32((u64::from(l) * u64::from(r)) >> 32),
                    BinaryOp::Min if signed => li.min(ri).cast_unsigned(),
                    BinaryOp::Min => l.min(r),
                    BinaryOp::Max if signed => li.max(ri).cast_unsigned(),
                    BinaryOp::Max => l.max(r),
                    BinaryOp::BitXor => l ^ r,
                    BinaryOp::BitAnd => l & r,
                    other => panic!("unexpected binary op {other:?}"),
                };
                u64::from(res)
            }
            IrOp::Compare {
                predicate,
                lhs,
                rhs,
            } => {
                let (ty, lb) = get(lhs);
                let rb = get(rhs).1;
                let flag = if ty == IrType::Scalar(ScalarType::I32) {
                    eval_cmp_ord(predicate, as_i32(lb), as_i32(rb))
                } else {
                    eval_cmp_ord(predicate, as_u32(lb), as_u32(rb))
                };
                u64::from(flag)
            }
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                if get(cond).1 != 0 {
                    get(if_true).1
                } else {
                    get(if_false).1
                }
            }
            IrOp::LoadBuiltIn(_) | IrOp::Extract { .. } => 0,
            ref other => panic!("unexpected IR op {other:?}"),
        };
        vals.extend([(res_id, (inst.result_type, out))]);
    }
    assert_eq!(SRC_LITERAL, u16::from(SRC_LIT_U8));
    let Some(&res) = stores.get(&0) else {
        panic!("missing stored result at offset 0");
    };
    let Some(&scc) = stores.get(&4) else {
        panic!("missing stored SCC at offset 4");
    };
    (res, scc != 0)
}

fn eval_sop2_case(op: u8, lhs: u32, rhs: u32, seed_scc: bool) -> (u32, bool) {
    let scc_rhs = if seed_scc { SRC_INLINE_0 } else { SRC_INLINE_1 };
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 0, SRC_LIT_U8),
        lhs,
        sop1(SOP1_OP_MOV_B32, 1, SRC_LIT_U8),
        rhs,
        sopc(SOPC_OP_CMP_EQ_U32, SRC_INLINE_0, scc_rhs),
        sop2(op, 2, 0, 1),
        sop2(SOP2_OP_CSELECT_B32, 3, SRC_INLINE_1, SRC_INLINE_0),
        vop1(VOP_MOV_B32, 1, 2),
        vop1(VOP_MOV_B32, 2, 3),
    ];
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    eval_result_and_scc(&lift_compute(&words, WaveSize::Wave32))
}

fn eval_sopk_case(op: u8, lhs: u32, imm: i16, seed_scc: bool) -> (u32, bool) {
    let scc_rhs = if seed_scc { SRC_INLINE_0 } else { SRC_INLINE_1 };
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, SRC_LIT_U8),
        lhs,
        sopc(SOPC_OP_CMP_EQ_U32, SRC_INLINE_0, scc_rhs),
        sopk(op, 2, imm),
        sop2(SOP2_OP_CSELECT_B32, 3, SRC_INLINE_1, SRC_INLINE_0),
        vop1(VOP_MOV_B32, 1, 2),
        vop1(VOP_MOV_B32, 2, 3),
    ];
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    eval_result_and_scc(&lift_compute(&words, WaveSize::Wave32))
}

#[test]
fn sop2_and_sopk_signed_overflow_scc_matches_hardware_without_int64() {
    for (a, b) in [
        (i32::MAX, 1),
        (i32::MIN, -1),
        (i32::MIN, i32::MIN),
        (i32::MAX, i32::MAX),
        (i32::MAX, 0),
        (i32::MIN, 0),
        (i32::MAX, -1),
        (-1, 1),
        (0, 0),
    ] {
        let (res, ovf) = a.overflowing_add(b);
        assert_eq!(
            eval_sop2_case(SOP2_OP_ADD_I32, a.cast_unsigned(), b.cast_unsigned(), false),
            (res.cast_unsigned(), ovf)
        );
    }
    for (a, b) in [
        (i32::MIN, 1),
        (i32::MAX, -1),
        (0, i32::MIN),
        (i32::MIN, i32::MIN),
        (-1, i32::MIN),
        (i32::MAX, i32::MAX),
        (0, 1),
        (0, 0),
    ] {
        let (res, ovf) = a.overflowing_sub(b);
        assert_eq!(
            eval_sop2_case(SOP2_OP_SUB_I32, a.cast_unsigned(), b.cast_unsigned(), false),
            (res.cast_unsigned(), ovf)
        );
    }
    for (a, imm) in [
        (i32::MAX, 1i16),
        (i32::MIN, -1),
        (i32::MAX, -1),
        (i32::MIN, 0),
        (-1, 1),
        (0, 0),
    ] {
        let (res, ovf) = a.overflowing_add(i32::from(imm));
        assert_eq!(
            eval_sopk_case(SOPK_OP_ADDK_I32, a.cast_unsigned(), imm, false),
            (res.cast_unsigned(), ovf)
        );
    }
}

#[test]
fn sop2_minmax_and_multiply_scc_semantics_match_hardware() {
    for (a, b) in [(-1i32, 0), (0, -1), (i32::MIN, i32::MAX), (0, 1), (5, 5)] {
        assert_eq!(
            eval_sop2_case(SOP2_OP_MIN_I32, a.cast_unsigned(), b.cast_unsigned(), false),
            (a.min(b).cast_unsigned(), a < b)
        );
        assert_eq!(
            eval_sop2_case(SOP2_OP_MAX_I32, a.cast_unsigned(), b.cast_unsigned(), false),
            (a.max(b).cast_unsigned(), a > b)
        );
    }
    for (a, b) in [(0u32, 1), (1, 0), (0, u32::MAX), (u32::MAX, 0), (5, 5)] {
        assert_eq!(
            eval_sop2_case(SOP2_OP_MIN_U32, a, b, false),
            (a.min(b), a < b)
        );
        assert_eq!(
            eval_sop2_case(SOP2_OP_MAX_U32, a, b, false),
            (a.max(b), a > b)
        );
    }
    for seed in [false, true] {
        assert_eq!(eval_sop2_case(SOP2_OP_MUL_I32, 7, 6, seed), (42, seed));
        assert_eq!(
            eval_sop2_case(SOP2_OP_MUL_HI_I32, (-2i32).cast_unsigned(), 2, seed),
            ((-1i32).cast_unsigned(), seed)
        );
        assert_eq!(
            eval_sop2_case(SOP2_OP_MUL_HI_U32, 0x8000_0000, 2, seed),
            (1, seed)
        );
        assert_eq!(eval_sop2_case(SOP2_OP_MUL_HI_U32, 0, 0, seed), (0, seed));
        assert_eq!(
            eval_sopk_case(SOPK_OP_MULK_I32, 7, -3, seed),
            ((-21i32).cast_unsigned(), seed)
        );
    }
}
