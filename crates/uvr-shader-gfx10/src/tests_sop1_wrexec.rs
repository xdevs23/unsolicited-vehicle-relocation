// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrModule, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId,
    WaveSize,
};

use crate::opcodes::{
    SOP1_OP_ANDN1_WREXEC_B32, SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B32,
    SOP1_OP_ANDN2_WREXEC_B64, SOP1_OP_MOV_B32, SOP2_OP_CSELECT_B32, SOPP_OP_ENDPGM, VOP_MOV_B32,
};
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};

const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
const SRC_LITERAL: u8 = 255;

fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn eval_stored_words(module: &IrModule) -> BTreeMap<u32, u64> {
    let mut vals: BTreeMap<ValueId, (IrType, u64)> = BTreeMap::new();
    let mut stores: BTreeMap<u32, u64> = BTreeMap::new();
    for inst in &module.blocks[0].instructions {
        let get = |id| match vals.get(&id).copied() {
            Some(v) => v,
            None => panic!("missing SSA value {id:?}"),
        };
        if let IrOp::BufferStore {
            byte_offset, value, ..
        } = inst.op
        {
            stores.extend([(as_u32(get(byte_offset).1), get(value).1)]);
            continue;
        }
        let Some(res_id) = inst.result else { continue };
        let (l, r) = match inst.op {
            IrOp::Binary { lhs, rhs, .. } => (get(lhs).1, get(rhs).1),
            _ => (0, 0),
        };
        let out = match inst.op {
            IrOp::Const { bits } => bits,
            IrOp::Convert { value } => {
                let (src_ty, bits) = get(value);
                match (src_ty, inst.result_type) {
                    (IrType::Scalar(ScalarType::U32), IrType::Scalar(ScalarType::U64))
                    | (IrType::Scalar(ScalarType::U64), IrType::Scalar(ScalarType::U32)) => {
                        u64::from(as_u32(bits))
                    }
                    ref other => panic!("unexpected convert {other:?}"),
                }
            }
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            } => match inst.result_type {
                IrType::Scalar(ScalarType::U32) => u64::from(!as_u32(get(value).1)),
                IrType::Scalar(ScalarType::U64) => !get(value).1,
                ref other => panic!("unexpected not type {other:?}"),
            },
            IrOp::Binary { op, .. } => match (op, inst.result_type) {
                (BinaryOp::BitAnd, IrType::Scalar(ScalarType::U32)) => {
                    u64::from(as_u32(l) & as_u32(r))
                }
                (BinaryOp::BitAnd, IrType::Scalar(ScalarType::U64)) => l & r,
                (BinaryOp::BitOr, IrType::Scalar(ScalarType::U32)) => {
                    u64::from(as_u32(l) | as_u32(r))
                }
                (BinaryOp::BitOr, IrType::Scalar(ScalarType::U64)) => l | r,
                (BinaryOp::Shl, IrType::Scalar(ScalarType::U64)) => l.wrapping_shl(as_u32(r)),
                (BinaryOp::ShrLogical, IrType::Scalar(ScalarType::U64)) => {
                    l.wrapping_shr(as_u32(r))
                }
                (BinaryOp::ShrLogical, IrType::Scalar(ScalarType::U32)) => {
                    u64::from(as_u32(l).wrapping_shr(as_u32(r)))
                }
                ref other => panic!("unexpected binary op {other:?}"),
            },
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs,
                rhs,
            } => u64::from(get(lhs).1 != get(rhs).1),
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
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            }
            | IrOp::LoadBuiltIn(_) => 0,
            IrOp::Extract { vector, .. } => get(vector).1,
            ref other => panic!("unexpected IR op {other:?}"),
        };
        vals.extend([(res_id, (inst.result_type, out))]);
    }
    stores
}

fn eval_wrexec(op: u8, wave_size: WaveSize, exec: u64, src0: u64) -> (u64, u64) {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        as_u32(exec),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, SRC_LITERAL),
        as_u32(exec >> 32),
        sop1(SOP1_OP_MOV_B32, 0, SRC_LITERAL),
        as_u32(src0),
        sop1(SOP1_OP_MOV_B32, 1, SRC_LITERAL),
        as_u32(src0 >> 32),
        sop1(op, 2, 0),
        sop2(SOP2_OP_CSELECT_B32, 4, SRC_INLINE_1, SRC_INLINE_0),
        vop1(VOP_MOV_B32, 1, 2),
        vop1(VOP_MOV_B32, 2, 3),
        vop1(VOP_MOV_B32, 3, 4),
    ];
    words.extend_from_slice(&mubuf_store_dword(1, 0));
    words.extend_from_slice(&mubuf_store_dword(2, 4));
    words.extend_from_slice(&mubuf_store_dword(3, 8));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let stores = eval_stored_words(&lift_compute(&words, wave_size));
    let lo = stores
        .get(&0)
        .copied()
        .unwrap_or_else(|| panic!("missing low word"));
    let hi = stores
        .get(&4)
        .copied()
        .unwrap_or_else(|| panic!("missing high word"));
    let scc = stores
        .get(&8)
        .copied()
        .unwrap_or_else(|| panic!("missing scc"));
    (lo | (hi << 32), scc)
}

#[test]
fn wrexec_writes_bitwise_result_to_destination_and_exec_and_sets_scc() {
    let cases = [
        (
            SOP1_OP_ANDN2_WREXEC_B32,
            WaveSize::Wave32,
            0x5555_5555u64,
            0xAAAA_AAA8u64,
            0x5555_5555u64,
        ),
        (
            SOP1_OP_ANDN1_WREXEC_B32,
            WaveSize::Wave32,
            0x0F0F_0F0Eu64,
            0xF0F0_F0F1u64,
            0xF0F0_F0F1u64,
        ),
        (
            SOP1_OP_ANDN2_WREXEC_B64,
            WaveSize::Wave64,
            0xF0F0_F0F1_5555_5555u64,
            0x0F0F_0F0E_AAAA_AAA8u64,
            0xF0F0_F0F1_5555_5555u64,
        ),
        (
            SOP1_OP_ANDN1_WREXEC_B64,
            WaveSize::Wave64,
            0xAAAA_AAA8_0F0F_0F0Eu64,
            0x5555_5555_F0F0_F0F1u64,
            0x5555_5555_F0F0_F0F1u64,
        ),
    ];
    for (op, wave_size, src0, exec, expected) in cases {
        let (result, scc) = eval_wrexec(op, wave_size, exec, src0);
        assert_eq!(result, expected, "opcode {op:#04x}");
        assert_eq!(scc, u64::from(expected != 0), "opcode {op:#04x}");
    }
}
