// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrModule, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId,
    WaveSize,
};

use crate::opcodes::{
    SOPP_OP_ENDPGM, VOP_MOV_B32, VOP3_ALIGNBIT_B32, VOP3_ALIGNBYTE_B32, VOP3_ASHRREV_I64,
    VOP3_BCNT_U32_B32, VOP3_CUBEID_F32, VOP3_CUBEMA_F32, VOP3_CUBESC_F32, VOP3_CUBETC_F32,
    VOP3_LSHLREV_B64, VOP3_LSHRREV_B64, VOP3_MAD_I32_I24, VOP3_MAD_U32_U24, VOP3_MAD_U64_U32,
    VOP3_PACK_B32_F16,
};
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sopp, vop1};

const VGPR0: u16 = 256;
const VGPR1: u16 = 257;
const VGPR2: u16 = 258;
const CARRY_SGPR: u8 = 6;

fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn vop3(op: u16, vdst: u8, src: [u16; 3], opsel: u8, sdst: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(opsel & 0xF) << 11)
        | (u32::from(sdst & 0x7F) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(src[2] & 0x1FF) << 18)
        | (u32::from(src[1] & 0x1FF) << 9)
        | u32::from(src[0] & 0x1FF);
    [w0, w1]
}

fn vop3_mod(
    op: u16,
    vdst: u8,
    src: [u16; 3],
    opsel: u8,
    abs: u8,
    neg: u8,
    clamp: bool,
) -> [u32; 2] {
    let [w0, w1] = vop3(op, vdst, src, opsel, abs & 0x7);
    [
        w0 | (u32::from(clamp) << 15),
        w1 | (u32::from(neg & 0x7) << 29),
    ]
}

fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn as_f32(bits: u64) -> f32 {
    f32::from_bits(as_u32(bits))
}

fn scalar_of(ty: IrType) -> ScalarType {
    match ty {
        IrType::Scalar(scalar) | IrType::Vector { scalar, .. } => scalar,
        IrType::Void => panic!("void has no scalar type"),
    }
}

fn eval_binary(op: BinaryOp, scalar: ScalarType, lhs: u64, rhs: u64) -> u64 {
    match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            let res = match op {
                BinaryOp::Add => a + b,
                BinaryOp::Mul => a * b,
                other => panic!("unexpected float binary op {other:?}"),
            };
            u64::from(res.to_bits())
        }
        ScalarType::Bool => u64::from(match op {
            BinaryOp::BitAnd => lhs != 0 && rhs != 0,
            BinaryOp::BitOr => lhs != 0 || rhs != 0,
            other => panic!("unexpected bool binary op {other:?}"),
        }),
        ScalarType::U32 | ScalarType::I32 => {
            let (a, b) = (as_u32(lhs), as_u32(rhs));
            u64::from(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::BitAnd => a & b,
                BinaryOp::BitOr => a | b,
                BinaryOp::BitXor => a ^ b,
                BinaryOp::Shl => a.wrapping_shl(b),
                BinaryOp::ShrLogical => a.wrapping_shr(b),
                BinaryOp::ShrArith => a.cast_signed().wrapping_shr(b).cast_unsigned(),
                other => panic!("unexpected 32-bit binary op {other:?}"),
            })
        }
        ScalarType::I64 => match op {
            BinaryOp::Mul => lhs.wrapping_mul(rhs),
            BinaryOp::Add => lhs.wrapping_add(rhs),
            BinaryOp::Min => lhs.cast_signed().min(rhs.cast_signed()).cast_unsigned(),
            BinaryOp::Max => lhs.cast_signed().max(rhs.cast_signed()).cast_unsigned(),
            BinaryOp::ShrArith => lhs.cast_signed().wrapping_shr(as_u32(rhs)).cast_unsigned(),
            other => panic!("unexpected 64-bit signed binary op {other:?}"),
        },
        ScalarType::U64 => match op {
            BinaryOp::Mul => lhs.wrapping_mul(rhs),
            BinaryOp::Add => lhs.wrapping_add(rhs),
            BinaryOp::Min => lhs.min(rhs),
            BinaryOp::Max => lhs.max(rhs),
            BinaryOp::BitAnd => lhs & rhs,
            BinaryOp::BitOr => lhs | rhs,
            BinaryOp::Shl => lhs.checked_shl(as_u32(rhs)).unwrap_or(0),
            BinaryOp::ShrLogical => lhs.checked_shr(as_u32(rhs)).unwrap_or(0),
            other => panic!("unexpected 64-bit binary op {other:?}"),
        },
        other => panic!("unexpected binary operand type {other:?}"),
    }
}

fn eval_compare(predicate: ComparePredicate, scalar: ScalarType, lhs: u64, rhs: u64) -> u64 {
    let matches = match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            match predicate {
                ComparePredicate::Lt => a < b,
                ComparePredicate::Ge => a >= b,
                other => panic!("unexpected float predicate {other:?}"),
            }
        }
        ScalarType::U32 => {
            let (a, b) = (as_u32(lhs), as_u32(rhs));
            match predicate {
                ComparePredicate::Lt => a < b,
                ComparePredicate::Ge => a >= b,
                other => panic!("unexpected unsigned predicate {other:?}"),
            }
        }
        ScalarType::U64 => match predicate {
            ComparePredicate::Lt => lhs < rhs,
            other => panic!("unexpected 64-bit predicate {other:?}"),
        },
        other => panic!("unexpected compare operand type {other:?}"),
    };
    u64::from(matches)
}

fn eval_module(module: &IrModule) -> BTreeMap<u32, u64> {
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
        let scalar = scalar_of(inst.result_type);
        let out = match inst.op {
            IrOp::Const { bits } => bits,
            IrOp::Bitcast { value } => get(value).1,
            IrOp::Convert { value } => {
                let (src_ty, bits) = get(value);
                match (scalar_of(src_ty), scalar) {
                    (ScalarType::U32, ScalarType::U64)
                    | (ScalarType::U64, ScalarType::U32)
                    | (ScalarType::I64, ScalarType::I32) => u64::from(as_u32(bits)),
                    (ScalarType::I32, ScalarType::I64) => {
                        i64::from(as_u32(bits).cast_signed()).cast_unsigned()
                    }
                    (src, dst) => panic!("unexpected convert {src:?} to {dst:?}"),
                }
            }
            IrOp::Unary { op, value } => {
                let v = get(value).1;
                match (op, scalar) {
                    (UnaryOp::Abs, ScalarType::F32) => u64::from(as_f32(v).abs().to_bits()),
                    (UnaryOp::Neg, ScalarType::F32) => u64::from((-as_f32(v)).to_bits()),
                    (UnaryOp::BitCount, ScalarType::U32) => u64::from(as_u32(v).count_ones()),
                    other => panic!("unexpected unary op {other:?}"),
                }
            }
            IrOp::Binary { op, lhs, rhs } => {
                let (l, r) = (get(lhs).1, get(rhs).1);
                eval_binary(op, scalar, l, r)
            }
            IrOp::Compare {
                predicate,
                lhs,
                rhs,
            } => {
                let (l, r) = (get(lhs), get(rhs));
                eval_compare(predicate, scalar_of(l.0), l.1, r.1)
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
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                ref args,
            } => u64::from(args.first().is_some_and(|&arg| get(arg).1 != 0)),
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

fn stored(stores: &BTreeMap<u32, u64>, offset: u32) -> u64 {
    stores
        .get(&offset)
        .copied()
        .unwrap_or_else(|| panic!("missing store at offset {offset}"))
}

fn lift_program(words: &[u32], wave_size: WaveSize) -> BTreeMap<u32, u64> {
    eval_module(&lift_compute(words, wave_size))
}

fn with_sources(sources: &[u32], body: &mut Vec<u32>) -> Vec<u32> {
    let mut words = Vec::new();
    for (reg, &bits) in (0u8..).zip(sources) {
        words.extend_from_slice(&vop1_mov_lit(reg, bits));
    }
    words.append(body);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn store_vgprs(body: &mut Vec<u32>, regs: &[u8]) {
    for (index, &reg) in regs.iter().enumerate() {
        let offset = u16::try_from(index * 4).unwrap_or(0);
        body.extend_from_slice(&mubuf_store_dword(reg, offset));
    }
}

fn run_vop3_u32(inst: [u32; 2], sources: &[u32]) -> u32 {
    let mut body = Vec::from(inst);
    store_vgprs(&mut body, &[4]);
    let stores = lift_program(&with_sources(sources, &mut body), WaveSize::Wave32);
    as_u32(stored(&stores, 0))
}

#[test]
fn lifts_v_mad_u32_u24_and_v_mad_i32_i24_on_low_24_bits() {
    let i32_max = i32::MAX.cast_unsigned();
    let i32_min = i32::MIN.cast_unsigned();
    let (u24, i24) = (VOP3_MAD_U32_U24, VOP3_MAD_I32_I24);
    let cases = [
        (u24, false, 0x00FF_FFFF, 0x00FF_FFFF, 0u32, 0xFE00_0001u32),
        (u24, false, 0xFF00_0003, 4, 5, 17),
        (u24, false, 3, 4, u32::MAX, 11),
        (u24, true, 0x00FF_FFFF, 0x00FF_FFFF, 0, u32::MAX),
        (u24, true, 3, 4, u32::MAX, u32::MAX),
        (u24, true, 0xFF00_0003, 4, 5, 17),
        (i24, false, 0x007F_FFFF, 0x007F_FFFF, 0, 0xFF00_0001),
        (i24, false, 0x00FF_FFFF, 1, 0, 0xFFFF_FFFF),
        (i24, false, 0x0080_0000, 2, 1, 0xFF00_0001),
        (i24, false, 0x00FF_FFFF, 0x00FF_FFFF, 1, 2),
        (i24, true, 0x007F_FFFF, 0x007F_FFFF, 0, i32_max),
        (i24, true, 0x0080_0000, 0x007F_FFFF, 0, i32_min),
        (i24, true, 10, 2, i32_max, i32_max),
        (i24, true, 0x00FF_FFFF, 10, i32_min, i32_min),
        (i24, true, 0x0080_0000, 2, 1, 0xFF00_0001),
    ];
    for (op, clamp, s0, s1, s2, expected) in cases {
        let inst = vop3_mod(op, 4, [VGPR0, VGPR1, VGPR2], 0, 0, 0, clamp);
        assert_eq!(
            run_vop3_u32(inst, &[s0, s1, s2]),
            expected,
            "op {op:#05x} clamp {clamp}"
        );
    }
}

#[test]
fn lifts_v_mad_u64_u32_with_64_bit_product_sum_and_carry_out() {
    let cases = [
        (
            0xFFFF_FFFFu32,
            0xFFFF_FFFFu32,
            0u64,
            0xFFFF_FFFE_0000_0001u64,
            0u32,
        ),
        (2, 3, u64::MAX, 5, 1),
        (0x8000_0000, 2, 0, 0x1_0000_0000, 0),
    ];
    for (s0, s1, s2, expected, carry) in cases {
        let mut body = Vec::new();
        body.extend_from_slice(&vop3(
            VOP3_MAD_U64_U32,
            4,
            [VGPR0, VGPR1, VGPR2],
            0,
            CARRY_SGPR,
        ));
        body.push(vop1(VOP_MOV_B32, 6, u16::from(CARRY_SGPR)));
        store_vgprs(&mut body, &[4, 5, 6]);
        let stores = lift_program(
            &with_sources(&[s0, s1, as_u32(s2), as_u32(s2 >> 32)], &mut body),
            WaveSize::Wave32,
        );
        let lo = stored(&stores, 0);
        let hi = stored(&stores, 4);
        assert_eq!(lo | (hi << 32), expected);
        assert_eq!(stored(&stores, 8), u64::from(carry));
    }
}

#[test]
fn lifts_v_bcnt_u32_b32_as_bit_count_plus_second_operand() {
    let cases = [
        (0xF0F0_F0F0u32, 100u32, 116u32),
        (0xFFFF_FFFF, 0xFFFF_FFFF, 31),
        (0, 7, 7),
        (0x8000_0000, 0, 1),
    ];
    let inst = vop3(VOP3_BCNT_U32_B32, 4, [VGPR0, VGPR1, 0], 0, 0);
    for (s0, s1, expected) in cases {
        assert_eq!(run_vop3_u32(inst, &[s0, s1]), expected);
    }
}

#[test]
fn lifts_v_alignbit_b32_and_v_alignbyte_b32_from_the_64_bit_pair() {
    let high = 0x1234_5678u32;
    let low = 0x9ABC_DEF0u32;
    let pair = (u64::from(high) << 32) | u64::from(low);
    let aligned = |shift: u32| as_u32(pair.checked_shr(shift).unwrap_or(0));
    let bit_inst = vop3(VOP3_ALIGNBIT_B32, 4, [VGPR0, VGPR1, VGPR2], 0, 0);
    for (s2, shift) in [(0u32, 0u32), (4, 4), (31, 31), (32, 0), (36, 4)] {
        assert_eq!(
            run_vop3_u32(bit_inst, &[high, low, s2]),
            aligned(shift),
            "bit {s2}"
        );
    }
    let byte_inst = vop3(VOP3_ALIGNBYTE_B32, 4, [VGPR0, VGPR1, VGPR2], 0, 0);
    let byte_cases = [
        (0u32, 0u32),
        (1, 8),
        (2, 16),
        (3, 24),
        (4, 0),
        (5, 8),
        (31, 24),
        (32, 0),
        (36, 0),
    ];
    for (s2, shift) in byte_cases {
        assert_eq!(
            run_vop3_u32(byte_inst, &[high, low, s2]),
            aligned(shift),
            "byte {s2}"
        );
    }
}

#[test]
fn lifts_v_lshlrev_b64_v_lshrrev_b64_and_v_ashrrev_i64() {
    let value = 0x8123_4567_89AB_CDEFu64;
    let ashr = |n: u32| (value.cast_signed() >> n).cast_unsigned();
    let cases = [
        (VOP3_LSHLREV_B64, 0u32, value),
        (VOP3_LSHLREV_B64, 4, value << 4),
        (VOP3_LSHLREV_B64, 32, value << 32),
        (VOP3_LSHLREV_B64, 63, value << 63),
        (VOP3_LSHLREV_B64, 64, value),
        (VOP3_LSHLREV_B64, 68, value << 4),
        (VOP3_LSHRREV_B64, 0, value),
        (VOP3_LSHRREV_B64, 4, value >> 4),
        (VOP3_LSHRREV_B64, 63, value >> 63),
        (VOP3_LSHRREV_B64, 70, value >> 6),
        (VOP3_ASHRREV_I64, 0, value),
        (VOP3_ASHRREV_I64, 4, ashr(4)),
        (VOP3_ASHRREV_I64, 63, ashr(63)),
        (VOP3_ASHRREV_I64, 66, ashr(2)),
    ];
    for (op, count, expected) in cases {
        let mut body = Vec::new();
        body.extend_from_slice(&vop3(op, 4, [VGPR0, VGPR1, 0], 0, 0));
        store_vgprs(&mut body, &[4, 5]);
        let stores = lift_program(
            &with_sources(&[count, as_u32(value), as_u32(value >> 32)], &mut body),
            WaveSize::Wave32,
        );
        let result = stored(&stores, 0) | (stored(&stores, 4) << 32);
        assert_eq!(result, expected, "opcode {op:#05x} count {count}");
    }
}

#[test]
fn lifts_v_pack_b32_f16_with_opsel_abs_and_neg_modifiers() {
    let src0 = 0xAABB_CCDDu32;
    let src1 = 0x1122_3344u32;
    let cases = [
        (0x0u8, 0u8, 0u8, 0x3344_CCDDu32),
        (0x1, 0, 0, 0x3344_AABBu32),
        (0x2, 0, 0, 0x1122_CCDDu32),
        (0x3, 0, 0, 0x1122_AABBu32),
        (0x0, 0x1, 0x0, 0x3344_4CDDu32),
        (0x1, 0x0, 0x3, 0xB344_2ABBu32),
        (0x3, 0x3, 0x2, 0x9122_2ABBu32),
    ];
    for (opsel, abs, neg, expected) in cases {
        let inst = vop3_mod(
            VOP3_PACK_B32_F16,
            4,
            [VGPR0, VGPR1, 0],
            opsel,
            abs,
            neg,
            false,
        );
        assert_eq!(
            run_vop3_u32(inst, &[src0, src1]),
            expected,
            "opsel {opsel:#x} abs {abs:#x} neg {neg:#x}"
        );
    }
}

#[test]
fn lifts_cubemap_face_id_scale_and_major_axis() {
    let cases = [
        (1.0f32, 2.0f32, 3.0f32, [4.0f32, 1.0, -2.0, 6.0]),
        (1.0, 2.0, -3.0, [5.0, -1.0, -2.0, -6.0]),
        (1.0, 3.0, 2.0, [2.0, 1.0, 2.0, 6.0]),
        (1.0, -3.0, 2.0, [3.0, 1.0, -2.0, -6.0]),
        (3.0, 1.0, 2.0, [0.0, -2.0, -1.0, 6.0]),
        (-3.0, 1.0, 2.0, [1.0, 2.0, -1.0, -6.0]),
    ];
    for (x, y, z, expected) in cases {
        let mut body = Vec::new();
        for (reg, op) in [
            (4, VOP3_CUBEID_F32),
            (5, VOP3_CUBESC_F32),
            (6, VOP3_CUBETC_F32),
            (7, VOP3_CUBEMA_F32),
        ] {
            body.extend_from_slice(&vop3(op, reg, [VGPR0, VGPR1, VGPR2], 0, 0));
        }
        store_vgprs(&mut body, &[4, 5, 6, 7]);
        let stores = lift_program(
            &with_sources(&[x.to_bits(), y.to_bits(), z.to_bits()], &mut body),
            WaveSize::Wave32,
        );
        let actual = [0, 4, 8, 12].map(|off| as_f32(stored(&stores, off)));
        assert_eq!(actual, expected, "cube of {x} {y} {z}");
    }
}
