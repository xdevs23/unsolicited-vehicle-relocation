// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, ComparePredicate, DecodedContainer, IrModule, IrOp, IrType, IsaLifterSlot,
    RegisterContract, ScalarType, ShaderStage, UnaryOp, ValueId, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_FF1_I32_B64, SOP1_OP_FLBIT_I32_B64, SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP3_MAD_F32,
    VOP3_MAX3_F32, VOP3_MAX3_I32, VOP3_MAX3_U32, VOP3_MIN3_F32, VOP3_MIN3_I32, VOP3_MIN3_U32,
    VOP3P_DOT2_I32_I16, VOP3P_DOT2_U32_U16,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn vop3_mods(
    op: u16,
    vdst: u8,
    src: [u16; 3],
    abs_bits: u8,
    neg_bits: u8,
    omod: u8,
    clamp: bool,
) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs_bits & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg_bits & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src[2] & 0x1FF) << 18)
        | (u32::from(src[1] & 0x1FF) << 9)
        | u32::from(src[0] & 0x1FF);
    [w0, w1]
}

fn vop3p(op: u8, vdst: u8, src: [u16; 3], opsel: u8, opsel_hi: u8, clamp: bool) -> [u32; 2] {
    let w0 = (0x33u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((opsel_hi >> 2) & 0x1) << 14)
        | (u32::from(opsel & 0x7) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(opsel_hi & 0x3) << 27)
        | (u32::from(src[2] & 0x1FF) << 18)
        | (u32::from(src[1] & 0x1FF) << 9)
        | u32::from(src[0] & 0x1FF);
    [w0, w1]
}

fn smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [
        w0,
        (u32::from(SMEM_SOFFSET_NULL) << 25) | (offset & 0x001F_FFFF),
    ]
}

fn lift_compute(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        content_digest: [0x44u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

fn as_i32(bits: u64) -> i32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    i32::from_le_bytes([b0, b1, b2, b3])
}

fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn as_i64(bits: u64) -> i64 {
    i64::from_le_bytes(bits.to_le_bytes())
}

fn eval_int_binary(op: BinaryOp, ty: IrType, l: u64, r: u64) -> u64 {
    match (op, ty) {
        (BinaryOp::Add, IrType::Scalar(ScalarType::I32 | ScalarType::U32)) => {
            u64::from(as_u32(l).wrapping_add(as_u32(r)))
        }
        (BinaryOp::Add, IrType::Scalar(ScalarType::I64 | ScalarType::U64)) => l.wrapping_add(r),
        (BinaryOp::Mul, IrType::Scalar(ScalarType::I32 | ScalarType::U32)) => {
            u64::from(as_u32(l).wrapping_mul(as_u32(r)))
        }
        (BinaryOp::BitAnd, IrType::Scalar(ScalarType::U32)) => u64::from(as_u32(l) & as_u32(r)),
        (BinaryOp::BitOr, IrType::Scalar(ScalarType::U64)) => l | r,
        (BinaryOp::Shl, IrType::Scalar(ScalarType::I32 | ScalarType::U32)) => {
            u64::from(as_u32(l).wrapping_shl(as_u32(r)))
        }
        (BinaryOp::Shl, IrType::Scalar(ScalarType::U64)) => l.wrapping_shl(as_u32(r)),
        (BinaryOp::ShrLogical, IrType::Scalar(ScalarType::U32)) => {
            u64::from(as_u32(l).wrapping_shr(as_u32(r)))
        }
        (BinaryOp::ShrLogical, IrType::Scalar(ScalarType::U64)) => l.wrapping_shr(as_u32(r)),
        (BinaryOp::ShrArith, IrType::Scalar(ScalarType::I32)) => u64::from(u32::from_ne_bytes(
            as_i32(l).wrapping_shr(as_u32(r)).to_ne_bytes(),
        )),
        (BinaryOp::Min, IrType::Scalar(ScalarType::I32)) => {
            u64::from(u32::from_ne_bytes(as_i32(l).min(as_i32(r)).to_ne_bytes()))
        }
        (BinaryOp::Max, IrType::Scalar(ScalarType::I32)) => {
            u64::from(u32::from_ne_bytes(as_i32(l).max(as_i32(r)).to_ne_bytes()))
        }
        (BinaryOp::Min, IrType::Scalar(ScalarType::U32)) => u64::from(as_u32(l).min(as_u32(r))),
        (BinaryOp::Max, IrType::Scalar(ScalarType::U32)) => u64::from(as_u32(l).max(as_u32(r))),
        (BinaryOp::Min, IrType::Scalar(ScalarType::I64)) => {
            u64::from_ne_bytes(as_i64(l).min(as_i64(r)).to_ne_bytes())
        }
        (BinaryOp::Max, IrType::Scalar(ScalarType::I64)) => {
            u64::from_ne_bytes(as_i64(l).max(as_i64(r)).to_ne_bytes())
        }
        (BinaryOp::Min, IrType::Scalar(ScalarType::U64)) => l.min(r),
        other => panic!("unexpected binary op {other:?}"),
    }
}

fn eval_int_ir(module: &IrModule) -> u32 {
    let mut vals: BTreeMap<ValueId, (IrType, u64)> = BTreeMap::new();
    let mut last = 0u32;
    for inst in &module.blocks[0].instructions {
        let Some(res_id) = inst.result else {
            continue;
        };
        let get = |id| match vals.get(&id).copied() {
            Some(v) => v,
            None => panic!("missing SSA value {id:?}"),
        };
        let out = match inst.op {
            IrOp::Const { bits } => bits,
            IrOp::Bitcast { value } => get(value).1,
            IrOp::Convert { value } => {
                let (src_ty, bits) = get(value);
                match (src_ty, inst.result_type) {
                    (IrType::Scalar(ScalarType::U32), IrType::Scalar(ScalarType::U64)) => {
                        u64::from(as_u32(bits))
                    }
                    (IrType::Scalar(ScalarType::I32), IrType::Scalar(ScalarType::I64)) => {
                        u64::from_ne_bytes(i64::from(as_i32(bits)).to_ne_bytes())
                    }
                    (
                        IrType::Scalar(ScalarType::U64 | ScalarType::I64),
                        IrType::Scalar(ScalarType::U32 | ScalarType::I32),
                    ) => u64::from(as_u32(bits)),
                    other => panic!("unexpected convert {other:?}"),
                }
            }
            IrOp::Unary { op, value } => {
                let v = as_u32(get(value).1);
                match op {
                    UnaryOp::FindLsb => {
                        u64::from(if v == 0 { u32::MAX } else { v.trailing_zeros() })
                    }
                    UnaryOp::Clz => u64::from(if v == 0 { u32::MAX } else { v.leading_zeros() }),
                    other => panic!("unexpected unary op {other:?}"),
                }
            }
            IrOp::Binary { op, lhs, rhs } => {
                eval_int_binary(op, inst.result_type, get(lhs).1, get(rhs).1)
            }
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs,
                rhs,
            } => u64::from(as_u32(get(lhs).1) != as_u32(get(rhs).1)),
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
        last = as_u32(out);
    }
    last
}

#[test]
fn lifts_vop3_min3_and_max3_i32_u32_without_float_modifiers_and_f32_with_modifiers() {
    let inputs = [(-10i32).cast_unsigned(), 5u32, (-3i32).cast_unsigned()];
    let cases = [
        (VOP3_MIN3_I32, (-10i32).cast_unsigned()),
        (VOP3_MAX3_I32, 5u32),
        (VOP3_MIN3_U32, 5u32),
        (VOP3_MAX3_U32, (-3i32).cast_unsigned()),
    ];
    for (op, expected) in cases {
        let mut words = Vec::new();
        for (reg_u8, val) in (0u8..).zip(inputs) {
            words.extend_from_slice(&vop1_mov_lit(reg_u8, val));
        }
        words.extend_from_slice(&vop3_mods(op, 3, [256, 257, 258], 0x7, 0x7, 1, true));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_compute(&words);
        let ops = &module.blocks[0].instructions;
        assert!(!ops.iter().any(|i| matches!(
            i.op,
            IrOp::Unary {
                op: UnaryOp::Abs | UnaryOp::Neg | UnaryOp::Saturate,
                ..
            }
        )));
        assert_eq!(eval_int_ir(&module), expected);
    }

    let mut f32_words = Vec::new();
    f32_words.extend_from_slice(&vop3_mods(
        VOP3_MIN3_F32,
        2,
        [256, 257, 258],
        0x1,
        0x2,
        1,
        true,
    ));
    f32_words.extend_from_slice(&vop3_mods(
        VOP3_MAX3_F32,
        3,
        [256, 257, 258],
        0x0,
        0x0,
        0,
        true,
    ));
    f32_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let f32_mod = lift_compute(&f32_words);
    let f32_ops = &f32_mod.blocks[0].instructions;
    assert!(f32_ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Abs,
            ..
        }
    )));
    assert!(f32_ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Neg,
            ..
        }
    )));
    assert_eq!(
        f32_ops
            .iter()
            .filter(|i| matches!(
                i.op,
                IrOp::Unary {
                    op: UnaryOp::Saturate,
                    ..
                }
            ))
            .count(),
        2
    );
}

#[test]
fn lifts_vop3_mad_f32_with_source_and_output_modifiers() {
    let inst = vop3_mods(VOP3_MAD_F32, 3, [256, 257, 258], 0x1, 0x2, 1, true);
    let words = [inst[0], inst[1], sopp(SOPP_OP_ENDPGM, 0)];
    let module = lift_compute(&words);
    let ops = &module.blocks[0].instructions;
    assert!(!ops.iter().any(|i| matches!(i.op, IrOp::Fma { .. })));
    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::F32)
            && matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    ..
                }
            )
    }));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Abs,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Neg,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::Mul,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Saturate,
            ..
        }
    )));
}

#[test]
fn lifts_sop1_ff1_and_flbit_i32_b64_with_exact_64bit_semantics() {
    let cases = [
        (0u64, u32::MAX, u32::MAX),
        (1u64, 0, 63),
        (1u64 << 31, 31, 32),
        (1u64 << 32, 32, 31),
        (1u64 << 63, 63, 0),
        ((1u64 << 40) | (1u64 << 5), 5, 23),
    ];
    for (input, exp_ff1, exp_flbit) in cases {
        let lo = as_u32(input);
        let hi = as_u32(input >> 32);
        for (op, expected) in [
            (SOP1_OP_FF1_I32_B64, exp_ff1),
            (SOP1_OP_FLBIT_I32_B64, exp_flbit),
        ] {
            let words = [
                sop1(SOP1_OP_MOV_B32, 2, 0xFF),
                lo,
                sop1(SOP1_OP_MOV_B32, 3, 0xFF),
                hi,
                sop1(op, 4, 2),
                sopp(SOPP_OP_ENDPGM, 0),
            ];
            let module = lift_compute(&words);
            assert_eq!(eval_int_ir(&module), expected);
        }
    }
}

#[test]
fn descriptor_tracking_counts_ff1_and_flbit_b64_high_sgpr_as_scalar_read() {
    for op in [SOP1_OP_FF1_I32_B64, SOP1_OP_FLBIT_I32_B64] {
        let load4 = smem(0x02, 4, 8, 0x00);
        let use_buf = smem(0x08, 12, 4, 0x00);
        let words = [
            load4[0],
            load4[1],
            sop1(op, 10, 6),
            use_buf[0],
            use_buf[1],
            sopp(SOPP_OP_ENDPGM, 0),
        ];
        let module = lift_compute(&words);
        let load_count = module.blocks[0]
            .instructions
            .iter()
            .filter(|i| matches!(i.op, IrOp::BufferLoad { .. }))
            .count();
        assert_eq!(load_count, 5);
    }
}

#[test]
fn lifts_vop3p_dot2_i32_i16_and_u32_u16_unclamped_and_clamped() {
    let pack_signed = |lo: i16, hi: i16| -> u32 {
        u32::from(u16::from_ne_bytes(lo.to_ne_bytes()))
            | (u32::from(u16::from_ne_bytes(hi.to_ne_bytes())) << 16)
    };
    let pack_unsigned = |lo: u16, hi: u16| -> u32 { u32::from(lo) | (u32::from(hi) << 16) };

    let cases = [
        (
            VOP3P_DOT2_I32_I16,
            0x0,
            0x3,
            false,
            pack_signed(-3, 4),
            pack_signed(5, -6),
            100u32,
            61u32,
        ),
        (
            VOP3P_DOT2_I32_I16,
            0x1,
            0x0,
            false,
            pack_signed(-3, 4),
            pack_signed(5, -6),
            100u32,
            105u32,
        ),
        (
            VOP3P_DOT2_I32_I16,
            0x0,
            0x3,
            true,
            pack_signed(30_000, 30_000),
            pack_signed(30_000, 30_000),
            i32::MAX.cast_unsigned(),
            i32::MAX.cast_unsigned(),
        ),
        (
            VOP3P_DOT2_I32_I16,
            0x0,
            0x3,
            true,
            pack_signed(-30_000, -30_000),
            pack_signed(30_000, 30_000),
            i32::MIN.cast_unsigned(),
            i32::MIN.cast_unsigned(),
        ),
        (
            VOP3P_DOT2_U32_U16,
            0x0,
            0x3,
            false,
            pack_unsigned(1000, 2000),
            pack_unsigned(3, 4),
            50u32,
            11_050u32,
        ),
        (
            VOP3P_DOT2_U32_U16,
            0x0,
            0x3,
            true,
            pack_unsigned(u16::MAX, u16::MAX),
            pack_unsigned(u16::MAX, u16::MAX),
            0u32,
            u32::MAX,
        ),
    ];
    for (op, opsel, opsel_hi, clamp, s0, s1, s2, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, s0));
        words.extend_from_slice(&vop1_mov_lit(1, s1));
        words.extend_from_slice(&vop1_mov_lit(2, s2));
        words.extend_from_slice(&vop3p(op, 3, [256, 257, 258], opsel, opsel_hi, clamp));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_compute(&words);
        assert_eq!(eval_int_ir(&module), expected);
    }
}
