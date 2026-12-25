// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{GlslStd450Op as GLOp, Op};
use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ResourceKind, ResourceRef, ScalarType, ShaderStage, UnaryOp, ValueId,
    WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

fn compute_module(instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn collect_ext_ops(words: &[u32]) -> Vec<u32> {
    let spv = decode_spirv_module(words);
    spv.functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::ExtInst)
        .filter_map(|i| match i.operands.get(1) {
            Some(&Operand::LiteralExtInstInteger(op)) => Some(op),
            _ => None,
        })
        .collect()
}

fn un(id: u32, ty: IrType, op: UnaryOp, value: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::Unary {
            op,
            value: ValueId(value),
        },
    )
}

fn bin(id: u32, ty: IrType, op: BinaryOp, lhs: u32, rhs: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::Binary {
            op,
            lhs: ValueId(lhs),
            rhs: ValueId(rhs),
        },
    )
}

fn bitcast(id: u32, ty: IrType, value: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::Bitcast {
            value: ValueId(value),
        },
    )
}

fn cvt(id: u32, ty: IrType, value: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::Convert {
            value: ValueId(value),
        },
    )
}

fn bfe(id: u32, ty: IrType, value: u32, offset: u32, count: u32, signed: bool) -> IrInst {
    val(
        id,
        ty,
        IrOp::BitFieldExtract {
            value: ValueId(value),
            offset: ValueId(offset),
            count: ValueId(count),
            signed,
        },
    )
}

fn shared_atomic(id: u32, op: AtomicOp, byte_offset: u32, value: u32) -> IrInst {
    val(
        id,
        IrType::Scalar(ScalarType::U32),
        IrOp::SharedAtomic {
            op,
            byte_offset: ValueId(byte_offset),
            value: ValueId(value),
            predicate: None,
        },
    )
}

fn store_and_return(value: u32) -> [IrInst; 2] {
    [
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(0),
            value: ValueId(value),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]
}

fn scalar_bit_and_bfe64_instructions() -> Vec<IrInst> {
    let (u32_t, i32_t) = (
        IrType::Scalar(ScalarType::U32),
        IrType::Scalar(ScalarType::I32),
    );
    let (u64_t, i64_t) = (
        IrType::Scalar(ScalarType::U64),
        IrType::Scalar(ScalarType::I64),
    );
    let mut insts = vec![
        val(0, u32_t, IrOp::Const { bits: 0x00FF_00FF }),
        un(1, u32_t, UnaryOp::FindLsb, 0),
        bitcast(2, i32_t, 0),
        un(3, i32_t, UnaryOp::FindMsb, 2),
        un(4, u32_t, UnaryOp::Clz, 0),
        val(
            5,
            u64_t,
            IrOp::Const {
                bits: 0x0123_4567_89AB_CDEF,
            },
        ),
        val(6, u64_t, IrOp::Const { bits: 8 }),
        bin(7, u64_t, BinaryOp::Shl, 5, 6),
        bin(8, u64_t, BinaryOp::ShrLogical, 7, 6),
        bitcast(9, i64_t, 5),
        val(10, i64_t, IrOp::Const { bits: 12 }),
        bin(11, i64_t, BinaryOp::ShrArith, 9, 10),
        bitcast(12, u64_t, 11),
        bin(13, u64_t, BinaryOp::BitOr, 8, 12),
        cvt(14, u32_t, 13),
        bitcast(15, u32_t, 3),
        bin(16, u32_t, BinaryOp::BitXor, 1, 4),
        bin(17, u32_t, BinaryOp::BitXor, 14, 15),
        bin(18, u32_t, BinaryOp::BitXor, 16, 17),
    ];
    insts.extend(store_and_return(18));
    insts
}

fn dot4_pknorm_and_ds_atomic_instructions() -> Vec<IrInst> {
    let (u32_t, i32_t) = (
        IrType::Scalar(ScalarType::U32),
        IrType::Scalar(ScalarType::I32),
    );
    let (f32_t, bool_t) = (
        IrType::Scalar(ScalarType::F32),
        IrType::Scalar(ScalarType::Bool),
    );
    let mut insts = vec![
        val(0, u32_t, IrOp::Const { bits: 0 }),
        val(1, i32_t, IrOp::Const { bits: 0x01FE_03FC }),
        val(2, u32_t, IrOp::Const { bits: 8 }),
        bfe(3, i32_t, 1, 2, 2, true),
        bfe(4, u32_t, 0, 2, 2, false),
        bitcast(5, u32_t, 3),
        val(
            6,
            f32_t,
            IrOp::Const {
                bits: u64::from(0.25_f32.to_bits()),
            },
        ),
        val(
            7,
            bool_t,
            IrOp::Compare {
                predicate: ComparePredicate::OrderedEq,
                lhs: ValueId(6),
                rhs: ValueId(6),
            },
        ),
        val(
            8,
            f32_t,
            IrOp::Select {
                cond: ValueId(7),
                if_true: ValueId(6),
                if_false: ValueId(6),
            },
        ),
        un(9, f32_t, UnaryOp::RoundEven, 8),
        cvt(10, i32_t, 9),
        bitcast(11, u32_t, 10),
        shared_atomic(12, AtomicOp::FMin, 0, 11),
        shared_atomic(13, AtomicOp::FMax, 0, 5),
        bin(14, u32_t, BinaryOp::BitXor, 12, 13),
        bin(15, u32_t, BinaryOp::BitXor, 14, 4),
    ];
    insts.extend(store_and_return(15));
    insts
}

#[test]
fn emits_valid_spirv_for_scalar_bit_and_bfe64_ops() {
    let module = compute_module(scalar_bit_and_bfe64_instructions());
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("scalar bit and bfe64 ops must emit");
    };
    validate_spirv(&bin.words);
    let ext_ops = collect_ext_ops(&bin.words);
    assert!(ext_ops.contains(&(GLOp::FindILsb as u32)));
    assert!(ext_ops.contains(&(GLOp::FindSMsb as u32)));
    assert!(ext_ops.contains(&(GLOp::FindUMsb as u32)));
}

#[test]
fn emits_valid_spirv_for_dot2_f32_f16_native_and_emulated() {
    let (u32_t, f16_t, f32_t) = (
        IrType::Scalar(ScalarType::U32),
        IrType::Scalar(ScalarType::F16),
        IrType::Scalar(ScalarType::F32),
    );
    let vec2_f16 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F16,
    };
    let mut insts = vec![
        val(0, u32_t, IrOp::Const { bits: 0 }),
        val(1, u32_t, IrOp::Const { bits: 0x3C00_4000 }),
        bitcast(2, vec2_f16, 1),
        val(
            3,
            f16_t,
            IrOp::Extract {
                vector: ValueId(2),
                index: 0,
            },
        ),
        val(
            4,
            f16_t,
            IrOp::Extract {
                vector: ValueId(2),
                index: 1,
            },
        ),
        cvt(5, f32_t, 3),
        cvt(6, f32_t, 4),
        val(
            7,
            f32_t,
            IrOp::Const {
                bits: u64::from(0.5_f32.to_bits()),
            },
        ),
        val(
            8,
            f32_t,
            IrOp::Fma {
                a: ValueId(5),
                b: ValueId(6),
                c: ValueId(7),
            },
        ),
        un(9, f32_t, UnaryOp::Saturate, 8),
        bitcast(10, u32_t, 9),
    ];
    insts.extend(store_and_return(10));
    let module = compute_module(insts);

    let Ok(native_bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("dot2_f32_f16 must emit with native f16");
    };
    validate_spirv(&native_bin.words);
    assert!(collect_ext_ops(&native_bin.words).contains(&(GLOp::Fma as u32)));

    let mut emu_target = target_wave32_max();
    emu_target.features = LoweringFeatureFlags::all() & !LoweringFeatureFlags::FLOAT16;
    let Ok(emu_bin) = emit_via_registry(&module, &emu_target) else {
        panic!("dot2_f32_f16 must emit without native f16");
    };
    validate_spirv(&emu_bin.words);
    assert!(collect_ext_ops(&emu_bin.words).contains(&(GLOp::UnpackHalf2x16 as u32)));
}

#[test]
fn emits_valid_spirv_for_dot4_int8_pknorm_and_ds_float_atomics() {
    let module = compute_module(dot4_pknorm_and_ds_atomic_instructions());
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("dot4 int8, pknorm, and ds float atomics must emit");
    };
    validate_spirv(&bin.words);
    let body_ops = collect_body_ops(&bin.words);
    assert!(body_ops.contains(&Op::BitFieldSExtract));
    assert!(body_ops.contains(&Op::BitFieldUExtract));
    assert!(body_ops.contains(&Op::AtomicCompareExchange));
    assert!(body_ops.contains(&Op::FOrdLessThan));
    assert!(body_ops.contains(&Op::FOrdGreaterThan));
    assert!(collect_ext_ops(&bin.words).contains(&(GLOp::RoundEven as u32)));
}
