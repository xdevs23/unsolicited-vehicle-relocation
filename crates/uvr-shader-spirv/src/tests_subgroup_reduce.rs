// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, GroupOperation, Op};
use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BuiltInKind, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderStage,
    SubgroupOp, SubgroupReduceOp, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{collect_body_ops, validate_spirv};

fn reduce_body(scalar: ScalarType, op: SubgroupReduceOp) -> Vec<IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let ty = IrType::Scalar(scalar);
    vec![
        val(
            0,
            u32_t,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        ),
        val(1, ty, IrOp::Bitcast { value: ValueId(0) }),
        val(
            2,
            ty,
            IrOp::Subgroup {
                op: SubgroupOp::Reduce(op),
                args: vec![ValueId(1)],
            },
        ),
        val(3, u32_t, IrOp::Bitcast { value: ValueId(2) }),
        val(4, u32_t, IrOp::Const { bits: 0 }),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(4),
            value: ValueId(3),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]
}

fn compute_module(wave_size: WaveSize, threads: u32, instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [threads, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn emit(module: &IrModule) -> Vec<u32> {
    match emit_via_registry(module, &target_wave32_max()) {
        Ok(spirv) => {
            validate_spirv(&spirv.words);
            spirv.words
        }
        Err(err) => panic!("subgroup reduction must emit: {err}"),
    }
}

#[test]
fn reductions_select_the_group_instruction_for_the_value_class() {
    use ScalarType::{F32, I32, U32};
    use SubgroupReduceOp::{Add, BitAnd, BitOr, BitXor, Max, Min, Mul};
    for (scalar, op, expected) in [
        (U32, Min, Op::GroupNonUniformUMin),
        (U32, Max, Op::GroupNonUniformUMax),
        (I32, Min, Op::GroupNonUniformSMin),
        (I32, Max, Op::GroupNonUniformSMax),
        (F32, Min, Op::GroupNonUniformFMin),
        (F32, Max, Op::GroupNonUniformFMax),
        (U32, Add, Op::GroupNonUniformIAdd),
        (F32, Add, Op::GroupNonUniformFAdd),
        (U32, Mul, Op::GroupNonUniformIMul),
        (F32, Mul, Op::GroupNonUniformFMul),
        (U32, BitAnd, Op::GroupNonUniformBitwiseAnd),
        (U32, BitOr, Op::GroupNonUniformBitwiseOr),
        (U32, BitXor, Op::GroupNonUniformBitwiseXor),
    ] {
        let words = emit(&compute_module(
            WaveSize::Wave32,
            32,
            reduce_body(scalar, op),
        ));
        let module = decode_spirv_module(&words);
        assert!(has_capability(
            &module,
            Capability::GroupNonUniformArithmetic
        ));
        let reductions: Vec<_> = module
            .all_inst_iter()
            .filter(|inst| inst.class.opcode == expected)
            .collect();
        assert_eq!(reductions.len(), 1, "{scalar:?} {op:?}");
        assert_eq!(
            reductions[0].operands[1],
            Operand::GroupOperation(GroupOperation::Reduce)
        );
    }
}

#[test]
fn wave64_emulation_reduces_both_halves_and_combines_them() {
    for threads in [64, 40] {
        let body = reduce_body(ScalarType::U32, SubgroupReduceOp::BitOr);
        let words = emit(&compute_module(WaveSize::Wave64, threads, body));
        let ops = collect_body_ops(&words);
        let halves = ops
            .iter()
            .filter(|&&op| op == Op::GroupNonUniformBitwiseOr)
            .count();
        assert_eq!(halves, 2, "{threads} threads");
        assert!(ops.contains(&Op::BitwiseOr));
    }
}

#[test]
fn reductions_lower_via_ballot_and_shuffle_when_device_lacks_subgroup_arithmetic() {
    let mut target = target_wave32_max();
    target
        .subgroup_operations
        .remove(SubgroupOperationFlags::ARITHMETIC);
    for (wave_size, threads, scalar, op) in [
        (WaveSize::Wave32, 32, ScalarType::U32, SubgroupReduceOp::Min),
        (WaveSize::Wave32, 32, ScalarType::F32, SubgroupReduceOp::Add),
        (
            WaveSize::Wave64,
            64,
            ScalarType::U32,
            SubgroupReduceOp::BitOr,
        ),
        (WaveSize::Wave64, 40, ScalarType::I32, SubgroupReduceOp::Max),
    ] {
        let module = compute_module(wave_size, threads, reduce_body(scalar, op));
        let spirv = match emit_via_registry(&module, &target) {
            Ok(spirv) => spirv,
            Err(err) => panic!("fallback reduction must emit ({wave_size:?} {op:?}): {err}"),
        };
        validate_spirv(&spirv.words);
        let decoded = decode_spirv_module(&spirv.words);
        assert!(!has_capability(
            &decoded,
            Capability::GroupNonUniformArithmetic
        ));
        assert!(has_capability(&decoded, Capability::GroupNonUniformBallot));
        assert!(has_capability(&decoded, Capability::GroupNonUniformShuffle));
        let ops = collect_body_ops(&spirv.words);
        assert!(ops.contains(&Op::GroupNonUniformBallot));
        assert!(ops.contains(&Op::GroupNonUniformShuffle));
    }
}

#[test]
fn identities_leave_every_operand_unchanged() {
    for op in [
        SubgroupReduceOp::Add,
        SubgroupReduceOp::Mul,
        SubgroupReduceOp::Min,
        SubgroupReduceOp::Max,
        SubgroupReduceOp::BitAnd,
        SubgroupReduceOp::BitOr,
        SubgroupReduceOp::BitXor,
    ] {
        let Some(identity) = op
            .identity_bits(ScalarType::I32)
            .and_then(|bits| u32::try_from(bits).ok())
            .map(u32::cast_signed)
        else {
            panic!("{op:?} must have a 32-bit identity");
        };
        for value in [i32::MIN, -7, 0, 1, i32::MAX] {
            let combined = match op.binary() {
                BinaryOp::Add => value.wrapping_add(identity),
                BinaryOp::Mul => value.wrapping_mul(identity),
                BinaryOp::Min => value.min(identity),
                BinaryOp::Max => value.max(identity),
                BinaryOp::BitAnd => value & identity,
                BinaryOp::BitOr => value | identity,
                BinaryOp::BitXor => value ^ identity,
                other => panic!("unexpected reduction {other:?}"),
            };
            assert_eq!(combined, value, "{op:?}");
        }
    }
}
