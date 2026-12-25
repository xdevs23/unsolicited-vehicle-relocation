// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{Op, Word};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceBinding,
    ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;

const F32: IrType = IrType::Scalar(ScalarType::F32);
const U32: IrType = IrType::Scalar(ScalarType::U32);

fn float_const(id: u32, value: f32) -> IrInst {
    val(
        id,
        F32,
        IrOp::Const {
            bits: u64::from(value.to_bits()),
        },
    )
}

fn load_float(id: u32, offset_id: u32) -> IrInst {
    val(
        id,
        F32,
        IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(offset_id),
            coherent: false,
        },
    )
}

fn emit_mul_legacy_module(lhs: IrInst, rhs: Option<IrInst>) -> Module {
    let lhs_id = ValueId(2);
    let rhs_id = rhs.as_ref().map_or(lhs_id, |_| ValueId(3));
    let mut instructions = vec![
        val(0, U32, IrOp::Const { bits: 0 }),
        val(1, U32, IrOp::Const { bits: 4 }),
        lhs,
    ];
    instructions.extend(rhs);
    instructions.extend([
        val(
            4,
            F32,
            IrOp::Binary {
                op: BinaryOp::MulLegacy,
                lhs: lhs_id,
                rhs: rhs_id,
            },
        ),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(0),
            value: ValueId(4),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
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
    };
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(bin) => bin,
        Err(err) => panic!("legacy multiply shader must emit: {err}"),
    };
    validate_spirv(&bin.words);
    decode_spirv_module(&bin.words)
}

fn count_mul_legacy_ops(lhs: IrInst, rhs: Option<IrInst>) -> [usize; 4] {
    let spv = emit_mul_legacy_module(lhs, rhs);
    [Op::FMul, Op::FOrdEqual, Op::LogicalOr, Op::Select].map(|op| {
        spv.functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .filter(|inst| inst.class.opcode == op)
            .count()
    })
}

#[derive(Clone, Copy)]
enum EvalVal {
    U32(u32),
    F32(f32),
    Bool(bool),
}

struct MulLegacyEvaluator<'a> {
    defs: HashMap<Word, &'a Instruction>,
    float_types: HashMap<Word, bool>,
    words: [u32; 2],
}

impl<'a> MulLegacyEvaluator<'a> {
    fn new(module: &'a Module, lhs: f32, rhs: f32) -> Self {
        let defs: HashMap<Word, &'a Instruction> = module
            .types_global_values
            .iter()
            .chain(
                module
                    .functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.instructions),
            )
            .filter_map(|inst| inst.result_id.map(|id| (id, inst)))
            .collect();
        let float_types = module
            .types_global_values
            .iter()
            .filter_map(|inst| {
                inst.result_id
                    .map(|id| (id, inst.class.opcode == Op::TypeFloat))
            })
            .collect();
        Self {
            defs,
            float_types,
            words: [lhs.to_bits(), rhs.to_bits()],
        }
    }

    fn id_operand(inst: &Instruction, position: usize) -> Word {
        match inst.operands.get(position) {
            Some(&Operand::IdRef(id)) => id,
            other => panic!("expected id operand, found {other:?}"),
        }
    }

    fn eval_f32(&self, id: Word) -> f32 {
        match self.eval(id) {
            EvalVal::F32(v) => v,
            EvalVal::U32(bits) => f32::from_bits(bits),
            EvalVal::Bool(_) => panic!("expected f32"),
        }
    }

    fn eval_u32(&self, id: Word) -> u32 {
        match self.eval(id) {
            EvalVal::U32(v) => v,
            EvalVal::F32(v) => v.to_bits(),
            EvalVal::Bool(_) => panic!("expected u32"),
        }
    }

    fn eval_bool(&self, id: Word) -> bool {
        match self.eval(id) {
            EvalVal::Bool(v) => v,
            _ => panic!("expected bool"),
        }
    }

    fn eval(&self, id: Word) -> EvalVal {
        let inst = self.defs[&id];
        match inst.class.opcode {
            Op::Constant => {
                let bits = match inst.operands.first() {
                    Some(&Operand::LiteralBit32(bits)) => bits,
                    other => panic!("unexpected constant {other:?}"),
                };
                if inst
                    .result_type
                    .and_then(|ty| self.float_types.get(&ty))
                    .copied()
                    .unwrap_or(false)
                {
                    EvalVal::F32(f32::from_bits(bits))
                } else {
                    EvalVal::U32(bits)
                }
            }
            Op::ShiftRightLogical => {
                let lhs = self.eval_u32(Self::id_operand(inst, 0));
                let rhs = self.eval_u32(Self::id_operand(inst, 1));
                EvalVal::U32(lhs >> rhs)
            }
            Op::Load => {
                let chain = self.defs[&Self::id_operand(inst, 0)];
                let idx = match chain.operands.last() {
                    Some(&Operand::IdRef(idx_id)) => self.eval_u32(idx_id),
                    other => panic!("expected access chain index, found {other:?}"),
                };
                let slot = usize::try_from(idx).unwrap_or(usize::MAX);
                EvalVal::U32(self.words[slot])
            }
            Op::Bitcast => {
                let bits = self.eval_u32(Self::id_operand(inst, 0));
                if inst
                    .result_type
                    .and_then(|ty| self.float_types.get(&ty))
                    .copied()
                    .unwrap_or(false)
                {
                    EvalVal::F32(f32::from_bits(bits))
                } else {
                    EvalVal::U32(bits)
                }
            }
            Op::FMul => {
                let lhs = self.eval_f32(Self::id_operand(inst, 0));
                let rhs = self.eval_f32(Self::id_operand(inst, 1));
                EvalVal::F32(lhs * rhs)
            }
            Op::FOrdEqual => {
                let lhs = self.eval_f32(Self::id_operand(inst, 0));
                let rhs = self.eval_f32(Self::id_operand(inst, 1));
                EvalVal::Bool(lhs.partial_cmp(&rhs) == Some(std::cmp::Ordering::Equal))
            }
            Op::LogicalOr => {
                let lhs = self.eval_bool(Self::id_operand(inst, 0));
                let rhs = self.eval_bool(Self::id_operand(inst, 1));
                EvalVal::Bool(lhs || rhs)
            }
            Op::Select => {
                if self.eval_bool(Self::id_operand(inst, 0)) {
                    self.eval(Self::id_operand(inst, 1))
                } else {
                    self.eval(Self::id_operand(inst, 2))
                }
            }
            other => panic!("unexpected MulLegacy instruction {other:?}"),
        }
    }
}

fn eval_stored_f32(module: &Module, lhs: f32, rhs: f32) -> f32 {
    let store_val = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .find(|inst| inst.class.opcode == Op::Store)
        .and_then(|inst| inst.operands.get(1));
    let Some(&Operand::IdRef(val_id)) = store_val else {
        panic!("expected store value");
    };
    MulLegacyEvaluator::new(module, lhs, rhs).eval_f32(val_id)
}

#[test]
fn unknown_operands_keep_a_zero_check_on_each_side() {
    assert_eq!(
        count_mul_legacy_ops(load_float(2, 0), Some(load_float(3, 1))),
        [1, 2, 1, 1]
    );
}

#[test]
fn nonzero_finite_constant_leaves_one_zero_check() {
    assert_eq!(
        count_mul_legacy_ops(load_float(2, 0), Some(float_const(3, 0.5))),
        [1, 1, 0, 1]
    );
    assert_eq!(
        count_mul_legacy_ops(float_const(2, -3.0), Some(load_float(3, 1))),
        [1, 1, 0, 1]
    );
}

#[test]
fn two_nonzero_finite_constants_become_a_plain_multiply() {
    assert_eq!(
        count_mul_legacy_ops(float_const(2, 2.0), Some(float_const(3, 0.25))),
        [1, 0, 0, 0]
    );
}

#[test]
fn squaring_checks_the_shared_operand_once() {
    assert_eq!(count_mul_legacy_ops(load_float(2, 0), None), [1, 1, 0, 1]);
}

#[test]
fn zero_subnormal_and_nonfinite_constants_keep_every_zero_check() {
    for constant in [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        assert_eq!(
            count_mul_legacy_ops(load_float(2, 0), Some(float_const(3, constant))),
            [1, 2, 1, 1],
            "{constant}"
        );
    }
}

#[test]
fn mul_legacy_evaluates_zero_nonfinite_negative_zero_finite_and_subnormal_cases() {
    let dynamic_spv = emit_mul_legacy_module(load_float(2, 0), Some(load_float(3, 1)));
    let subnormal = f32::from_bits(1);
    let exact_bit_cases = [
        (0.0, f32::NAN, 0.0f32.to_bits()),
        (f32::NAN, 0.0, 0.0f32.to_bits()),
        (-0.0, f32::NAN, 0.0f32.to_bits()),
        (0.0, f32::INFINITY, 0.0f32.to_bits()),
        (0.0, f32::NEG_INFINITY, 0.0f32.to_bits()),
        (f32::INFINITY, -0.0, 0.0f32.to_bits()),
        (-0.0, 3.5, 0.0f32.to_bits()),
        (2.5, -4.0, (-10.0f32).to_bits()),
        (subnormal, 4.0, f32::from_bits(4).to_bits()),
        (subnormal, f32::INFINITY, f32::INFINITY.to_bits()),
    ];
    for (lhs, rhs, expected_bits) in exact_bit_cases {
        let got = eval_stored_f32(&dynamic_spv, lhs, rhs);
        assert_eq!(
            got.to_bits(),
            expected_bits,
            "dynamic mul_legacy({lhs}, {rhs}) produced {got} ({:#x})",
            got.to_bits()
        );
    }
    assert!(eval_stored_f32(&dynamic_spv, subnormal, f32::NAN).is_nan());

    let const_finite_spv = emit_mul_legacy_module(load_float(2, 0), Some(float_const(3, 0.5)));
    assert_eq!(
        eval_stored_f32(&const_finite_spv, 0.0, 0.5).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        eval_stored_f32(&const_finite_spv, -0.0, 0.5).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        eval_stored_f32(&const_finite_spv, 6.0, 0.5).to_bits(),
        3.0f32.to_bits()
    );

    let const_nan_spv = emit_mul_legacy_module(load_float(2, 0), Some(float_const(3, f32::NAN)));
    assert_eq!(
        eval_stored_f32(&const_nan_spv, 0.0, f32::NAN).to_bits(),
        0.0f32.to_bits()
    );
    assert!(eval_stored_f32(&const_nan_spv, 2.0, f32::NAN).is_nan());

    let const_inf_spv =
        emit_mul_legacy_module(load_float(2, 0), Some(float_const(3, f32::INFINITY)));
    assert_eq!(
        eval_stored_f32(&const_inf_spv, 0.0, f32::INFINITY).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        eval_stored_f32(&const_inf_spv, subnormal, f32::INFINITY).to_bits(),
        f32::INFINITY.to_bits()
    );
}
