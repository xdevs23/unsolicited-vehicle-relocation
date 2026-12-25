// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{BuiltIn, Decoration, Op, Word};
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BinaryOp, BindingCount,
    BlockId, BuiltInKind, IrBlock, IrInst, IrModule, IrOp, IrType, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;

const U32: IrType = IrType::Scalar(ScalarType::U32);
const FALLBACK_STRIDE: u32 = 4;

#[derive(Clone, Copy)]
enum Stride {
    Table,
    Constant(u32),
}

fn strided_load_module(stride: Stride, const_offset: u32) -> IrModule {
    let stride_op = match stride {
        Stride::Table => IrOp::BufferStride {
            buffer: ResourceRef::Binding(0),
            fallback_stride: FALLBACK_STRIDE,
        },
        Stride::Constant(bytes) => IrOp::Const {
            bits: u64::from(bytes),
        },
    };
    let binary = |id, op, lhs, rhs| {
        val(
            id,
            U32,
            IrOp::Binary {
                op,
                lhs: ValueId(lhs),
                rhs: ValueId(rhs),
            },
        )
    };
    let instructions: Vec<IrInst> = vec![
        val(0, U32, IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex)),
        val(1, U32, stride_op),
        val(
            2,
            U32,
            IrOp::Const {
                bits: u64::from(const_offset),
            },
        ),
        binary(3, BinaryOp::Mul, 0, 1),
        binary(4, BinaryOp::Add, 2, 3),
        val(
            5,
            U32,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(4),
                coherent: false,
            },
        ),
        val(6, U32, IrOp::Const { bits: 0 }),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(1),
            byte_offset: ValueId(6),
            value: ValueId(5),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ];
    let storage = |binding| {
        ResourceBinding::new(
            0,
            binding,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            storage(0),
            storage(1),
            ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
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

fn emit_module(stride: Stride, const_offset: u32) -> Module {
    match emit_via_registry(
        &strided_load_module(stride, const_offset),
        &target_wave32_max(),
    ) {
        Ok(bin) => {
            validate_spirv(&bin.words);
            decode_spirv_module(&bin.words)
        }
        Err(err) => panic!("strided load shader must emit: {err}"),
    }
}

struct WordIndexEvaluator<'a> {
    defs: HashMap<Word, &'a Instruction>,
    index_var: Word,
    index: u32,
    table_stride: u32,
}

impl<'a> WordIndexEvaluator<'a> {
    fn new(module: &'a Module, index: u32, table_stride: u32) -> Self {
        let defs = module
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
        let index_var = module.annotations.iter().find_map(|inst| {
            match (
                inst.operands.first(),
                inst.operands.get(1),
                inst.operands.get(2),
            ) {
                (
                    Some(&Operand::IdRef(var)),
                    Some(Operand::Decoration(Decoration::BuiltIn)),
                    Some(Operand::BuiltIn(BuiltIn::LocalInvocationIndex)),
                ) => Some(var),
                _ => None,
            }
        });
        let Some(index_var) = index_var else {
            panic!("index input must be declared");
        };
        Self {
            defs,
            index_var,
            index,
            table_stride,
        }
    }

    fn id_operand(inst: &Instruction, position: usize) -> Word {
        match inst.operands.get(position) {
            Some(&Operand::IdRef(id)) => id,
            other => panic!("expected an id operand, found {other:?}"),
        }
    }

    fn eval(&self, id: Word) -> u32 {
        let inst = self.defs[&id];
        let arg = |position| self.eval(Self::id_operand(inst, position));
        match inst.class.opcode {
            Op::Constant => match inst.operands.first() {
                Some(&Operand::LiteralBit32(bits)) => bits,
                other => panic!("unexpected constant {other:?}"),
            },
            Op::Load if Self::id_operand(inst, 0) == self.index_var => self.index,
            Op::Load => self.table_stride,
            Op::IMul => arg(0).wrapping_mul(arg(1)),
            Op::IAdd => arg(0).wrapping_add(arg(1)),
            Op::ShiftRightLogical => arg(0) >> arg(1),
            Op::BitwiseAnd => arg(0) & arg(1),
            Op::IEqual => u32::from(arg(0) == arg(1)),
            Op::INotEqual => u32::from(arg(0) != arg(1)),
            Op::Select if arg(0) != 0 => arg(1),
            Op::Select => arg(2),
            other => panic!("unexpected word index operation {other:?}"),
        }
    }
}

fn loaded_word_index(module: &Module) -> Word {
    let chains = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == Op::AccessChain);
    match chains.rev().nth(1).and_then(|inst| inst.operands.last()) {
        Some(&Operand::IdRef(id)) => id,
        other => panic!("strided load must index its buffer, found {other:?}"),
    }
}

#[test]
fn strided_loads_read_the_same_dword_for_aligned_and_unaligned_strides() {
    let offsets = [
        0,
        4,
        6,
        12,
        4092,
        0u32.wrapping_sub(4),
        0u32.wrapping_sub(1),
        0x8000_0000,
    ];
    let indices = [0, 1, 2, 3, 31, 1000, 0x1000_0000, 0x4000_0000, u32::MAX];
    let strides = [1, 2, 4, 6, 7, 12, 16, 48, 4095];
    for offset in offsets {
        let table_module = emit_module(Stride::Table, offset);
        for (stride, index) in strides
            .into_iter()
            .chain([0])
            .flat_map(|s| indices.map(|i| (s, i)))
        {
            let effective = if stride == 0 { FALLBACK_STRIDE } else { stride };
            let byte_offset = index.wrapping_mul(effective).wrapping_add(offset);
            let evaluator = WordIndexEvaluator::new(&table_module, index, stride);
            assert_eq!(
                evaluator.eval(loaded_word_index(&table_module)),
                byte_offset >> 2,
                "table stride {stride} index {index:#x} offset {offset:#x}"
            );
        }
        for stride in strides {
            let module = emit_module(Stride::Constant(stride), offset);
            for index in indices {
                let byte_offset = index.wrapping_mul(stride).wrapping_add(offset);
                let evaluator = WordIndexEvaluator::new(&module, index, 0);
                assert_eq!(
                    evaluator.eval(loaded_word_index(&module)),
                    byte_offset >> 2,
                    "constant stride {stride} index {index:#x} offset {offset:#x}"
                );
            }
        }
    }
}

#[test]
fn wrapping_u32_byte_offsets_match_exact_shifted_dword_index() {
    let cases = [
        (16u32, 0x1000_0000u32, 0u32, 0u32),
        (16, 0, (-4i32).cast_unsigned(), 0x3FFF_FFFF),
        (16, 0, (-1i32).cast_unsigned(), 0x3FFF_FFFF),
        (16, u32::MAX, 0, u32::MAX.wrapping_mul(16) >> 2),
        (
            16,
            u32::MAX,
            (-1i32).cast_unsigned(),
            u32::MAX
                .wrapping_mul(16)
                .wrapping_add((-1i32).cast_unsigned())
                >> 2,
        ),
    ];
    for (stride, index, offset, expected) in cases {
        for kind in [Stride::Constant(stride), Stride::Table] {
            let module = emit_module(kind, offset);
            let evaluator = WordIndexEvaluator::new(&module, index, stride);
            assert_eq!(
                evaluator.eval(loaded_word_index(&module)),
                expected,
                "stride={stride} index={index:#x} offset={offset:#x}"
            );
        }
    }
}

#[test]
fn aligned_constant_stride_multiplies_by_dwords_without_a_shift() {
    let count_shifts = |stride| {
        emit_module(Stride::Constant(stride), 8)
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .filter(|inst| inst.class.opcode == Op::ShiftRightLogical)
            .count()
    };
    assert_eq!(count_shifts(6), count_shifts(16) + 1);
}
