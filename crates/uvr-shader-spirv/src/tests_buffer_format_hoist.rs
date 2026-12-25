// SPDX-License-Identifier: MIT

use rspirv::dr::{Function, Instruction, Module};
use spirv::Op;
use uvr_shader_core::{
    BlockId, BufferFormatAccess, ComparePredicate, IndexUniformity, IrBlock, IrInst, IrModule,
    IrOp, IrType, LoweringFeatureFlags, ResourceRef, ScalarType, ValueId,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_buffer_format::{OUTPUT, VIEW, compute_module};
use crate::tests_buffer_format_heap::heap_module;
use crate::tests_compute_audit::validate_spirv;
use crate::tests_resource_heap::{emit_module, target_with};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const ACCESS: BufferFormatAccess = BufferFormatAccess::dwords(2);

fn const_u32(id: u32, bits: u32) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::Const {
            bits: u64::from(bits),
        },
    )
}

fn typed_load(id: u32, buffer: ResourceRef) -> IrInst {
    val(
        id,
        ACCESS.value_type(),
        IrOp::BufferFormatLoad {
            buffer,
            byte_offset: ValueId(0),
            access: ACCESS,
            coherent: false,
        },
    )
}

fn typed_store(buffer: ResourceRef, value: u32) -> IrInst {
    void_op(IrOp::BufferFormatStore {
        buffer,
        byte_offset: ValueId(0),
        access: ACCESS,
        value: ValueId(value),
        predicate: None,
        coherent: false,
    })
}

fn emit_bound(module: &IrModule) -> Module {
    match emit_via_registry(module, &target_wave32_max()) {
        Ok(spirv) => {
            validate_spirv(&spirv.words);
            decode_spirv_module(&spirv.words)
        }
        Err(err) => panic!("typed buffer module must emit: {err}"),
    }
}

fn emit_heap(instructions: Vec<IrInst>) -> Module {
    emit_heap_module(&heap_module(instructions))
}

fn emit_heap_module(module: &IrModule) -> Module {
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    match emit_module(module, &target) {
        Ok(words) => {
            validate_spirv(&words);
            decode_spirv_module(&words)
        }
        Err(err) => panic!("typed heap module must emit: {err}"),
    }
}

fn count_ops<'m>(insts: impl IntoIterator<Item = &'m Instruction>, op: Op) -> usize {
    insts
        .into_iter()
        .filter(|inst| inst.class.opcode == op)
        .count()
}

fn blocks_with(function: &Function, op: Op) -> Vec<usize> {
    function
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| count_ops(&block.instructions, op) > 0)
        .map(|(position, _)| position)
        .collect()
}

fn layout_switch_blocks(module: &Module) -> (&Function, Vec<usize>) {
    let switching: Vec<&Function> = module
        .functions
        .iter()
        .filter(|function| count_ops(function.all_inst_iter(), Op::Switch) > 0)
        .collect();
    let &[body] = switching.as_slice() else {
        panic!("only the shader body may switch on the layout");
    };
    assert!(count_ops(body.all_inst_iter(), Op::FunctionCall) > 0);
    (body, blocks_with(body, Op::Switch))
}

fn repeated_loads(count: u32) -> Module {
    let mut insts = vec![const_u32(0, 0)];
    insts.extend((1..=count).map(|id| typed_load(id, ResourceRef::Binding(VIEW))));
    insts.push(void_op(IrOp::Return));
    emit_bound(&compute_module(insts))
}

#[test]
fn repeated_bound_loads_add_no_control_flow() {
    let single = repeated_loads(1);
    let many = repeated_loads(64);
    for op in [Op::Switch, Op::BranchConditional, Op::Phi, Op::Label] {
        assert_eq!(
            count_ops(many.all_inst_iter(), op),
            count_ops(single.all_inst_iter(), op),
            "{op:?}"
        );
    }
    let (_, switches) = layout_switch_blocks(&many);
    assert_eq!(switches, vec![0]);
}

#[test]
fn bound_descriptors_resolve_once_in_the_entry_block() {
    let mut module = compute_module(vec![
        const_u32(0, 0),
        void_op(IrOp::Branch { target: BlockId(1) }),
    ]);
    module.blocks.push(IrBlock {
        id: BlockId(1),
        instructions: vec![
            typed_load(1, ResourceRef::Binding(VIEW)),
            typed_load(2, ResourceRef::Binding(OUTPUT)),
            typed_store(ResourceRef::Binding(OUTPUT), 1),
            void_op(IrOp::Branch { target: BlockId(2) }),
        ],
    });
    module.blocks.push(IrBlock {
        id: BlockId(2),
        instructions: vec![
            typed_load(3, ResourceRef::Binding(VIEW)),
            typed_store(ResourceRef::Binding(OUTPUT), 3),
            void_op(IrOp::Return),
        ],
    });
    let emitted = emit_bound(&module);
    let (body, switches) = layout_switch_blocks(&emitted);
    let accesses = blocks_with(body, Op::FunctionCall);
    assert_eq!(switches.len(), 2);
    assert_eq!(switches.first(), Some(&0));
    assert!(switches.last() < accesses.first());
}

#[test]
fn heap_accesses_with_one_index_share_a_resolved_descriptor() {
    let buffer = |index| ResourceRef::Heap {
        index: ValueId(index),
        uniformity: IndexUniformity::NonUniform,
    };
    let layout_switches = |accesses: Vec<IrInst>| {
        let mut insts = vec![const_u32(0, 0), const_u32(1, 1), const_u32(2, 2)];
        insts.extend(accesses);
        insts.push(void_op(IrOp::Return));
        layout_switch_blocks(&emit_heap(insts)).1.len()
    };
    let same_index = layout_switches(vec![
        typed_load(10, buffer(1)),
        typed_store(buffer(1), 10),
        typed_load(11, buffer(1)),
        typed_store(buffer(1), 11),
    ]);
    assert_eq!(same_index, 1);
    let two_indices = layout_switches(vec![
        typed_load(10, buffer(1)),
        typed_load(11, buffer(2)),
        typed_load(12, buffer(1)),
    ]);
    assert_eq!(two_indices, 2);
}

#[test]
fn heap_descriptors_resolved_before_a_predicated_store_stay_usable_after_it() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let buffer = ResourceRef::Heap {
        index: ValueId(1),
        uniformity: IndexUniformity::DrawUniform,
    };
    let module = emit_heap(vec![
        const_u32(0, 0),
        const_u32(1, 1),
        val(
            5,
            U32_T,
            IrOp::BufferLoad {
                buffer,
                byte_offset: ValueId(0),
                coherent: false,
            },
        ),
        val(
            2,
            bool_t,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(5),
                rhs: ValueId(0),
            },
        ),
        val(
            3,
            ACCESS.value_type(),
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(1)],
            },
        ),
        void_op(IrOp::BufferFormatStore {
            buffer,
            byte_offset: ValueId(0),
            access: ACCESS,
            value: ValueId(3),
            predicate: Some(ValueId(2)),
            coherent: false,
        }),
        typed_load(4, buffer),
        typed_store(buffer, 4),
        void_op(IrOp::Return),
    ]);
    let (body, switches) = layout_switch_blocks(&module);
    assert_eq!(switches, vec![0]);
    assert!(blocks_with(body, Op::FunctionCall).len() > 1);
}

#[test]
fn heap_load_in_a_loop_header_keeps_the_loop_structured() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let buffer = ResourceRef::Heap {
        index: ValueId(1),
        uniformity: IndexUniformity::DrawUniform,
    };
    let mut module = heap_module(vec![
        const_u32(0, 0),
        const_u32(1, 1),
        val(2, bool_t, IrOp::Const { bits: 0 }),
        void_op(IrOp::Branch { target: BlockId(1) }),
    ]);
    let blocks = [
        vec![
            typed_load(3, buffer),
            void_op(IrOp::LoopMerge {
                merge_block: BlockId(3),
                continue_block: BlockId(2),
            }),
            void_op(IrOp::BranchConditional {
                cond: ValueId(2),
                true_target: BlockId(2),
                false_target: BlockId(3),
                merge_block: None,
            }),
        ],
        vec![void_op(IrOp::Branch { target: BlockId(1) })],
        vec![typed_store(buffer, 3), void_op(IrOp::Return)],
    ];
    module
        .blocks
        .extend((1u32..).zip(blocks).map(|(id, instructions)| IrBlock {
            id: BlockId(id),
            instructions,
        }));
    let emitted = emit_heap_module(&module);
    let (_, switches) = layout_switch_blocks(&emitted);
    assert_eq!(switches.len(), 2);
}
