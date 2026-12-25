// SPDX-License-Identifier: MIT

use crate::tests_ir_opt::optimize_verifying_each_pass;
use crate::tests_ir_verify::{load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType, OptimizationProfile,
    ResourceRef, ScalarType, ValueEquiv, ValueId,
};

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const U64_T: IrType = IrType::Scalar(ScalarType::U64);
const BUFFER: ResourceRef = ResourceRef::Binding(0);

const OFFSET: ValueId = ValueId(0);
const FIRST_VALUE: ValueId = ValueId(1);
const SECOND_VALUE: ValueId = ValueId(2);
const ADDRESS: ValueId = ValueId(3);

fn load(id: u32, coherent: bool) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::BufferLoad {
            buffer: BUFFER,
            byte_offset: OFFSET,
            coherent,
        },
    )
}

fn store(value: ValueId, coherent: bool) -> IrInst {
    void_op(IrOp::BufferStore {
        buffer: BUFFER,
        byte_offset: OFFSET,
        value,
        predicate: None,
        coherent,
    })
}

fn global_load(id: u32, coherent: bool) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::GlobalLoad {
            addr: ADDRESS,
            coherent,
        },
    )
}

fn global_store(value: ValueId, coherent: bool) -> IrInst {
    void_op(IrOp::GlobalStore {
        addr: ADDRESS,
        value,
        predicate: None,
        coherent,
    })
}

fn optimized_memory_ops(body: Vec<IrInst>) -> Vec<IrOp> {
    let mut instructions = vec![
        val(0, U32_T, IrOp::Const { bits: 16 }),
        load_flat(1, U32_T, 1),
        load_flat(2, U32_T, 2),
        val(3, U64_T, IrOp::Const { bits: 0x1000 }),
    ];
    instructions.extend(body);
    instructions.push(void_op(IrOp::Return));
    let module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    );
    memory_ops(&optimize_verifying_each_pass(
        &module,
        OptimizationProfile::Tier2HotThroughput,
    ))
}

fn memory_ops(module: &IrModule) -> Vec<IrOp> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| {
            matches!(
                inst.op,
                IrOp::BufferLoad { .. }
                    | IrOp::BufferStore { .. }
                    | IrOp::GlobalLoad { .. }
                    | IrOp::GlobalStore { .. }
            )
        })
        .map(|inst| inst.op.clone())
        .collect()
}

#[test]
fn repeated_coherent_loads_are_all_kept() {
    let outputs = || [store_out(0, ValueId(4)), store_out(1, ValueId(5))];
    let buffer = |coherent| {
        let mut body = vec![load(4, coherent), load(5, coherent)];
        body.extend(outputs());
        optimized_memory_ops(body).len()
    };
    let global = |coherent| {
        let mut body = vec![global_load(4, coherent), global_load(5, coherent)];
        body.extend(outputs());
        optimized_memory_ops(body).len()
    };
    assert_eq!([buffer(false), global(false)], [1, 1]);
    assert_eq!([buffer(true), global(true)], [2, 2]);
}

#[test]
fn a_coherent_load_ends_the_reuse_of_earlier_loads() {
    let ops = optimized_memory_ops(vec![
        load(4, false),
        global_load(5, true),
        load(6, false),
        store_out(0, ValueId(4)),
        store_out(1, ValueId(5)),
        store_out(2, ValueId(6)),
    ]);
    assert_eq!(ops.len(), 3);
}

#[test]
fn overwritten_coherent_stores_are_kept_and_never_forwarded() {
    let buffer = |coherent| {
        optimized_memory_ops(vec![
            store(FIRST_VALUE, coherent),
            store(SECOND_VALUE, coherent),
            load(4, false),
            store_out(0, ValueId(4)),
        ])
        .len()
    };
    let global = |coherent| {
        optimized_memory_ops(vec![
            global_store(FIRST_VALUE, coherent),
            global_store(SECOND_VALUE, coherent),
            global_load(4, false),
            store_out(0, ValueId(4)),
        ])
        .len()
    };
    assert_eq!([buffer(false), global(false)], [1, 1]);
    assert_eq!([buffer(true), global(true)], [3, 3]);
}

#[test]
fn stores_before_a_disjoint_coherent_store_are_not_eliminated() {
    let kept = |coherent| {
        optimized_memory_ops(vec![
            store(FIRST_VALUE, false),
            val(4, U32_T, IrOp::Const { bits: 32 }),
            void_op(IrOp::BufferStore {
                buffer: BUFFER,
                byte_offset: ValueId(4),
                value: FIRST_VALUE,
                predicate: None,
                coherent,
            }),
            store(SECOND_VALUE, false),
        ])
        .len()
    };
    assert_eq!(kept(false), 2);
    assert_eq!(kept(true), 3);
}

#[test]
fn a_coherent_polling_load_stays_inside_its_loop() {
    let module = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, U32_T, IrOp::Const { bits: 16 }),
                    val(1, U32_T, IrOp::Const { bits: 0 }),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(3),
                        continue_block: BlockId(2),
                    }),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    load(4, true),
                    val(
                        5,
                        IrType::Scalar(ScalarType::Bool),
                        IrOp::Compare {
                            predicate: ComparePredicate::Eq,
                            lhs: ValueId(4),
                            rhs: ValueId(1),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(5),
                        true_target: BlockId(1),
                        false_target: BlockId(3),
                        merge_block: None,
                    }),
                ],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    );
    let optimized = optimize_verifying_each_pass(&module, OptimizationProfile::Tier2HotThroughput);
    let Some(entry) = optimized
        .blocks
        .iter()
        .find(|block| block.id == optimized.entry_block)
    else {
        panic!("optimized module must keep its entry block");
    };
    assert!(
        !entry
            .instructions
            .iter()
            .any(|inst| matches!(inst.op, IrOp::BufferLoad { .. }))
    );
    assert!(matches!(
        memory_ops(&optimized)[..],
        [IrOp::BufferLoad { coherent: true, .. }]
    ));
}

#[test]
fn coherent_loads_of_one_address_are_not_equivalent_values() {
    let equivalent = |coherent| {
        let equiv = ValueEquiv::of_blocks(&[IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, IrOp::Const { bits: 16 }),
                load(4, coherent),
                load(5, coherent),
            ],
        }]);
        equiv.expr_of(ValueId(4)) == equiv.expr_of(ValueId(5))
    };
    assert!(equivalent(false));
    assert!(!equivalent(true));
}
