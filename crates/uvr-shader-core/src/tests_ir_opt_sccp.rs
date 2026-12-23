// SPDX-License-Identifier: MIT

use crate::tests_ir_interp::{InterpInput, InterpValue};
use crate::tests_ir_opt::assert_profiles_equivalent;
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrModule, IrOp, IrType, OptimizationPass,
    ScalarType, ValueId, run_pass,
};

const U32: IrType = IrType::Scalar(ScalarType::U32);
const BOOL: IrType = IrType::Scalar(ScalarType::Bool);

fn guarded_select_module(true_bits: u64, false_bits: u64) -> IrModule {
    let constant = |id, bits| val(id, U32, IrOp::Const { bits });
    module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    load_flat(0, U32, 0),
                    load_flat(1, U32, 1),
                    constant(2, 0),
                    constant(3, true_bits),
                    constant(4, false_bits),
                    val(
                        5,
                        BOOL,
                        IrOp::Compare {
                            predicate: ComparePredicate::Ne,
                            lhs: ValueId(0),
                            rhs: ValueId(2),
                        },
                    ),
                    val(
                        6,
                        BOOL,
                        IrOp::Compare {
                            predicate: ComparePredicate::Ne,
                            lhs: ValueId(1),
                            rhs: ValueId(2),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(5),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(2)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        7,
                        U32,
                        IrOp::Select {
                            cond: ValueId(6),
                            if_true: ValueId(3),
                            if_false: ValueId(4),
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        8,
                        U32,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(4)), (BlockId(1), ValueId(7))],
                        },
                    ),
                    bin_val(9, U32, BinaryOp::Add, ValueId(8), ValueId(0)),
                    store_out(0, ValueId(8)),
                    store_out(1, ValueId(9)),
                    void_op(IrOp::Return),
                ],
            },
        ],
    )
}

fn op_of(module: &IrModule, id: u32) -> Option<&IrOp> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|inst| inst.result == Some(ValueId(id)))
        .map(|inst| &inst.op)
}

#[test]
fn select_of_distinct_constants_under_unknown_condition_keeps_downstream_phi_variable() {
    let mut folded = guarded_select_module(7, 9);
    assert!(!run_pass(&mut folded, OptimizationPass::Sccp));
    assert!(matches!(op_of(&folded, 7), Some(IrOp::Select { .. })));
    assert!(matches!(op_of(&folded, 8), Some(IrOp::Phi { .. })));

    let module = guarded_select_module(7, 9);
    for guard in [0, 1] {
        for choice in [0, 1] {
            let mut input = InterpInput::default();
            input
                .inputs
                .extend([(0, guard), (1, choice)].map(|(location, bits)| {
                    (
                        location,
                        InterpValue {
                            ty: U32,
                            lanes: [bits, 0, 0, 0],
                        },
                    )
                }));
            assert_ne!(
                assert_profiles_equivalent(&module, &input).1.blocks.len(),
                0
            );
        }
    }
}

#[test]
fn select_of_equal_constants_under_unknown_condition_folds_through_phi() {
    let mut module = guarded_select_module(9, 9);
    assert!(run_pass(&mut module, OptimizationPass::Sccp));
    assert_eq!(op_of(&module, 7), Some(&IrOp::Const { bits: 9 }));
    assert_eq!(op_of(&module, 8), Some(&IrOp::Const { bits: 9 }));
}

#[test]
fn select_with_constant_vector_mask_folds_constant_arms_and_preserves_variable_arms() {
    let vec2_u32 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let vec2_bool = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::Bool,
    };
    let mut const_arms = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, BOOL, IrOp::Const { bits: 1 }),
                val(1, BOOL, IrOp::Const { bits: 0 }),
                val(
                    2,
                    vec2_bool,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(1)],
                    },
                ),
                val(3, U32, IrOp::Const { bits: 9 }),
                val(4, U32, IrOp::Const { bits: 1 }),
                val(5, U32, IrOp::Const { bits: 2 }),
                val(
                    6,
                    vec2_u32,
                    IrOp::Construct {
                        elements: vec![ValueId(3), ValueId(4)],
                    },
                ),
                val(
                    7,
                    vec2_u32,
                    IrOp::Construct {
                        elements: vec![ValueId(5), ValueId(3)],
                    },
                ),
                val(
                    8,
                    vec2_u32,
                    IrOp::Select {
                        cond: ValueId(2),
                        if_true: ValueId(6),
                        if_false: ValueId(7),
                    },
                ),
                store_out(0, ValueId(8)),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert!(run_pass(&mut const_arms, OptimizationPass::Sccp));
    assert_eq!(op_of(&const_arms, 8), Some(&IrOp::Const { bits: 9 }));

    let mut variable_arm = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, BOOL, IrOp::Const { bits: 1 }),
                val(1, BOOL, IrOp::Const { bits: 0 }),
                val(
                    2,
                    vec2_bool,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(1)],
                    },
                ),
                load_flat(3, vec2_u32, 0),
                val(4, vec2_u32, IrOp::Const { bits: 5 }),
                val(
                    5,
                    vec2_u32,
                    IrOp::Select {
                        cond: ValueId(2),
                        if_true: ValueId(3),
                        if_false: ValueId(4),
                    },
                ),
                store_out(0, ValueId(5)),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert!(!run_pass(&mut variable_arm, OptimizationPass::Sccp));
    assert!(matches!(op_of(&variable_arm, 5), Some(IrOp::Select { .. })));
}

#[test]
fn select_with_mixed_top_and_bottom_arms_in_loop_stays_sound() {
    let build = |use_const_true_cond: bool| {
        let cond_id = if use_const_true_cond {
            ValueId(2)
        } else {
            ValueId(5)
        };
        module_with_blocks(
            BlockId(0),
            vec![
                IrBlock {
                    id: BlockId(0),
                    instructions: vec![
                        load_flat(0, U32, 0),
                        val(1, U32, IrOp::Const { bits: 0 }),
                        val(2, BOOL, IrOp::Const { bits: 1 }),
                        val(3, U32, IrOp::Const { bits: 11 }),
                        void_op(IrOp::Branch { target: BlockId(1) }),
                    ],
                },
                IrBlock {
                    id: BlockId(1),
                    instructions: vec![
                        val(
                            4,
                            U32,
                            IrOp::Phi {
                                incoming: vec![(BlockId(0), ValueId(3)), (BlockId(2), ValueId(7))],
                            },
                        ),
                        val(
                            5,
                            BOOL,
                            IrOp::Compare {
                                predicate: ComparePredicate::Ne,
                                lhs: ValueId(0),
                                rhs: ValueId(1),
                            },
                        ),
                        val(
                            6,
                            U32,
                            IrOp::Select {
                                cond: cond_id,
                                if_true: ValueId(4),
                                if_false: ValueId(0),
                            },
                        ),
                        void_op(IrOp::LoopMerge {
                            merge_block: BlockId(3),
                            continue_block: BlockId(2),
                        }),
                        void_op(IrOp::BranchConditional {
                            cond: ValueId(5),
                            true_target: BlockId(2),
                            false_target: BlockId(3),
                            merge_block: None,
                        }),
                    ],
                },
                IrBlock {
                    id: BlockId(2),
                    instructions: vec![
                        bin_val(7, U32, BinaryOp::Add, ValueId(6), ValueId(1)),
                        void_op(IrOp::Branch { target: BlockId(1) }),
                    ],
                },
                IrBlock {
                    id: BlockId(3),
                    instructions: vec![store_out(0, ValueId(6)), void_op(IrOp::Return)],
                },
            ],
        )
    };

    let mut const_cond = build(true);
    assert!(run_pass(&mut const_cond, OptimizationPass::Sccp));
    assert_eq!(op_of(&const_cond, 6), Some(&IrOp::Const { bits: 11 }));

    let mut unknown_cond = build(false);
    assert!(!run_pass(&mut unknown_cond, OptimizationPass::Sccp));
    assert!(matches!(op_of(&unknown_cond, 6), Some(IrOp::Select { .. })));
}
