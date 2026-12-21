// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::tests_ir_interp::{InterpInput, InterpValue, interpret_module};
use crate::tests_ir_opt::assert_profiles_equivalent;
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    AtomicOp, BinaryOp, BlockId, ComparePredicate, IrBlock, IrModule, IrOp, IrType, MemoryScope,
    OptimizationConfig, OptimizationProfile, ScalarType, UnaryOp, ValueId,
    optimize_module_with_config,
};

fn build_licm_loop_body() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    IrBlock {
        id: BlockId(2),
        instructions: vec![
            bin_val(20, u32_t, BinaryOp::Mul, ValueId(2), ValueId(3)),
            bin_val(21, u32_t, BinaryOp::Div, ValueId(2), ValueId(3)),
            val(
                22,
                u32_t,
                IrOp::SharedLoad {
                    byte_offset: ValueId(0),
                },
            ),
            bin_val(23, u32_t, BinaryOp::Add, ValueId(20), ValueId(21)),
            bin_val(24, u32_t, BinaryOp::Add, ValueId(23), ValueId(22)),
            bin_val(15, u32_t, BinaryOp::Add, ValueId(11), ValueId(24)),
            bin_val(14, u32_t, BinaryOp::Add, ValueId(10), ValueId(1)),
            void_op(IrOp::Branch { target: BlockId(1) }),
        ],
    }
}

fn build_licm_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 0 }),
                    val(1, u32_t, IrOp::Const { bits: 1 }),
                    load_flat(2, u32_t, 0),
                    load_flat(3, u32_t, 1),
                    load_flat(4, u32_t, 2),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(14))],
                        },
                    ),
                    val(
                        11,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(15))],
                        },
                    ),
                    val(
                        12,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(10),
                            rhs: ValueId(4),
                        },
                    ),
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(3),
                        continue_block: BlockId(2),
                    }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(12),
                        true_target: BlockId(2),
                        false_target: BlockId(3),
                        merge_block: None,
                    }),
                ],
            },
            build_licm_loop_body(),
            IrBlock {
                id: BlockId(3),
                instructions: vec![store_out(0, ValueId(11)), void_op(IrOp::Return)],
            },
        ],
    )
}

#[test]
fn licm_hoists_pure_invariants_and_blocks_integer_div_and_memory_loads() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = build_licm_module();
    let mut input_zero_iters = InterpInput::default();
    input_zero_iters.inputs.extend([
        (
            0,
            InterpValue {
                ty: u32_t,
                lanes: [20, 0, 0, 0],
            },
        ),
        (
            1,
            InterpValue {
                ty: u32_t,
                lanes: [0, 0, 0, 0],
            },
        ),
        (
            2,
            InterpValue {
                ty: u32_t,
                lanes: [0, 0, 0, 0],
            },
        ),
    ]);
    let (_, t2) = assert_profiles_equivalent(&module, &input_zero_iters);

    let mut input_three_iters = InterpInput::default();
    input_three_iters.inputs.extend([
        (
            0,
            InterpValue {
                ty: u32_t,
                lanes: [20, 0, 0, 0],
            },
        ),
        (
            1,
            InterpValue {
                ty: u32_t,
                lanes: [4, 0, 0, 0],
            },
        ),
        (
            2,
            InterpValue {
                ty: u32_t,
                lanes: [3, 0, 0, 0],
            },
        ),
    ]);
    assert_eq!(
        interpret_module(&t2, &input_three_iters),
        interpret_module(&module, &input_three_iters)
    );

    let preheader = &t2.blocks[0];
    assert!(
        preheader
            .instructions
            .iter()
            .any(|i| i.result == Some(ValueId(20)))
    );
    assert!(!preheader.instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::Div,
            ..
        } | IrOp::SharedLoad { .. }
    )));
}

fn build_memory_barrier_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                load_flat(1, u32_t, 0),
                load_flat(2, u32_t, 1),
                void_op(IrOp::SharedStore {
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::SharedStore {
                    byte_offset: ValueId(0),
                    value: ValueId(2),
                    predicate: None,
                }),
                val(
                    3,
                    u32_t,
                    IrOp::SharedLoad {
                        byte_offset: ValueId(0),
                    },
                ),
                void_op(IrOp::Barrier {
                    execution: Some(MemoryScope::Workgroup),
                    memory: MemoryScope::Workgroup,
                }),
                val(
                    4,
                    u32_t,
                    IrOp::SharedLoad {
                        byte_offset: ValueId(0),
                    },
                ),
                val(
                    5,
                    u32_t,
                    IrOp::SharedAtomic {
                        op: AtomicOp::Add,
                        byte_offset: ValueId(0),
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                val(
                    6,
                    u32_t,
                    IrOp::SharedLoad {
                        byte_offset: ValueId(0),
                    },
                ),
                bin_val(7, u32_t, BinaryOp::Add, ValueId(3), ValueId(4)),
                bin_val(8, u32_t, BinaryOp::Add, ValueId(7), ValueId(6)),
                store_out(0, ValueId(8)),
                void_op(IrOp::Return),
            ],
        }],
    )
}

#[test]
fn memory_opt_forwards_loads_eliminates_dead_stores_and_respects_barriers() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = build_memory_barrier_module();
    let mut input = InterpInput {
        inputs: BTreeMap::from([
            (
                0,
                InterpValue {
                    ty: u32_t,
                    lanes: [5, 0, 0, 0],
                },
            ),
            (
                1,
                InterpValue {
                    ty: u32_t,
                    lanes: [9, 0, 0, 0],
                },
            ),
        ]),
        ..InterpInput::default()
    };
    let (_, t2) = assert_profiles_equivalent(&module, &input);
    let store_count = t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| matches!(i.op, IrOp::SharedStore { .. }))
        .count();
    let load_count = t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| matches!(i.op, IrOp::SharedLoad { .. }))
        .count();
    assert_eq!(store_count, 1);
    assert_eq!(load_count, 2);

    input.inputs.extend([(
        0,
        InterpValue {
            ty: u32_t,
            lanes: [100, 0, 0, 0],
        },
    )]);
    assert_eq!(
        interpret_module(&t2, &input),
        interpret_module(&module, &input)
    );
}

fn build_algebraic_bitfield_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, u32_t, 0),
                load_flat(1, f32_t, 1),
                val(2, u32_t, IrOp::Const { bits: 0 }),
                val(3, u32_t, IrOp::Const { bits: 8 }),
                val(4, u32_t, IrOp::Const { bits: 4 }),
                val(5, u32_t, IrOp::Const { bits: 0xFF }),
                bin_val(6, u32_t, BinaryOp::Add, ValueId(0), ValueId(2)),
                val(
                    7,
                    u32_t,
                    IrOp::Unary {
                        op: UnaryOp::Not,
                        value: ValueId(6),
                    },
                ),
                val(
                    8,
                    u32_t,
                    IrOp::Unary {
                        op: UnaryOp::Not,
                        value: ValueId(7),
                    },
                ),
                val(
                    9,
                    u32_t,
                    IrOp::BitFieldInsert {
                        base: ValueId(2),
                        insert: ValueId(8),
                        offset: ValueId(4),
                        count: ValueId(3),
                    },
                ),
                val(
                    10,
                    u32_t,
                    IrOp::BitFieldExtract {
                        value: ValueId(9),
                        offset: ValueId(4),
                        count: ValueId(3),
                        signed: false,
                    },
                ),
                val(11, f32_t, IrOp::Const { bits: 0 }),
                bin_val(12, f32_t, BinaryOp::Mul, ValueId(1), ValueId(11)),
                bin_val(13, u32_t, BinaryOp::BitAnd, ValueId(10), ValueId(5)),
                store_out(0, ValueId(13)),
                store_out(1, ValueId(12)),
                void_op(IrOp::Return),
            ],
        }],
    )
}

#[test]
fn algebraic_and_bitfield_passes_fold_identities_and_preserve_float_nan_semantics() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let module = build_algebraic_bitfield_module();
    let mut input = InterpInput::default();
    input.inputs.extend([
        (
            0,
            InterpValue {
                ty: u32_t,
                lanes: [0x1234_ABCD, 0, 0, 0],
            },
        ),
        (
            1,
            InterpValue {
                ty: f32_t,
                lanes: [u64::from(f32::to_bits(-0.0)), 0, 0, 0],
            },
        ),
    ]);
    let (t1, t2) = assert_profiles_equivalent(&module, &input);
    assert!(t1.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BitFieldInsert { .. } | IrOp::BitFieldExtract { .. }
    )));
    assert!(t2.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::Mul,
            ..
        }
    )));
    assert!(!t2.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BitFieldInsert { .. } | IrOp::BitFieldExtract { .. }
    )));
    let Ok((_, report)) = optimize_module_with_config(
        &module,
        OptimizationConfig::new(OptimizationProfile::Tier2HotThroughput),
    ) else {
        panic!("tier2 optimization must succeed");
    };
    assert!(report.changed);
    assert!(report.converged);
    assert!(report.iterations >= 2);
}
