// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::tests_ir_interp::{InterpInput, InterpValue};
use crate::tests_ir_opt::{assert_profiles_equivalent, optimize_verifying_each_pass};
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BinaryOp, BlockId, ComparePredicate, ImageDim, IrBlock, IrOp, IrType, OptimizationProfile,
    ResourceRef, ScalarType, ShaderStage, UnaryOp, ValueId,
};

#[test]
fn unsigned_abs_is_not_folded_to_identity_and_matches_sabs() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0xFFFF_FFFF }),
                val(
                    1,
                    u32_t,
                    IrOp::Unary {
                        op: UnaryOp::Abs,
                        value: ValueId(0),
                    },
                ),
                store_out(0, ValueId(1)),
                void_op(IrOp::Return),
            ],
        }],
    );
    let (t1, t2) = assert_profiles_equivalent(&module, &InterpInput::default());
    assert!(t1.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Abs,
            ..
        }
    )));
    assert!(t2.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Abs,
            ..
        }
    )));
}

#[test]
fn float_min_max_are_not_commuted_by_gvn() {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, f32_t, 0),
                load_flat(1, f32_t, 1),
                bin_val(2, f32_t, BinaryOp::Min, ValueId(0), ValueId(1)),
                bin_val(3, f32_t, BinaryOp::Min, ValueId(1), ValueId(0)),
                store_out(0, ValueId(2)),
                store_out(1, ValueId(3)),
                void_op(IrOp::Return),
            ],
        }],
    );
    let input = InterpInput {
        inputs: BTreeMap::from([
            (
                0,
                InterpValue {
                    ty: f32_t,
                    lanes: [u64::from(0.0f32.to_bits()), 0, 0, 0],
                },
            ),
            (
                1,
                InterpValue {
                    ty: f32_t,
                    lanes: [u64::from((-0.0f32).to_bits()), 0, 0, 0],
                },
            ),
        ]),
        ..InterpInput::default()
    };
    let (_, t2) = assert_profiles_equivalent(&module, &input);
    let min_count = t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::Min,
                    ..
                }
            )
        })
        .count();
    assert_eq!(min_count, 2);
}

#[test]
fn image_load_blocks_dead_store_elimination_and_fragment_blocks_store_forwarding() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec2_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let img_module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 11 }),
                val(2, u32_t, IrOp::Const { bits: 22 }),
                val(
                    3,
                    uvec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                    coherent: false,
                }),
                val(
                    4,
                    u32_t,
                    IrOp::ImageLoad {
                        texture: ResourceRef::Binding(1),
                        dim: ImageDim::D2,
                        coords: ValueId(3),
                        sample: None,
                        lod: None,
                        coherent: false,
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(2),
                    predicate: None,
                    coherent: false,
                }),
                store_out(0, ValueId(4)),
                void_op(IrOp::Return),
            ],
        }],
    );
    let img_t2 = optimize_verifying_each_pass(&img_module, OptimizationProfile::Tier2HotThroughput);
    let store_count = img_t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| matches!(i.op, IrOp::BufferStore { .. }))
        .count();
    assert_eq!(store_count, 2);

    let mut frag_module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                load_flat(1, u32_t, 0),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                    coherent: false,
                }),
                val(
                    2,
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                store_out(0, ValueId(2)),
                void_op(IrOp::Return),
            ],
        }],
    );
    frag_module.stage = ShaderStage::Fragment;
    frag_module.hw_stage = ShaderStage::Fragment;
    let frag_t2 =
        optimize_verifying_each_pass(&frag_module, OptimizationProfile::Tier2HotThroughput);
    assert!(
        frag_t2.blocks[0]
            .instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::BufferLoad { .. }))
    );
}

fn build_conditional_preheader_loop_module() -> crate::IrModule {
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
                    val(
                        5,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Ne,
                            lhs: ValueId(4),
                            rhs: ValueId(0),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(5),
                        true_target: BlockId(1),
                        false_target: BlockId(4),
                        merge_block: Some(BlockId(4)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(2) })],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(0)), (BlockId(3), ValueId(14))],
                        },
                    ),
                    val(
                        11,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(0)), (BlockId(3), ValueId(15))],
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
                        merge_block: BlockId(4),
                        continue_block: BlockId(3),
                    }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(12),
                        true_target: BlockId(3),
                        false_target: BlockId(4),
                        merge_block: None,
                    }),
                ],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![
                    bin_val(13, u32_t, BinaryOp::Mul, ValueId(2), ValueId(3)),
                    bin_val(15, u32_t, BinaryOp::Add, ValueId(11), ValueId(13)),
                    bin_val(14, u32_t, BinaryOp::Add, ValueId(10), ValueId(1)),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(4),
                instructions: vec![
                    val(
                        20,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(11))],
                        },
                    ),
                    store_out(0, ValueId(20)),
                    void_op(IrOp::Return),
                ],
            },
        ],
    )
}

#[test]
fn preserves_loop_preheader_under_conditional_entry_for_licm() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = build_conditional_preheader_loop_module();
    let input = InterpInput {
        inputs: BTreeMap::from([
            (
                0,
                InterpValue {
                    ty: u32_t,
                    lanes: [7, 0, 0, 0],
                },
            ),
            (
                1,
                InterpValue {
                    ty: u32_t,
                    lanes: [9, 0, 0, 0],
                },
            ),
            (
                2,
                InterpValue {
                    ty: u32_t,
                    lanes: [4, 0, 0, 0],
                },
            ),
        ]),
        ..InterpInput::default()
    };
    let (_, t2) = assert_profiles_equivalent(&module, &input);
    let preheader = t2.blocks.iter().find(|b| b.id == BlockId(1));
    assert!(
        preheader.is_some_and(|b| { b.instructions.iter().any(|i| i.result == Some(ValueId(13))) })
    );
}

#[test]
fn preserves_structured_merge_when_loop_loses_backedge() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    load_flat(0, bool_t, 0),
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
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(2),
                        false_target: BlockId(3),
                        merge_block: None,
                    }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(3) })],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    );
    let t1 = optimize_verifying_each_pass(&module, OptimizationProfile::Tier1FastCold);
    let hdr = t1.blocks.iter().find(|b| b.id == BlockId(1));
    assert!(hdr.is_some_and(|b| {
        matches!(
            b.instructions.last().map(|i| &i.op),
            Some(IrOp::BranchConditional {
                merge_block: Some(BlockId(3)),
                ..
            })
        )
    }));
}

#[test]
fn stubs_kept_unreachable_merge_blocks_and_runs_iterative_gvn_on_deep_cfg() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let unreach_merge = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    load_flat(0, bool_t, 0),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![
                    val(9, u32_t, IrOp::Const { bits: 7 }),
                    void_op(IrOp::Branch { target: BlockId(4) }),
                ],
            },
            IrBlock {
                id: BlockId(4),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(3), ValueId(9))],
                        },
                    ),
                    store_out(0, ValueId(10)),
                    void_op(IrOp::Return),
                ],
            },
        ],
    );
    let t2_stub =
        optimize_verifying_each_pass(&unreach_merge, OptimizationProfile::Tier2HotThroughput);
    let kept_stub = t2_stub.blocks.iter().find(|b| b.id == BlockId(3));
    assert!(kept_stub.is_some_and(|b| {
        b.instructions.len() == 1 && matches!(b.instructions[0].op, IrOp::Unreachable)
    }));
    assert!(!t2_stub.blocks.iter().any(|b| b.id == BlockId(4)));

    let depth = 400u32;
    let mut blocks = Vec::with_capacity(usize::try_from(depth).map_or(0, |d| d + 1));
    blocks.push(IrBlock {
        id: BlockId(0),
        instructions: vec![
            load_flat(0, u32_t, 0),
            val(1, u32_t, IrOp::Const { bits: 1 }),
            void_op(IrOp::Branch { target: BlockId(1) }),
        ],
    });
    for i in 1..depth {
        blocks.push(IrBlock {
            id: BlockId(i),
            instructions: vec![
                bin_val(i + 1, u32_t, BinaryOp::Add, ValueId(0), ValueId(1)),
                void_op(IrOp::Branch {
                    target: BlockId(i + 1),
                }),
            ],
        });
    }
    blocks.push(IrBlock {
        id: BlockId(depth),
        instructions: vec![store_out(0, ValueId(depth)), void_op(IrOp::Return)],
    });
    let deep_mod = module_with_blocks(BlockId(0), blocks);
    let t2_deep = optimize_verifying_each_pass(&deep_mod, OptimizationProfile::Tier2HotThroughput);
    assert_eq!(t2_deep.blocks.len(), 1);
}
