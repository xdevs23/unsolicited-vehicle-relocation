// SPDX-License-Identifier: MIT

use crate::tests_ir_interp::{InterpInput, InterpValue, interpret_module};
use crate::tests_ir_verify::{bin_val, load_flat, module_with_blocks, store_out, val, void_op};
use crate::{
    BinaryOp, BlockId, ComparePredicate, InterpolationMode, IrBlock, IrModule, IrOp, IrType,
    OptimizationConfig, OptimizationProfile, ScalarType, ShaderStage, SubgroupOp, ValueId,
    optimize_module_with_config, profile_passes, run_pass, verify_module,
};

pub(crate) fn optimize_verifying_each_pass(
    module: &IrModule,
    profile: OptimizationProfile,
) -> IrModule {
    assert_eq!(verify_module(module), Ok(()));
    let mut stepped = module.clone();
    let mut stepped_changed = false;
    let passes = profile_passes(profile);
    match profile {
        OptimizationProfile::Tier1FastCold => {
            for &pass in passes {
                if run_pass(&mut stepped, pass) {
                    stepped_changed = true;
                }
                assert_eq!(verify_module(&stepped), Ok(()));
            }
        }
        OptimizationProfile::Tier2HotThroughput => {
            if run_pass(&mut stepped, passes[0]) {
                stepped_changed = true;
            }
            assert_eq!(verify_module(&stepped), Ok(()));
            let inst_count: usize = stepped.blocks.iter().map(|b| b.instructions.len()).sum();
            let budget = inst_count
                .saturating_add(stepped.blocks.len())
                .saturating_add(1);
            for _ in 0..budget {
                let mut iter_changed = false;
                for &pass in &passes[1..] {
                    if run_pass(&mut stepped, pass) {
                        iter_changed = true;
                    }
                    assert_eq!(verify_module(&stepped), Ok(()));
                }
                if iter_changed {
                    stepped_changed = true;
                } else {
                    break;
                }
            }
        }
    }
    let res = optimize_module_with_config(module, OptimizationConfig::new(profile));
    let Ok((direct, report)) = res else {
        panic!("optimize_module_with_config failed: {res:?}");
    };
    assert!(report.converged);
    assert_eq!(report.changed, stepped_changed);
    assert_eq!(direct, stepped);
    direct
}

pub(crate) fn assert_profiles_equivalent(
    module: &IrModule,
    input: &InterpInput,
) -> (IrModule, IrModule) {
    assert_eq!(verify_module(module), Ok(()));
    let orig_out = interpret_module(module, input);
    assert!(
        orig_out.is_ok(),
        "original interpreter failed: {orig_out:?}"
    );

    let t1_mod = optimize_verifying_each_pass(module, OptimizationProfile::Tier1FastCold);
    assert_eq!(interpret_module(&t1_mod, input), orig_out);

    let t2_mod = optimize_verifying_each_pass(module, OptimizationProfile::Tier2HotThroughput);
    assert_eq!(interpret_module(&t2_mod, input), orig_out);

    (t1_mod, t2_mod)
}

#[test]
fn tier1_normalizes_rpo_prunes_unreachable_and_removes_dead_code() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(9),
                instructions: vec![
                    val(90, u32_t, IrOp::Const { bits: 999 }),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        5,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(2))],
                        },
                    ),
                    void_op(IrOp::StoreOutput {
                        location: 0,
                        value: ValueId(5),
                        predicate: None,
                    }),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 7 }),
                    val(1, u32_t, IrOp::Const { bits: 5 }),
                    val(
                        2,
                        u32_t,
                        IrOp::Binary {
                            op: BinaryOp::Add,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    ),
                    val(
                        3,
                        u32_t,
                        IrOp::Binary {
                            op: BinaryOp::Mul,
                            lhs: ValueId(0),
                            rhs: ValueId(2),
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(2) })],
            },
        ],
    );

    let (t1, t2) = assert_profiles_equivalent(&module, &InterpInput::default());
    let t1_ids: Vec<BlockId> = t1.blocks.iter().map(|b| b.id).collect();
    assert_eq!(t1_ids, vec![BlockId(0), BlockId(1), BlockId(2)]);
    assert!(
        !t1.blocks
            .iter()
            .flat_map(|b| b.instructions.iter())
            .any(|i| i.result == Some(ValueId(3)))
    );
    assert_eq!(t2.blocks.len(), 1);
}

#[test]
fn sccp_folds_conditional_branch_and_constant_phi() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 10 }),
                    val(1, u32_t, IrOp::Const { bits: 20 }),
                    val(
                        2,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(2),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(3, u32_t, IrOp::Const { bits: 42 }),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        4,
                        u32_t,
                        IrOp::LoadInput {
                            location: 0,
                            interpolation: InterpolationMode::Flat,
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![
                    val(
                        5,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(3)), (BlockId(2), ValueId(4))],
                        },
                    ),
                    val(
                        6,
                        u32_t,
                        IrOp::Binary {
                            op: BinaryOp::Add,
                            lhs: ValueId(5),
                            rhs: ValueId(0),
                        },
                    ),
                    void_op(IrOp::StoreOutput {
                        location: 0,
                        value: ValueId(6),
                        predicate: None,
                    }),
                    void_op(IrOp::Return),
                ],
            },
        ],
    );

    let (_, t2) = assert_profiles_equivalent(&module, &InterpInput::default());
    assert_eq!(t2.blocks.len(), 1);
    assert!(
        t2.blocks[0]
            .instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::Const { bits: 52 }))
    );
}

fn build_gvn_subgroup_helper_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let mut module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, u32_t, 0),
                load_flat(1, u32_t, 1),
                bin_val(2, u32_t, BinaryOp::Add, ValueId(0), ValueId(1)),
                bin_val(3, u32_t, BinaryOp::Add, ValueId(1), ValueId(0)),
                val(4, bool_t, IrOp::Const { bits: 1 }),
                val(
                    5,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![ValueId(4)],
                    },
                ),
                val(6, bool_t, IrOp::IsHelperInvocation),
                void_op(IrOp::Demote { predicate: None }),
                val(
                    7,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![ValueId(4)],
                    },
                ),
                val(8, bool_t, IrOp::IsHelperInvocation),
                bin_val(9, u32_t, BinaryOp::Add, ValueId(2), ValueId(3)),
                bin_val(10, u32_t, BinaryOp::BitXor, ValueId(5), ValueId(7)),
                bin_val(11, u32_t, BinaryOp::Add, ValueId(9), ValueId(10)),
                store_out(0, ValueId(11)),
                store_out(1, ValueId(6)),
                store_out(2, ValueId(8)),
                void_op(IrOp::Return),
            ],
        }],
    );
    module.stage = ShaderStage::Fragment;
    module.hw_stage = ShaderStage::Fragment;
    module
}

#[test]
fn gvn_deduplicates_pure_commutative_ops_and_preserves_subgroup_and_helper_boundaries() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = build_gvn_subgroup_helper_module();
    let mut input = InterpInput {
        lane_id: 3,
        ..InterpInput::default()
    };
    input.inputs.extend([
        (
            0,
            InterpValue {
                ty: u32_t,
                lanes: [11, 0, 0, 0],
            },
        ),
        (
            1,
            InterpValue {
                ty: u32_t,
                lanes: [29, 0, 0, 0],
            },
        ),
    ]);
    let (_, t2) = assert_profiles_equivalent(&module, &input);
    let ballot_count = t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Subgroup {
                    op: SubgroupOp::Ballot,
                    ..
                }
            )
        })
        .count();
    let helper_count = t2.blocks[0]
        .instructions
        .iter()
        .filter(|i| matches!(i.op, IrOp::IsHelperInvocation))
        .count();
    assert_eq!(ballot_count, 2);
    assert_eq!(helper_count, 2);
    assert!(
        !t2.blocks[0]
            .instructions
            .iter()
            .any(|i| i.result == Some(ValueId(3)))
    );
}
