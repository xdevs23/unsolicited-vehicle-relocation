// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{LoopControl, Op, SelectionControl};
use uvr_gfx_core::{GpuFeatureFlags, PipelineTier, SubgroupControlFlags};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BranchLoweringPolicy, BuiltInKind, ComparePredicate, IrBlock,
    IrModule, IrOp, IrType, LoweringObservation, LoweringProfile, ResourceBinding, ResourceKind,
    ResourceRef, ScalarType, SelectLoweringPolicy, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, val, void_op};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_profile_subgroup::{emit_profile_via_registry, simulated_caps, subgroup_caps};

fn build_selection_blocks(u32_t: IrType, bool_t: IrType) -> Vec<IrBlock> {
    vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 4 }),
                val(2, u32_t, IrOp::Const { bits: 1 }),
                val(
                    3,
                    IrType::Vector {
                        lanes: 3,
                        scalar: ScalarType::U32,
                    },
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
                ),
                val(
                    4,
                    u32_t,
                    IrOp::Extract {
                        vector: ValueId(3),
                        index: 0,
                    },
                ),
                val(
                    5,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(4),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(5),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                    merge_block: Some(BlockId(3)),
                }),
            ],
        },
        IrBlock {
            id: BlockId(1),
            instructions: vec![
                val(
                    6,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(4),
                        rhs: ValueId(2),
                    },
                ),
                void_op(IrOp::Branch { target: BlockId(3) }),
            ],
        },
        IrBlock {
            id: BlockId(2),
            instructions: vec![
                val(
                    7,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(4),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::Branch { target: BlockId(3) }),
            ],
        },
        IrBlock {
            id: BlockId(3),
            instructions: vec![
                val(
                    8,
                    u32_t,
                    IrOp::Phi {
                        incoming: vec![(BlockId(1), ValueId(6)), (BlockId(2), ValueId(7))],
                    },
                ),
                void_op(IrOp::Branch { target: BlockId(4) }),
            ],
        },
    ]
}

fn build_loop_and_exit_blocks(u32_t: IrType, bool_t: IrType) -> Vec<IrBlock> {
    vec![
        IrBlock {
            id: BlockId(4),
            instructions: vec![
                val(
                    9,
                    u32_t,
                    IrOp::Phi {
                        incoming: vec![(BlockId(3), ValueId(0)), (BlockId(4), ValueId(11))],
                    },
                ),
                val(
                    10,
                    u32_t,
                    IrOp::Select {
                        cond: ValueId(5),
                        if_true: ValueId(8),
                        if_false: ValueId(2),
                    },
                ),
                val(
                    11,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(9),
                        rhs: ValueId(10),
                    },
                ),
                val(
                    12,
                    bool_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Lt,
                        lhs: ValueId(11),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::LoopMerge {
                    merge_block: BlockId(5),
                    continue_block: BlockId(4),
                }),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(12),
                    true_target: BlockId(4),
                    false_target: BlockId(5),
                    merge_block: None,
                }),
            ],
        },
        IrBlock {
            id: BlockId(5),
            instructions: vec![
                val(
                    13,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(4),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(13),
                    value: ValueId(11),
                    predicate: Some(ValueId(5)),
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        },
    ]
}

fn build_control_flow_compute() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let mut blocks = build_selection_blocks(u32_t, bool_t);
    blocks.extend(build_loop_and_exit_blocks(u32_t, bool_t));
    IrModule {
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
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

#[test]
fn validates_control_flow_and_select_lowering_policies_including_loops() {
    let module = build_control_flow_compute();
    let caps = simulated_caps(
        subgroup_caps(32, Some(32), Some(32), SubgroupControlFlags::SIZE_CONTROL),
        GpuFeatureFlags::empty(),
    );
    let base = LoweringProfile::from_gpu_capabilities(&caps);

    let tier1 = base.for_tier(PipelineTier::Tier1Monolithic);
    let Ok(t1_bin) = emit_profile_via_registry(&module, &tier1) else {
        panic!("tier1 control-flow compute must emit");
    };
    let t1_spv = decode_spirv_module(&t1_bin.words);
    assert!(t1_spv.functions[0].blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            i.class.opcode == Op::LoopMerge
                && i.operands.get(2) == Some(&Operand::LoopControl(LoopControl::DONT_UNROLL))
        })
    }));
    assert!(
        t1_spv.functions[0]
            .blocks
            .iter()
            .any(|b| { b.instructions.iter().any(|i| i.class.opcode == Op::Select) })
    );
    validate_spirv(&t1_bin.words);

    let predicated = base.for_tier(PipelineTier::Tier2Optimized).adapt(
        &LoweringObservation::BranchPolicyTiming {
            predicated_nanos: 90_000,
            structured_branch_nanos: 170_000,
        },
    );
    let Ok(pred_bin) = emit_profile_via_registry(&module, &predicated) else {
        panic!("predicated-select compute must emit");
    };
    let pred_spv = decode_spirv_module(&pred_bin.words);
    assert!(pred_spv.functions[0].blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            i.class.opcode == Op::SelectionMerge
                && i.operands.get(1) == Some(&Operand::SelectionControl(SelectionControl::FLATTEN))
        })
    }));
    assert!(
        pred_spv.functions[0]
            .blocks
            .iter()
            .any(|b| { b.instructions.iter().any(|i| i.class.opcode == Op::Select) })
    );
    validate_spirv(&pred_bin.words);

    let structured = base.for_tier(PipelineTier::Tier2Optimized).adapt(
        &LoweringObservation::BranchPolicyTiming {
            predicated_nanos: 180_000,
            structured_branch_nanos: 85_000,
        },
    );
    let Ok(branch_bin) = emit_profile_via_registry(&module, &structured) else {
        panic!("structured-branch compute must emit");
    };
    let branch_spv = decode_spirv_module(&branch_bin.words);
    assert!(branch_spv.functions[0].blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            i.class.opcode == Op::SelectionMerge
                && i.operands.get(1)
                    == Some(&Operand::SelectionControl(SelectionControl::DONT_FLATTEN))
        })
    }));
    assert!(
        !branch_spv.functions[0]
            .blocks
            .iter()
            .any(|b| { b.instructions.iter().any(|i| i.class.opcode == Op::Select) })
    );
    validate_spirv(&branch_bin.words);

    let mut contradictory = base;
    contradictory.control_flow.branch_lowering = BranchLoweringPolicy::PreferPredicatedSelect;
    contradictory.control_flow.select_lowering = SelectLoweringPolicy::StructuredBranch;
    let Ok(contra_bin) = emit_profile_via_registry(&module, &contradictory) else {
        panic!("contradictory branch/select policy must sanitize and emit");
    };
    let contra_spv = decode_spirv_module(&contra_bin.words);
    assert!(!contra_spv.functions[0].blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            i.class.opcode == Op::SelectionMerge
                && i.operands.get(1) == Some(&Operand::SelectionControl(SelectionControl::FLATTEN))
        })
    }));
    validate_spirv(&contra_bin.words);
}
