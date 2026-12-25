// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    MemoryScope, ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout, ScalarType,
    ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

mod ir_opt_support;

use ir_opt_support::emit_and_validate_all_profiles;

fn val(id: u32, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type,
        op,
    }
}

fn void_op(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

fn bin_val(id: u32, ty: IrType, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> IrInst {
    val(id, ty, IrOp::Binary { op, lhs, rhs })
}

fn c32(id: u32, bits: u64) -> IrInst {
    val(id, IrType::Scalar(ScalarType::U32), IrOp::Const { bits })
}

fn bstore(off: u32, value: u32) -> IrInst {
    void_op(IrOp::BufferStore {
        buffer: ResourceRef::Binding(0),
        byte_offset: ValueId(off),
        value: ValueId(value),
        predicate: None,
        coherent: false,
    })
}

fn bload(id: u32, off: u32) -> IrInst {
    val(
        id,
        IrType::Scalar(ScalarType::U32),
        IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(off),
            coherent: false,
        },
    )
}

fn build_loop_exit_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let sh_store = || {
        void_op(IrOp::SharedStore {
            byte_offset: ValueId(0),
            value: ValueId(11),
            predicate: None,
        })
    };
    let sh_load = |id| {
        val(
            id,
            u32_t,
            IrOp::SharedLoad {
                byte_offset: ValueId(0),
            },
        )
    };
    IrBlock {
        id: BlockId(3),
        instructions: vec![
            sh_store(),
            sh_store(),
            sh_load(30),
            void_op(IrOp::Barrier {
                execution: Some(MemoryScope::Workgroup),
                memory: MemoryScope::Workgroup,
            }),
            sh_load(31),
            bin_val(32, u32_t, BinaryOp::Add, ValueId(30), ValueId(31)),
            bstore(0, 32),
            void_op(IrOp::Return),
        ],
    }
}

fn build_loop_body_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    IrBlock {
        id: BlockId(2),
        instructions: vec![
            bin_val(20, u32_t, BinaryOp::Mul, ValueId(2), ValueId(4)),
            bin_val(21, u32_t, BinaryOp::Mul, ValueId(4), ValueId(2)),
            bin_val(22, u32_t, BinaryOp::Add, ValueId(20), ValueId(21)),
            val(
                23,
                u32_t,
                IrOp::BitFieldExtract {
                    value: ValueId(22),
                    offset: ValueId(0),
                    count: ValueId(5),
                    signed: false,
                },
            ),
            bin_val(25, u32_t, BinaryOp::Add, ValueId(11), ValueId(23)),
            bin_val(24, u32_t, BinaryOp::Add, ValueId(10), ValueId(1)),
            void_op(IrOp::Branch { target: BlockId(1) }),
        ],
    }
}

fn module_for_stage(stage: ShaderStage, blocks: Vec<IrBlock>) -> IrModule {
    let workgroup_size = if stage == ShaderStage::Compute {
        [32, 1, 1]
    } else {
        [1, 1, 1]
    };
    IrModule {
        stage,
        hw_stage: stage,
        wave_size: WaveSize::Wave32,
        workgroup_size,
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
        blocks,
    }
}

#[test]
fn validates_compute_loop_with_licm_gvn_bitfield_and_shared_memory() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_for_stage(
        ShaderStage::Compute,
        vec![
            IrBlock {
                id: BlockId(9),
                instructions: vec![void_op(IrOp::Return)],
            },
            build_loop_exit_block(),
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(24))],
                        },
                    ),
                    val(
                        11,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(25))],
                        },
                    ),
                    val(
                        12,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(10),
                            rhs: ValueId(3),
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
            build_loop_body_block(),
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    c32(0, 0),
                    c32(1, 1),
                    bload(2, 0),
                    c32(3, 8),
                    c32(4, 3),
                    c32(5, 16),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&module);
    assert!(t1.len() <= orig.len());
    assert!(t2.len() < orig.len());
}

fn build_branch_subgroup_merge_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    IrBlock {
        id: BlockId(3),
        instructions: vec![
            val(
                7,
                u32_t,
                IrOp::Phi {
                    incoming: vec![(BlockId(1), ValueId(5)), (BlockId(2), ValueId(6))],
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
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: ValueId(8),
                },
            ),
            c32(10, 0),
            bstore(10, 9),
            void_op(IrOp::Return),
        ],
    }
}

#[test]
fn validates_compute_branch_folding_and_subgroup_preservation() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_for_stage(
        ShaderStage::Compute,
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(
                        0,
                        u32_t,
                        IrOp::Subgroup {
                            op: SubgroupOp::LaneId,
                            args: Vec::new(),
                        },
                    ),
                    c32(1, 4),
                    c32(2, 8),
                    val(
                        3,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(1),
                            rhs: ValueId(2),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(3),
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
                        4,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    ),
                    val(
                        5,
                        u32_t,
                        IrOp::Subgroup {
                            op: SubgroupOp::Ballot,
                            args: vec![ValueId(4)],
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![c32(6, 0xDEAD), void_op(IrOp::Branch { target: BlockId(3) })],
            },
            build_branch_subgroup_merge_block(),
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&module);
    assert!(t1.len() <= orig.len());
    assert!(t2.len() < orig.len());
}

#[test]
fn validates_unreachable_merge_stub_and_fragment_helper_store_load() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let stub_module = module_for_stage(
        ShaderStage::Fragment,
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    c32(0, 0),
                    c32(1, 7),
                    bstore(0, 1),
                    bload(2, 0),
                    val(3, bool_t, IrOp::IsHelperInvocation),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(3),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    void_op(IrOp::Demote { predicate: None }),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![bstore(0, 2), void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![void_op(IrOp::Unreachable)],
            },
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&stub_module);
    assert!(t1.len() <= orig.len() && t2.len() <= orig.len());
}
