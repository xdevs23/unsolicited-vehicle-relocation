// SPDX-License-Identifier: MIT

use crate::{
    BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType, IrVerifyError,
    RootArgumentLayout, ScalarType, ShaderStage, UnaryOp, ValueId, WaveSize, verify_module,
};

pub(crate) fn val(id: u32, ty: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type: ty,
        op,
    }
}

pub(crate) fn void_op(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

pub(crate) fn bin_val(id: u32, ty: IrType, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> IrInst {
    val(id, ty, IrOp::Binary { op, lhs, rhs })
}

pub(crate) fn load_flat(id: u32, ty: IrType, location: u32) -> IrInst {
    val(
        id,
        ty,
        IrOp::LoadInput {
            location,
            interpolation: crate::InterpolationMode::Flat,
        },
    )
}

pub(crate) fn store_out(location: u32, value: ValueId) -> IrInst {
    void_op(IrOp::StoreOutput {
        location,
        value,
        predicate: None,
    })
}

pub(crate) fn module_with_blocks(entry_block: BlockId, blocks: Vec<IrBlock>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block,
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: crate::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

#[test]
fn rejects_empty_missing_entry_and_duplicate_ids() {
    assert_eq!(
        verify_module(&module_with_blocks(BlockId(0), Vec::new())),
        Err(IrVerifyError::EmptyModule)
    );
    let m_missing = module_with_blocks(
        BlockId(1),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![void_op(IrOp::Return)],
        }],
    );
    assert_eq!(
        verify_module(&m_missing),
        Err(IrVerifyError::MissingEntryBlock { entry: BlockId(1) })
    );
    let m_dup_blk = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_dup_blk),
        Err(IrVerifyError::DuplicateBlockId { block: BlockId(0) })
    );
    let u32_t = IrType::Scalar(ScalarType::U32);
    let m_dup_val = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 1 }),
                val(0, u32_t, IrOp::Const { bits: 2 }),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_dup_val),
        Err(IrVerifyError::DuplicateValueId {
            block: BlockId(0),
            value: ValueId(0),
        })
    );
}

#[test]
fn rejects_terminator_and_target_violations() {
    let m_no_term = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![val(
                0,
                IrType::Scalar(ScalarType::U32),
                IrOp::Const { bits: 1 },
            )],
        }],
    );
    assert_eq!(
        verify_module(&m_no_term),
        Err(IrVerifyError::MissingTerminator { block: BlockId(0) })
    );
    let m_early_term = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![void_op(IrOp::Return), void_op(IrOp::Return)],
        }],
    );
    assert_eq!(
        verify_module(&m_early_term),
        Err(IrVerifyError::TerminatorNotLast {
            block: BlockId(0),
            inst_index: 0,
        })
    );
    let m_bad_target = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![void_op(IrOp::Branch { target: BlockId(9) })],
        }],
    );
    assert_eq!(
        verify_module(&m_bad_target),
        Err(IrVerifyError::InvalidBranchTarget {
            block: BlockId(0),
            target: BlockId(9),
        })
    );
    let m_bad_merge = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, IrType::Scalar(ScalarType::Bool), IrOp::Const { bits: 1 }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(42)),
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
        ],
    );
    assert_eq!(
        verify_module(&m_bad_merge),
        Err(IrVerifyError::InvalidMergeTarget {
            block: BlockId(0),
            target: BlockId(42),
        })
    );
}

#[test]
fn rejects_entry_phi_and_use_before_def() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let m_entry_phi = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    u32_t,
                    IrOp::Phi {
                        incoming: Vec::new(),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_entry_phi),
        Err(IrVerifyError::EntryBlockHasPhi { block: BlockId(0) })
    );

    let m_use_before_def = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    1,
                    u32_t,
                    IrOp::Unary {
                        op: UnaryOp::Not,
                        value: ValueId(0),
                    },
                ),
                val(0, u32_t, IrOp::Const { bits: 7 }),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_use_before_def),
        Err(IrVerifyError::UseNotDominatedByDef {
            block: BlockId(0),
            value: ValueId(0),
            def_block: BlockId(0),
        })
    );
}

#[test]
fn rejects_cross_block_dominance_and_missing_phi_predecessor() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let m_non_dom = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, bool_t, IrOp::Const { bits: 1 }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(2)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(1, u32_t, IrOp::Const { bits: 5 }),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        2,
                        u32_t,
                        IrOp::Unary {
                            op: UnaryOp::Not,
                            value: ValueId(1),
                        },
                    ),
                    void_op(IrOp::Return),
                ],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_non_dom),
        Err(IrVerifyError::UseNotDominatedByDef {
            block: BlockId(2),
            value: ValueId(1),
            def_block: BlockId(1),
        })
    );

    let m_missing_phi_pred = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, bool_t, IrOp::Const { bits: 1 }),
                    val(1, u32_t, IrOp::Const { bits: 10 }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(2)),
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
                        2,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(1))],
                        },
                    ),
                    void_op(IrOp::Return),
                ],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_missing_phi_pred),
        Err(IrVerifyError::MissingPhiPredecessor {
            block: BlockId(2),
            pred: BlockId(1),
            value: ValueId(2),
        })
    );
}

#[test]
fn rejects_type_and_vector_extract_errors() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let m_ty = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 1 }),
                val(1, f32_t, IrOp::Const { bits: 0x3F80_0000 }),
                val(
                    2,
                    u32_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_ty),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 2,
            expected: u32_t,
            actual: f32_t,
        })
    );

    let m_extract = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    IrType::Vector {
                        lanes: 2,
                        scalar: ScalarType::F32,
                    },
                    IrOp::Const { bits: 0 },
                ),
                val(
                    1,
                    f32_t,
                    IrOp::Extract {
                        vector: ValueId(0),
                        index: 3,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_extract),
        Err(IrVerifyError::InvalidExtractIndex {
            block: BlockId(0),
            inst_index: 1,
            index: 3,
            lanes: 2,
        })
    );
}

#[test]
fn rejects_loop_merge_and_compare_result_errors() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let m_misplaced_loop = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                void_op(IrOp::LoopMerge {
                    merge_block: BlockId(0),
                    continue_block: BlockId(0),
                }),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_misplaced_loop),
        Err(IrVerifyError::MisplacedLoopMerge {
            block: BlockId(0),
            inst_index: 0,
        })
    );

    let m_bad_cmp = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 1 }),
                val(
                    1,
                    u32_t,
                    IrOp::Compare {
                        predicate: ComparePredicate::Eq,
                        lhs: ValueId(0),
                        rhs: ValueId(0),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_bad_cmp),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 1,
            expected: IrType::Scalar(ScalarType::Bool),
            actual: u32_t,
        })
    );
}
