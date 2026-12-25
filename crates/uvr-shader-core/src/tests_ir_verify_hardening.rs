// SPDX-License-Identifier: MIT

use crate::tests_ir_verify::{load_flat, module_with_blocks, val, void_op};
use crate::{
    BlockId, ImageDim, ImageSampleLod, IndexUniformity, IrBlock, IrOp, IrType, IrVerifyError,
    ResourceRef, SamplerRef, ScalarType, ShaderStage, SubgroupOp, ValueId, verify_module,
};

#[test]
fn rejects_branch_to_entry_and_invalid_structured_merges() {
    let m_branch_entry = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(1) })],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(0) })],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_branch_entry),
        Err(IrVerifyError::BranchToEntryBlock { block: BlockId(1) })
    );

    let m_loop_eq = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(1) })],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(2),
                        continue_block: BlockId(2),
                    }),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_loop_eq),
        Err(IrVerifyError::InvalidStructuredMerge { block: BlockId(1) })
    );
}

#[test]
fn rejects_self_referencing_loop_and_selection_merges() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let m_loop_cont_self = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(1) })],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(2),
                        continue_block: BlockId(1),
                    }),
                    void_op(IrOp::Branch { target: BlockId(2) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_loop_cont_self),
        Err(IrVerifyError::InvalidStructuredMerge { block: BlockId(1) })
    );

    let m_sel_self = module_with_blocks(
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
                        merge_block: Some(BlockId(0)),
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
        verify_module(&m_sel_self),
        Err(IrVerifyError::InvalidStructuredMerge { block: BlockId(0) })
    );
}

#[test]
fn rejects_unreachable_block_def_type_and_phi_predecessor_errors() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let m_unreach_undef = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        1,
                        u32_t,
                        IrOp::BufferLoad {
                            buffer: ResourceRef::Binding(0),
                            byte_offset: ValueId(99),
                            coherent: false,
                        },
                    ),
                    void_op(IrOp::Return),
                ],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_unreach_undef),
        Err(IrVerifyError::UndefinedValue {
            block: BlockId(1),
            value: ValueId(99),
        })
    );

    let m_unreach_pred_missing_phi = module_with_blocks(
        BlockId(0),
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 1 }),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        1,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0))],
                        },
                    ),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(1) })],
            },
        ],
    );
    assert_eq!(
        verify_module(&m_unreach_pred_missing_phi),
        Err(IrVerifyError::MissingPhiPredecessor {
            block: BlockId(1),
            pred: BlockId(2),
            value: ValueId(1),
        })
    );
}

#[test]
fn rejects_bool_casts_and_invalid_global_addr() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);

    let m_bool_convert = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, bool_t, IrOp::Const { bits: 1 }),
                val(1, u32_t, IrOp::Convert { value: ValueId(0) }),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_bool_convert),
        Err(IrVerifyError::InvalidScalarKind {
            block: BlockId(0),
            inst_index: 1,
            actual: bool_t,
        })
    );

    let m_global_addr = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    u32_t,
                    IrOp::GlobalLoad {
                        addr: ValueId(0),
                        coherent: false,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_global_addr),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 1,
            expected: IrType::Scalar(ScalarType::U64),
            actual: u32_t,
        })
    );
}

#[test]
fn rejects_subgroup_image_and_stage_violations() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let m_subgroup_args = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![ValueId(0)],
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_subgroup_args),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 1,
            expected: bool_t,
            actual: u32_t,
        })
    );

    let m_img_coords = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, f32_t, 0),
                val(
                    1,
                    f32_t,
                    IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                        min_lod: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_img_coords),
        Err(IrVerifyError::InvalidScalarKind {
            block: BlockId(0),
            inst_index: 1,
            actual: f32_t,
        })
    );

    let m_compute_demote = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                void_op(IrOp::Demote { predicate: None }),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_compute_demote),
        Err(IrVerifyError::InvalidStageOp {
            block: BlockId(0),
            inst_index: 0,
            stage: ShaderStage::Compute,
        })
    );
}

#[test]
fn rejects_non_f32_image_sample_min_lod() {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec2_f32 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let module = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                load_flat(0, vec2_f32, 0),
                load_flat(1, u32_t, 1),
                val(
                    2,
                    f32_t,
                    IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                        min_lod: Some(ValueId(1)),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&module),
        Err(IrVerifyError::TypeMismatch {
            block: BlockId(0),
            inst_index: 2,
            expected: f32_t,
            actual: u32_t,
        })
    );
}

#[test]
fn verifies_resource_heap_index_definition_and_scalar_type() {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let i32_t = IrType::Scalar(ScalarType::I32);
    let m_undef = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Heap {
                            index: ValueId(77),
                            uniformity: IndexUniformity::DrawUniform,
                        },
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_undef),
        Err(IrVerifyError::UndefinedValue {
            block: BlockId(0),
            value: ValueId(77),
        })
    );

    let m_bad_type = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, f32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    u32_t,
                    IrOp::BufferStride {
                        buffer: ResourceRef::Heap {
                            index: ValueId(0),
                            uniformity: IndexUniformity::NonUniform,
                        },
                        fallback_stride: 16,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(
        verify_module(&m_bad_type),
        Err(IrVerifyError::InvalidScalarKind {
            block: BlockId(0),
            inst_index: 1,
            actual: f32_t,
        })
    );

    let m_ok = module_with_blocks(
        BlockId(0),
        vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, i32_t, IrOp::Const { bits: 3 }),
                val(1, u32_t, IrOp::Const { bits: 0 }),
                val(
                    2,
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Heap {
                            index: ValueId(0),
                            uniformity: IndexUniformity::NonUniform,
                        },
                        byte_offset: ValueId(1),
                        coherent: false,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    );
    assert_eq!(verify_module(&m_ok), Ok(()));
}
