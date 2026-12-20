// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BindingCount, BlockId, ImageDim, ImageSampleLod, IrBlock, IrInst, IrOp, IrType,
    ResourceBinding, ResourceKind, SamplerRef, ScalarType, ValueId,
};

use crate::lift_bindings::reconcile_bindings;

fn fixed_binding(set: u32, binding: u32, kind: ResourceKind) -> ResourceBinding {
    ResourceBinding::new(set, binding, kind, BindingCount::Fixed(1))
}

fn inst(result: Option<u32>, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: result.map(ValueId),
        result_type,
        op,
    }
}

#[test]
fn preserves_valid_explicit_bindings_verbatim() {
    let explicit = vec![
        fixed_binding(0, 0, ResourceKind::UniformBuffer),
        fixed_binding(0, 1, ResourceKind::SampledTexture),
        fixed_binding(0, 2, ResourceKind::Sampler),
    ];
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(
                Some(0),
                IrType::Scalar(ScalarType::U32),
                IrOp::Const { bits: 0 },
            ),
            inst(
                Some(1),
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index: 0,
                    byte_offset: ValueId(0),
                },
            ),
            inst(
                Some(2),
                IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::F32,
                },
                IrOp::ImageSample {
                    texture_binding: 1,
                    sampler: SamplerRef::Binding(2),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                },
            ),
            inst(None, IrType::Void, IrOp::Return),
        ],
    }];

    assert_eq!(
        reconcile_bindings(&explicit, &blocks, &BTreeMap::new()),
        explicit
    );
}

#[test]
fn synthesizes_four_set_layout_for_colliding_and_missing_sgpr_bindings() {
    let colliding = vec![
        fixed_binding(0, 0, ResourceKind::UniformBuffer),
        fixed_binding(0, 0, ResourceKind::SampledTexture),
    ];
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(
                Some(0),
                IrType::Scalar(ScalarType::U32),
                IrOp::Const { bits: 0 },
            ),
            inst(
                Some(1),
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index: 0,
                    byte_offset: ValueId(0),
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::BufferStore {
                    binding_index: 2,
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                },
            ),
            inst(
                Some(2),
                vec4_f32,
                IrOp::ImageSample {
                    texture_binding: 1,
                    sampler: SamplerRef::Binding(3),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                },
            ),
            inst(
                Some(3),
                vec4_f32,
                IrOp::ImageLoad {
                    texture_binding: 4,
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::ImageStore {
                    texture_binding: 5,
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                    value: ValueId(2),
                    predicate: None,
                },
            ),
            inst(None, IrType::Void, IrOp::Return),
        ],
    }];

    let expected = vec![
        fixed_binding(0, 0, ResourceKind::StorageBuffer),
        fixed_binding(0, 2, ResourceKind::StorageBuffer),
        fixed_binding(1, 1, ResourceKind::SampledTexture),
        fixed_binding(1, 4, ResourceKind::SampledTexture),
        fixed_binding(2, 3, ResourceKind::Sampler),
        fixed_binding(3, 5, ResourceKind::StorageTexture),
    ];

    assert_eq!(
        reconcile_bindings(&colliding, &blocks, &BTreeMap::new()),
        expected
    );
    assert_eq!(reconcile_bindings(&[], &blocks, &BTreeMap::new()), expected);
}

#[test]
fn synthesizes_storage_buffer_when_explicit_binding_is_not_writable() {
    let readonly_explicit = vec![fixed_binding(0, 0, ResourceKind::UniformBuffer)];
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(
                Some(0),
                IrType::Scalar(ScalarType::U32),
                IrOp::Const { bits: 0 },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::BufferStore {
                    binding_index: 0,
                    byte_offset: ValueId(0),
                    value: ValueId(0),
                    predicate: None,
                },
            ),
            inst(None, IrType::Void, IrOp::Return),
        ],
    }];

    assert_eq!(
        reconcile_bindings(&readonly_explicit, &blocks, &BTreeMap::new()),
        vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)]
    );
}

#[test]
fn rejects_storage_texture_only_explicit_binding_for_image_sample_and_separates_binding_zero() {
    let storage_only = vec![
        fixed_binding(0, 0, ResourceKind::StorageTexture),
        fixed_binding(0, 1, ResourceKind::Sampler),
    ];
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(
                Some(0),
                IrType::Scalar(ScalarType::U32),
                IrOp::Const { bits: 0 },
            ),
            inst(
                Some(1),
                vec4_f32,
                IrOp::ImageSample {
                    texture_binding: 0,
                    sampler: SamplerRef::Binding(1),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::ImageStore {
                    texture_binding: 0,
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                    value: ValueId(1),
                    predicate: None,
                },
            ),
            inst(None, IrType::Void, IrOp::Return),
        ],
    }];

    assert_eq!(
        reconcile_bindings(&storage_only, &blocks, &BTreeMap::new()),
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 1, ResourceKind::Sampler),
            fixed_binding(3, 0, ResourceKind::StorageTexture),
        ]
    );
}
