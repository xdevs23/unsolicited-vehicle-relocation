// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_shader_core::{
    BindingCount, BlockId, ImageDim, ImageSampleLod, IndexUniformity, IrErrorKind, IrOp, IrType,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    ResourceBinding, ResourceKind, ResourceRef, SamplerRef, ScalarType, ShaderError, ShaderStage,
    ValueId, WaveSize,
};

use crate::tests::{emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};
use crate::tests_image_dim::{sample_op, single_block_module, vec_ty};

fn dual_binding_zero_prelude(
    storage_dim: ImageDim,
    storage_coords: ValueId,
) -> Vec<uvr_shader_core::IrInst> {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let color_ty = vec_ty(4, ScalarType::F32);
    vec![
        val(0, f32_t, IrOp::Const { bits: 0 }),
        val(1, u32_t, IrOp::Const { bits: 0 }),
        val(
            2,
            vec_ty(2, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(0); 2],
            },
        ),
        val(
            3,
            vec_ty(2, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(1); 2],
            },
        ),
        val(
            4,
            vec_ty(3, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(1); 3],
            },
        ),
        val(
            5,
            color_ty,
            sample_op(
                0,
                ImageDim::D2,
                ValueId(2),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
        ),
        void_op(IrOp::ImageStore {
            texture: ResourceRef::Binding(0),
            dim: storage_dim,
            coords: storage_coords,
            sample: None,
            value: ValueId(5),
            predicate: None,
            coherent: false,
        }),
    ]
}

fn dual_binding_zero_instructions() -> Vec<uvr_shader_core::IrInst> {
    let color_ty = vec_ty(4, ScalarType::F32);
    let size_ty = vec_ty(4, ScalarType::U32);
    let mut insts = dual_binding_zero_prelude(ImageDim::D2Array, ValueId(4));
    insts.extend([
        val(
            6,
            color_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                coords: ValueId(4),
                sample: None,
                lod: None,
                coherent: false,
            },
        ),
        val(
            7,
            color_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                lod: None,
                coherent: false,
            },
        ),
        val(
            8,
            size_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                lod: ValueId(1),
            },
        ),
        val(
            9,
            size_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
        ),
        void_op(IrOp::Return),
    ]);
    insts
}

#[test]
fn disambiguates_image_load_and_query_when_sampled_and_storage_share_binding_with_different_dims() {
    let base_bindings = vec![
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        fixed_binding(2, 0, ResourceKind::Sampler),
        fixed_binding(3, 0, ResourceKind::StorageTexture),
    ];
    let base_insts = dual_binding_zero_instructions();
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        base_bindings.clone(),
        base_insts.clone(),
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected dual sampled/storage binding 0 to emit cleanly, got {err}"),
    };
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::ImageFetch));
    assert!(ops.contains(&Op::ImageRead));
    assert!(ops.contains(&Op::ImageQuerySizeLod));
    assert!(ops.contains(&Op::ImageQuerySize));
    validate_spirv(&bin.words);

    let mut bad_insts = base_insts;
    let ret = bad_insts.pop();
    bad_insts.push(val(
        10,
        vec_ty(4, ScalarType::U32),
        IrOp::ImageQuerySize {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D3,
            lod: ValueId(1),
        },
    ));
    if let Some(r) = ret {
        bad_insts.push(r);
    }
    let bad_module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        base_bindings,
        bad_insts,
    );
    assert_eq!(
        emit_via_registry(&bad_module, &target_wave32_max()),
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::TypeMismatch,
        })
    );
}

#[test]
fn rejects_ambiguous_image_load_and_prefers_sampled_query_when_shared_binding_and_dim() {
    let bindings = vec![
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        fixed_binding(2, 0, ResourceKind::Sampler),
        fixed_binding(3, 0, ResourceKind::StorageTexture),
    ];
    let base = dual_binding_zero_prelude(ImageDim::D2, ValueId(3));

    let mut load_insts = base.clone();
    load_insts.push(val(
        6,
        vec_ty(4, ScalarType::F32),
        IrOp::ImageLoad {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D2,
            coords: ValueId(3),
            sample: None,
            lod: None,
            coherent: false,
        },
    ));
    load_insts.push(void_op(IrOp::Return));
    let load_module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        bindings.clone(),
        load_insts,
    );
    assert_eq!(
        emit_via_registry(&load_module, &target_wave32_max()),
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::TypeMismatch,
        })
    );

    let mut query_insts = base;
    query_insts.push(val(
        6,
        vec_ty(4, ScalarType::U32),
        IrOp::ImageQuerySize {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D2,
            lod: ValueId(1),
        },
    ));
    query_insts.push(void_op(IrOp::Return));
    let query_module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        bindings,
        query_insts,
    );
    let bin = match emit_via_registry(&query_module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("shared sampled/storage binding ImageQuerySize must emit, got {err}"),
    };
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::ImageQuerySizeLod));
    assert!(ops.contains(&Op::ImageQueryLevels));
    assert!(!ops.contains(&Op::ImageQuerySize));
    validate_spirv(&bin.words);
}

fn mixed_heap_query_insts() -> Vec<uvr_shader_core::IrInst> {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let color_ty = vec_ty(4, ScalarType::F32);
    let size_ty = vec_ty(4, ScalarType::U32);
    let shared_heap = ResourceRef::Heap {
        index: ValueId(1),
        uniformity: IndexUniformity::DrawUniform,
    };
    let storage_only_heap = ResourceRef::Heap {
        index: ValueId(2),
        uniformity: IndexUniformity::DrawUniform,
    };
    vec![
        val(0, f32_t, IrOp::Const { bits: 0 }),
        val(1, u32_t, IrOp::Const { bits: 4 }),
        val(2, u32_t, IrOp::Const { bits: 7 }),
        val(
            3,
            vec_ty(2, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(0); 2],
            },
        ),
        val(
            4,
            vec_ty(2, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(1); 2],
            },
        ),
        val(
            5,
            color_ty,
            IrOp::ImageSample {
                texture: shared_heap,
                sampler: SamplerRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(3),
                lod: ImageSampleLod::Explicit(ValueId(0)),
                dref: None,
                const_offset: None,
                min_lod: None,
            },
        ),
        void_op(IrOp::ImageStore {
            texture: shared_heap,
            dim: ImageDim::D2,
            coords: ValueId(4),
            sample: None,
            value: ValueId(5),
            predicate: None,
            coherent: false,
        }),
        val(
            6,
            size_ty,
            IrOp::ImageQuerySize {
                texture: shared_heap,
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
        ),
        void_op(IrOp::ImageStore {
            texture: storage_only_heap,
            dim: ImageDim::D2,
            coords: ValueId(4),
            sample: None,
            value: ValueId(5),
            predicate: None,
            coherent: false,
        }),
        val(
            7,
            size_ty,
            IrOp::ImageQuerySize {
                texture: storage_only_heap,
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
        ),
        void_op(IrOp::Return),
    ]
}

#[test]
fn prefers_sampled_heap_for_query_size_only_when_heap_index_is_also_sampled() {
    let bindings = vec![
        ResourceBinding::new(
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapSampledImages,
            BindingCount::Unbounded,
        ),
        ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        ),
        fixed_binding(2, 0, ResourceKind::Sampler),
    ];
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        bindings,
        mixed_heap_query_insts(),
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("mixed sampled+storage heap ImageQuerySize must emit, got {err}"),
    };
    let ops = collect_body_ops(&bin.words);
    assert_eq!(
        ops.iter()
            .filter(|&&op| op == Op::ImageQuerySizeLod)
            .count(),
        1
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQueryLevels).count(),
        1
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQuerySize).count(),
        1
    );
    validate_spirv(&bin.words);
}
