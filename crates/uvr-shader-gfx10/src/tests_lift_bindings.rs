// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BindingCount, BlockId, ImageDim, ImageSampleLod, IndexUniformity, IrBlock, IrInst, IrOp,
    IrType, ResourceBinding, ResourceKind, ResourceRef, RootArgumentKind, RootArgumentLayout,
    SamplerRef, ScalarType, UserSgprContent, UserSgprLayout, UserSgprSlot, ValueId,
};

use crate::lift_bindings::reconcile_bindings;
use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, sop1, sopp};
use crate::tests_sampler_heap::{smem_soff, try_lift_fragment, v_mov_b32_sgpr};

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
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            ),
            inst(
                Some(2),
                IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::F32,
                },
                IrOp::ImageSample {
                    texture: ResourceRef::Binding(1),
                    sampler: SamplerRef::Binding(2),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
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
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::BufferStore {
                    buffer: ResourceRef::Binding(2),
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                    coherent: false,
                },
            ),
            inst(
                Some(2),
                vec4_f32,
                IrOp::ImageSample {
                    texture: ResourceRef::Binding(1),
                    sampler: SamplerRef::Binding(3),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            ),
            inst(
                Some(3),
                vec4_f32,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(4),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                    lod: None,
                    coherent: false,
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::ImageStore {
                    texture: ResourceRef::Binding(5),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                    value: ValueId(2),
                    predicate: None,
                    coherent: false,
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
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(0),
                    predicate: None,
                    coherent: false,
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
                    texture: ResourceRef::Binding(0),
                    sampler: SamplerRef::Binding(1),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            ),
            inst(
                None,
                IrType::Void,
                IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    sample: None,
                    value: ValueId(1),
                    predicate: None,
                    coherent: false,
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

fn mimg_raw(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

#[derive(Default)]
struct ReusedSgprHeapOps {
    sample_d2: usize,
    sample_d2_array: usize,
    load_d2: usize,
    query_d2: usize,
    store_d2: usize,
    atomic_d2: usize,
    buffer_loads: usize,
}

fn collect_reused_sgpr_heap_ops(module: &uvr_shader_core::IrModule) -> ReusedSgprHeapOps {
    let mut out = ReusedSgprHeapOps::default();
    for inst in module.blocks.iter().flat_map(|b| &b.instructions) {
        match inst.op {
            IrOp::ImageSample {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2,
                ..
            } => out.sample_d2 += 1,
            IrOp::ImageSample {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2Array,
                ..
            } => out.sample_d2_array += 1,
            IrOp::ImageLoad {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2,
                ..
            } => out.load_d2 += 1,
            IrOp::ImageQuerySize {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2,
                ..
            } => out.query_d2 += 1,
            IrOp::ImageStore {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2,
                ..
            } => out.store_d2 += 1,
            IrOp::ImageAtomic {
                texture:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                dim: ImageDim::D2,
                ..
            } => out.atomic_d2 += 1,
            IrOp::BufferLoad {
                buffer:
                    ResourceRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                ..
            } => out.buffer_loads += 1,
            _ => {}
        }
    }
    out
}

#[test]
fn disambiguates_reused_resource_heap_sgpr_across_image_dims_and_access_modes() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 12,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::ResourceHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };
    let root_layout = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(4),
        is_sampler: true,
    }]);

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sop1(SOP1_OP_MOV_B32, 20, 6),
        sop1(SOP1_OP_MOV_B32, 21, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x02, 32, 18, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x03, 24, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    words.extend_from_slice(&mimg_sample(0xF, 5, 4, 0, 24, 32));
    words.extend_from_slice(&mimg_raw(0x00, 0xF, 1, 8, 0, 24));
    words.extend_from_slice(&mimg_raw(0x0E, 0xF, 1, 12, 0, 24));
    words.extend_from_slice(&smem_soff(0x08, 40, 24, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(1, 40));
    words.extend_from_slice(&mimg_raw(0x08, 0xF, 1, 0, 0, 24));
    words.extend_from_slice(&mimg_raw(0x11, 0x1, 1, 16, 0, 24));
    words.extend_from_slice(&exp_mrt(0, [0, 4, 8, 12], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, Some(&root_layout)) else {
        panic!("reused resource heap SGPR shader must lift");
    };
    let found = collect_reused_sgpr_heap_ops(&module);

    assert_eq!(found.sample_d2, 1);
    assert_eq!(found.sample_d2_array, 1);
    assert_eq!(found.load_d2, 1);
    assert_eq!(found.query_d2, 1);
    assert_eq!(found.store_d2, 1);
    assert_eq!(found.atomic_d2, 1);
    assert_eq!(found.buffer_loads, 1);

    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::ResourceHeapBuffers)
    );
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::ResourceHeapSampledImages)
    );
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::ResourceHeapStorageImages)
    );
}
