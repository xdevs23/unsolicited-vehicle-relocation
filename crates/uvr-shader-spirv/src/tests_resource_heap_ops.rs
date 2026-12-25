// SPDX-License-Identifier: MIT

use rspirv::dr::{Module, Operand};
use spirv::Op;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, BuiltInKind, EmissionErrorKind,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, ImageDim, IndexUniformity, IrBlock, IrModule, IrOp, IrType,
    LoweringFeatureFlags, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout,
    ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::tests_resource_heap::{
    count_descriptor_vars, emit_module, heap_buffer_compute_module, inst, parse_module, target_with,
};

fn count_op(module: &Module, op: Op) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|i| i.class.opcode == op)
        .count()
}

fn find_u32_const_id(module: &Module, value: u32) -> Option<u32> {
    module.types_global_values.iter().find_map(|i| {
        if i.class.opcode == Op::Constant
            && i.operands.first() == Some(&Operand::LiteralBit32(value))
        {
            i.result_id
        } else {
            None
        }
    })
}

#[test]
fn rejects_resource_heap_without_target_feature() {
    let mut features = LoweringFeatureFlags::all();
    features.remove(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
    let target = target_with(features, 32, 64);
    let res = emit_module(
        &heap_buffer_compute_module(IndexUniformity::DrawUniform, WaveSize::Wave32),
        &target,
    );
    assert_eq!(
        res,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedResourceHeapIndexing,
        })
    );
}

#[test]
fn rejects_heap_buffer_stride_without_resource_heap_feature() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(Some(0), u32_t, IrOp::Const { bits: 1 }),
                inst(
                    Some(1),
                    u32_t,
                    IrOp::BufferStride {
                        buffer: ResourceRef::Heap {
                            index: ValueId(0),
                            uniformity: IndexUniformity::DrawUniform,
                        },
                        fallback_stride: 16,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    };
    let mut features = LoweringFeatureFlags::all();
    features.remove(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
    let target = target_with(features, 32, 64);
    assert_eq!(
        emit_module(&module, &target),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedResourceHeapIndexing,
        })
    );
}

fn storage_heap_compute_module(instructions: Vec<uvr_shader_core::IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        )],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

#[test]
fn rejects_non_atomic_heap_storage_image_without_formatless_support() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let color_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let heap_tex = ResourceRef::Heap {
        index: ValueId(0),
        uniformity: IndexUniformity::DrawUniform,
    };
    let store_module = storage_heap_compute_module(vec![
        inst(Some(0), u32_t, IrOp::Const { bits: 0 }),
        inst(
            Some(1),
            coord_ty,
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(Some(2), color_ty, IrOp::Const { bits: 0 }),
        inst(
            None,
            IrType::Void,
            IrOp::ImageStore {
                texture: heap_tex,
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(2),
                predicate: None,
                coherent: false,
            },
        ),
        inst(None, IrType::Void, IrOp::Return),
    ]);
    let mut features = LoweringFeatureFlags::all();
    features.remove(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS);
    let no_formatless = target_with(features, 32, 64);
    assert_eq!(
        emit_module(&store_module, &no_formatless),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedResourceHeapIndexing,
        })
    );

    let atomic_module = storage_heap_compute_module(vec![
        inst(Some(0), u32_t, IrOp::Const { bits: 0 }),
        inst(
            Some(1),
            coord_ty,
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(
            Some(2),
            u32_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                texture: heap_tex,
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(0),
                predicate: None,
            },
        ),
        inst(None, IrType::Void, IrOp::Return),
    ]);
    assert!(emit_module(&atomic_module, &no_formatless).is_ok());
}

fn uav_read_and_query_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let color_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let size_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let heap_slot = |index, uniformity| ResourceRef::Heap { index, uniformity };
    let rw_tex = heap_slot(ValueId(0), IndexUniformity::DrawUniform);
    let rw_tex_same_const = heap_slot(ValueId(1), IndexUniformity::DrawUniform);
    let atomic_tex = heap_slot(ValueId(2), IndexUniformity::NonUniform);
    storage_heap_compute_module(vec![
        inst(Some(0), u32_t, IrOp::Const { bits: 4 }),
        inst(Some(1), u32_t, IrOp::Const { bits: 4 }),
        inst(
            Some(2),
            u32_t,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        ),
        inst(
            Some(3),
            coord_ty,
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(
            Some(4),
            color_ty,
            IrOp::ImageLoad {
                texture: rw_tex,
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                lod: None,
                coherent: false,
            },
        ),
        inst(
            Some(5),
            size_ty,
            IrOp::ImageQuerySize {
                texture: rw_tex_same_const,
                dim: ImageDim::D2,
                lod: ValueId(0),
            },
        ),
        inst(
            None,
            IrType::Void,
            IrOp::ImageStore {
                texture: rw_tex,
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                value: ValueId(4),
                predicate: None,
                coherent: false,
            },
        ),
        inst(
            Some(6),
            u32_t,
            IrOp::ImageLoad {
                texture: atomic_tex,
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                lod: None,
                coherent: false,
            },
        ),
        inst(
            Some(7),
            u32_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                texture: atomic_tex,
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                value: ValueId(6),
                predicate: None,
            },
        ),
        inst(None, IrType::Void, IrOp::Return),
    ])
}

#[test]
fn lowers_heap_image_load_and_query_size_on_uav_index_to_storage_image_set() {
    let module = uav_read_and_query_module();
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    let Ok(words) = emit_module(&module, &target) else {
        panic!("UAV heap ImageLoad + ImageQuerySize module must emit");
    };
    let parsed = parse_module(&words);
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        0
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        2
    );
    assert_eq!(count_op(&parsed, Op::ImageRead), 2);
    assert_eq!(count_op(&parsed, Op::ImageFetch), 0);
    assert_eq!(count_op(&parsed, Op::ImageQuerySize), 1);
    assert_eq!(count_op(&parsed, Op::ImageQuerySizeLod), 0);
    assert_eq!(count_op(&parsed, Op::ImageQueryLevels), 0);
}

#[test]
fn emits_8byte_metadata_offset_shift_and_stride_for_wave32_and_wave64_dual_lane() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let load_only = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapBuffers,
            BindingCount::Unbounded,
        )],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(Some(0), u32_t, IrOp::Const { bits: 3 }),
                inst(Some(1), u32_t, IrOp::Const { bits: 8 }),
                inst(
                    Some(2),
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Heap {
                            index: ValueId(0),
                            uniformity: IndexUniformity::DrawUniform,
                        },
                        byte_offset: ValueId(1),
                        coherent: false,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    };
    let target_w32 = target_with(LoweringFeatureFlags::all(), 32, 32);
    let Ok(w32_words) = emit_module(&load_only, &target_w32) else {
        panic!("load-only heap buffer module must emit with metadata table");
    };
    let parsed_w32 = parse_module(&w32_words);
    assert_eq!(
        count_descriptor_vars(
            &parsed_w32,
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING
        ),
        1
    );
    assert_eq!(count_op(&parsed_w32, Op::ArrayLength), 1);
    let Some(c1_id) = find_u32_const_id(&parsed_w32, 1) else {
        panic!("expected u32 constant 1 for 8-byte metadata indexing");
    };
    let has_len_shr_1 = parsed_w32.functions[0].blocks[0]
        .instructions
        .iter()
        .any(|i| {
            i.class.opcode == Op::ShiftRightLogical
                && i.operands.get(1) == Some(&Operand::IdRef(c1_id))
        });
    let has_idx_shl_1 = parsed_w32.functions[0].blocks[0]
        .instructions
        .iter()
        .any(|i| {
            i.class.opcode == Op::ShiftLeftLogical
                && i.operands.get(1) == Some(&Operand::IdRef(c1_id))
        });
    let has_field_add_1 = parsed_w32.functions[0].blocks[0]
        .instructions
        .iter()
        .any(|i| i.class.opcode == Op::IAdd && i.operands.get(1) == Some(&Operand::IdRef(c1_id)));
    assert!(has_len_shr_1);
    assert!(has_idx_shl_1);
    assert!(has_field_add_1);

    let mut full_w64 = heap_buffer_compute_module(IndexUniformity::NonUniform, WaveSize::Wave64);
    full_w64.blocks[0].instructions[0] = inst(
        Some(0),
        u32_t,
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            args: Vec::new(),
        },
    );
    let Ok(w64_words) = emit_module(&full_w64, &target_w32) else {
        panic!("wave64 dual-lane full heap buffer module must emit");
    };
    let parsed_w64 = parse_module(&w64_words);
    assert_eq!(count_op(&parsed_w64, Op::ArrayLength), 10);
}
