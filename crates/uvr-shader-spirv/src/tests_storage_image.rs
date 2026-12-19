// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, ImageFormat, Op};
use uvr_gfx_core::{ImageComponentType, ImageViewKind};
use uvr_shader_core::{
    AtomicOp, BlockId, ImageDim, IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags,
    ResourceKind, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{fixed_binding, validate_spirv};

fn storage_image_formats(words: &[u32]) -> Vec<ImageFormat> {
    let spv = decode_spirv_module(words);
    spv.types_global_values
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::TypeImage
                && inst.operands.get(5) == Some(&Operand::LiteralBit32(2))
        })
        .filter_map(|inst| match inst.operands.get(6) {
            Some(&Operand::ImageFormat(fmt)) => Some(fmt),
            _ => None,
        })
        .collect()
}

fn build_storage_load_store_and_atomic_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec2_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(3, 0, ResourceKind::StorageTexture),
            fixed_binding(3, 1, ResourceKind::StorageTexture),
        ],
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 1 }),
                val(
                    2,
                    uvec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(1)],
                    },
                ),
                val(
                    3,
                    vec4_f32,
                    IrOp::ImageLoad {
                        texture_binding: 0,
                        dim: ImageDim::D2,
                        coords: ValueId(2),
                        sample: None,
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture_binding: 0,
                    dim: ImageDim::D2,
                    coords: ValueId(2),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                }),
                val(
                    4,
                    u32_t,
                    IrOp::ImageAtomic {
                        op: AtomicOp::Add,
                        texture_binding: 1,
                        dim: ImageDim::D2,
                        coords: ValueId(2),
                        sample: None,
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_formatless_unknown_for_non_atomic_storage_images_and_keeps_atomic_r32ui() {
    let module = build_storage_load_store_and_atomic_module();

    let Ok(formatless_bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("formatless storage image shader must emit");
    };
    validate_spirv(&formatless_bin.words);
    let formatless_spv = decode_spirv_module(&formatless_bin.words);
    assert!(has_capability(
        &formatless_spv,
        Capability::StorageImageReadWithoutFormat
    ));
    assert!(has_capability(
        &formatless_spv,
        Capability::StorageImageWriteWithoutFormat
    ));
    assert_eq!(
        storage_image_formats(&formatless_bin.words),
        vec![ImageFormat::Unknown, ImageFormat::R32ui]
    );
    assert_eq!(
        formatless_bin.image_component_types.get(&(3, 0)),
        Some(&ImageComponentType::Float)
    );
    assert_eq!(
        formatless_bin.image_component_types.get(&(3, 1)),
        Some(&ImageComponentType::Uint)
    );
    assert_eq!(
        formatless_bin.image_view_kinds.get(&(3, 0)),
        Some(&ImageViewKind::Dim2D)
    );
    assert_eq!(
        formatless_bin.image_view_kinds.get(&(3, 1)),
        Some(&ImageViewKind::Dim2D)
    );

    let mut formatted_target = target_wave32_max();
    formatted_target
        .features
        .remove(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS);
    let Ok(formatted_bin) = emit_via_registry(&module, &formatted_target) else {
        panic!("fallback formatted storage image shader must emit");
    };
    validate_spirv(&formatted_bin.words);
    let formatted_spv = decode_spirv_module(&formatted_bin.words);
    assert!(!has_capability(
        &formatted_spv,
        Capability::StorageImageReadWithoutFormat
    ));
    assert!(!has_capability(
        &formatted_spv,
        Capability::StorageImageWriteWithoutFormat
    ));
    assert_eq!(
        storage_image_formats(&formatted_bin.words),
        vec![ImageFormat::Rgba32f, ImageFormat::R32ui]
    );
}

#[test]
fn emits_formatless_unknown_for_read_only_storage_image() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec2_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let read_only_mod = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(3, 0, ResourceKind::StorageTexture)],
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uvec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    vec4_f32,
                    IrOp::ImageLoad {
                        texture_binding: 0,
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        sample: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(read_bin) = emit_via_registry(&read_only_mod, &target_wave32_max()) else {
        panic!("read-only storage image shader must emit");
    };
    validate_spirv(&read_bin.words);
    let read_spv = decode_spirv_module(&read_bin.words);
    assert!(has_capability(
        &read_spv,
        Capability::StorageImageReadWithoutFormat
    ));
    assert!(has_capability(
        &read_spv,
        Capability::StorageImageWriteWithoutFormat
    ));
    assert_eq!(
        storage_image_formats(&read_bin.words),
        vec![ImageFormat::Unknown]
    );
}

#[test]
fn keeps_r32ui_without_formatless_caps_for_atomic_only_storage_image() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec2_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let atomic_only_mod = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(3, 0, ResourceKind::StorageTexture)],
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u32_t, IrOp::Const { bits: 1 }),
                val(
                    2,
                    uvec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    3,
                    u32_t,
                    IrOp::ImageAtomic {
                        op: AtomicOp::Add,
                        texture_binding: 0,
                        dim: ImageDim::D2,
                        coords: ValueId(2),
                        sample: None,
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(atomic_bin) = emit_via_registry(&atomic_only_mod, &target_wave32_max()) else {
        panic!("atomic-only storage image shader must emit");
    };
    validate_spirv(&atomic_bin.words);
    let atomic_spv = decode_spirv_module(&atomic_bin.words);
    assert!(!has_capability(
        &atomic_spv,
        Capability::StorageImageReadWithoutFormat
    ));
    assert!(!has_capability(
        &atomic_spv,
        Capability::StorageImageWriteWithoutFormat
    ));
    assert_eq!(
        storage_image_formats(&atomic_bin.words),
        vec![ImageFormat::R32ui]
    );
    assert_eq!(
        atomic_bin.image_component_types.get(&(3, 0)),
        Some(&ImageComponentType::Uint)
    );
}

#[test]
fn reports_sint_component_type_for_signed_storage_image_store() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec2_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let ivec4_t = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::I32,
    };
    let sint_mod = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(3, 2, ResourceKind::StorageTexture)],
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uvec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(2, IrType::Scalar(ScalarType::I32), IrOp::Const { bits: 1 }),
                val(
                    3,
                    ivec4_t,
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(2), ValueId(2), ValueId(2)],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture_binding: 2,
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(bin) = emit_via_registry(&sint_mod, &target_wave32_max()) else {
        panic!("sint storage image shader must emit");
    };
    validate_spirv(&bin.words);
    assert_eq!(
        bin.image_component_types.get(&(3, 2)),
        Some(&ImageComponentType::Sint)
    );
    assert_eq!(
        bin.image_view_kinds.get(&(3, 2)),
        Some(&ImageViewKind::Dim2D)
    );
}
