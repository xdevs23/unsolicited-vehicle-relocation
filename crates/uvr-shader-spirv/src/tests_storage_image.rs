// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, ImageFormat, Op};
use uvr_gfx_core::{ImageComponentType, ImageViewKind};
use uvr_shader_core::{
    AtomicOp, BlockId, EmissionErrorKind, ImageDim, IrBlock, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ResourceKind, ResourceRef, ScalarType, ShaderError, ShaderStage, ValueId,
    WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{fixed_binding, validate_spirv};

pub(crate) const U32_T: IrType = IrType::Scalar(ScalarType::U32);
pub(crate) const UVEC2_T: IrType = IrType::Vector {
    lanes: 2,
    scalar: ScalarType::U32,
};
pub(crate) const VEC4_F32: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

pub(crate) fn storage_image_formats(words: &[u32]) -> Vec<ImageFormat> {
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
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, IrOp::Const { bits: 0 }),
                val(1, U32_T, IrOp::Const { bits: 1 }),
                val(
                    2,
                    UVEC2_T,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(1)],
                    },
                ),
                val(
                    3,
                    VEC4_F32,
                    IrOp::ImageLoad {
                        texture: ResourceRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(2),
                        sample: None,
                        lod: None,
                        coherent: false,
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(2),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                    coherent: false,
                }),
                val(
                    4,
                    U32_T,
                    IrOp::ImageAtomic {
                        op: AtomicOp::Add,
                        texture: ResourceRef::Binding(1),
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
        Some(&ImageComponentType::AtomicUint)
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

pub(crate) fn storage_compute_module(
    wave_size: WaveSize,
    workgroup_x: u32,
    binding: u32,
    instructions: Vec<uvr_shader_core::IrInst>,
) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [workgroup_x, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![fixed_binding(3, binding, ResourceKind::StorageTexture)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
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
fn emits_formatless_unknown_for_read_only_storage_image() {
    let read_only_mod = storage_compute_module(
        WaveSize::Wave32,
        32,
        0,
        vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(
                1,
                UVEC2_T,
                IrOp::Construct {
                    elements: vec![ValueId(0), ValueId(0)],
                },
            ),
            val(
                2,
                VEC4_F32,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    lod: None,
                    coherent: false,
                },
            ),
            void_op(IrOp::Return),
        ],
    );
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
    let atomic_only_mod = storage_compute_module(
        WaveSize::Wave32,
        32,
        0,
        vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(1, U32_T, IrOp::Const { bits: 1 }),
            val(
                2,
                UVEC2_T,
                IrOp::Construct {
                    elements: vec![ValueId(0), ValueId(0)],
                },
            ),
            val(
                3,
                U32_T,
                IrOp::ImageAtomic {
                    op: AtomicOp::Add,
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(2),
                    sample: None,
                    value: ValueId(1),
                    predicate: None,
                },
            ),
            void_op(IrOp::Return),
        ],
    );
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
        Some(&ImageComponentType::AtomicUint)
    );
}

#[test]
fn reports_sint_component_type_for_signed_storage_image_store() {
    let ivec4_t = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::I32,
    };
    let sint_mod = storage_compute_module(
        WaveSize::Wave32,
        32,
        2,
        vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(
                1,
                UVEC2_T,
                IrOp::Construct {
                    elements: vec![ValueId(0), ValueId(0)],
                },
            ),
            val(2, IrType::Scalar(ScalarType::I32), IrOp::Const { bits: 1 }),
            val(
                3,
                ivec4_t,
                IrOp::Construct {
                    elements: vec![ValueId(2); 4],
                },
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(2),
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(3),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::Return),
        ],
    );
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

fn has_extension(spv: &rspirv::dr::Module, name: &str) -> bool {
    spv.extensions.iter().any(|inst| {
        inst.class.opcode == Op::Extension
            && inst.operands.first() == Some(&Operand::LiteralString(name.to_owned()))
    })
}

#[test]
fn emits_r64ui_with_int64_image_ext_and_rejects_without_target_feature() {
    let u64_t = IrType::Scalar(ScalarType::U64);
    let u64_const = |id, bits| val(id, u64_t, IrOp::Const { bits });
    let atomic64_mod = storage_compute_module(
        WaveSize::Wave32,
        32,
        0,
        vec![
            val(0, U32_T, IrOp::Const { bits: 0 }),
            val(
                1,
                UVEC2_T,
                IrOp::Construct {
                    elements: vec![ValueId(0), ValueId(0)],
                },
            ),
            u64_const(2, 0x0102_0304_0506_0708),
            u64_const(3, 0x1112_1314_1516_1718),
            val(
                4,
                u64_t,
                IrOp::ImageAtomic {
                    op: AtomicOp::UMax,
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(2),
                    predicate: None,
                },
            ),
            val(
                5,
                u64_t,
                IrOp::ImageAtomicCompareExchange {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    comparator: ValueId(3),
                    value: ValueId(4),
                    predicate: None,
                },
            ),
            val(
                6,
                VEC4_F32,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    lod: None,
                    coherent: false,
                },
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(6),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::Return),
        ],
    );

    let Ok(bin) = emit_via_registry(&atomic64_mod, &target_wave32_max()) else {
        panic!("64-bit storage image atomic shader must emit when feature is enabled");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::Int64));
    assert!(has_capability(&spv, Capability::Int64Atomics));
    assert!(has_capability(&spv, Capability::Int64ImageEXT));
    assert!(has_extension(&spv, "SPV_EXT_shader_image_int64"));
    assert_eq!(storage_image_formats(&bin.words), vec![ImageFormat::R64ui]);
    assert_eq!(
        bin.image_component_types.get(&(3, 0)),
        Some(&ImageComponentType::AtomicUint64)
    );

    let mut no_img64 = target_wave32_max();
    no_img64
        .features
        .remove(LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS);
    assert_eq!(
        emit_via_registry(&atomic64_mod, &no_img64),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedImageInt64Atomics,
        })
    );
}
