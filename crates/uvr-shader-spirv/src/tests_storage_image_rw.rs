// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, ImageFormat, Op};
use uvr_gfx_core::ImageComponentType;
use uvr_shader_core::{
    AtomicOp, ImageDim, IrOp, IrType, LoweringFeatureFlags, ResourceRef, ScalarType, SubgroupOp,
    ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_storage_image::{
    U32_T, UVEC2_T, VEC4_F32, storage_compute_module, storage_image_formats,
};

const F32_T: IrType = IrType::Scalar(ScalarType::F32);
const VEC4_U32: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::U32,
};

fn function_opcodes(words: &[u32]) -> Vec<Op> {
    let spv = decode_spirv_module(words);
    spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .map(|inst| inst.class.opcode)
        .collect()
}

fn image_write_texel_def_ops(words: &[u32]) -> Vec<Op> {
    let spv = decode_spirv_module(words);
    let body: Vec<_> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .collect();
    body.iter()
        .filter(|inst| inst.class.opcode == Op::ImageWrite)
        .filter_map(|inst| match inst.operands.get(2) {
            Some(&Operand::IdRef(texel_id)) => body
                .iter()
                .find(|def| def.result_id == Some(texel_id))
                .map(|def| def.class.opcode),
            _ => None,
        })
        .collect()
}

fn image_read_consumer_ops(words: &[u32]) -> Vec<Op> {
    let spv = decode_spirv_module(words);
    let body: Vec<_> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .collect();
    body.iter()
        .filter(|inst| inst.class.opcode == Op::ImageRead)
        .filter_map(|read| read.result_id)
        .flat_map(|read_id| {
            body.iter()
                .filter(move |inst| inst.operands.contains(&Operand::IdRef(read_id)))
                .map(|inst| inst.class.opcode)
        })
        .collect()
}

#[test]
fn bitcasts_f32_image_store_texel_on_atomic_r32ui_storage_image() {
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let module = storage_compute_module(
            wave_size,
            64,
            2,
            vec![
                val(
                    0,
                    U32_T,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(
                    1,
                    UVEC2_T,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    U32_T,
                    IrOp::ImageAtomic {
                        op: AtomicOp::UMax,
                        texture: ResourceRef::Binding(2),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        sample: None,
                        value: ValueId(0),
                        predicate: None,
                    },
                ),
                val(3, F32_T, IrOp::Bitcast { value: ValueId(0) }),
                val(
                    4,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(3); 4],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(2),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(4),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
            panic!("mixed atomic + f32 store shader must emit");
        };
        validate_spirv(&bin.words);
        assert_eq!(storage_image_formats(&bin.words), vec![ImageFormat::R32ui]);
        let expected_writes = if wave_size == WaveSize::Wave64 { 2 } else { 1 };
        assert_eq!(
            image_write_texel_def_ops(&bin.words),
            vec![Op::Bitcast; expected_writes]
        );
    }
}

#[test]
fn bitcasts_f32_image_load_on_atomic_r32ui_storage_image() {
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let module = storage_compute_module(
            wave_size,
            64,
            2,
            vec![
                val(
                    0,
                    U32_T,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(
                    1,
                    UVEC2_T,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    U32_T,
                    IrOp::ImageAtomic {
                        op: AtomicOp::UMax,
                        texture: ResourceRef::Binding(2),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        sample: None,
                        value: ValueId(0),
                        predicate: None,
                    },
                ),
                val(
                    3,
                    VEC4_F32,
                    IrOp::ImageLoad {
                        texture: ResourceRef::Binding(2),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        sample: None,
                        lod: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
            panic!("mixed atomic + f32 load shader must emit");
        };
        validate_spirv(&bin.words);
        assert_eq!(storage_image_formats(&bin.words), vec![ImageFormat::R32ui]);
        let expected_reads = if wave_size == WaveSize::Wave64 { 2 } else { 1 };
        assert_eq!(
            image_read_consumer_ops(&bin.words),
            vec![Op::Bitcast; expected_reads]
        );
        let ops = function_opcodes(&bin.words);
        assert!(!ops.contains(&Op::ConvertUToF));
        assert!(!ops.contains(&Op::ConvertSToF));
        assert!(!ops.contains(&Op::ConvertFToU));
        assert!(!ops.contains(&Op::ConvertFToS));
    }
}

#[test]
fn bitcasts_then_narrows_f16_image_load_on_atomic_r32ui_storage_image() {
    let vec4_f16 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F16,
    };
    let module = storage_compute_module(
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
                U32_T,
                IrOp::ImageAtomic {
                    op: AtomicOp::Add,
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(0),
                    predicate: None,
                },
            ),
            val(
                3,
                vec4_f16,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    lod: None,
                },
            ),
            void_op(IrOp::Return),
        ],
    );
    let mut no_16bit = target_wave32_max();
    no_16bit.features = LoweringFeatureFlags::empty();
    for (target, expected_narrow) in [
        (target_wave32_max(), Op::FConvert),
        (no_16bit, Op::QuantizeToF16),
    ] {
        let Ok(bin) = emit_via_registry(&module, &target) else {
            panic!("f16 load on atomic r32ui image must emit");
        };
        validate_spirv(&bin.words);
        assert_eq!(image_read_consumer_ops(&bin.words), vec![Op::Bitcast]);
        let ops = function_opcodes(&bin.words);
        assert!(ops.contains(&expected_narrow));
        assert!(!ops.contains(&Op::ConvertUToF));
    }
}

#[test]
fn bitcasts_scalar_f32_image_store_texel_on_atomic_r32ui_storage_image() {
    let module = storage_compute_module(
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
                U32_T,
                IrOp::ImageAtomic {
                    op: AtomicOp::Add,
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(0),
                    predicate: None,
                },
            ),
            val(3, F32_T, IrOp::Const { bits: 0x3F80_0000 }),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(3),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ],
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("scalar f32 store on atomic r32ui image must emit");
    };
    validate_spirv(&bin.words);
    assert_eq!(storage_image_formats(&bin.words), vec![ImageFormat::R32ui]);
    assert_eq!(image_write_texel_def_ops(&bin.words), vec![Op::Bitcast]);
    assert!(!function_opcodes(&bin.words).contains(&Op::ConvertFToU));
}

#[test]
fn bitcasts_u32_load_and_store_on_f32_storage_image() {
    let module = storage_compute_module(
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
            val(2, F32_T, IrOp::Const { bits: 0x3F80_0000 }),
            val(
                3,
                VEC4_F32,
                IrOp::Construct {
                    elements: vec![ValueId(2); 4],
                },
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(3),
                predicate: None,
            }),
            val(
                4,
                VEC4_U32,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    lod: None,
                },
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(1),
                sample: None,
                value: ValueId(4),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ],
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("u32 load/store on f32 storage image must emit");
    };
    validate_spirv(&bin.words);
    assert_eq!(
        bin.image_component_types.get(&(3, 0)),
        Some(&ImageComponentType::Float)
    );
    assert_eq!(image_read_consumer_ops(&bin.words), vec![Op::Bitcast]);
    assert_eq!(
        image_write_texel_def_ops(&bin.words),
        vec![Op::CompositeConstruct, Op::Bitcast]
    );
    let ops = function_opcodes(&bin.words);
    assert!(!ops.contains(&Op::ConvertUToF));
    assert!(!ops.contains(&Op::ConvertFToU));
}

#[test]
fn converts_16bit_image_store_texels_to_32bit_sampled_type() {
    let cases = [
        (ScalarType::F16, Op::FConvert),
        (ScalarType::U16, Op::UConvert),
        (ScalarType::I16, Op::SConvert),
    ];
    for (scalar, expected_op) in cases {
        let vec4_t = IrType::Vector { lanes: 4, scalar };
        let module = storage_compute_module(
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
                val(2, IrType::Scalar(scalar), IrOp::Const { bits: 1 }),
                val(
                    3,
                    vec4_t,
                    IrOp::Construct {
                        elements: vec![ValueId(2); 4],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
            panic!("16-bit image store shader must emit");
        };
        validate_spirv(&bin.words);
        assert_eq!(image_write_texel_def_ops(&bin.words), vec![expected_op]);
    }
}

#[test]
fn lowers_16bit_image_store_texels_without_native_16bit_features() {
    let cases = [
        (ScalarType::F16, Op::CompositeConstruct),
        (ScalarType::U16, Op::BitwiseAnd),
        (ScalarType::I16, Op::BitFieldSExtract),
    ];
    let mut target = target_wave32_max();
    target.features = LoweringFeatureFlags::empty();
    for (scalar, expected_op) in cases {
        let vec4_t = IrType::Vector { lanes: 4, scalar };
        let module = storage_compute_module(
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
                val(2, IrType::Scalar(scalar), IrOp::Const { bits: 1 }),
                val(
                    3,
                    vec4_t,
                    IrOp::Construct {
                        elements: vec![ValueId(2); 4],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target) else {
            panic!("16-bit image store without native 16-bit types must emit");
        };
        validate_spirv(&bin.words);
        let spv = decode_spirv_module(&bin.words);
        assert!(!has_capability(&spv, Capability::Float16));
        assert!(!has_capability(&spv, Capability::Int16));
        assert_eq!(image_write_texel_def_ops(&bin.words), vec![expected_op]);
    }
}
