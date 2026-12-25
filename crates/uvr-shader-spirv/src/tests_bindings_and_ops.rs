// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Decoration, Op};
use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, ImageDim, ImageOffset, ImageSampleLod, IrBlock, IrInst, IrModule,
    IrOp, IrType, ResourceKind, ResourceRef, ScalarType, ShaderStage, SubgroupOp, UnaryOp, ValueId,
    WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

fn vec_ty(lanes: u8, scalar: ScalarType) -> IrType {
    IrType::Vector { lanes, scalar }
}

fn splat_vec(id: u32, lanes: u8, scalar: ScalarType, elem: u32) -> IrInst {
    val(
        id,
        vec_ty(lanes, scalar),
        IrOp::Construct {
            elements: vec![ValueId(elem); usize::from(lanes)],
        },
    )
}

fn single_block_module(
    stage: ShaderStage,
    wave_size: WaveSize,
    workgroup_size: [u32; 3],
    bindings: Vec<uvr_shader_core::ResourceBinding>,
    instructions: Vec<IrInst>,
) -> IrModule {
    IrModule {
        stage,
        hw_stage: stage,
        wave_size,
        workgroup_size,
        entry_block: BlockId(0),
        bindings,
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

fn build_binding_zero_compute_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let texel_ty = vec_ty(4, ScalarType::F32);
    single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        [64, 1, 1],
        vec![
            fixed_binding(0, 0, ResourceKind::StorageBuffer),
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
            fixed_binding(3, 0, ResourceKind::StorageTexture),
        ],
        vec![
            val(0, u32_t, IrOp::Const { bits: 0 }),
            val(
                1,
                u32_t,
                IrOp::BufferLoad {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            ),
            val(
                2,
                IrType::Scalar(ScalarType::F32),
                IrOp::Convert { value: ValueId(1) },
            ),
            splat_vec(3, 2, ScalarType::F32, 2),
            splat_vec(4, 2, ScalarType::U32, 0),
            splat_vec(8, 3, ScalarType::U32, 0),
            val(
                5,
                texel_ty,
                IrOp::ImageSample {
                    texture: ResourceRef::Binding(0),
                    sampler: uvr_shader_core::SamplerRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(3),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            ),
            val(
                6,
                texel_ty,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(4),
                    sample: None,
                    lod: None,
                    coherent: false,
                },
            ),
            val(
                7,
                texel_ty,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(5),
                    rhs: ValueId(6),
                },
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                coords: ValueId(8),
                sample: None,
                value: ValueId(7),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::BufferStore {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(1),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::Return),
        ],
    )
}

#[test]
fn emits_compute_with_binding_zero_as_buffer_sampled_sampler_and_storage_texture() {
    let module = build_binding_zero_compute_module();
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("compute shader sharing binding 0 across all resource sets must emit");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    let mut sets: Vec<u32> = spv
        .annotations
        .iter()
        .filter_map(|inst| {
            if inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::DescriptorSet))
                && let Some(&Operand::LiteralBit32(set_idx)) = inst.operands.get(2)
            {
                Some(set_idx)
            } else {
                None
            }
        })
        .collect();
    sets.sort_unstable();
    assert_eq!(sets, vec![0, 1, 2, 3]);

    let body_ops = collect_body_ops(&bin.words);
    assert!(body_ops.contains(&Op::ImageSampleExplicitLod));
    assert!(body_ops.contains(&Op::ImageFetch));
    assert!(body_ops.contains(&Op::ImageWrite));
}

#[test]
fn emits_storage_only_image_load_and_store_on_same_binding_zero() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let texel_ty = vec_ty(4, ScalarType::F32);
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        [32, 1, 1],
        vec![fixed_binding(0, 0, ResourceKind::StorageTexture)],
        vec![
            val(0, u32_t, IrOp::Const { bits: 0 }),
            splat_vec(1, 2, ScalarType::U32, 0),
            val(
                2,
                texel_ty,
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
                value: ValueId(2),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::Return),
        ],
    );

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("storage-only image load and store on binding 0 must emit");
    };
    validate_spirv(&bin.words);
    let body_ops = collect_body_ops(&bin.words);
    assert!(body_ops.contains(&Op::ImageRead));
    assert!(body_ops.contains(&Op::ImageWrite));
}

fn gather_insts() -> Vec<uvr_shader_core::IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let uv_ty = vec_ty(2, ScalarType::F32);
    let texel_ty = vec_ty(4, ScalarType::F32);
    vec![
        val(0, u32_t, IrOp::Const { bits: 0 }),
        val(
            1,
            u32_t,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(2, bool_t, IrOp::Const { bits: 1 }),
        val(3, f32_t, IrOp::Convert { value: ValueId(1) }),
        val(
            4,
            uv_ty,
            IrOp::Construct {
                elements: vec![ValueId(3), ValueId(3)],
            },
        ),
        val(
            5,
            texel_ty,
            IrOp::ImageGather {
                texture: ResourceRef::Binding(0),
                sampler: uvr_shader_core::SamplerRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(4),
                component: 1,
                dref: None,
                offset: ImageOffset::Const([1, -2]),
            },
        ),
        val(
            6,
            texel_ty,
            IrOp::ImageGather {
                texture: ResourceRef::Binding(0),
                sampler: uvr_shader_core::SamplerRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(4),
                component: 0,
                dref: None,
                offset: ImageOffset::None,
            },
        ),
    ]
}

fn atomic_tail_insts() -> Vec<uvr_shader_core::IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    vec![
        val(
            7,
            f32_t,
            IrOp::Extract {
                vector: ValueId(5),
                index: 0,
            },
        ),
        val(
            8,
            f32_t,
            IrOp::Extract {
                vector: ValueId(6),
                index: 0,
            },
        ),
        val(
            9,
            f32_t,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(7),
                rhs: ValueId(8),
            },
        ),
        val(10, u32_t, IrOp::Bitcast { value: ValueId(9) }),
        val(
            11,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::Add,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(10),
                predicate: None,
            },
        ),
        val(
            13,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Compare {
                predicate: uvr_shader_core::ComparePredicate::Ne,
                lhs: ValueId(11),
                rhs: ValueId(0),
            },
        ),
        val(
            12,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::SMax,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(11),
                predicate: Some(ValueId(13)),
            },
        ),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(0),
            value: ValueId(12),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]
}

fn build_gather_and_atomic_module() -> IrModule {
    let mut instructions = gather_insts();
    instructions.extend(atomic_tail_insts());
    single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave64,
        [64, 1, 1],
        vec![
            fixed_binding(0, 0, ResourceKind::StorageBuffer),
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        instructions,
    )
}

#[test]
fn emits_image_gather_with_and_without_const_offset_and_buffer_atomics() {
    let module = build_gather_and_atomic_module();
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("image gather and buffer atomics under wave64 emulation must emit");
    };
    validate_spirv(&bin.words);
    let body_ops = collect_body_ops(&bin.words);
    assert_eq!(
        body_ops.iter().filter(|&&op| op == Op::ImageGather).count(),
        4
    );
    assert!(body_ops.contains(&Op::AtomicIAdd));
    assert!(body_ops.contains(&Op::AtomicSMax));
    assert!(body_ops.contains(&Op::Phi));
}

#[test]
fn emits_vertex_ubyte_unpack_convert_and_clamp_sequence() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let ops = vec![
        val(0, u32_t, IrOp::Const { bits: 0 }),
        val(
            1,
            u32_t,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                coherent: false,
            },
        ),
        val(2, u32_t, IrOp::Const { bits: 8 }),
        val(3, u32_t, IrOp::Const { bits: 0xFF }),
        val(
            4,
            u32_t,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(1),
                rhs: ValueId(2),
            },
        ),
        val(
            5,
            u32_t,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: ValueId(4),
                rhs: ValueId(3),
            },
        ),
        val(6, f32_t, IrOp::Convert { value: ValueId(5) }),
        val(
            7,
            f32_t,
            IrOp::Unary {
                op: UnaryOp::Saturate,
                value: ValueId(6),
            },
        ),
        splat_vec(8, 4, ScalarType::F32, 7),
        void_op(IrOp::StoreOutput {
            location: 0,
            value: ValueId(8),
            predicate: None,
        }),
        void_op(IrOp::Return),
    ];
    let module = single_block_module(
        ShaderStage::Vertex,
        WaveSize::Wave32,
        [1, 1, 1],
        vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)],
        ops,
    );

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("vertex ubyte convert and clamp sequence must emit");
    };
    validate_spirv(&bin.words);
    let body_ops = collect_body_ops(&bin.words);
    assert!(body_ops.contains(&Op::ShiftRightLogical));
    assert!(body_ops.contains(&Op::BitwiseAnd));
    assert!(body_ops.contains(&Op::ConvertUToF));
}

#[test]
fn emits_vec4_fragment_input_load_with_extract_for_vintrp_interface() {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let load = IrOp::LoadInput {
        location: 0,
        interpolation: uvr_shader_core::InterpolationMode::Smooth,
    };
    let extract = IrOp::Extract {
        vector: ValueId(0),
        index: 1,
    };
    let construct = IrOp::Construct {
        elements: vec![ValueId(1); 4],
    };
    let store = IrOp::StoreOutput {
        location: 0,
        value: ValueId(2),
        predicate: None,
    };
    let module = single_block_module(
        ShaderStage::Fragment,
        WaveSize::Wave32,
        [1, 1, 1],
        Vec::new(),
        vec![
            val(0, vec4_f32, load),
            val(1, f32_t, extract),
            val(2, vec4_f32, construct),
            void_op(store),
            void_op(IrOp::Return),
        ],
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("vec4 fragment input shader must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    assert!(spv.functions[0].blocks[0].instructions.iter().any(|i| {
        i.class.opcode == Op::CompositeExtract
            && i.operands.get(1) == Some(&Operand::LiteralBit32(1))
    }));
}
