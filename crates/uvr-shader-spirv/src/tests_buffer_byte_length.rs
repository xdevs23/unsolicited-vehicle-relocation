// SPDX-License-Identifier: MIT

use rspirv::dr::{Module, Operand};
use spirv::{Op, StorageClass};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BuiltInKind, GLOBAL_VA_TABLE_DESCRIPTOR_SET, ImageDim,
    IndexUniformity, IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
    verify_module,
};

use crate::tests_compute_audit::validate_spirv;
use crate::tests_resource_heap::{
    count_descriptor_vars, emit_module, inst, parse_module, target_with,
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

fn compute_module(
    wave_size: WaveSize,
    bindings: Vec<ResourceBinding>,
    blocks: Vec<IrBlock>,
) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

#[test]
fn buffer_byte_length_emits_array_length_for_binding_and_resource_heap() {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let void_ty = IrType::Void;
    let bindings = vec![
        ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(0, 1, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapBuffers,
            BindingCount::Unbounded,
        ),
        ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING,
            ResourceKind::ResourceHeapStrideTable,
            BindingCount::Fixed(1),
        ),
    ];
    for (wave_size, max_sub, uniformity) in [
        (WaveSize::Wave32, 64, IndexUniformity::DrawUniform),
        (WaveSize::Wave32, 64, IndexUniformity::NonUniform),
        (WaveSize::Wave64, 32, IndexUniformity::NonUniform),
    ] {
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
                inst(
                    Some(1),
                    u32_ty,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                ),
                inst(
                    Some(2),
                    u32_ty,
                    IrOp::BufferByteLength {
                        buffer: ResourceRef::Binding(0),
                    },
                ),
                inst(
                    Some(3),
                    u32_ty,
                    IrOp::BufferByteLength {
                        buffer: ResourceRef::Heap {
                            index: ValueId(1),
                            uniformity,
                        },
                    },
                ),
                inst(
                    Some(4),
                    u32_ty,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(2),
                        rhs: ValueId(3),
                    },
                ),
                inst(
                    None,
                    void_ty,
                    IrOp::BufferStore {
                        buffer: ResourceRef::Binding(1),
                        byte_offset: ValueId(0),
                        value: ValueId(4),
                        predicate: None,
                        coherent: false,
                    },
                ),
                inst(None, void_ty, IrOp::Return),
            ],
        }];
        let module = compute_module(wave_size, bindings.clone(), blocks);
        assert_eq!(verify_module(&module), Ok(()));
        for features in [
            LoweringFeatureFlags::all(),
            LoweringFeatureFlags::all()
                - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
        ] {
            let target = target_with(features, 32, max_sub);
            let words = match emit_module(&module, &target) {
                Ok(words) => words,
                Err(err) => panic!("BufferByteLength must emit, got {err}"),
            };
            let parsed = parse_module(&words);
            assert!(count_op(&parsed, Op::ArrayLength) >= 2);
            assert_eq!(
                count_descriptor_vars(
                    &parsed,
                    RESOURCE_HEAP_STORAGE_BUFFER_SET,
                    RESOURCE_HEAP_BINDING
                ),
                1
            );
        }
    }
}

fn append_heap_uav_store_and_query(
    insts: &mut Vec<uvr_shader_core::IrInst>,
    first_id: u32,
    zero: ValueId,
    store_index: ValueId,
    query_index: ValueId,
    uniformity: IndexUniformity,
) {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let size_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let texel_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let void_ty = IrType::Void;
    let coord = ValueId(first_id);
    let texel = ValueId(first_id + 1);
    let queried = ValueId(first_id + 2);
    let height = ValueId(first_id + 3);
    insts.extend([
        inst(
            Some(coord.0),
            coord_ty,
            IrOp::Construct {
                elements: vec![zero, zero],
            },
        ),
        inst(Some(texel.0), texel_ty, IrOp::Const { bits: 0 }),
        inst(
            None,
            void_ty,
            IrOp::ImageStore {
                texture: ResourceRef::Heap {
                    index: store_index,
                    uniformity,
                },
                dim: ImageDim::D2,
                coords: coord,
                sample: None,
                value: texel,
                predicate: None,
                coherent: false,
            },
        ),
        inst(
            Some(queried.0),
            size_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Heap {
                    index: query_index,
                    uniformity,
                },
                dim: ImageDim::D2,
                lod: zero,
            },
        ),
        inst(
            Some(height.0),
            u32_ty,
            IrOp::Extract {
                vector: queried,
                index: 1,
            },
        ),
        inst(
            None,
            void_ty,
            IrOp::BufferStore {
                buffer: ResourceRef::Binding(0),
                byte_offset: zero,
                value: height,
                predicate: None,
                coherent: false,
            },
        ),
        inst(None, void_ty, IrOp::Return),
    ]);
}

fn select_heap_uav_blocks() -> Vec<IrBlock> {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    let mut insts = vec![
        inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
        inst(Some(1), u32_ty, IrOp::Const { bits: 3 }),
        inst(Some(2), u32_ty, IrOp::Const { bits: 5 }),
        inst(Some(3), bool_ty, IrOp::Const { bits: 1 }),
        inst(
            Some(4),
            u32_ty,
            IrOp::Select {
                cond: ValueId(3),
                if_true: ValueId(1),
                if_false: ValueId(2),
            },
        ),
    ];
    append_heap_uav_store_and_query(
        &mut insts,
        5,
        ValueId(0),
        ValueId(4),
        ValueId(1),
        IndexUniformity::DrawUniform,
    );
    vec![IrBlock {
        id: BlockId(0),
        instructions: insts,
    }]
}

fn dynamic_heap_uav_blocks() -> Vec<IrBlock> {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let mut insts = vec![
        inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
        inst(Some(1), u32_ty, IrOp::Const { bits: 7 }),
        inst(
            Some(2),
            u32_ty,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        ),
        inst(
            Some(3),
            u32_ty,
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args: vec![ValueId(2)],
            },
        ),
        inst(
            Some(4),
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(3),
                rhs: ValueId(1),
            },
        ),
        inst(
            Some(5),
            u32_ty,
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args: vec![ValueId(2)],
            },
        ),
        inst(
            Some(6),
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: ValueId(5),
                rhs: ValueId(1),
            },
        ),
    ];
    append_heap_uav_store_and_query(
        &mut insts,
        7,
        ValueId(0),
        ValueId(4),
        ValueId(6),
        IndexUniformity::NonUniform,
    );
    vec![IrBlock {
        id: BlockId(0),
        instructions: insts,
    }]
}

#[test]
fn heap_uav_query_size_through_select_and_equivalent_dynamic_index_uses_storage_set() {
    let bindings = vec![
        ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        ),
    ];
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    for (name, blocks) in [
        ("select", select_heap_uav_blocks()),
        ("dynamic", dynamic_heap_uav_blocks()),
    ] {
        let module = compute_module(WaveSize::Wave32, bindings.clone(), blocks);
        assert_eq!(verify_module(&module), Ok(()));
        let words = match emit_module(&module, &target) {
            Ok(words) => words,
            Err(err) => panic!("{name} heap uav query must emit, got {err}"),
        };
        let parsed = parse_module(&words);
        assert_eq!(count_op(&parsed, Op::ImageQuerySize), 1, "{name}");
        assert_eq!(count_op(&parsed, Op::ImageQuerySizeLod), 0, "{name}");
        assert_eq!(
            count_descriptor_vars(
                &parsed,
                RESOURCE_HEAP_STORAGE_IMAGE_SET,
                RESOURCE_HEAP_BINDING
            ),
            1,
            "{name}"
        );
        assert_eq!(
            count_descriptor_vars(
                &parsed,
                RESOURCE_HEAP_SAMPLED_IMAGE_SET,
                RESOURCE_HEAP_BINDING
            ),
            0,
            "{name}"
        );
    }
}

#[test]
fn buffer_byte_length_disqualifies_uniform_buffer_and_emits_array_length() {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let void_ty = IrType::Void;
    let bindings = vec![
        ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(0, 1, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
    ];
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
            inst(
                Some(1),
                u32_ty,
                IrOp::BufferLoad {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            ),
            inst(
                Some(2),
                u32_ty,
                IrOp::BufferByteLength {
                    buffer: ResourceRef::Binding(0),
                },
            ),
            inst(
                Some(3),
                u32_ty,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(1),
                    rhs: ValueId(2),
                },
            ),
            inst(
                None,
                void_ty,
                IrOp::BufferStore {
                    buffer: ResourceRef::Binding(1),
                    byte_offset: ValueId(0),
                    value: ValueId(3),
                    predicate: None,
                    coherent: false,
                },
            ),
            inst(None, void_ty, IrOp::Return),
        ],
    }];
    let module = compute_module(WaveSize::Wave32, bindings, blocks);
    assert_eq!(verify_module(&module), Ok(()));
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    let words = match emit_module(&module, &target) {
        Ok(words) => words,
        Err(err) => panic!("UniformBuffer with BufferByteLength must emit, got {err}"),
    };
    validate_spirv(&words);
    let parsed = parse_module(&words);
    assert_eq!(count_op(&parsed, Op::ArrayLength), 1);
    let has_uniform_var = parsed.types_global_values.iter().any(|i| {
        i.class.opcode == Op::Variable
            && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Uniform))
    });
    assert!(!has_uniform_var, "binding 0 must stay StorageBuffer");
    let has_device_limit_const = parsed.types_global_values.iter().any(|i| {
        i.class.opcode == Op::Constant
            && i.operands.first() == Some(&Operand::LiteralBit32(target.max_uniform_buffer_bytes))
    });
    assert!(
        !has_device_limit_const,
        "must not emit max_uniform_buffer_bytes constant"
    );
}
