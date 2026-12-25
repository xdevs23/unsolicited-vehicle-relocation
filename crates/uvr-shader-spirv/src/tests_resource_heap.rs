// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use rspirv::binary::parse_words;
use rspirv::dr::{Loader, Module, Operand};
use spirv::{Capability, Decoration, Op};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, BuiltInKind, GLOBAL_VA_TABLE_DESCRIPTOR_SET, IndexUniformity,
    IrBlock, IrInst, IrModule, IrOp, IrType, LoweringFeatureFlags, LoweringTarget,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STRIDE_BINDING,
    ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderError,
    ShaderStage, SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::register;

pub(crate) fn target_with(
    features: LoweringFeatureFlags,
    subgroup_size: u32,
    max_sg: u32,
) -> LoweringTarget {
    LoweringTarget {
        subgroup_size,
        subgroup_min_size: Some(subgroup_size),
        subgroup_max_size: Some(max_sg),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 32_768,
        max_uniform_buffer_bytes: 65_536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features,
    }
}

pub(crate) fn emit_module(
    module: &IrModule,
    target: &LoweringTarget,
) -> Result<Vec<u32>, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must be registered");
    };
    emitter.emit(module, target).map(|spv| spv.words)
}

pub(crate) fn parse_module(words: &[u32]) -> Module {
    let mut loader = Loader::new();
    if let Err(err) = parse_words(words, &mut loader) {
        panic!("emitted SPIR-V failed to parse: {err:?}");
    }
    loader.module()
}

pub(crate) fn has_capability(module: &Module, cap: Capability) -> bool {
    module
        .capabilities
        .iter()
        .any(|inst| inst.operands.first() == Some(&Operand::Capability(cap)))
}

pub(crate) fn has_extension(module: &Module, name: &str) -> bool {
    module
        .extensions
        .iter()
        .any(|inst| inst.operands.first() == Some(&Operand::LiteralString(String::from(name))))
}

pub(crate) fn count_descriptor_vars(module: &Module, set: u32, binding: u32) -> usize {
    let mut sets = HashSet::new();
    let mut bindings = HashSet::new();
    for inst in &module.annotations {
        if inst.class.opcode != Op::Decorate {
            continue;
        }
        let Some(Operand::IdRef(target)) = inst.operands.first() else {
            continue;
        };
        match (inst.operands.get(1), inst.operands.get(2)) {
            (
                Some(&Operand::Decoration(Decoration::DescriptorSet)),
                Some(&Operand::LiteralBit32(s)),
            ) if s == set => {
                sets.extend([*target]);
            }
            (Some(&Operand::Decoration(Decoration::Binding)), Some(&Operand::LiteralBit32(b)))
                if b == binding =>
            {
                bindings.extend([*target]);
            }
            _ => {}
        }
    }
    sets.intersection(&bindings).count()
}

pub(crate) fn non_uniform_count(module: &Module) -> usize {
    module
        .annotations
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::NonUniform))
        })
        .count()
}

pub(crate) fn inst(id: Option<u32>, ty: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: id.map(ValueId),
        result_type: ty,
        op,
    }
}

pub(crate) fn heap_buffer_compute_module(
    uniformity: IndexUniformity,
    wave_size: WaveSize,
) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let idx = ResourceRef::Heap {
        index: ValueId(0),
        uniformity,
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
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
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    u32_t,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                ),
                inst(Some(1), u32_t, IrOp::Const { bits: 0 }),
                inst(
                    Some(2),
                    u32_t,
                    IrOp::BufferStride {
                        buffer: idx,
                        fallback_stride: 16,
                    },
                ),
                inst(
                    Some(3),
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: idx,
                        byte_offset: ValueId(2),
                        coherent: false,
                    },
                ),
                inst(
                    Some(4),
                    u32_t,
                    IrOp::BufferAtomic {
                        op: AtomicOp::Add,
                        buffer: idx,
                        byte_offset: ValueId(1),
                        value: ValueId(3),
                        predicate: None,
                    },
                ),
                inst(
                    Some(5),
                    u32_t,
                    IrOp::BufferAtomicCompareExchange {
                        buffer: idx,
                        byte_offset: ValueId(1),
                        comparator: ValueId(4),
                        value: ValueId(3),
                        predicate: None,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::BufferStore {
                        buffer: idx,
                        byte_offset: ValueId(2),
                        value: ValueId(5),
                        predicate: None,
                        coherent: false,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_resource_heap_buffers_strides_atomics_and_wave64_emulation() {
    let target = target_with(LoweringFeatureFlags::all(), 32, 32);
    let Ok(words) = emit_module(
        &heap_buffer_compute_module(IndexUniformity::NonUniform, WaveSize::Wave64),
        &target,
    ) else {
        panic!("wave64 emulated non-uniform resource heap buffer module must emit");
    };
    let parsed = parse_module(&words);
    assert!(has_extension(&parsed, "SPV_EXT_descriptor_indexing"));
    assert!(has_capability(&parsed, Capability::RuntimeDescriptorArray));
    assert!(has_capability(
        &parsed,
        Capability::StorageBufferArrayDynamicIndexing
    ));
    assert!(has_capability(
        &parsed,
        Capability::StorageBufferArrayNonUniformIndexing
    ));
    assert!(has_capability(&parsed, Capability::ShaderNonUniform));
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING
        ),
        1
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING
        ),
        1
    );
    assert!(non_uniform_count(&parsed) >= 4);
    assert_eq!(parsed.functions[0].blocks.len(), 1);
    assert!(parsed.functions.iter().any(|f| {
        f.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == Op::ArrayLength)
    }));
}
