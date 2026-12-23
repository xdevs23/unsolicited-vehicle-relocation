// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use rspirv::binary::parse_words;
use rspirv::dr::{Instruction, Loader, Operand};
use spirv::{Capability, Decoration, Op, Word};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, EmissionErrorKind, ImageDim, ImageSampleLod, IndexUniformity, IrBlock,
    IrInst, IrModule, IrOp, IrType, LoweringFeatureFlags, LoweringTarget, ResourceBinding,
    ResourceKind, ResourceRef, RootArgumentKind, RootArgumentLayout, SAMPLER_HEAP_BINDING,
    SAMPLER_HEAP_DESCRIPTOR_SET, SamplerRef, ScalarType, ShaderError, ShaderStage,
    SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::register;

fn target_with_features(features: LoweringFeatureFlags) -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(32),
        subgroup_max_size: Some(64),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 32768,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features,
    }
}

fn emit_module(module: &IrModule, target: &LoweringTarget) -> Result<Vec<u32>, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    emitter.emit(module, target).map(|spv| spv.words)
}

fn sampler_heap_module(uniformity: IndexUniformity) -> IrModule {
    let vec2_f32 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(
                SAMPLER_HEAP_DESCRIPTOR_SET,
                SAMPLER_HEAP_BINDING,
                ResourceKind::SamplerHeap,
                BindingCount::Unbounded,
            ),
        ],
        root_argument_layout: RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: false,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 2,
            },
        ]),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::LoadRootConstant {
                        parameter: 1,
                        dword: 0,
                    },
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: vec2_f32,
                    op: IrOp::Const { bits: 0 },
                },
                IrInst {
                    result: Some(ValueId(2)),
                    result_type: vec4_f32,
                    op: IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: SamplerRef::Heap {
                            index: ValueId(0),
                            uniformity,
                        },
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                        min_lod: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::StoreOutput {
                        location: 0,
                        value: ValueId(2),
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    }
}

fn parse_module(words: &[u32]) -> rspirv::dr::Module {
    let mut loader = Loader::new();
    assert!(parse_words(words, &mut loader).is_ok());
    loader.module()
}

fn has_capability(module: &rspirv::dr::Module, cap: Capability) -> bool {
    module
        .capabilities
        .iter()
        .any(|inst| inst.operands == [Operand::Capability(cap)])
}

fn non_uniform_decorated_ids(module: &rspirv::dr::Module) -> HashSet<Word> {
    let mut ids = HashSet::new();
    for inst in &module.annotations {
        if inst.class.opcode == Op::Decorate
            && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::NonUniform))
            && let Some(Operand::IdRef(target)) = inst.operands.first()
        {
            ids.extend([*target]);
        }
    }
    ids
}

fn id_ref_operand(inst: &Instruction, idx: usize) -> Word {
    match inst.operands.get(idx) {
        Some(Operand::IdRef(id)) => *id,
        other => panic!("expected IdRef at operand {idx}, got {other:?}"),
    }
}

#[test]
fn emits_draw_uniform_and_non_uniform_sampler_heap_capabilities_and_decorations() {
    let target = target_with_features(LoweringFeatureFlags::all());

    let Ok(uniform_words) =
        emit_module(&sampler_heap_module(IndexUniformity::DrawUniform), &target)
    else {
        panic!("draw-uniform sampler heap module must emit");
    };
    let uniform_mod = parse_module(&uniform_words);
    assert!(has_capability(
        &uniform_mod,
        Capability::RuntimeDescriptorArray
    ));
    assert!(has_capability(
        &uniform_mod,
        Capability::SampledImageArrayDynamicIndexing
    ));
    assert!(!has_capability(&uniform_mod, Capability::ShaderNonUniform));
    assert!(
        uniform_mod
            .types_global_values
            .iter()
            .any(|inst| inst.class.opcode == Op::TypeRuntimeArray)
    );
    assert!(non_uniform_decorated_ids(&uniform_mod).is_empty());

    let Ok(non_uniform_words) =
        emit_module(&sampler_heap_module(IndexUniformity::NonUniform), &target)
    else {
        panic!("non-uniform sampler heap module must emit");
    };
    let non_uniform_mod = parse_module(&non_uniform_words);
    assert!(has_capability(
        &non_uniform_mod,
        Capability::RuntimeDescriptorArray
    ));
    assert!(has_capability(
        &non_uniform_mod,
        Capability::ShaderNonUniform
    ));
    assert!(has_capability(
        &non_uniform_mod,
        Capability::SampledImageArrayNonUniformIndexing
    ));

    let mut by_result: HashMap<Word, &Instruction> = HashMap::new();
    let mut sample_inst: Option<&Instruction> = None;
    for func in &non_uniform_mod.functions {
        for block in &func.blocks {
            for inst in &block.instructions {
                if let Some(res_id) = inst.result_id {
                    let prev = by_result.insert(res_id, inst);
                    assert!(prev.is_none());
                }
                if inst.class.opcode == Op::ImageSampleImplicitLod {
                    sample_inst = Some(inst);
                }
            }
        }
    }
    let Some(sample_inst) = sample_inst else {
        panic!("OpImageSampleImplicitLod must be emitted");
    };
    let sampled_img_id = id_ref_operand(sample_inst, 0);
    let Some(sampled_img_inst) = by_result.get(&sampled_img_id).copied() else {
        panic!("OpSampledImage definition must exist");
    };
    assert_eq!(sampled_img_inst.class.opcode, Op::SampledImage);
    let sampler_load_id = id_ref_operand(sampled_img_inst, 1);
    let Some(sampler_load_inst) = by_result.get(&sampler_load_id).copied() else {
        panic!("sampler OpLoad definition must exist");
    };
    assert_eq!(sampler_load_inst.class.opcode, Op::Load);
    let access_chain_id = id_ref_operand(sampler_load_inst, 0);
    let Some(access_chain_inst) = by_result.get(&access_chain_id).copied() else {
        panic!("sampler heap OpAccessChain definition must exist");
    };
    assert_eq!(access_chain_inst.class.opcode, Op::AccessChain);
    let index_id = id_ref_operand(access_chain_inst, 1);

    let decorated = non_uniform_decorated_ids(&non_uniform_mod);
    assert!(decorated.contains(&sampled_img_id));
    assert!(decorated.contains(&sampler_load_id));
    assert!(decorated.contains(&access_chain_id));
    assert!(decorated.contains(&index_id));
}

#[test]
fn rejects_sampler_heap_without_feature_flag_invalid_root_param_and_mixed_root_constants() {
    let mut no_heap = LoweringFeatureFlags::all();
    no_heap.remove(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING);
    let err = emit_module(
        &sampler_heap_module(IndexUniformity::DrawUniform),
        &target_with_features(no_heap),
    );
    assert_eq!(
        err,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedSamplerHeapIndexing,
        })
    );

    let mut bad_rc = sampler_heap_module(IndexUniformity::DrawUniform);
    bad_rc.blocks[0].instructions[0].op = IrOp::LoadRootConstant {
        parameter: 1,
        dword: 2,
    };
    let rc_err = emit_module(&bad_rc, &target_with_features(LoweringFeatureFlags::all()));
    assert_eq!(
        rc_err,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::InvalidRootConstantBinding {
                parameter: 1,
                dword: 2,
            },
        })
    );

    let mut mixed_rc = sampler_heap_module(IndexUniformity::DrawUniform);
    mixed_rc.bindings.push(ResourceBinding::new(
        0,
        0,
        ResourceKind::RootConstants {
            num_32bit_values: 4,
        },
        BindingCount::Fixed(1),
    ));
    let mixed_err = emit_module(
        &mixed_rc,
        &target_with_features(LoweringFeatureFlags::all()),
    );
    assert_eq!(
        mixed_err,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::ConflictingRootConstantBindings,
        })
    );
}
