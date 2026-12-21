// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, CompiledShaderStage,
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError,
    GpuFeatureFlags, ImageComponentType, ImageViewKind, InputElementSummary, PipelineErrorKind,
    PipelineKind, PipelineLayoutDesc, PipelineStageMask, PipelineStateDescriptor,
    RootArgumentLayout, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, ShaderStage,
    StageBytecodeRef, sampler_heap_stage_mask,
};
use uvr_shader_core::{
    BindingCount, IrModule, LoweringProfile, LoweringTarget, ResourceBinding, ResourceKind,
    ShaderStageTools, VertexInputSemantic,
};

pub fn validate_graphics_stages(
    desc: &PipelineStateDescriptor,
    stages: &[StageBytecodeRef<'_>],
    features: GpuFeatureFlags,
) -> Result<bool, GfxError> {
    let is_mesh = match desc.kind {
        PipelineKind::Mesh => {
            if !features.contains(GpuFeatureFlags::MESH_SHADERS) {
                return Err(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::UnsupportedShaderStage {
                        stage: ShaderStage::Mesh,
                    },
                });
            }
            true
        }
        PipelineKind::Graphics => false,
        PipelineKind::Compute => {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::Compute,
                },
            });
        }
    };
    for &(req_stage, req_digest) in &desc.stage_digests {
        if !stages
            .iter()
            .any(|s| s.stage == req_stage && s.digest == req_digest)
        {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::MissingRequiredStage { stage: req_stage },
            });
        }
    }
    if is_mesh {
        return validate_mesh_stages(stages, features).map(|()| false);
    }
    if !stages.iter().any(|s| s.stage == ShaderStage::Vertex) {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Vertex,
            },
        });
    }
    Ok(stages
        .iter()
        .all(|s| matches!(s.stage, ShaderStage::Vertex | ShaderStage::Fragment)))
}

fn validate_mesh_stages(
    stages: &[StageBytecodeRef<'_>],
    features: GpuFeatureFlags,
) -> Result<(), GfxError> {
    let mut has_mesh = false;
    for stage in stages {
        match stage.stage {
            ShaderStage::Mesh => has_mesh = true,
            ShaderStage::Task if !features.contains(GpuFeatureFlags::TASK_SHADERS) => {
                return Err(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::UnsupportedShaderStage {
                        stage: ShaderStage::Task,
                    },
                });
            }
            ShaderStage::Task | ShaderStage::Fragment => {}
            other => {
                return Err(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::UnsupportedShaderStage { stage: other },
                });
            }
        }
    }
    if !has_mesh {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Mesh,
            },
        });
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct LiftedStageEntry {
    pub module: IrModule,
    pub vertex_inputs: Vec<VertexInputSemantic>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledStageEntry {
    pub stage: CompiledShaderStage,
    pub bindings: Vec<ResourceBinding>,
    pub root_push_constant_bytes: u32,
    pub image_component_types: BTreeMap<(u32, u32), ImageComponentType>,
    pub image_view_kinds: BTreeMap<(u32, u32), ImageViewKind>,
    pub vertex_inputs: Vec<VertexInputSemantic>,
    pub workgroup_size: [u32; 3],
}

pub fn lift_stage(
    tools: &ShaderStageTools,
    stage_ref: StageBytecodeRef<'_>,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<LiftedStageEntry, GfxError> {
    let mut decoded = None;
    let mut last_decode_err = None;
    for decoder in &tools.decoders {
        match decoder.decode(stage_ref.bytes) {
            Ok(container) => {
                decoded = Some(container);
                break;
            }
            Err(err) => {
                last_decode_err = Some(err);
            }
        }
    }
    let Some(container) = decoded else {
        eprintln!(
            "uvr-shader-tiers: decode failed stage={:?} digest={} len={} err={:?}",
            stage_ref.stage,
            stage_ref.digest,
            stage_ref.bytes.len(),
            last_decode_err
        );
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::ShaderCompilationFailed {
                stage: stage_ref.stage,
            },
        });
    };

    let module = tools.lifter.lift(&container, root_layout).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: lift failed stage={:?} digest={} err={err}",
            stage_ref.stage, stage_ref.digest
        );
        GfxError::PipelineFailed {
            reason: PipelineErrorKind::ShaderCompilationFailed {
                stage: stage_ref.stage,
            },
        }
    })?;

    Ok(LiftedStageEntry {
        module,
        vertex_inputs: container.register_contract.vertex_inputs,
    })
}

pub fn emit_stage_with_profile(
    tools: &ShaderStageTools,
    profile: &LoweringProfile,
    stage_ref: StageBytecodeRef<'_>,
    module: &IrModule,
    vertex_inputs: Vec<VertexInputSemantic>,
) -> Result<CompiledStageEntry, GfxError> {
    let spv = tools
        .emitter
        .emit_with_profile(module, profile)
        .map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: emit failed stage={:?} digest={} err={err}",
                stage_ref.stage, stage_ref.digest
            );
            GfxError::PipelineFailed {
                reason: PipelineErrorKind::ShaderCompilationFailed {
                    stage: stage_ref.stage,
                },
            }
        })?;

    if spv.stage != stage_ref.stage {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::StageMismatch {
                expected: stage_ref.stage,
                actual: spv.stage,
            },
        });
    }

    let root_push_constant_bytes = module
        .root_argument_layout
        .total_push_constant_dwords()
        .and_then(|dwords| dwords.checked_mul(4))
        .ok_or(GfxError::PipelineFailed {
            reason: PipelineErrorKind::ShaderCompilationFailed {
                stage: stage_ref.stage,
            },
        })?;

    Ok(CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: spv.stage,
            spirv_words: spv.words,
            entry_point: spv.entry_point,
            required_subgroup_size: spv.required_subgroup_size,
            require_full_subgroups: spv.require_full_subgroups,
        },
        bindings: module.bindings.clone(),
        root_push_constant_bytes,
        image_component_types: spv.image_component_types,
        image_view_kinds: spv.image_view_kinds,
        vertex_inputs,
        workgroup_size: module.workgroup_size,
    })
}

pub fn emit_stage(
    tools: &ShaderStageTools,
    target: &LoweringTarget,
    stage_ref: StageBytecodeRef<'_>,
    module: &IrModule,
    vertex_inputs: Vec<VertexInputSemantic>,
) -> Result<CompiledStageEntry, GfxError> {
    let profile = LoweringProfile::from_target(*target);
    emit_stage_with_profile(tools, &profile, stage_ref, module, vertex_inputs)
}

pub fn resolve_vertex_inputs(
    input_elements: &[InputElementSummary],
    vertex_strides: &[u32],
    vs_inputs: &[VertexInputSemantic],
) -> (Vec<InputElementSummary>, Vec<u32>) {
    if vs_inputs.is_empty() || input_elements.is_empty() {
        return (input_elements.to_vec(), vertex_strides.to_vec());
    }
    let mut slot_cursors: BTreeMap<u32, u32> = BTreeMap::new();
    let mut matched_slots: BTreeSet<u32> = BTreeSet::new();
    let mut matched = Vec::with_capacity(input_elements.len());

    for elem in input_elements {
        let cursor = slot_cursors.entry(elem.input_slot).or_insert(0);
        let resolved_offset = elem.aligned_byte_offset.unwrap_or(*cursor);
        if let Some(elem_size) = elem.format.byte_size() {
            *cursor = (*cursor).max(resolved_offset.saturating_add(elem_size));
        }
        if let Some(sem) = vs_inputs.iter().find(|sem| {
            sem.semantic_index == elem.semantic_index
                && sem.semantic_name.eq_ignore_ascii_case(&elem.semantic_name)
        }) {
            let mut resolved = elem.clone();
            resolved.aligned_byte_offset = Some(resolved_offset);
            resolved.shader_location = Some(sem.register);
            matched.push(resolved);
            matched_slots.extend([elem.input_slot]);
        }
    }

    let mut resolved_strides = vertex_strides.to_vec();
    for (slot, computed_stride) in slot_cursors {
        if matched_slots.contains(&slot)
            && let Ok(slot_idx) = usize::try_from(slot)
            && slot_idx >= resolved_strides.len()
        {
            resolved_strides.resize(slot_idx + 1, 0);
            resolved_strides[slot_idx] = computed_stride;
        }
    }
    (matched, resolved_strides)
}

fn binding_spec_for_resource(
    entry: &CompiledStageEntry,
    stage_mask: PipelineStageMask,
    binding: &ResourceBinding,
    mesh_shaders: bool,
    push_constant_bytes: &mut u32,
) -> Option<DescriptorBindingSpec> {
    let (set, slot, kind, count, stages, shape) = match binding.kind {
        ResourceKind::RootConstants { num_32bit_values } => {
            let bytes = num_32bit_values.max(1).saturating_mul(4);
            *push_constant_bytes = (*push_constant_bytes).max(bytes);
            return None;
        }
        ResourceKind::SamplerHeap => (
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            DescriptorBindingKind::Sampler,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            sampler_heap_stage_mask(mesh_shaders),
            DescriptorBindingShape::VariableUpdateAfterBind {
                max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            },
        ),
        ResourceKind::GlobalVaTable => (
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            DescriptorBindingKind::StorageBuffer,
            1,
            stage_mask,
            DescriptorBindingShape::Fixed,
        ),
        ResourceKind::BufferStrideTable => (
            BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            BUFFER_STRIDE_TABLE_BINDING,
            DescriptorBindingKind::StorageBuffer,
            1,
            stage_mask,
            DescriptorBindingShape::Fixed,
        ),
        other => {
            let kind = match other {
                ResourceKind::UniformBuffer => DescriptorBindingKind::UniformBuffer,
                ResourceKind::StorageBuffer => DescriptorBindingKind::StorageBuffer,
                ResourceKind::SampledTexture => DescriptorBindingKind::SampledTexture,
                ResourceKind::StorageTexture => DescriptorBindingKind::StorageTexture,
                ResourceKind::Sampler | ResourceKind::InlineSampler(_) => {
                    DescriptorBindingKind::Sampler
                }
                ResourceKind::RootConstants { .. }
                | ResourceKind::SamplerHeap
                | ResourceKind::GlobalVaTable
                | ResourceKind::BufferStrideTable => return None,
            };
            let count = match binding.count {
                BindingCount::Fixed(n) => n.max(1),
                BindingCount::Unbounded => 1,
            };
            (
                binding.set,
                binding.binding,
                kind,
                count,
                stage_mask,
                DescriptorBindingShape::Fixed,
            )
        }
    };
    let key = (set, slot);
    let is_image = matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    );
    let image_component_type = is_image
        .then(|| entry.image_component_types.get(&key).copied())
        .flatten();
    let image_view_kind = is_image
        .then(|| entry.image_view_kinds.get(&key).copied())
        .flatten();
    Some(DescriptorBindingSpec {
        set,
        binding: slot,
        kind,
        count,
        stages,
        shape,
        image_component_type,
        image_view_kind,
    })
}

pub fn build_pipeline_layout_desc(
    entries: &[&CompiledStageEntry],
    mesh_shaders: bool,
) -> Result<PipelineLayoutDesc, GfxError> {
    let mut bindings_map: BTreeMap<(u32, u32), DescriptorBindingSpec> = BTreeMap::new();
    let mut push_constant_bytes = 0u32;

    for entry in entries {
        push_constant_bytes = push_constant_bytes.max(entry.root_push_constant_bytes);
        let stage_mask = entry.stage.stage.to_stage_mask();
        for binding in &entry.bindings {
            let Some(spec) = binding_spec_for_resource(
                entry,
                stage_mask,
                binding,
                mesh_shaders,
                &mut push_constant_bytes,
            ) else {
                continue;
            };
            let key = (spec.set, spec.binding);
            if let Some(existing) = bindings_map.get_mut(&key) {
                let merged_component =
                    match (existing.image_component_type, spec.image_component_type) {
                        (Some(prev), Some(next)) => prev.merge(next),
                        (Some(prev), None) => Some(prev),
                        (None, Some(next)) => Some(next),
                        (None, None) => None,
                    };
                let component_conflict = existing.image_component_type.is_some()
                    && spec.image_component_type.is_some()
                    && merged_component.is_none();
                let view_kind_conflict = matches!(
                    (existing.image_view_kind, spec.image_view_kind),
                    (Some(prev), Some(next)) if prev != next
                );
                if existing.kind != spec.kind
                    || existing.count != spec.count
                    || existing.shape != spec.shape
                    || component_conflict
                    || view_kind_conflict
                {
                    return Err(GfxError::PipelineFailed {
                        reason: PipelineErrorKind::IncompatibleBindings {
                            set: spec.set,
                            binding: spec.binding,
                        },
                    });
                }
                existing.stages |= spec.stages;
                existing.image_component_type = merged_component;
                if existing.image_view_kind.is_none() {
                    existing.image_view_kind = spec.image_view_kind;
                }
            } else {
                bindings_map.extend([(key, spec)]);
            }
        }
    }

    Ok(PipelineLayoutDesc {
        bindings: bindings_map.into_values().collect(),
        push_constant_bytes,
    })
}
