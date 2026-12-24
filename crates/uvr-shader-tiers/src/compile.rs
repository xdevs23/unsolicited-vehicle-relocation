// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::{
    CompiledShaderStage, GfxError, GpuFeatureFlags, ImageComponentType, ImageViewKind,
    InputElementSummary, PipelineErrorKind, PipelineKind, PipelineStateDescriptor,
    RootArgumentLayout, ShaderStage, StageBytecodeRef,
};
use uvr_shader_core::{
    DecodedContainer, IrModule, IrOp, LoweringProfile, RectListVaryingDesc, ResourceBinding,
    ResourceRef, ShaderError, ShaderStageTools, VertexInputSemantic,
};

pub use crate::layout_desc::{LayoutHeapCaps, build_pipeline_layout_desc};
use crate::rectlist_stage::{extract_ps_flat_inputs, extract_vs_outputs};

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
    pub vs_outputs: Vec<RectListVaryingDesc>,
    pub ps_flat_inputs: Vec<u32>,
    pub workgroup_size: [u32; 3],
    pub uses_heap_guest_address: bool,
}

pub fn decode_stage_container(
    tools: &ShaderStageTools,
    bytes: &[u8],
) -> Result<DecodedContainer, Option<ShaderError>> {
    let mut last_decode_err = None;
    for decoder in &tools.decoders {
        match decoder.decode(bytes) {
            Ok(container) => return Ok(container),
            Err(err) => last_decode_err = Some(err),
        }
    }
    Err(last_decode_err)
}

pub fn lift_stage(
    tools: &ShaderStageTools,
    stage_ref: StageBytecodeRef<'_>,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<LiftedStageEntry, GfxError> {
    let container = decode_stage_container(tools, stage_ref.bytes).map_err(|decode_err| {
        eprintln!(
            "uvr-shader-tiers: decode failed stage={:?} digest={} len={} err={decode_err:?}",
            stage_ref.stage,
            stage_ref.digest,
            stage_ref.bytes.len(),
        );
        GfxError::PipelineFailed {
            reason: PipelineErrorKind::ShaderCompilationFailed {
                stage: stage_ref.stage,
            },
        }
    })?;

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

    let uses_heap_guest_address = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .any(|inst| {
            matches!(
                inst.op,
                IrOp::BufferGuestAddress {
                    buffer: ResourceRef::Heap { .. }
                }
            )
        });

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
        vs_outputs: extract_vs_outputs(module),
        ps_flat_inputs: extract_ps_flat_inputs(module),
        workgroup_size: module.workgroup_size,
        uses_heap_guest_address,
    })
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
