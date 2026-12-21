// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, CompiledShaderStage,
    ContentDigest, DescriptorBindingKind, DescriptorBindingShape, DrawVariantKey,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError, GpuFeatureFlags,
    GraphicsDevice, InlineSamplerBinding, PipelineErrorKind, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineStateDescriptor, PipelineTier, RootArgumentLayout, ShaderStage,
    StageBytecodeRef, decode_resource_binding,
};
use uvr_shader_core::{
    IrModule, LoweringTarget, ResourceKind, ShaderStageTools, VertexInputSemantic,
};

use crate::cache::{PipelineMetadata, Tier2BuildTemplate};
use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{
    CompiledStageEntry, LiftedStageEntry, build_pipeline_layout_desc, emit_stage, lift_stage,
    resolve_vertex_inputs, validate_graphics_stages,
};
use crate::gpl_link::{GplLinkRequest, link_gpl_graphics};
use crate::inline_samplers::assign_pipeline_inline_samplers;
use crate::keys::{emitted_stage_cache_key, layout_cache_key, stage_cache_key};

pub struct BuiltPipeline {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
}

fn layout_uses_sampler_heap(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        matches!(
            b.shape,
            DescriptorBindingShape::VariableUpdateAfterBind { .. }
        )
    })
}

fn layout_uses_global_va_table(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && b.binding == GLOBAL_VA_TABLE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
    })
}

fn layout_uses_buffer_stride_table(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == BUFFER_STRIDE_TABLE_DESCRIPTOR_SET
            && b.binding == BUFFER_STRIDE_TABLE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
    })
}

struct StageSlotSummary {
    descriptor_slot_count: u32,
    sampler_slot_count: u32,
    table_slot_limits: Vec<(u32, u32)>,
    sampler_table_slot_limits: Vec<(u32, u32)>,
}

fn stage_slot_counts(
    entries: &[&CompiledStageEntry],
    root_layout: Option<&RootArgumentLayout>,
) -> StageSlotSummary {
    let mut descriptor_slot_count = 0u32;
    let mut sampler_slot_count = 0u32;
    let mut table_limits: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sampler_table_limits: BTreeMap<u32, u32> = BTreeMap::new();

    for entry in entries {
        for b in &entry.bindings {
            let next = b.binding.saturating_add(1);
            match b.kind {
                ResourceKind::RootConstants { .. }
                | ResourceKind::SamplerHeap
                | ResourceKind::GlobalVaTable
                | ResourceKind::BufferStrideTable => {}
                ResourceKind::InlineSampler(_) => {
                    if root_layout.is_none() {
                        sampler_slot_count = sampler_slot_count.max(next);
                    }
                }
                ResourceKind::Sampler => {
                    if b.set == 2 {
                        if let Some(layout) = root_layout {
                            if b.binding < layout.static_sampler_slot_end() {
                                sampler_slot_count = sampler_slot_count.max(next);
                            } else if let Some((param, slot)) =
                                layout.decode_sampler_binding(b.binding)
                            {
                                let cur = sampler_table_limits.entry(param).or_insert(0);
                                *cur = (*cur).max(slot.saturating_add(1));
                            }
                        } else {
                            sampler_slot_count = sampler_slot_count.max(next);
                            if let Some((param, slot)) = decode_resource_binding(b.binding) {
                                let cur = sampler_table_limits.entry(param).or_insert(0);
                                *cur = (*cur).max(slot.saturating_add(1));
                            }
                        }
                    } else if root_layout.is_none() {
                        sampler_slot_count = sampler_slot_count.max(next);
                    }
                }
                ResourceKind::UniformBuffer
                | ResourceKind::StorageBuffer
                | ResourceKind::SampledTexture
                | ResourceKind::StorageTexture => {
                    if let Some((param, slot)) = decode_resource_binding(b.binding) {
                        descriptor_slot_count = descriptor_slot_count.max(next);
                        if matches!(b.set, 0 | 1 | 3) {
                            let cur = table_limits.entry(param).or_insert(0);
                            *cur = (*cur).max(slot.saturating_add(1));
                        }
                    }
                }
            }
        }
    }

    StageSlotSummary {
        descriptor_slot_count,
        sampler_slot_count,
        table_slot_limits: table_limits.into_iter().collect(),
        sampler_table_slot_limits: sampler_table_limits.into_iter().collect(),
    }
}

pub struct PipelineBuilder<'a> {
    pub device: &'a dyn GraphicsDevice,
    pub tools: &'a ShaderStageTools,
    pub target: &'a LoweringTarget,
    pub gpl_active: bool,
    pub capture_tier2_template: bool,
    pub cache: &'a CacheStore,
}

type CompiledStageList = Vec<(ShaderStage, ContentDigest, CompiledStageEntry)>;

fn apply_vertex_input_semantics(
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    compiled_entries: &CompiledStageList,
) -> (Option<PipelineStateDescriptor>, Option<DrawVariantKey>) {
    let vs_inputs = compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Vertex)
        .map_or(&[][..], |(_, _, entry)| entry.vertex_inputs.as_slice());
    if vs_inputs.is_empty() || desc.input_elements.is_empty() {
        return (None, None);
    }
    let (input_elements, vertex_strides) =
        resolve_vertex_inputs(&desc.input_elements, &variant.vertex_strides, vs_inputs);
    let mut next_desc = desc.clone();
    next_desc.input_elements = input_elements;
    let mut next_variant = variant.clone();
    next_variant.vertex_strides = vertex_strides;
    (Some(next_desc), Some(next_variant))
}

impl PipelineBuilder<'_> {
    fn supports_mesh_shaders(&self) -> bool {
        self.device
            .capabilities()
            .features
            .contains(GpuFeatureFlags::MESH_SHADERS)
    }

    fn get_or_lift_stage(
        &self,
        stage_ref: StageBytecodeRef<'_>,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<LiftedStageEntry, GfxError> {
        let key = stage_cache_key(stage_ref.stage, stage_ref.digest, root_layout)?;
        if let Some(existing) = self
            .cache
            .get_lifted_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok(existing);
        }
        let lifted = lift_stage(self.tools, stage_ref, root_layout)?;
        self.cache
            .insert_lifted_stage(key, lifted)
            .map_err(|err| map_actor_ask_error("cache", err))
    }

    fn get_or_emit_stage(
        &self,
        stage_ref: StageBytecodeRef<'_>,
        root_layout: Option<&RootArgumentLayout>,
        inline_remap: &[(u32, u32)],
        module: &IrModule,
        vertex_inputs: Vec<VertexInputSemantic>,
        dual_src_blend: bool,
    ) -> Result<(ContentDigest, CompiledStageEntry), GfxError> {
        let stage_dual_src = stage_ref.stage == ShaderStage::Fragment && dual_src_blend;
        let key = emitted_stage_cache_key(
            stage_ref.stage,
            stage_ref.digest,
            root_layout,
            inline_remap,
            stage_dual_src,
        )?;
        if let Some(existing) = self
            .cache
            .get_compiled_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok((key, existing));
        }
        let target = self.target.with_dual_src_blend(stage_dual_src);
        let compiled = emit_stage(self.tools, &target, stage_ref, module, vertex_inputs)?;
        let stored = self
            .cache
            .insert_compiled_stage(key, compiled)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        Ok((key, stored))
    }

    fn get_or_create_layout(
        &self,
        layout_desc: &PipelineLayoutDesc,
    ) -> Result<(ContentDigest, PipelineLayoutHandle), GfxError> {
        let key = layout_cache_key(layout_desc)?;
        if let Some(handle) = self
            .cache
            .get_layout(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok((key, handle));
        }
        let handle = self.device.create_pipeline_layout(layout_desc)?;
        let winner = match self.cache.insert_layout(key, handle) {
            Ok(winner) => winner,
            Err(err) => {
                if let Err(destroy_err) = self.device.destroy_pipeline_layout(handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying layout {handle} after cache error: {destroy_err}"
                    );
                }
                return Err(map_actor_ask_error("cache", err));
            }
        };
        if let Some(existing) = winner {
            if let Err(err) = self.device.destroy_pipeline_layout(handle) {
                eprintln!("uvr-shader-tiers: failed destroying duplicate layout {handle}: {err}");
            }
            return Ok((key, existing));
        }
        Ok((key, handle))
    }

    fn compile_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
    ) -> Result<(CompiledStageList, Vec<InlineSamplerBinding>), GfxError> {
        let mut lifted_modules = Vec::with_capacity(stages.len());
        let mut lifted_vertex_inputs = Vec::with_capacity(stages.len());
        for &stage_ref in stages {
            let lifted = self.get_or_lift_stage(stage_ref, root_layout)?;
            lifted_modules.push(lifted.module);
            lifted_vertex_inputs.push(lifted.vertex_inputs);
        }
        let assigned_inline = assign_pipeline_inline_samplers(&mut lifted_modules)?;
        let mut compiled_entries = Vec::with_capacity(stages.len());
        for (((&stage_ref, remap), module), vertex_inputs) in stages
            .iter()
            .zip(&assigned_inline.stage_remaps)
            .zip(&lifted_modules)
            .zip(lifted_vertex_inputs)
        {
            let (emitted_key, entry) = self.get_or_emit_stage(
                stage_ref,
                root_layout,
                remap,
                module,
                vertex_inputs,
                dual_src_blend,
            )?;
            compiled_entries.push((stage_ref.stage, emitted_key, entry));
        }
        Ok((compiled_entries, assigned_inline.bindings))
    }

    pub fn build_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<BuiltPipeline, GfxError> {
        let only_vs_fs =
            validate_graphics_stages(desc, stages, self.device.capabilities().features)?;
        let (compiled_entries, inline_samplers) = self.compile_pipeline_stages(
            stages,
            desc.root_argument_layout.as_ref(),
            desc.blend.uses_dual_src_blend(),
        )?;

        let entry_refs: Vec<&CompiledStageEntry> =
            compiled_entries.iter().map(|(_, _, e)| e).collect();
        let layout_desc = build_pipeline_layout_desc(&entry_refs, self.supports_mesh_shaders())?;
        let uses_sampler_heap = layout_uses_sampler_heap(&layout_desc);
        let uses_global_va_table = layout_uses_global_va_table(&layout_desc);
        let uses_buffer_stride_table = layout_uses_buffer_stride_table(&layout_desc);
        let slots = stage_slot_counts(&entry_refs, desc.root_argument_layout.as_ref());
        let (layout_digest, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let (resolved_desc, resolved_variant) =
            apply_vertex_input_semantics(desc, variant, &compiled_entries);
        let effective_desc = resolved_desc.as_ref().unwrap_or(desc);
        let effective_variant = resolved_variant.as_ref().unwrap_or(variant);

        if self.gpl_active && only_vs_fs {
            let (vs_digest, vs_stage) = compiled_entries
                .iter()
                .find(|(st, _, _)| *st == ShaderStage::Vertex)
                .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage))
                .ok_or(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage {
                        stage: ShaderStage::Vertex,
                    },
                })?;
            let fs = compiled_entries
                .iter()
                .find(|(st, _, _)| *st == ShaderStage::Fragment)
                .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage));
            let req = GplLinkRequest {
                desc: effective_desc,
                variant: effective_variant,
                vs_digest,
                vs_stage,
                fs,
                layout_digest,
                layout_handle,
            };
            let linked = link_gpl_graphics(self.device, self.cache, &req)?;
            let tier2_template = self.capture_tier2_template.then(|| {
                Box::new(Tier2BuildTemplate {
                    layout: layout_handle,
                    gpl_libraries: Some(linked.libraries),
                    desc: effective_desc.clone(),
                    variant: effective_variant.clone(),
                    compiled_stages: compiled_entries
                        .into_iter()
                        .map(|(_, _, entry)| entry.stage)
                        .collect(),
                })
            });
            return Ok(BuiltPipeline {
                handle: linked.handle,
                tier: PipelineTier::Tier1FastLinked,
                driver_cache_hit: linked.driver_cache_hit,
                tier2_template,
                metadata: PipelineMetadata {
                    descriptor_slot_count: slots.descriptor_slot_count,
                    sampler_slot_count: slots.sampler_slot_count,
                    table_slot_limits: slots.table_slot_limits,
                    sampler_table_slot_limits: slots.sampler_table_slot_limits,
                    inline_samplers,
                    uses_sampler_heap,
                    uses_global_va_table,
                    uses_buffer_stride_table,
                    compute_workgroup_size: None,
                },
            });
        }

        let compiled_stages: Vec<CompiledShaderStage> = compiled_entries
            .into_iter()
            .map(|(_, _, entry)| entry.stage)
            .collect();
        let created = self.device.create_monolithic_graphics_pipeline(
            effective_desc,
            effective_variant,
            &compiled_stages,
            layout_handle,
        )?;
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            tier2_template: None,
            metadata: PipelineMetadata {
                descriptor_slot_count: slots.descriptor_slot_count,
                sampler_slot_count: slots.sampler_slot_count,
                table_slot_limits: slots.table_slot_limits,
                sampler_table_slot_limits: slots.sampler_table_slot_limits,
                inline_samplers,
                uses_sampler_heap,
                uses_global_va_table,
                uses_buffer_stride_table,
                compute_workgroup_size: None,
            },
        })
    }

    pub fn build_compute_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<BuiltPipeline, GfxError> {
        if stage.stage != ShaderStage::Compute {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::StageMismatch {
                    expected: ShaderStage::Compute,
                    actual: stage.stage,
                },
            });
        }
        for &(req_stage, req_digest) in &desc.stage_digests {
            if req_stage != ShaderStage::Compute || req_digest != stage.digest {
                return Err(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage { stage: req_stage },
                });
            }
        }
        let root_layout = desc.root_argument_layout.as_ref();
        let lifted = self.get_or_lift_stage(stage, root_layout)?;
        let mut modules = [lifted.module];
        let assigned_inline = assign_pipeline_inline_samplers(&mut modules)?;
        let (_, compiled) = self.get_or_emit_stage(
            stage,
            root_layout,
            &assigned_inline.stage_remaps[0],
            &modules[0],
            lifted.vertex_inputs,
            false,
        )?;
        let layout_desc = build_pipeline_layout_desc(&[&compiled], self.supports_mesh_shaders())?;
        let uses_sampler_heap = layout_uses_sampler_heap(&layout_desc);
        let uses_global_va_table = layout_uses_global_va_table(&layout_desc);
        let uses_buffer_stride_table = layout_uses_buffer_stride_table(&layout_desc);
        let inline_samplers = assigned_inline.bindings;
        let slots = stage_slot_counts(&[&compiled], root_layout);
        let (_, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let created = self
            .device
            .create_compute_pipeline(&compiled.stage, layout_handle)?;
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            tier2_template: None,
            metadata: PipelineMetadata {
                descriptor_slot_count: slots.descriptor_slot_count,
                sampler_slot_count: slots.sampler_slot_count,
                table_slot_limits: slots.table_slot_limits,
                sampler_table_slot_limits: slots.sampler_table_slot_limits,
                inline_samplers,
                uses_sampler_heap,
                uses_global_va_table,
                uses_buffer_stride_table,
                compute_workgroup_size: Some(compiled.workgroup_size),
            },
        })
    }
}
