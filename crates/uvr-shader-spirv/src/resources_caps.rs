// SPDX-License-Identifier: MIT

use rspirv::dr::Builder;
use spirv::{Capability, ExecutionMode, Word};
use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BuiltInKind, ImageDim, IrModule, MeshOutputTopology, PsConservativeZ, ResourceKind, ShaderStage,
};

use crate::policy::LoweringPlan;

fn emit_image_capabilities(builder: &mut Builder, module: &IrModule, plan: &LoweringPlan) {
    let mut need_sampled_1d = plan
        .usage
        .sampled_textures
        .values()
        .any(|tex| tex.dim.is_1d())
        || plan
            .usage
            .resource_heap_sampled_images
            .keys()
            .any(|key| key.dim.is_1d());
    let mut need_image_1d = plan
        .usage
        .storage_textures
        .values()
        .any(|tex| tex.dim.is_1d())
        || plan
            .usage
            .resource_heap_storage_images
            .keys()
            .any(|key| key.dim.is_1d());
    let mut need_image_ms_array = plan
        .usage
        .storage_textures
        .values()
        .any(|tex| tex.dim == ImageDim::D2MsaaArray)
        || plan
            .usage
            .resource_heap_storage_images
            .keys()
            .any(|key| key.dim == ImageDim::D2MsaaArray);
    for (&binding_idx, tex) in &plan.usage.loaded_textures {
        if plan.usage.sampled_textures.contains_key(&binding_idx)
            || plan.usage.storage_textures.contains_key(&binding_idx)
        {
            continue;
        }
        match crate::policy_scan_image::resolve_loaded_texture_binding(
            &module.bindings,
            binding_idx,
        ) {
            Some(b) if b.kind == ResourceKind::SampledTexture => {
                need_sampled_1d |= tex.dim.is_1d();
            }
            Some(_) => {
                need_image_1d |= tex.dim.is_1d();
                need_image_ms_array |= tex.dim == ImageDim::D2MsaaArray;
            }
            None => {}
        }
    }
    if need_sampled_1d {
        builder.capability(Capability::Sampled1D);
    }
    if need_image_1d {
        builder.capability(Capability::Image1D);
    }
    if plan.use_storage_image_multisample() {
        builder.capability(Capability::StorageImageMultisample);
        if need_image_ms_array {
            builder.capability(Capability::ImageMSArray);
        }
    }
    if plan.usage.image_caps.dynamic_gather_offset {
        builder.capability(Capability::ImageGatherExtended);
    }
    if plan.usage.image_caps.image_query {
        builder.capability(Capability::ImageQuery);
    }
    if plan.use_min_lod() {
        builder.capability(Capability::MinLod);
    }
    if plan.use_formatless_storage_image() {
        builder.capability(Capability::StorageImageReadWithoutFormat);
        builder.capability(Capability::StorageImageWriteWithoutFormat);
    }
    if plan.use_shader_image_int64_atomics() {
        builder.extension("SPV_EXT_shader_image_int64");
        builder.capability(Capability::Int64Atomics);
        builder.capability(Capability::Int64ImageEXT);
    }
    emit_descriptor_indexing_capabilities(builder, module, plan);
}

fn emit_descriptor_indexing_capabilities(
    builder: &mut Builder,
    module: &IrModule,
    plan: &LoweringPlan,
) {
    let uses_res_heap = plan.usage.uses_resource_heap()
        || module
            .bindings
            .iter()
            .any(|b| b.kind.is_resource_heap_array());
    let uses_samp_heap = plan.usage.sampler_heap.is_used()
        || module.bindings.iter().any(|b| b.kind.is_sampler_heap());
    if uses_res_heap {
        builder.extension("SPV_EXT_descriptor_indexing");
    }
    if uses_samp_heap || uses_res_heap {
        builder.capability(Capability::RuntimeDescriptorArray);
    }
    let sampled_heap_used =
        plan.usage.sampler_heap.is_used() || !plan.usage.resource_heap_sampled_images.is_empty();
    let sampled_heap_non_uniform = plan.usage.sampler_heap.is_non_uniform()
        || plan
            .usage
            .resource_heap_sampled_images
            .values()
            .any(|u| u.is_non_uniform());
    let storage_img_heap_used = !plan.usage.resource_heap_storage_images.is_empty();
    let storage_img_heap_non_uniform = plan
        .usage
        .resource_heap_storage_images
        .values()
        .any(|u| u.is_non_uniform());
    let buf_heap_used = plan.usage.resource_heap_buffers.is_used();
    let buf_heap_non_uniform = plan.usage.resource_heap_buffers.is_non_uniform();
    if buf_heap_used {
        builder.capability(Capability::StorageBufferArrayDynamicIndexing);
    }
    if sampled_heap_used {
        builder.capability(Capability::SampledImageArrayDynamicIndexing);
    }
    if storage_img_heap_used {
        builder.capability(Capability::StorageImageArrayDynamicIndexing);
    }
    if buf_heap_non_uniform || sampled_heap_non_uniform || storage_img_heap_non_uniform {
        builder.capability(Capability::ShaderNonUniform);
    }
    if buf_heap_non_uniform {
        builder.capability(Capability::StorageBufferArrayNonUniformIndexing);
    }
    if sampled_heap_non_uniform {
        builder.capability(Capability::SampledImageArrayNonUniformIndexing);
    }
    if storage_img_heap_non_uniform {
        builder.capability(Capability::StorageImageArrayNonUniformIndexing);
    }
}

pub fn emit_capabilities_and_extensions(
    builder: &mut Builder,
    module: &IrModule,
    plan: &LoweringPlan,
) {
    builder.capability(Capability::Shader);
    match module.stage {
        ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation => {
            builder.capability(Capability::Tessellation);
        }
        ShaderStage::Geometry => {
            builder.capability(Capability::Geometry);
        }
        ShaderStage::Task | ShaderStage::Mesh => {
            builder.extension("SPV_EXT_mesh_shader");
            builder.capability(Capability::MeshShadingEXT);
        }
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute => {}
    }

    if plan.native_f16() {
        builder.capability(Capability::Float16);
    }
    if plan.native_i16() {
        builder.capability(Capability::Int16);
    }
    if plan.native_f64() {
        builder.capability(Capability::Float64);
    }
    if plan.native_i64() || plan.usage.uses_global_memory || plan.use_shader_image_int64_atomics() {
        builder.capability(Capability::Int64);
    }
    if plan.usage.uses_global_memory {
        builder.capability(Capability::PhysicalStorageBufferAddresses);
    }
    if plan.use_demote_ext() {
        builder.extension("SPV_EXT_demote_to_helper_invocation");
        builder.capability(Capability::DemoteToHelperInvocation);
    }

    let sg = plan.usage.subgroup_ops;
    if sg.contains(SubgroupOperationFlags::BASIC) || plan.wave_lowering.is_emulate_wave64() {
        builder.capability(Capability::GroupNonUniform);
    }
    if sg.contains(SubgroupOperationFlags::VOTE) {
        builder.capability(Capability::GroupNonUniformVote);
    }
    if sg.contains(SubgroupOperationFlags::ARITHMETIC) {
        builder.capability(Capability::GroupNonUniformArithmetic);
    }
    if sg.contains(SubgroupOperationFlags::BALLOT) {
        builder.capability(Capability::GroupNonUniformBallot);
    }
    if sg.contains(SubgroupOperationFlags::SHUFFLE) {
        builder.capability(Capability::GroupNonUniformShuffle);
    }
    if sg.contains(SubgroupOperationFlags::QUAD) {
        builder.capability(Capability::GroupNonUniformQuad);
    }

    if plan.use_draw_parameters() {
        builder.capability(Capability::DrawParameters);
    }
    if plan.use_sample_rate_shading() {
        builder.capability(Capability::SampleRateShading);
    }

    emit_image_capabilities(builder, module, plan);
}

pub fn emit_execution_modes(
    builder: &mut Builder,
    entry_fn: Word,
    module: &IrModule,
    plan: &LoweringPlan,
) {
    match module.stage {
        ShaderStage::Fragment => {
            builder.execution_mode(entry_fn, ExecutionMode::OriginUpperLeft, []);
            let writes_depth = plan
                .usage
                .stored_builtins
                .contains_key(&BuiltInKind::FragDepth);
            if module.fragment_control.early_fragment_tests && !writes_depth {
                builder.execution_mode(entry_fn, ExecutionMode::EarlyFragmentTests, []);
            }
            if writes_depth {
                builder.execution_mode(entry_fn, ExecutionMode::DepthReplacing, []);
                match module.fragment_control.conservative_z {
                    PsConservativeZ::DepthLess => {
                        builder.execution_mode(entry_fn, ExecutionMode::DepthLess, []);
                    }
                    PsConservativeZ::DepthGreater => {
                        builder.execution_mode(entry_fn, ExecutionMode::DepthGreater, []);
                    }
                    PsConservativeZ::Any => {}
                }
            }
        }
        ShaderStage::Compute | ShaderStage::Task => {
            builder.execution_mode(entry_fn, ExecutionMode::LocalSize, plan.local_size);
        }
        ShaderStage::Mesh => {
            builder.execution_mode(entry_fn, ExecutionMode::LocalSize, plan.local_size);
            if let Some(mesh) = module.mesh.as_ref() {
                builder.execution_mode(
                    entry_fn,
                    ExecutionMode::OutputVertices,
                    [mesh.max_vertices],
                );
                builder.execution_mode(
                    entry_fn,
                    ExecutionMode::OutputPrimitivesEXT,
                    [mesh.max_primitives],
                );
                let topo_mode = match mesh.topology {
                    MeshOutputTopology::Lines => ExecutionMode::OutputLinesEXT,
                    MeshOutputTopology::Triangles => ExecutionMode::OutputTrianglesEXT,
                };
                builder.execution_mode(entry_fn, topo_mode, []);
            }
        }
        ShaderStage::Vertex
        | ShaderStage::TessellationControl
        | ShaderStage::TessellationEvaluation
        | ShaderStage::Geometry => {}
    }
}
