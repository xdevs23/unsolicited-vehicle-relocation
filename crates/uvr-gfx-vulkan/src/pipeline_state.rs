// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::ffi::CString;

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, DepthStencilFlags, FillMode, GfxError, GfxOperation, GpuCapabilities,
    GpuFeatureFlags, IndexStripCut, InputElementSummary, PipelineBlendSummary,
    PipelineDepthStencilSummary, PipelineErrorKind, PipelineRasterizerSummary,
    PipelineTopologyClass, PixelFormat, PrimitiveTopology, RasterizerFlags, ShaderStage,
    StencilOpSummary, SubgroupControlFlags,
};

use crate::error::VulkanError;
use crate::pipeline_formats::{
    is_strip_topology, map_blend_factor, map_blend_op, map_color_write_mask, map_compare_op,
    map_cull_mode, map_fill_mode, map_logic_op, map_pixel_format, map_shader_stage, map_stencil_op,
    map_topology,
};

pub const PRE_RASTER_DYNAMIC_STATES: [vk::DynamicState; 2] =
    [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
pub const PRE_RASTER_DYNAMIC_STATES_WITH_COUNT: [vk::DynamicState; 2] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
];
pub const FRAGMENT_SHADER_DYNAMIC_STATES: [vk::DynamicState; 1] =
    [vk::DynamicState::STENCIL_REFERENCE];
pub const FRAGMENT_SHADER_DYNAMIC_STATES_DEPTH_BOUNDS: [vk::DynamicState; 2] = [
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BOUNDS,
];
pub const FRAGMENT_OUTPUT_DYNAMIC_STATES: [vk::DynamicState; 1] =
    [vk::DynamicState::BLEND_CONSTANTS];

#[must_use]
pub const fn pre_raster_dynamic_states(
    use_viewport_with_count: bool,
) -> &'static [vk::DynamicState] {
    if use_viewport_with_count {
        &PRE_RASTER_DYNAMIC_STATES_WITH_COUNT
    } else {
        &PRE_RASTER_DYNAMIC_STATES
    }
}

#[must_use]
pub const fn fragment_shader_dynamic_states(caps: &GpuCapabilities) -> &'static [vk::DynamicState] {
    if caps.features.contains(GpuFeatureFlags::DEPTH_BOUNDS) {
        &FRAGMENT_SHADER_DYNAMIC_STATES_DEPTH_BOUNDS
    } else {
        &FRAGMENT_SHADER_DYNAMIC_STATES
    }
}

#[must_use]
pub fn monolithic_dynamic_states(
    caps: &GpuCapabilities,
    use_viewport_with_count: bool,
) -> Vec<vk::DynamicState> {
    let pre = pre_raster_dynamic_states(use_viewport_with_count);
    let frag = fragment_shader_dynamic_states(caps);
    let mut states =
        Vec::with_capacity(pre.len() + frag.len() + FRAGMENT_OUTPUT_DYNAMIC_STATES.len());
    states.extend_from_slice(pre);
    states.extend_from_slice(frag);
    states.extend_from_slice(&FRAGMENT_OUTPUT_DYNAMIC_STATES);
    states
}

pub fn viewport_and_scissor_state(
    use_viewport_with_count: bool,
) -> vk::PipelineViewportStateCreateInfo<'static> {
    let count = u32::from(!use_viewport_with_count);
    vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(count)
        .scissor_count(count)
}

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

fn require_feature(caps: &GpuCapabilities, feature: GpuFeatureFlags) -> Result<(), VulkanError> {
    if caps.features.contains(feature) {
        Ok(())
    } else {
        Err(pipe_err(PipelineErrorKind::UnsupportedFeature { feature }))
    }
}

pub struct ShaderModuleBatch<'a> {
    device: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
}

impl<'a> ShaderModuleBatch<'a> {
    #[must_use]
    pub const fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            modules: Vec::new(),
        }
    }

    pub fn create(&mut self, spirv_words: &[u32]) -> Result<vk::ShaderModule, VulkanError> {
        if spirv_words.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyShaderBytecode));
        }
        let info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
        // SAFETY: `self.device` is live and `spirv_words` is a non-empty `u32`-aligned slice.
        let module = unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateShaderModule, err))?;
        self.modules.push(module);
        Ok(module)
    }
}

impl Drop for ShaderModuleBatch<'_> {
    fn drop(&mut self) {
        for module in self.modules.drain(..) {
            // SAFETY: Every shader module in `self.modules` was created by `self.device` and is
            // no longer needed once pipeline creation returns.
            unsafe {
                self.device.destroy_shader_module(module, None);
            }
        }
    }
}

pub struct ValidatedSubgroupState {
    pub flags: vk::PipelineShaderStageCreateFlags,
    pub required_subgroup: Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>,
}

pub fn validate_shader_stage_subgroup(
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
) -> Result<ValidatedSubgroupState, VulkanError> {
    let required_subgroup = if let Some(size) = stage.required_subgroup_size {
        let stage_mask = stage.stage.to_stage_mask();
        let in_range = match (caps.subgroup.min_size, caps.subgroup.max_size) {
            (Some(min_s), Some(max_s)) => size >= min_s && size <= max_s,
            _ => false,
        };
        if !caps
            .subgroup
            .controls
            .contains(SubgroupControlFlags::SIZE_CONTROL)
            || !caps.subgroup.required_size_stages.contains(stage_mask)
            || !size.is_power_of_two()
            || !in_range
        {
            return Err(pipe_err(PipelineErrorKind::UnsupportedSubgroupRequirement));
        }
        Some(
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size),
        )
    } else {
        None
    };

    let mut flags = vk::PipelineShaderStageCreateFlags::empty();
    if stage.require_full_subgroups {
        if stage.stage != ShaderStage::Compute
            || !caps
                .subgroup
                .controls
                .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        {
            return Err(pipe_err(PipelineErrorKind::UnsupportedSubgroupRequirement));
        }
        flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
    }

    Ok(ValidatedSubgroupState {
        flags,
        required_subgroup,
    })
}

pub struct PreparedShaderStage {
    pub module: vk::ShaderModule,
    pub vk_stage: vk::ShaderStageFlags,
    pub flags: vk::PipelineShaderStageCreateFlags,
    pub entry_point: CString,
    pub required_subgroup: Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>,
}

pub fn validate_shader_stage_supported(
    caps: &GpuCapabilities,
    stage: ShaderStage,
) -> Result<(), VulkanError> {
    match stage {
        ShaderStage::Mesh if !caps.features.contains(GpuFeatureFlags::MESH_SHADERS) => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
        ShaderStage::Task if !caps.features.contains(GpuFeatureFlags::TASK_SHADERS) => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
        _ => Ok(()),
    }
}

pub fn prepare_shader_stage(
    batch: &mut ShaderModuleBatch<'_>,
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
) -> Result<PreparedShaderStage, VulkanError> {
    if stage.entry_point.is_empty() {
        return Err(pipe_err(PipelineErrorKind::InvalidEntryPoint));
    }
    let entry_point = CString::new(stage.entry_point.as_str())
        .map_err(|_| pipe_err(PipelineErrorKind::InvalidEntryPoint))?;
    validate_shader_stage_supported(caps, stage.stage)?;
    let vk_stage = map_shader_stage(stage.stage)?;
    let subgroup = validate_shader_stage_subgroup(caps, stage)?;
    let module = batch.create(&stage.spirv_words)?;

    Ok(PreparedShaderStage {
        module,
        vk_stage,
        flags: subgroup.flags,
        entry_point,
        required_subgroup: subgroup.required_subgroup,
    })
}

pub fn build_stage_create_info(
    prepared: &mut PreparedShaderStage,
) -> vk::PipelineShaderStageCreateInfo<'_> {
    let mut info = vk::PipelineShaderStageCreateInfo::default()
        .flags(prepared.flags)
        .stage(prepared.vk_stage)
        .module(prepared.module)
        .name(prepared.entry_point.as_c_str());
    if let Some(sub) = prepared.required_subgroup.as_mut() {
        info = info.push_next(sub);
    }
    info
}

pub fn build_multisample_state(
    samples: vk::SampleCountFlags,
    alpha_to_coverage_enable: bool,
    sample_mask_storage: &[u32; 1],
) -> vk::PipelineMultisampleStateCreateInfo<'_> {
    let mut ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples)
        .alpha_to_coverage_enable(alpha_to_coverage_enable);
    if sample_mask_storage[0] != u32::MAX {
        ms = ms.sample_mask(sample_mask_storage);
    }
    ms
}

pub struct VertexInputData {
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart_enable: bool,
}

pub fn build_vertex_input_data(
    input_elements: &[InputElementSummary],
    vertex_strides: &[u32],
    topology_class: PipelineTopologyClass,
    primitive_topology: PrimitiveTopology,
    strip_cut: IndexStripCut,
) -> Result<VertexInputData, VulkanError> {
    let topology = map_topology(topology_class, primitive_topology)?;
    let primitive_restart_enable =
        strip_cut != IndexStripCut::Disabled && is_strip_topology(topology);

    let mut slot_state: BTreeMap<u32, (u32, vk::VertexInputRate)> = BTreeMap::new();
    let mut attributes = Vec::with_capacity(input_elements.len());

    for (idx, elem) in input_elements.iter().enumerate() {
        let location = match elem.shader_location {
            Some(loc) => loc,
            None => u32::try_from(idx)
                .map_err(|_| pipe_err(PipelineErrorKind::UnsupportedVertexInput))?,
        };
        let elem_size = elem.format.byte_size().ok_or_else(|| {
            pipe_err(PipelineErrorKind::UnsupportedFormat {
                format: elem.format,
            })
        })?;
        let vk_format = map_pixel_format(elem.format);
        let rate = if elem.per_instance {
            vk::VertexInputRate::INSTANCE
        } else {
            vk::VertexInputRate::VERTEX
        };

        let offset = if let Some((cursor, existing_rate)) = slot_state.get_mut(&elem.input_slot) {
            if *existing_rate != rate {
                return Err(pipe_err(PipelineErrorKind::UnsupportedVertexInput));
            }
            let off = elem.aligned_byte_offset.unwrap_or(*cursor);
            *cursor = (*cursor).max(off.saturating_add(elem_size));
            off
        } else {
            let off = elem.aligned_byte_offset.unwrap_or(0);
            slot_state.extend([(elem.input_slot, (off.saturating_add(elem_size), rate))]);
            off
        };

        attributes.push(
            vk::VertexInputAttributeDescription::default()
                .location(location)
                .binding(elem.input_slot)
                .format(vk_format)
                .offset(offset),
        );
    }

    let mut bindings = Vec::with_capacity(slot_state.len());
    for (slot, (computed_stride, input_rate)) in slot_state {
        let stride = usize::try_from(slot)
            .ok()
            .and_then(|s| vertex_strides.get(s).copied())
            .unwrap_or(computed_stride);
        bindings.push(
            vk::VertexInputBindingDescription::default()
                .binding(slot)
                .stride(stride)
                .input_rate(input_rate),
        );
    }

    Ok(VertexInputData {
        bindings,
        attributes,
        topology,
        primitive_restart_enable,
    })
}

fn i32_to_f32(value: i32) -> f32 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = i16::from_le_bytes([b2, b3]);
    f32::from(hi) * 65_536.0 + f32::from(lo)
}

pub fn build_rasterization_state(
    caps: &GpuCapabilities,
    rasterizer: &PipelineRasterizerSummary,
) -> Result<vk::PipelineRasterizationStateCreateInfo<'static>, VulkanError> {
    if rasterizer.fill_mode == FillMode::Wireframe {
        require_feature(caps, GpuFeatureFlags::FILL_MODE_NON_SOLID)?;
    }
    let depth_clamp_enable = !rasterizer
        .flags
        .contains(RasterizerFlags::DEPTH_CLIP_ENABLE);
    if depth_clamp_enable {
        require_feature(caps, GpuFeatureFlags::DEPTH_CLAMP)?;
    }
    let clamp = f32::from_bits(rasterizer.depth_bias_clamp_bits);
    if clamp != 0.0 {
        require_feature(caps, GpuFeatureFlags::DEPTH_BIAS_CLAMP)?;
    }

    let polygon_mode = map_fill_mode(rasterizer.fill_mode);
    let cull_mode = map_cull_mode(rasterizer.cull_mode);
    let front_face = if rasterizer
        .flags
        .contains(RasterizerFlags::FRONT_COUNTER_CLOCKWISE)
    {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    let constant_factor = i32_to_f32(rasterizer.depth_bias);
    let slope_factor = f32::from_bits(rasterizer.slope_scaled_depth_bias_bits);
    let depth_bias_enable = rasterizer.depth_bias != 0 || slope_factor != 0.0;

    Ok(vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(depth_clamp_enable)
        .rasterizer_discard_enable(false)
        .polygon_mode(polygon_mode)
        .cull_mode(cull_mode)
        .front_face(front_face)
        .depth_bias_enable(depth_bias_enable)
        .depth_bias_constant_factor(constant_factor)
        .depth_bias_clamp(clamp)
        .depth_bias_slope_factor(slope_factor)
        .line_width(1.0))
}

fn build_stencil_face(face: StencilOpSummary, read_mask: u8, write_mask: u8) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(map_stencil_op(face.fail_op))
        .pass_op(map_stencil_op(face.pass_op))
        .depth_fail_op(map_stencil_op(face.depth_fail_op))
        .compare_op(map_compare_op(face.func))
        .compare_mask(u32::from(read_mask))
        .write_mask(u32::from(write_mask))
        .reference(0)
}

pub fn build_depth_stencil_state(
    caps: &GpuCapabilities,
    ds: &PipelineDepthStencilSummary,
    depth_format: PixelFormat,
) -> Result<vk::PipelineDepthStencilStateCreateInfo<'static>, VulkanError> {
    let has_depth = depth_format != PixelFormat::Unknown;
    let depth_test_enable = has_depth && ds.flags.contains(DepthStencilFlags::DEPTH_ENABLE);
    let depth_write_enable =
        depth_test_enable && ds.flags.contains(DepthStencilFlags::DEPTH_WRITE_ALL);
    let depth_bounds_test_enable = has_depth
        && ds
            .flags
            .contains(DepthStencilFlags::DEPTH_BOUNDS_TEST_ENABLE);
    if depth_bounds_test_enable {
        require_feature(caps, GpuFeatureFlags::DEPTH_BOUNDS)?;
    }
    let depth_compare_op = map_compare_op(ds.depth_func);
    let stencil_test_enable =
        depth_format.has_stencil() && ds.flags.contains(DepthStencilFlags::STENCIL_ENABLE);
    let front = build_stencil_face(ds.front_face, ds.stencil_read_mask, ds.stencil_write_mask);
    let back = build_stencil_face(ds.back_face, ds.stencil_read_mask, ds.stencil_write_mask);

    Ok(vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test_enable)
        .depth_write_enable(depth_write_enable)
        .depth_compare_op(depth_compare_op)
        .depth_bounds_test_enable(depth_bounds_test_enable)
        .stencil_test_enable(stencil_test_enable)
        .front(front)
        .back(back)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0))
}

pub struct ColorBlendBuildResult {
    pub attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    pub logic_op_enable: bool,
    pub logic_op: vk::LogicOp,
}

pub fn build_color_blend_attachments(
    caps: &GpuCapabilities,
    color_formats: &[PixelFormat],
    blend: &PipelineBlendSummary,
) -> Result<ColorBlendBuildResult, VulkanError> {
    let logic_op_enable = blend.render_targets[0].logic_op_enable;
    if logic_op_enable {
        require_feature(caps, GpuFeatureFlags::LOGIC_OP)?;
    }
    let logic_op = map_logic_op(blend.render_targets[0].logic_op);
    let mut attachments = Vec::with_capacity(color_formats.len());
    for idx in 0..color_formats.len() {
        let rt_idx = if blend.independent_blend_enable {
            idx.min(blend.render_targets.len().saturating_sub(1))
        } else {
            0
        };
        let rt = blend.render_targets[rt_idx];
        if rt.blend_enable
            && (rt.src_blend.is_dual_src()
                || rt.dst_blend.is_dual_src()
                || rt.src_blend_alpha.is_dual_src()
                || rt.dst_blend_alpha.is_dual_src())
        {
            require_feature(caps, GpuFeatureFlags::DUAL_SRC_BLEND)?;
        }
        attachments.push(
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(rt.blend_enable)
                .src_color_blend_factor(map_blend_factor(rt.src_blend))
                .dst_color_blend_factor(map_blend_factor(rt.dst_blend))
                .color_blend_op(map_blend_op(rt.blend_op))
                .src_alpha_blend_factor(map_blend_factor(rt.src_blend_alpha))
                .dst_alpha_blend_factor(map_blend_factor(rt.dst_blend_alpha))
                .alpha_blend_op(map_blend_op(rt.blend_op_alpha))
                .color_write_mask(map_color_write_mask(rt.write_mask)),
        );
    }

    let attachments_differ = attachments.windows(2).any(|w| {
        let a = w[0];
        let b = w[1];
        a.blend_enable != b.blend_enable
            || a.src_color_blend_factor != b.src_color_blend_factor
            || a.dst_color_blend_factor != b.dst_color_blend_factor
            || a.color_blend_op != b.color_blend_op
            || a.src_alpha_blend_factor != b.src_alpha_blend_factor
            || a.dst_alpha_blend_factor != b.dst_alpha_blend_factor
            || a.alpha_blend_op != b.alpha_blend_op
            || a.color_write_mask != b.color_write_mask
    });
    if attachments_differ {
        require_feature(caps, GpuFeatureFlags::INDEPENDENT_BLEND)?;
    }

    Ok(ColorBlendBuildResult {
        attachments,
        logic_op_enable,
        logic_op,
    })
}
