// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::slice;

use ash::vk;
use uvr_gfx_core::GfxOperation;

use crate::error::VulkanError;
use crate::image_export_shaders::{
    EXPORT_SOURCE_BINDING, ExportTarget, build_export_fragment_spirv, build_fullscreen_vertex_spirv,
};
use crate::image_format::format_aspect_mask;
use crate::pipeline_build::extract_single_pipeline;
use crate::pipeline_state::ShaderModuleBatch;

#[derive(Clone, Copy)]
pub(crate) struct ImageExportLayouts {
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
}

#[derive(Default)]
pub(crate) struct ImageExportPipelines {
    layouts: Option<ImageExportLayouts>,
    pipelines: HashMap<vk::Format, vk::Pipeline>,
}

fn create_layouts(device: &ash::Device) -> Result<ImageExportLayouts, VulkanError> {
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(EXPORT_SOURCE_BINDING)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT);
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(slice::from_ref(&binding));
    // SAFETY: Unavoidable Vulkan FFI (`vkCreateDescriptorSetLayout`); `device` is live and `binding` outlives `set_info`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateDescriptorSetLayout, err))?;
    let layout_info =
        vk::PipelineLayoutCreateInfo::default().set_layouts(slice::from_ref(&set_layout));
    // SAFETY: Unavoidable Vulkan FFI (`vkCreatePipelineLayout`); `set_layout` was just created by `device`.
    match unsafe { device.create_pipeline_layout(&layout_info, None) } {
        Ok(pipeline_layout) => Ok(ImageExportLayouts {
            set_layout,
            pipeline_layout,
        }),
        Err(err) => {
            // SAFETY: Unavoidable Vulkan FFI (`vkDestroyDescriptorSetLayout`); `set_layout` never escaped this function.
            unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
            Err(VulkanError::driver(GfxOperation::CreatePipelineLayout, err))
        }
    }
}

fn create_export_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    format: vk::Format,
) -> Result<vk::Pipeline, VulkanError> {
    let aspect = format_aspect_mask(format);
    let target = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        ExportTarget::Depth
    } else {
        ExportTarget::Color
    };
    let mut modules = ShaderModuleBatch::new(device);
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(modules.create(&build_fullscreen_vertex_spirv()?)?)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(modules.create(&build_export_fragment_spirv(target)?)?)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(false);
    let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    let (blend, mut rendering) = match target {
        ExportTarget::Depth => (
            vk::PipelineColorBlendStateCreateInfo::default(),
            vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(format)
                .stencil_attachment_format(if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    format
                } else {
                    vk::Format::UNDEFINED
                }),
        ),
        ExportTarget::Color => (
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment),
            vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(slice::from_ref(&format)),
        ),
    };
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: Unavoidable Vulkan FFI (`vkCreateGraphicsPipelines`); `layout`, `modules`, and every chained state struct outlive this call.
    let created = unsafe {
        device.create_graphics_pipelines(vk::PipelineCache::null(), slice::from_ref(&info), None)
    };
    extract_single_pipeline(device, created, GfxOperation::CreateGraphicsPipeline)
}

impl ImageExportPipelines {
    pub(crate) fn get_or_create(
        &mut self,
        device: &ash::Device,
        dst_format: vk::Format,
    ) -> Result<(ImageExportLayouts, vk::Pipeline), VulkanError> {
        let layouts = match self.layouts {
            Some(layouts) => layouts,
            None => *self.layouts.insert(create_layouts(device)?),
        };
        if let Some(&pipeline) = self.pipelines.get(&dst_format) {
            return Ok((layouts, pipeline));
        }
        let pipeline = create_export_pipeline(device, layouts.pipeline_layout, dst_format)?;
        self.pipelines.extend([(dst_format, pipeline)]);
        Ok((layouts, pipeline))
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for (_, pipeline) in self.pipelines.drain() {
            // SAFETY: Unavoidable Vulkan FFI (`vkDestroyPipeline`); `pipeline` was created by `device`, which is idle during shutdown.
            unsafe { device.destroy_pipeline(pipeline, None) };
        }
        if let Some(layouts) = self.layouts.take() {
            // SAFETY: Unavoidable Vulkan FFI; both layouts were created by `device`, every pipeline using them was destroyed above, and the device is idle.
            unsafe {
                device.destroy_pipeline_layout(layouts.pipeline_layout, None);
                device.destroy_descriptor_set_layout(layouts.set_layout, None);
            }
        }
    }
}
