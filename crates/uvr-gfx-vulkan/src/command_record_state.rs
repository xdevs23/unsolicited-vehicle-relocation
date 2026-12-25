// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, DescriptorBindingKind, GpuCapabilities, ImageHandle, PipelineHandle,
    RecordedGpuOp, ResourceHeapSetHandle, SamplerHeapSetHandle, SubmissionTicket,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::BufferTable;
use crate::command_barrier::{ImageTransition, transition_image_layout};
use crate::command_timestamps::{SlotTimestamps, TimestampQueryConfig};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export_pipelines::ImageExportPipelines;
use crate::pipeline_table::PipelineTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_set::ResourceHeapSetPool;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::submission_timing::SlotBusyQueries;
use crate::sync::CompletionEngine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullDescriptorSupport {
    Disabled,
    Enabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportCountMode {
    FixedSingle,
    DynamicWithCount,
}

impl ViewportCountMode {
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::DynamicWithCount)
    }
}

impl NullDescriptorSupport {
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptorLimits {
    pub min_uniform_offset_alignment: u64,
    pub min_storage_offset_alignment: u64,
    pub max_uniform_buffer_range: u64,
    pub max_storage_buffer_range: u64,
}

impl BufferDescriptorLimits {
    #[must_use]
    pub const fn for_kind(self, kind: DescriptorBindingKind) -> Option<(u64, u64)> {
        match kind {
            DescriptorBindingKind::UniformBuffer => Some((
                self.min_uniform_offset_alignment,
                self.max_uniform_buffer_range,
            )),
            DescriptorBindingKind::StorageBuffer => Some((
                self.min_storage_offset_alignment,
                self.max_storage_buffer_range,
            )),
            DescriptorBindingKind::SampledTexture
            | DescriptorBindingKind::StorageTexture
            | DescriptorBindingKind::Sampler => None,
        }
    }
}

pub struct RecordCommandArgs<'a> {
    pub alloc_ctx: &'a AllocatorContext<'a>,
    pub allocator: &'a mut VulkanAllocator,
    pub device: &'a ash::Device,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
    pub capabilities: &'a GpuCapabilities,
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub viewport_mode: ViewportCountMode,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub resource_heaps: &'a mut ResourceHeapSetPool,
    pub descriptor_arena: &'a mut DescriptorPoolArena,
    pub(crate) image_exports: &'a mut ImageExportPipelines,
    pub(crate) stencil_export_scratch: Option<BufferHandle>,
    pub(crate) compare_mirror_scratch: Option<BufferHandle>,
    pub buffers: &'a BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub ops: &'a [RecordedGpuOp],
    pub wait_tickets: &'a [SubmissionTicket],
    pub timestamps: &'a mut SlotTimestamps,
    pub(crate) busy_queries: &'a SlotBusyQueries,
    pub timestamp_config: TimestampQueryConfig,
    pub record_timestamps: bool,
}

pub struct RecordedBatchOutcome {
    pub all_waits: QueueTicketSet,
    pub touched_buffers: Vec<BufferHandle>,
    pub touched_images: Vec<ImageHandle>,
    pub touched_pipelines: Vec<PipelineHandle>,
    pub touched_sampler_heaps: Vec<SamplerHeapSetHandle>,
    pub touched_resource_heaps: Vec<ResourceHeapSetHandle>,
    pub final_layouts: HashMap<ImageHandle, vk::ImageLayout>,
    pub dirty_heap_images: HashSet<ImageHandle>,
    pub flushed_pending_heap_images: HashMap<ResourceHeapSetHandle, Vec<ImageHandle>>,
}

pub struct RecordState<'a> {
    pub alloc_ctx: &'a AllocatorContext<'a>,
    pub allocator: &'a mut VulkanAllocator,
    pub device: &'a ash::Device,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
    pub capabilities: &'a GpuCapabilities,
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub viewport_mode: ViewportCountMode,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub resource_heaps: &'a mut ResourceHeapSetPool,
    pub descriptor_arena: &'a mut DescriptorPoolArena,
    pub(crate) image_exports: &'a mut ImageExportPipelines,
    pub(crate) stencil_export_scratch: Option<BufferHandle>,
    pub(crate) compare_mirror_scratch: Option<BufferHandle>,
    pub buffers: &'a BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub in_render_pass: bool,
    pub bound_graphics_pipeline: Option<PipelineHandle>,
    pub bound_compute_pipeline: Option<PipelineHandle>,
    pub all_waits: QueueTicketSet,
    pub touched_buffers: Vec<BufferHandle>,
    pub touched_images: Vec<ImageHandle>,
    pub touched_pipelines: Vec<PipelineHandle>,
    pub touched_sampler_heaps: Vec<SamplerHeapSetHandle>,
    pub touched_resource_heaps: Vec<ResourceHeapSetHandle>,
    pub layouts: HashMap<ImageHandle, vk::ImageLayout>,
    pub dirty_heap_images: HashSet<ImageHandle>,
    pub flushed_pending_heap_images: HashMap<ResourceHeapSetHandle, Vec<ImageHandle>>,
}

impl RecordState<'_> {
    pub fn close_render_pass(&mut self) {
        if self.in_render_pass {
            // SAFETY: `self.cmd_buf` is recording inside an active dynamic rendering pass.
            unsafe { self.device.cmd_end_rendering(self.cmd_buf) };
            self.in_render_pass = false;
        }
    }

    pub fn note_tickets(&mut self, tickets: QueueTicketSet) -> Result<(), VulkanError> {
        self.all_waits
            .merge(tickets.pending_tickets(self.completion)?);
        Ok(())
    }

    pub fn current_layout(&self, handle: ImageHandle, stored: vk::ImageLayout) -> vk::ImageLayout {
        self.layouts.get(&handle).copied().unwrap_or(stored)
    }

    pub fn transition_image(
        &mut self,
        handle: ImageHandle,
        new_layout: vk::ImageLayout,
    ) -> Result<(), VulkanError> {
        let img = self.images.get(handle)?;
        let old_layout = self.current_layout(handle, img.current_layout);
        let in_resource_heap = img.is_in_resource_heap();
        let heap_target = img.heap_target_layout();
        transition_image_layout(
            self.device,
            self.cmd_buf,
            self.use_sync2,
            self.transfer_only,
            ImageTransition {
                image: img.image,
                aspect: img.aspect,
                old_layout,
                new_layout,
            },
        );
        self.layouts.extend([(handle, new_layout)]);
        if in_resource_heap {
            if new_layout == heap_target {
                self.dirty_heap_images.retain(|&h| h != handle);
            } else {
                self.dirty_heap_images.extend([handle]);
            }
        }
        Ok(())
    }
}
