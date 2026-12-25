// SPDX-License-Identifier: MIT

use std::sync::Arc;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, GfxOperation, PipelineTimestampSample, QueueRole, RecordedGpuOp, SubmissionTicket,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::BufferTable;
use crate::command_record::{
    BufferDescriptorLimits, NullDescriptorSupport, RecordCommandArgs, RecordedBatchOutcome,
    ViewportCountMode, finish_or_reset_timestamps, record_command_ops,
};
use crate::command_slot_ring::{CommandSlotRing, SlotAcquireContext};
use crate::command_timestamps::TimestampQueryConfig;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export_pipelines::ImageExportPipelines;
use crate::pipeline_table::PipelineTable;
use crate::resource_heap_set::ResourceHeapSetPool;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::submission_timing::SubmissionTimingCounters;
use crate::sync::{CompletionEngine, QueueStep};

pub struct SubmitResources<'a> {
    pub allocator: &'a mut VulkanAllocator,
    pub buffers: &'a mut BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub resource_heaps: &'a mut ResourceHeapSetPool,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
    pub stencil_export_scratch: Option<BufferHandle>,
    pub compare_mirror_scratch: Option<BufferHandle>,
}

#[derive(Debug, Clone, Copy)]
pub struct CommandSubmitterConfig {
    pub use_sync2: bool,
    pub use_viewport_with_count: bool,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub sampler_caps: SamplerDeviceCaps,
    pub timestamp_query: TimestampQueryConfig,
    pub depth_range_unrestricted: bool,
}

fn apply_submitted_outcome(
    resources: &mut SubmitResources<'_>,
    outcome: RecordedBatchOutcome,
    ticket: SubmissionTicket,
) -> Result<(), VulkanError> {
    for (handle, layout) in outcome.final_layouts {
        if let Ok(record) = resources.images.get_mut(handle) {
            record.current_layout = layout;
        }
    }
    resources
        .resource_heaps
        .replace_dirty_heap_images(outcome.dirty_heap_images);
    for (heap_handle, flushed) in outcome.flushed_pending_heap_images {
        resources
            .resource_heaps
            .clear_pending_layout_images(heap_handle, &flushed);
    }
    for handle in outcome.touched_buffers {
        resources.buffers.record_ticket(handle, ticket);
    }
    for handle in outcome.touched_images {
        resources.images.record_ticket(handle, ticket);
    }
    for handle in outcome.touched_sampler_heaps {
        resources.sampler_heaps.record_ticket(handle, ticket);
    }
    for handle in outcome.touched_resource_heaps {
        resources.resource_heaps.record_ticket(handle, ticket);
    }
    resources
        .pipelines
        .note_submission(&outcome.touched_pipelines, ticket)?;
    Ok(())
}

pub struct CommandSubmitter {
    graphics_pool: CommandSlotRing,
    transfer_pool: Option<CommandSlotRing>,
    default_sampler: vk::Sampler,
    samplers: SamplerCache,
    image_exports: ImageExportPipelines,
    config: CommandSubmitterConfig,
    timestamps_enabled: bool,
    completed_timestamps: Vec<PipelineTimestampSample>,
    timing: Arc<SubmissionTimingCounters>,
}

impl CommandSubmitter {
    pub fn new(
        device: &ash::Device,
        graphics_family: u32,
        transfer_family: u32,
        config: CommandSubmitterConfig,
    ) -> Result<Self, VulkanError> {
        let mut graphics_pool =
            CommandSlotRing::new(device, graphics_family, config.timestamp_query)?;
        let mut transfer_pool = if transfer_family == graphics_family {
            None
        } else {
            match CommandSlotRing::new(device, transfer_family, TimestampQueryConfig::unsupported())
            {
                Ok(pool) => Some(pool),
                Err(err) => {
                    graphics_pool.destroy(device);
                    return Err(err);
                }
            }
        };
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: `device` is a live logical device and `sampler_info` borrows nothing.
        let default_sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
            Ok(sampler) => sampler,
            Err(err) => {
                if let Some(ref mut pool) = transfer_pool {
                    pool.destroy(device);
                }
                graphics_pool.destroy(device);
                return Err(VulkanError::driver(GfxOperation::CreateCommandPool, err));
            }
        };
        Ok(Self {
            graphics_pool,
            transfer_pool,
            default_sampler,
            samplers: SamplerCache::new(),
            image_exports: ImageExportPipelines::new(config.depth_range_unrestricted),
            config,
            timestamps_enabled: false,
            completed_timestamps: Vec::new(),
            timing: Arc::default(),
        })
    }

    pub(crate) fn timing(&self) -> Arc<SubmissionTimingCounters> {
        Arc::clone(&self.timing)
    }

    pub fn harvest_completed_busy_timings(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        self.graphics_pool
            .harvest_completed_busy_timings(device, completion, &self.timing)?;
        if let Some(transfer_pool) = self.transfer_pool.as_mut() {
            transfer_pool.harvest_completed_busy_timings(device, completion, &self.timing)?;
        }
        Ok(())
    }

    pub fn set_pipeline_timestamps_enabled(&mut self, enabled: bool) {
        self.timestamps_enabled = enabled;
        if !enabled {
            self.completed_timestamps.clear();
        }
    }

    pub fn drain_pipeline_timestamps(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<Vec<PipelineTimestampSample>, VulkanError> {
        if !self.timestamps_enabled {
            self.completed_timestamps.clear();
            return Ok(Vec::new());
        }
        self.graphics_pool.harvest_completed_timestamps(
            device,
            completion,
            self.config.timestamp_query,
            &mut self.completed_timestamps,
        )?;
        Ok(std::mem::take(&mut self.completed_timestamps))
    }

    #[must_use]
    pub const fn default_sampler(&self) -> vk::Sampler {
        self.default_sampler
    }

    pub fn samplers_and_caps(&mut self) -> (&mut SamplerCache, SamplerDeviceCaps) {
        (&mut self.samplers, self.config.sampler_caps)
    }

    #[must_use]
    pub const fn null_descriptor(&self) -> NullDescriptorSupport {
        self.config.null_descriptor
    }

    #[must_use]
    pub const fn buffer_descriptor_limits(&self) -> BufferDescriptorLimits {
        self.config.buffer_descriptor_limits
    }

    pub fn submit_ops(
        &mut self,
        ctx: &AllocatorContext<'_>,
        resources: &mut SubmitResources<'_>,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<QueueStep<SubmissionTicket>, VulkanError> {
        let config = self.config;
        let default_sampler = self.default_sampler;
        let (transfer_only, pool) = match (role, self.transfer_pool.as_mut()) {
            (QueueRole::Transfer, Some(transfer)) => (true, transfer),
            _ => (false, &mut self.graphics_pool),
        };
        resources
            .pipelines
            .drain_retired(ctx.device, ctx.completion)?;
        resources
            .sampler_heaps
            .drain_retired(ctx.device, ctx.completion)?;
        resources
            .resource_heaps
            .reap_retired(ctx.device, ctx.completion)?;
        let timestamps_enabled = self.timestamps_enabled;
        let slot = match pool.acquire_slot(&mut SlotAcquireContext {
            device: ctx.device,
            completion: ctx.completion,
            timestamp_config: config.timestamp_query,
            timestamps_enabled,
            completed_timestamps: &mut self.completed_timestamps,
            timing: &self.timing,
        })? {
            QueueStep::Done(slot) => slot,
            QueueStep::Wait(ticket) => return Ok(QueueStep::Wait(ticket)),
        };
        let cmd_buf = slot.cmd_buf;

        let mut args = RecordCommandArgs {
            alloc_ctx: ctx,
            allocator: resources.allocator,
            device: ctx.device,
            mesh_shader: resources.mesh_shader,
            capabilities: ctx.capabilities,
            completion: ctx.completion,
            cmd_buf,
            use_sync2: config.use_sync2,
            viewport_mode: if config.use_viewport_with_count {
                ViewportCountMode::DynamicWithCount
            } else {
                ViewportCountMode::FixedSingle
            },
            null_descriptor: config.null_descriptor,
            buffer_descriptor_limits: config.buffer_descriptor_limits,
            transfer_only,
            default_sampler,
            samplers: &mut self.samplers,
            sampler_caps: config.sampler_caps,
            sampler_heaps: resources.sampler_heaps,
            resource_heaps: resources.resource_heaps,
            descriptor_arena: &mut slot.descriptor_arena,
            image_exports: &mut self.image_exports,
            stencil_export_scratch: resources.stencil_export_scratch,
            compare_mirror_scratch: resources.compare_mirror_scratch,
            buffers: resources.buffers,
            images: resources.images,
            pipelines: resources.pipelines,
            ops,
            wait_tickets,
            timestamps: &mut slot.timestamps,
            busy_queries: &slot.busy_queries,
            timestamp_config: config.timestamp_query,
            record_timestamps: timestamps_enabled,
        };
        let record_res = record_command_ops(&mut args);
        let outcome = finish_or_reset_timestamps(&mut slot.timestamps, record_res)?;

        let ticket = finish_or_reset_timestamps(
            &mut slot.timestamps,
            ctx.completion
                .submit_command_buffer_with_waits(role, cmd_buf, outcome.all_waits),
        )?;
        slot.in_flight = Some(ticket);
        slot.busy_pending = true;
        apply_submitted_outcome(resources, outcome, ticket)?;
        Ok(QueueStep::Done(ticket))
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.graphics_pool.destroy(device);
        if let Some(pool) = self.transfer_pool.as_mut() {
            pool.destroy(device);
        }
        self.samplers.destroy_all(device);
        self.image_exports.destroy(device);
        if self.default_sampler != vk::Sampler::null() {
            // SAFETY: Device is idle during shutdown before destroying default sampler.
            unsafe { device.destroy_sampler(self.default_sampler, None) };
            self.default_sampler = vk::Sampler::null();
        }
    }
}
