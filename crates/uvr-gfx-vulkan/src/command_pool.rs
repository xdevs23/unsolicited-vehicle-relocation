// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxOperation, PipelineTimestampSample, QueueRole, RecordedGpuOp, SubmissionTicket,
};

use crate::allocator::AllocatorContext;
use crate::buffer::BufferTable;
use crate::command_record::{
    BufferDescriptorLimits, NullDescriptorSupport, RecordCommandArgs, ViewportCountMode,
    finish_or_reset_timestamps, record_command_ops,
};
use crate::command_timestamps::{SlotTimestamps, TimestampQueryConfig};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::pipeline_table::PipelineTable;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::sync::{CompletionEngine, QueueStep};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotIndex {
    Front,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DoubleBufferSlot {
    Unallocated,
    Idle,
    InFlight(SubmissionTicket),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotAcquisition {
    Reuse(SlotIndex),
    Allocate(SlotIndex),
    Wait(SubmissionTicket),
}

enum PendingSlot {
    Unallocated,
    Busy(SubmissionTicket),
}

fn check_double_buffer_slot<F, E>(
    slot: DoubleBufferSlot,
    is_completed: &mut F,
) -> Result<Option<PendingSlot>, E>
where
    F: FnMut(SubmissionTicket) -> Result<bool, E>,
{
    match slot {
        DoubleBufferSlot::Unallocated => Ok(Some(PendingSlot::Unallocated)),
        DoubleBufferSlot::Idle => Ok(None),
        DoubleBufferSlot::InFlight(ticket) => {
            if is_completed(ticket)? {
                Ok(None)
            } else {
                Ok(Some(PendingSlot::Busy(ticket)))
            }
        }
    }
}

fn select_double_buffer_slot<F, E>(
    slots: [DoubleBufferSlot; 2],
    mut is_completed: F,
) -> Result<SlotAcquisition, E>
where
    F: FnMut(SubmissionTicket) -> Result<bool, E>,
{
    let [front, back] = slots;
    let Some(front_pending) = check_double_buffer_slot(front, &mut is_completed)? else {
        return Ok(SlotAcquisition::Reuse(SlotIndex::Front));
    };
    let Some(back_pending) = check_double_buffer_slot(back, &mut is_completed)? else {
        return Ok(SlotAcquisition::Reuse(SlotIndex::Back));
    };
    Ok(match (front_pending, back_pending) {
        (PendingSlot::Unallocated, _) => SlotAcquisition::Allocate(SlotIndex::Front),
        (_, PendingSlot::Unallocated) => SlotAcquisition::Allocate(SlotIndex::Back),
        (PendingSlot::Busy(t0), PendingSlot::Busy(t1)) => {
            SlotAcquisition::Wait(if t0.point <= t1.point { t0 } else { t1 })
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotTimestampAction {
    None,
    Harvest,
    Reset,
}

const fn slot_timestamp_action(
    has_recorded_spans: bool,
    timestamps_enabled: bool,
    has_in_flight_ticket: bool,
) -> SlotTimestampAction {
    if !has_recorded_spans {
        SlotTimestampAction::None
    } else if timestamps_enabled && has_in_flight_ticket {
        SlotTimestampAction::Harvest
    } else {
        SlotTimestampAction::Reset
    }
}

struct CommandSlot {
    cmd_buf: vk::CommandBuffer,
    in_flight: Option<SubmissionTicket>,
    descriptor_arena: DescriptorPoolArena,
    timestamps: SlotTimestamps,
}

impl CommandSlot {
    const fn state(slot: Option<&Self>) -> DoubleBufferSlot {
        match slot {
            None => DoubleBufferSlot::Unallocated,
            Some(Self {
                in_flight: None, ..
            }) => DoubleBufferSlot::Idle,
            Some(Self {
                in_flight: Some(ticket),
                ..
            }) => DoubleBufferSlot::InFlight(*ticket),
        }
    }
}

struct RolePool {
    pool: vk::CommandPool,
    slots: [Option<CommandSlot>; 2],
}

impl RolePool {
    fn new(device: &ash::Device, family_index: u32) -> Result<Self, VulkanError> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is a live logical device and `family_index` was enabled at device creation.
        let pool = unsafe { device.create_command_pool(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
        Ok(Self {
            pool,
            slots: [None, None],
        })
    }

    fn acquire_slot(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        timestamp_config: TimestampQueryConfig,
        timestamps_enabled: bool,
        completed_timestamps: &mut Vec<PipelineTimestampSample>,
    ) -> Result<QueueStep<&mut CommandSlot>, VulkanError> {
        let states = [
            CommandSlot::state(self.slots[0].as_ref()),
            CommandSlot::state(self.slots[1].as_ref()),
        ];
        let idx = match select_double_buffer_slot(states, |ticket| completion.is_completed(ticket))?
        {
            SlotAcquisition::Reuse(idx) | SlotAcquisition::Allocate(idx) => idx,
            SlotAcquisition::Wait(ticket) => return Ok(QueueStep::Wait(ticket)),
        };
        let slot_entry = match idx {
            SlotIndex::Front => &mut self.slots[0],
            SlotIndex::Back => &mut self.slots[1],
        };
        let slot = match slot_entry {
            Some(slot) => {
                match slot_timestamp_action(
                    slot.timestamps.has_recorded_spans(),
                    timestamps_enabled,
                    slot.in_flight.is_some(),
                ) {
                    SlotTimestampAction::None => {}
                    SlotTimestampAction::Harvest => {
                        slot.timestamps.harvest_completed(
                            device,
                            timestamp_config,
                            completed_timestamps,
                        );
                    }
                    SlotTimestampAction::Reset => slot.timestamps.reset_recorded(),
                }
                slot.in_flight = None;
                slot.descriptor_arena.reset_used(device)?;
                // SAFETY: Vulkan FFI (`vkResetCommandBuffer`) is unavoidable via `ash::Device`; previous submission on `slot.cmd_buf` completed and `self.pool` was created with `RESET_COMMAND_BUFFER`.
                unsafe {
                    device.reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
                }
                .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
                slot
            }
            empty @ None => {
                let alloc_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: `self.pool` belongs to `device` and access is serialized by the memory actor.
                let bufs = unsafe { device.allocate_command_buffers(&alloc_info) }
                    .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
                let Some(&cmd_buf) = bufs.first() else {
                    return Err(VulkanError::driver(
                        GfxOperation::CreateCommandPool,
                        vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    ));
                };
                empty.insert(CommandSlot {
                    cmd_buf,
                    in_flight: None,
                    descriptor_arena: DescriptorPoolArena::new(),
                    timestamps: SlotTimestamps::new(),
                })
            }
        };
        Ok(QueueStep::Done(slot))
    }

    fn harvest_completed_timestamps(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        timestamp_config: TimestampQueryConfig,
        out: &mut Vec<PipelineTimestampSample>,
    ) -> Result<(), VulkanError> {
        if !timestamp_config.is_supported() {
            return Ok(());
        }
        for slot in self.slots.iter_mut().flatten() {
            if !slot.timestamps.has_recorded_spans() {
                continue;
            }
            let Some(ticket) = slot.in_flight else {
                slot.timestamps.reset_recorded();
                continue;
            };
            if completion.is_completed(ticket)? {
                slot.timestamps
                    .harvest_completed(device, timestamp_config, out);
            }
        }
        Ok(())
    }

    fn destroy(&mut self, device: &ash::Device) {
        for slot in &mut self.slots {
            if let Some(mut slot) = slot.take() {
                slot.timestamps.destroy(device);
                slot.descriptor_arena.destroy(device);
            }
        }
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Device is idle during shutdown before destroying command pools.
            unsafe { device.destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

pub struct SubmitResources<'a> {
    pub buffers: &'a mut BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
}

#[derive(Debug, Clone, Copy)]
pub struct CommandSubmitterConfig {
    pub use_sync2: bool,
    pub use_viewport_with_count: bool,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub sampler_caps: SamplerDeviceCaps,
    pub timestamp_query: TimestampQueryConfig,
}

pub struct CommandSubmitter {
    graphics_pool: RolePool,
    transfer_pool: Option<RolePool>,
    default_sampler: vk::Sampler,
    samplers: SamplerCache,
    config: CommandSubmitterConfig,
    timestamps_enabled: bool,
    completed_timestamps: Vec<PipelineTimestampSample>,
}

impl CommandSubmitter {
    pub fn new(
        device: &ash::Device,
        graphics_family: u32,
        transfer_family: u32,
        config: CommandSubmitterConfig,
    ) -> Result<Self, VulkanError> {
        let mut graphics_pool = RolePool::new(device, graphics_family)?;
        let mut transfer_pool = if transfer_family == graphics_family {
            None
        } else {
            match RolePool::new(device, transfer_family) {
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
            config,
            timestamps_enabled: false,
            completed_timestamps: Vec::new(),
        })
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
        let timestamps_enabled = self.timestamps_enabled;
        let slot = match pool.acquire_slot(
            ctx.device,
            ctx.completion,
            config.timestamp_query,
            timestamps_enabled,
            &mut self.completed_timestamps,
        )? {
            QueueStep::Done(slot) => slot,
            QueueStep::Wait(ticket) => return Ok(QueueStep::Wait(ticket)),
        };
        let cmd_buf = slot.cmd_buf;

        let mut args = RecordCommandArgs {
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
            descriptor_arena: &mut slot.descriptor_arena,
            buffers: resources.buffers,
            images: resources.images,
            pipelines: resources.pipelines,
            ops,
            wait_tickets,
            timestamps: &mut slot.timestamps,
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
        for (handle, layout) in outcome.final_layouts {
            if let Ok(record) = resources.images.get_mut(handle) {
                record.current_layout = layout;
            }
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
        resources
            .pipelines
            .note_submission(&outcome.touched_pipelines, ticket)?;
        Ok(QueueStep::Done(ticket))
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.graphics_pool.destroy(device);
        if let Some(pool) = self.transfer_pool.as_mut() {
            pool.destroy(device);
        }
        self.samplers.destroy_all(device);
        if self.default_sampler != vk::Sampler::null() {
            // SAFETY: Device is idle during shutdown before destroying default sampler.
            unsafe { device.destroy_sampler(self.default_sampler, None) };
            self.default_sampler = vk::Sampler::null();
        }
    }
}

#[cfg(test)]
#[path = "command_pool_tests.rs"]
mod tests;
