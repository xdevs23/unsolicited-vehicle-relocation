// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, PipelineTimestampSample, SubmissionTicket, TimelinePoint};

use crate::command_pool_slot::{
    INITIAL_COMMAND_SLOTS, SlotTimestampAction, acquire_or_grow_slot, select_command_slot,
    slot_timestamp_action,
};
use crate::command_timestamps::{SlotTimestamps, TimestampQueryConfig};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::submission_timing::{QueueBusyClock, SlotBusyQueries, SubmissionTimingCounters};
use crate::sync::{CompletionEngine, QueueStep};

pub(crate) struct CommandSlot {
    pub(crate) cmd_buf: vk::CommandBuffer,
    pub(crate) in_flight: Option<SubmissionTicket>,
    pub(crate) busy_pending: bool,
    pub(crate) descriptor_arena: DescriptorPoolArena,
    pub(crate) timestamps: SlotTimestamps,
    pub(crate) busy_queries: SlotBusyQueries,
}

pub(crate) struct SlotAcquireContext<'a> {
    pub(crate) device: &'a ash::Device,
    pub(crate) completion: &'a CompletionEngine,
    pub(crate) timestamp_config: TimestampQueryConfig,
    pub(crate) timestamps_enabled: bool,
    pub(crate) completed_timestamps: &'a mut Vec<PipelineTimestampSample>,
    pub(crate) timing: &'a SubmissionTimingCounters,
}

pub(crate) struct CommandSlotRing {
    pool: vk::CommandPool,
    slots: Vec<CommandSlot>,
    busy_config: TimestampQueryConfig,
    busy_clock: QueueBusyClock,
}

impl CommandSlotRing {
    pub(crate) fn new(
        device: &ash::Device,
        family_index: u32,
        busy_config: TimestampQueryConfig,
    ) -> Result<Self, VulkanError> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is a live logical device and `family_index` was enabled at device creation.
        let pool = unsafe { device.create_command_pool(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
        let mut ring = Self {
            pool,
            slots: Vec::new(),
            busy_config,
            busy_clock: QueueBusyClock::new(busy_config),
        };
        if let Err(err) = ring.grow(device, INITIAL_COMMAND_SLOTS) {
            ring.destroy(device);
            return Err(err);
        }
        Ok(ring)
    }

    fn grow(&mut self, device: &ash::Device, additional: u32) -> Result<usize, VulkanError> {
        let first_new = self.slots.len();
        for _ in 0..additional {
            let mut busy_queries = match SlotBusyQueries::new(device, self.busy_config) {
                Ok(queries) => queries,
                Err(err) => {
                    return if self.slots.len() > first_new {
                        Ok(first_new)
                    } else {
                        Err(err)
                    };
                }
            };
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: `self.pool` belongs to `device` and access is serialized by the memory actor.
            let allocated =
                unsafe { device.allocate_command_buffers(&alloc_info) }.and_then(|cmd_bufs| {
                    cmd_bufs
                        .first()
                        .copied()
                        .ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
                });
            match allocated {
                Ok(cmd_buf) => self.slots.push(CommandSlot {
                    cmd_buf,
                    in_flight: None,
                    busy_pending: false,
                    descriptor_arena: DescriptorPoolArena::new(),
                    timestamps: SlotTimestamps::new(),
                    busy_queries,
                }),
                Err(err) => {
                    busy_queries.destroy(device);
                    return if self.slots.len() > first_new {
                        Ok(first_new)
                    } else {
                        Err(VulkanError::driver(GfxOperation::CreateCommandPool, err))
                    };
                }
            }
        }
        Ok(first_new)
    }

    pub(crate) fn harvest_completed_busy_timings(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        timing: &SubmissionTimingCounters,
    ) -> Result<(), VulkanError> {
        let mut completed: Vec<(TimelinePoint, usize)> = Vec::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if !slot.busy_pending {
                continue;
            }
            if let Some(ticket) = slot.in_flight
                && completion.is_completed(ticket)?
            {
                completed.push((ticket.point, idx));
            }
        }
        completed.sort_unstable_by_key(|&(point, _)| point);
        for (_, idx) in completed {
            let slot = &mut self.slots[idx];
            slot.busy_pending = false;
            slot.busy_queries
                .harvest_completed(device, &mut self.busy_clock, timing);
        }
        Ok(())
    }

    pub(crate) fn acquire_slot(
        &mut self,
        ctx: &mut SlotAcquireContext<'_>,
    ) -> Result<QueueStep<&mut CommandSlot>, VulkanError> {
        self.harvest_completed_busy_timings(ctx.device, ctx.completion, ctx.timing)?;
        let tickets = self.slots.iter().map(|slot| slot.in_flight);
        let selection = select_command_slot(tickets, |ticket| ctx.completion.is_completed(ticket))?;
        let idx = match acquire_or_grow_slot(selection, |additional| {
            self.grow(ctx.device, additional)
        })? {
            Ok(idx) => idx,
            Err(ticket) => return Ok(QueueStep::Wait(ticket)),
        };
        let slot = self.slots.get_mut(idx).ok_or_else(|| {
            VulkanError::driver(
                GfxOperation::CreateCommandPool,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            )
        })?;
        match slot_timestamp_action(
            slot.timestamps.has_recorded_spans(),
            ctx.timestamps_enabled,
            slot.in_flight.is_some(),
        ) {
            SlotTimestampAction::None => {}
            SlotTimestampAction::Harvest => slot.timestamps.harvest_completed(
                ctx.device,
                ctx.timestamp_config,
                ctx.completed_timestamps,
            ),
            SlotTimestampAction::Reset => slot.timestamps.reset_recorded(),
        }
        if slot.in_flight.take().is_some() && slot.busy_pending {
            slot.busy_pending = false;
            slot.busy_queries
                .harvest_completed(ctx.device, &mut self.busy_clock, ctx.timing);
        }
        slot.descriptor_arena.reset_used(ctx.device)?;
        // SAFETY: Vulkan FFI (`vkResetCommandBuffer`) is unavoidable via `ash::Device`; previous submission on `slot.cmd_buf` completed and `self.pool` was created with `RESET_COMMAND_BUFFER`.
        unsafe {
            ctx.device
                .reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
        Ok(QueueStep::Done(slot))
    }

    pub(crate) fn harvest_completed_timestamps(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        timestamp_config: TimestampQueryConfig,
        out: &mut Vec<PipelineTimestampSample>,
    ) -> Result<(), VulkanError> {
        if !timestamp_config.is_supported() {
            return Ok(());
        }
        for slot in &mut self.slots {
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

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for mut slot in self.slots.drain(..) {
            slot.timestamps.destroy(device);
            slot.busy_queries.destroy(device);
            slot.descriptor_arena.destroy(device);
        }
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Device is idle during shutdown before destroying command pools.
            unsafe { device.destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}
