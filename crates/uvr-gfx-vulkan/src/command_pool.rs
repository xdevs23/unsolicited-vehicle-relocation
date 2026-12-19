// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, QueueRole, RecordedGpuOp, SubmissionTicket};

use crate::allocator::AllocatorContext;
use crate::buffer::BufferTable;
use crate::command_record::{
    BufferDescriptorLimits, NullDescriptorSupport, RecordCommandArgs, record_command_ops,
};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::pipeline_table::PipelineTable;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sync::CompletionEngine;

struct CommandSlot {
    cmd_buf: vk::CommandBuffer,
    in_flight: Option<SubmissionTicket>,
    descriptor_arena: DescriptorPoolArena,
}

struct RolePool {
    pool: vk::CommandPool,
    slots: Vec<CommandSlot>,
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
            slots: Vec::new(),
        })
    }

    fn acquire_slot(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<usize, VulkanError> {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            let free = match slot.in_flight {
                None => true,
                Some(ticket) => completion.is_completed(ticket)?,
            };
            if free {
                slot.in_flight = None;
                slot.descriptor_arena.reset_used(device)?;
                // SAFETY: Vulkan FFI (`vkResetCommandBuffer`) is unavoidable via `ash::Device`; previous submission on `slot.cmd_buf` completed and `self.pool` was created with `RESET_COMMAND_BUFFER`.
                unsafe {
                    device.reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
                }
                .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
                return Ok(idx);
            }
        }

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `self.pool` belongs to `device` and access is serialized by the memory subsystem mutex.
        let bufs = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
        let Some(&cmd_buf) = bufs.first() else {
            return Err(VulkanError::driver(
                GfxOperation::CreateCommandPool,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ));
        };
        let idx = self.slots.len();
        self.slots.push(CommandSlot {
            cmd_buf,
            in_flight: None,
            descriptor_arena: DescriptorPoolArena::new(),
        });
        Ok(idx)
    }

    fn destroy(&mut self, device: &ash::Device) {
        for mut slot in self.slots.drain(..) {
            slot.descriptor_arena.destroy(device);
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
}

pub struct CommandSubmitter {
    graphics_pool: RolePool,
    transfer_pool: Option<RolePool>,
    default_sampler: vk::Sampler,
    samplers: SamplerCache,
    sampler_caps: SamplerDeviceCaps,
    use_sync2: bool,
    null_descriptor: NullDescriptorSupport,
    buffer_descriptor_limits: BufferDescriptorLimits,
}

impl CommandSubmitter {
    pub fn new(
        device: &ash::Device,
        graphics_family: u32,
        transfer_family: u32,
        use_sync2: bool,
        null_descriptor: NullDescriptorSupport,
        buffer_descriptor_limits: BufferDescriptorLimits,
        sampler_caps: SamplerDeviceCaps,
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
            sampler_caps,
            use_sync2,
            null_descriptor,
            buffer_descriptor_limits,
        })
    }

    pub fn submit_ops(
        &mut self,
        ctx: &AllocatorContext<'_>,
        resources: &mut SubmitResources<'_>,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, VulkanError> {
        let use_sync2 = self.use_sync2;
        let null_descriptor = self.null_descriptor;
        let buffer_descriptor_limits = self.buffer_descriptor_limits;
        let default_sampler = self.default_sampler;
        let sampler_caps = self.sampler_caps;
        let (transfer_only, pool) = match (role, self.transfer_pool.as_mut()) {
            (QueueRole::Transfer, Some(transfer)) => (true, transfer),
            _ => (false, &mut self.graphics_pool),
        };
        resources
            .pipelines
            .drain_retired(ctx.device, ctx.completion)?;
        let slot_idx = pool.acquire_slot(ctx.device, ctx.completion)?;
        let slot = &mut pool.slots[slot_idx];
        let cmd_buf = slot.cmd_buf;

        let mut args = RecordCommandArgs {
            device: ctx.device,
            completion: ctx.completion,
            cmd_buf,
            use_sync2,
            null_descriptor,
            buffer_descriptor_limits,
            transfer_only,
            default_sampler,
            samplers: &mut self.samplers,
            sampler_caps,
            descriptor_arena: &mut slot.descriptor_arena,
            buffers: resources.buffers,
            images: resources.images,
            pipelines: resources.pipelines,
            ops,
            wait_tickets,
        };
        let outcome = record_command_ops(&mut args)?;

        let ticket =
            ctx.completion
                .submit_command_buffer_with_waits(role, cmd_buf, &outcome.all_waits)?;
        slot.in_flight = Some(ticket);
        for (handle, layout) in outcome.final_layouts {
            if let Ok(record) = resources.images.get_mut(handle) {
                record.current_layout = layout;
            }
        }
        for handle in outcome.touched_buffers {
            resources.buffers.set_last_ticket(handle, ticket);
        }
        for handle in outcome.touched_images {
            resources.images.set_last_ticket(handle, ticket);
        }
        resources
            .pipelines
            .note_submission(&outcome.touched_pipelines, ticket)?;
        Ok(ticket)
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
