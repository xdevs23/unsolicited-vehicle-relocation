// SPDX-License-Identifier: MIT

mod actor;
mod backend;
mod backend_trait;
mod batch_create;
#[cfg(test)]
mod fake_backend;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use ash::vk;
use uvr_actor::{ActorHandle, Intake, spawn};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, GfxActorRole, GfxError, GpuCapabilities, ImageDesc, ImageHandle,
    MemoryPoolStats, PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp,
    ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate,
    StagingUploadResult, SubmissionTicket,
};

use self::actor::{MemoryActor, MemoryCommand};
use self::backend::VulkanMemoryBackend;
use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::BufferTable;
use crate::command_pool::CommandSubmitter;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::instance::VulkanInstance;
use crate::pipeline_table::PipelineTable;
use crate::pressure::PendingPressureEvent;
use crate::resource_heap_set::ResourceHeapSetPool;
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::staging::StagingRing;
use crate::staging_batch::{UploadBatchState, UploadBatchStepOutcome};
use crate::sync::CompletionEngine;

pub struct MemorySubsystem {
    pub allocator: VulkanAllocator,
    pub buffers: BufferTable,
    pub images: ImageTable,
    pub staging: StagingRing,
    pub commands: CommandSubmitter,
    pub sampler_heaps: SamplerHeapSetPool,
    pub resource_heaps: ResourceHeapSetPool,
    pub depth_copy_scratch: Option<(BufferHandle, u64)>,
    pub compare_mirror_scratch: Option<(BufferHandle, u64)>,
}

pub(crate) struct MemoryActorContext {
    pub(crate) instance: Arc<VulkanInstance>,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) capabilities: Arc<GpuCapabilities>,
    pub(crate) has_memory_budget: bool,
    pub(crate) has_maintenance5: bool,
    pub(crate) queue_families: Vec<u32>,
    pub(crate) completion: Arc<CompletionEngine>,
}

impl MemoryActorContext {
    pub(super) fn as_allocator_context(&self) -> AllocatorContext<'_> {
        AllocatorContext {
            instance: &self.instance,
            physical_device: self.physical_device,
            device: &self.device,
            capabilities: &self.capabilities,
            has_memory_budget: self.has_memory_budget,
            has_maintenance5: self.has_maintenance5,
            queue_families: &self.queue_families,
            completion: &self.completion,
        }
    }
}

pub(crate) struct MemoryOpOutcome<T> {
    pub(crate) result: Result<T, VulkanError>,
    pub(crate) pressure_events: Vec<PendingPressureEvent>,
    pub(crate) own_allocated: Vec<u64>,
}

pub(crate) enum UploadStepOutcome {
    Done(StagingUploadResult),
    Wait {
        ticket: SubmissionTicket,
        data: Box<[u8]>,
    },
}

pub(crate) enum SubmitStepOutcome {
    Done(SubmissionTicket),
    Wait {
        ticket: SubmissionTicket,
        ops: Box<[RecordedGpuOp]>,
        wait_tickets: Box<[SubmissionTicket]>,
    },
}

pub(crate) struct PresentBlitCommand {
    pub(crate) image: ImageHandle,
    pub(crate) wait_tickets: Box<[SubmissionTicket]>,
    pub(crate) use_sync2: bool,
    pub(crate) dst_extent: vk::Extent2D,
    pub(crate) cmd_buf: vk::CommandBuffer,
    pub(crate) acquire_sem: vk::Semaphore,
    pub(crate) dst_image: vk::Image,
    pub(crate) present_sem: vk::Semaphore,
}

pub(crate) struct MemoryActorHandle {
    handle: ActorHandle<MemoryCommand>,
}

impl MemoryActorHandle {
    pub(crate) fn spawn(
        context: MemoryActorContext,
        subsystem: MemorySubsystem,
    ) -> Result<Self, VulkanError> {
        let actor = MemoryActor::new(VulkanMemoryBackend::new(context, subsystem));
        let handle = spawn("uvr-gfx-memory", Intake::unbounded(), actor).map_err(|source| {
            VulkanError::ActorSpawn {
                actor: GfxActorRole::Memory,
                source,
            }
        })?;
        Ok(Self { handle })
    }

    fn ask_memory<R, F>(&self, build: F) -> Result<R, GfxError>
    where
        R: Send + 'static,
        F: FnOnce(uvr_actor::ReplySender<R>) -> MemoryCommand,
    {
        self.handle
            .ask(build)
            .map_err(|source| GfxError::from(VulkanError::actor_ask(GfxActorRole::Memory, source)))
    }

    pub(crate) fn own_allocated_by_heap(&self) -> Result<Vec<u64>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::OwnAllocatedByHeap { reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn memory_stats(&self) -> Result<MemoryOpOutcome<MemoryPoolStats>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::MemoryStats { reply })
    }

    pub(crate) fn create_buffer(
        &self,
        desc: BufferDesc,
    ) -> Result<MemoryOpOutcome<BufferHandle>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateBuffer { desc, reply })
    }

    pub(crate) fn create_buffers(
        &self,
        descs: Box<[BufferDesc]>,
    ) -> Result<MemoryOpOutcome<Vec<Result<BufferHandle, GfxError>>>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateBuffers { descs, reply })
    }

    pub(crate) fn destroy_buffer(
        &self,
        handle: BufferHandle,
    ) -> Result<MemoryOpOutcome<()>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::DestroyBuffer { handle, reply })
    }

    pub(crate) fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.ask_memory(|reply| MemoryCommand::BufferDeviceAddress { handle, reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn create_image(
        &self,
        desc: ImageDesc,
    ) -> Result<MemoryOpOutcome<ImageHandle>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateImage { desc, reply })
    }

    pub(crate) fn create_images(
        &self,
        descs: Box<[ImageDesc]>,
    ) -> Result<MemoryOpOutcome<Vec<Result<ImageHandle, GfxError>>>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateImages { descs, reply })
    }

    pub(crate) fn destroy_image(
        &self,
        handle: ImageHandle,
    ) -> Result<MemoryOpOutcome<()>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::DestroyImage { handle, reply })
    }

    pub(crate) fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateSamplerHeapSet {
            descriptor_count,
            reply,
        })?
        .map_err(GfxError::from)
    }

    pub(crate) fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: Box<[SamplerHeapUpdate]>,
    ) -> Result<(), GfxError> {
        self.ask_memory(|reply| MemoryCommand::UpdateSamplerHeapSet {
            handle,
            updates,
            reply,
        })?
        .map_err(GfxError::from)
    }

    pub(crate) fn destroy_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
    ) -> Result<(), GfxError> {
        self.ask_memory(|reply| MemoryCommand::DestroySamplerHeapSet { handle, reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn create_resource_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<MemoryOpOutcome<ResourceHeapSetHandle>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::CreateResourceHeapSet {
            descriptor_count,
            reply,
        })
    }

    pub(crate) fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: Box<[ResourceHeapUpdate]>,
    ) -> Result<(), GfxError> {
        self.ask_memory(|reply| MemoryCommand::UpdateResourceHeapSet {
            handle,
            updates,
            reply,
        })?
        .map_err(GfxError::from)
    }

    pub(crate) fn destroy_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
    ) -> Result<MemoryOpOutcome<()>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::DestroyResourceHeapSet { handle, reply })
    }

    pub(crate) fn upload_buffer_step(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: Box<[u8]>,
        len_u64: u64,
        atom_size: u64,
    ) -> Result<MemoryOpOutcome<UploadStepOutcome>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::UploadBufferStep {
            dst,
            dst_offset,
            data,
            len_u64,
            atom_size,
            reply,
        })
    }

    pub(crate) fn upload_buffers_step(
        &self,
        state: UploadBatchState,
        atom_size: u64,
    ) -> Result<MemoryOpOutcome<UploadBatchStepOutcome>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::UploadBuffersStep {
            state,
            atom_size,
            reply,
        })
    }

    pub(crate) fn submit_ops_step(
        &self,
        role: QueueRole,
        ops: Box<[RecordedGpuOp]>,
        wait_tickets: Box<[SubmissionTicket]>,
        pipelines: Arc<PipelineTable>,
        mesh_shader: Option<ash::ext::mesh_shader::Device>,
    ) -> Result<MemoryOpOutcome<SubmitStepOutcome>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::SubmitOpsStep {
            role,
            ops,
            wait_tickets,
            pipelines,
            mesh_shader,
            reply,
        })
    }

    pub(crate) fn reclaim_memory(
        &self,
        target_bytes: u64,
    ) -> Result<MemoryOpOutcome<(ReclaimOutcome, Vec<u64>)>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::ReclaimMemory {
            target_bytes,
            reply,
        })
    }

    pub(crate) fn validate_image(&self, image: ImageHandle) -> Result<(), GfxError> {
        self.ask_memory(|reply| MemoryCommand::ValidateImage { image, reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn submit_present_blit(
        &self,
        command: PresentBlitCommand,
    ) -> Result<MemoryOpOutcome<SubmissionTicket>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::SubmitPresentBlit { command, reply })
    }

    pub(crate) fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.ask_memory(|reply| MemoryCommand::SetPipelineTimestampsEnabled { enabled, reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn drain_pipeline_timestamps(
        &self,
    ) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.ask_memory(|reply| MemoryCommand::DrainPipelineTimestamps { reply })?
            .map_err(GfxError::from)
    }

    pub(crate) fn shutdown(&self) {
        if let Err(err) = self.handle.ask(|reply| MemoryCommand::Shutdown { reply }) {
            eprintln!("uvr-gfx-vulkan: memory actor shutdown request failed: {err}");
        }
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-gfx-vulkan: memory actor stop wait failed: {err}");
        }
    }
}
