// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{Actor, Flow, ReplySender};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, GfxError, ImageDesc, ImageHandle, MemoryPoolStats,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, SubmissionTicket,
};

use super::backend::MemoryBackend;
use super::{MemoryOpOutcome, PresentBlitCommand, SubmitStepOutcome, UploadStepOutcome};
use crate::error::VulkanError;
use crate::pipeline_table::PipelineTable;
use crate::staging_batch::{UploadBatchState, UploadBatchStepOutcome};

pub(super) enum MemoryCommand {
    OwnAllocatedByHeap {
        reply: ReplySender<Result<Vec<u64>, VulkanError>>,
    },
    MemoryStats {
        reply: ReplySender<MemoryOpOutcome<MemoryPoolStats>>,
    },
    CreateBuffer {
        desc: BufferDesc,
        reply: ReplySender<MemoryOpOutcome<BufferHandle>>,
    },
    CreateBuffers {
        descs: Box<[BufferDesc]>,
        reply: ReplySender<MemoryOpOutcome<Vec<Result<BufferHandle, GfxError>>>>,
    },
    DestroyBuffer {
        handle: BufferHandle,
        reply: ReplySender<MemoryOpOutcome<()>>,
    },
    BufferDeviceAddress {
        handle: BufferHandle,
        reply: ReplySender<Result<u64, VulkanError>>,
    },
    CreateImage {
        desc: ImageDesc,
        reply: ReplySender<MemoryOpOutcome<ImageHandle>>,
    },
    CreateImages {
        descs: Box<[ImageDesc]>,
        reply: ReplySender<MemoryOpOutcome<Vec<Result<ImageHandle, GfxError>>>>,
    },
    DestroyImage {
        handle: ImageHandle,
        reply: ReplySender<MemoryOpOutcome<()>>,
    },
    CreateSamplerHeapSet {
        descriptor_count: u32,
        reply: ReplySender<Result<SamplerHeapSetHandle, VulkanError>>,
    },
    UpdateSamplerHeapSet {
        handle: SamplerHeapSetHandle,
        updates: Box<[SamplerHeapUpdate]>,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    DestroySamplerHeapSet {
        handle: SamplerHeapSetHandle,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    CreateResourceHeapSet {
        descriptor_count: u32,
        reply: ReplySender<MemoryOpOutcome<ResourceHeapSetHandle>>,
    },
    UpdateResourceHeapSet {
        handle: ResourceHeapSetHandle,
        updates: Box<[ResourceHeapUpdate]>,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    DestroyResourceHeapSet {
        handle: ResourceHeapSetHandle,
        reply: ReplySender<MemoryOpOutcome<()>>,
    },
    UploadBufferStep {
        dst: BufferHandle,
        dst_offset: u64,
        data: Box<[u8]>,
        len_u64: u64,
        atom_size: u64,
        reply: ReplySender<MemoryOpOutcome<UploadStepOutcome>>,
    },
    UploadBuffersStep {
        state: UploadBatchState,
        atom_size: u64,
        reply: ReplySender<MemoryOpOutcome<UploadBatchStepOutcome>>,
    },
    SubmitOpsStep {
        role: QueueRole,
        ops: Box<[RecordedGpuOp]>,
        wait_tickets: Box<[SubmissionTicket]>,
        pipelines: Arc<PipelineTable>,
        mesh_shader: Option<ash::ext::mesh_shader::Device>,
        reply: ReplySender<MemoryOpOutcome<SubmitStepOutcome>>,
    },
    ReclaimMemory {
        target_bytes: u64,
        reply: ReplySender<MemoryOpOutcome<(ReclaimOutcome, Vec<u64>)>>,
    },
    ValidateImage {
        image: ImageHandle,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    SubmitPresentBlit {
        command: PresentBlitCommand,
        reply: ReplySender<MemoryOpOutcome<SubmissionTicket>>,
    },
    SetPipelineTimestampsEnabled {
        enabled: bool,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    DrainPipelineTimestamps {
        reply: ReplySender<Result<Vec<PipelineTimestampSample>, VulkanError>>,
    },
    Shutdown {
        reply: ReplySender<()>,
    },
}

pub(super) struct MemoryActor<B: MemoryBackend> {
    backend: B,
    cleanly_shut_down: bool,
}

impl<B: MemoryBackend> MemoryActor<B> {
    pub(super) const fn new(backend: B) -> Self {
        Self {
            backend,
            cleanly_shut_down: false,
        }
    }

    fn handle_resource_op(&mut self, message: MemoryCommand) -> Option<MemoryCommand> {
        match message {
            MemoryCommand::CreateBuffer { desc, reply } => {
                reply.send(self.backend.create_buffer(desc));
            }
            MemoryCommand::CreateBuffers { descs, reply } => {
                reply.send(self.backend.create_buffers(descs));
            }
            MemoryCommand::DestroyBuffer { handle, reply } => {
                reply.send(self.backend.destroy_buffer(handle));
            }
            MemoryCommand::BufferDeviceAddress { handle, reply } => {
                reply.send(self.backend.buffer_device_address(handle));
            }
            MemoryCommand::CreateImage { desc, reply } => {
                reply.send(self.backend.create_image(desc));
            }
            MemoryCommand::CreateImages { descs, reply } => {
                reply.send(self.backend.create_images(descs));
            }
            MemoryCommand::DestroyImage { handle, reply } => {
                reply.send(self.backend.destroy_image(handle));
            }
            MemoryCommand::CreateSamplerHeapSet {
                descriptor_count,
                reply,
            } => reply.send(self.backend.create_sampler_heap_set(descriptor_count)),
            MemoryCommand::UpdateSamplerHeapSet {
                handle,
                updates,
                reply,
            } => reply.send(self.backend.update_sampler_heap_set(handle, &updates)),
            MemoryCommand::DestroySamplerHeapSet { handle, reply } => {
                reply.send(self.backend.destroy_sampler_heap_set(handle));
            }
            MemoryCommand::CreateResourceHeapSet {
                descriptor_count,
                reply,
            } => reply.send(self.backend.create_resource_heap_set(descriptor_count)),
            MemoryCommand::UpdateResourceHeapSet {
                handle,
                updates,
                reply,
            } => reply.send(self.backend.update_resource_heap_set(handle, &updates)),
            MemoryCommand::DestroyResourceHeapSet { handle, reply } => {
                reply.send(self.backend.destroy_resource_heap_set(handle));
            }
            other => return Some(other),
        }
        None
    }
}

impl<B: MemoryBackend> Drop for MemoryActor<B> {
    fn drop(&mut self) {
        if !self.cleanly_shut_down {
            self.backend.destroy_subsystem(true);
            self.cleanly_shut_down = true;
        }
    }
}

impl<B: MemoryBackend> Actor for MemoryActor<B> {
    type Message = MemoryCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        let Some(message) = self.handle_resource_op(message) else {
            return Flow::Continue;
        };
        match message {
            MemoryCommand::OwnAllocatedByHeap { reply } => {
                reply.send(self.backend.own_allocated_by_heap());
            }
            MemoryCommand::MemoryStats { reply } => reply.send(self.backend.memory_stats()),
            MemoryCommand::UploadBufferStep {
                dst,
                dst_offset,
                data,
                len_u64,
                atom_size,
                reply,
            } => reply.send(
                self.backend
                    .upload_buffer_step(dst, dst_offset, data, len_u64, atom_size),
            ),
            MemoryCommand::UploadBuffersStep {
                state,
                atom_size,
                reply,
            } => reply.send(self.backend.upload_buffers_step(state, atom_size)),
            MemoryCommand::SubmitOpsStep {
                role,
                ops,
                wait_tickets,
                pipelines,
                mesh_shader,
                reply,
            } => reply.send(self.backend.submit_ops_step(
                role,
                ops,
                wait_tickets,
                &pipelines,
                mesh_shader.as_ref(),
            )),
            MemoryCommand::ReclaimMemory {
                target_bytes,
                reply,
            } => reply.send(self.backend.reclaim_memory(target_bytes)),
            MemoryCommand::ValidateImage { image, reply } => {
                reply.send(self.backend.validate_image(image));
            }
            MemoryCommand::SubmitPresentBlit { command, reply } => {
                reply.send(self.backend.submit_present_blit(command));
            }
            MemoryCommand::SetPipelineTimestampsEnabled { enabled, reply } => {
                reply.send(self.backend.set_pipeline_timestamps_enabled(enabled));
            }
            MemoryCommand::DrainPipelineTimestamps { reply } => {
                reply.send(self.backend.drain_pipeline_timestamps());
            }
            MemoryCommand::Shutdown { reply } => {
                self.backend.destroy_subsystem(false);
                self.cleanly_shut_down = true;
                reply.send(());
                return Flow::Stop;
            }
            MemoryCommand::CreateBuffer { .. }
            | MemoryCommand::CreateBuffers { .. }
            | MemoryCommand::DestroyBuffer { .. }
            | MemoryCommand::BufferDeviceAddress { .. }
            | MemoryCommand::CreateImage { .. }
            | MemoryCommand::CreateImages { .. }
            | MemoryCommand::DestroyImage { .. }
            | MemoryCommand::CreateSamplerHeapSet { .. }
            | MemoryCommand::UpdateSamplerHeapSet { .. }
            | MemoryCommand::DestroySamplerHeapSet { .. }
            | MemoryCommand::CreateResourceHeapSet { .. }
            | MemoryCommand::UpdateResourceHeapSet { .. }
            | MemoryCommand::DestroyResourceHeapSet { .. } => unreachable!(),
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        if !self.cleanly_shut_down {
            self.backend.destroy_subsystem(true);
            self.cleanly_shut_down = true;
        }
    }
}
