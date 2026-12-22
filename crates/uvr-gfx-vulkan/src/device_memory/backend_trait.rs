// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BufferDesc, BufferHandle, GfxError, ImageDesc, ImageHandle, MemoryPoolStats,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, SubmissionTicket,
};

use super::{MemoryOpOutcome, PresentBlitCommand, SubmitStepOutcome, UploadStepOutcome};
use crate::error::VulkanError;
use crate::pipeline_table::PipelineTable;
use crate::staging_batch::{UploadBatchState, UploadBatchStepOutcome};

pub(super) trait MemoryBackend: Send + 'static {
    fn own_allocated_by_heap(&mut self) -> Result<Vec<u64>, VulkanError>;
    fn memory_stats(&mut self) -> MemoryOpOutcome<MemoryPoolStats>;
    fn create_buffer(&mut self, desc: BufferDesc) -> MemoryOpOutcome<BufferHandle>;
    fn create_buffers(
        &mut self,
        descs: Box<[BufferDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<BufferHandle, GfxError>>>;
    fn destroy_buffer(&mut self, handle: BufferHandle) -> MemoryOpOutcome<()>;
    fn buffer_device_address(&mut self, handle: BufferHandle) -> Result<u64, VulkanError>;
    fn create_image(&mut self, desc: ImageDesc) -> MemoryOpOutcome<ImageHandle>;
    fn create_images(
        &mut self,
        descs: Box<[ImageDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<ImageHandle, GfxError>>>;
    fn destroy_image(&mut self, handle: ImageHandle) -> MemoryOpOutcome<()>;
    fn create_sampler_heap_set(
        &mut self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, VulkanError>;
    fn update_sampler_heap_set(
        &mut self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), VulkanError>;
    fn destroy_sampler_heap_set(&mut self, handle: SamplerHeapSetHandle)
    -> Result<(), VulkanError>;
    fn create_resource_heap_set(
        &mut self,
        descriptor_count: u32,
    ) -> MemoryOpOutcome<ResourceHeapSetHandle>;
    fn update_resource_heap_set(
        &mut self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), VulkanError>;
    fn destroy_resource_heap_set(&mut self, handle: ResourceHeapSetHandle) -> MemoryOpOutcome<()>;
    fn upload_buffer_step(
        &mut self,
        dst: BufferHandle,
        dst_offset: u64,
        data: Box<[u8]>,
        len_u64: u64,
        atom_size: u64,
    ) -> MemoryOpOutcome<UploadStepOutcome>;
    fn upload_buffers_step(
        &mut self,
        state: UploadBatchState,
        atom_size: u64,
    ) -> MemoryOpOutcome<UploadBatchStepOutcome>;
    fn submit_ops_step(
        &mut self,
        role: QueueRole,
        ops: Box<[RecordedGpuOp]>,
        wait_tickets: Box<[SubmissionTicket]>,
        pipelines: &PipelineTable,
        mesh_shader: Option<&ash::ext::mesh_shader::Device>,
    ) -> MemoryOpOutcome<SubmitStepOutcome>;
    fn reclaim_memory(&mut self, target_bytes: u64) -> MemoryOpOutcome<(ReclaimOutcome, Vec<u64>)>;
    fn validate_image(&mut self, image: ImageHandle) -> Result<(), VulkanError>;
    fn submit_present_blit(
        &mut self,
        command: PresentBlitCommand,
    ) -> MemoryOpOutcome<SubmissionTicket>;
    fn set_pipeline_timestamps_enabled(&mut self, enabled: bool) -> Result<(), VulkanError>;
    fn drain_pipeline_timestamps(&mut self) -> Result<Vec<PipelineTimestampSample>, VulkanError>;
    fn destroy_subsystem(&mut self, wait_idle_first: bool);
}
