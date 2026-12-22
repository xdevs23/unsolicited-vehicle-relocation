// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary,
    DrawVariantKey, GfxError, GpuCapabilities, GpuFeatureFlags, GpuPressureObserver,
    GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats, ObserverId,
    PipelineCacheIdentity, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult,
    SubmissionTicket, Swapchain, SwapchainConfig,
};

use crate::tests_fixtures::mock_gpu_capabilities;

#[derive(Clone, Default)]
pub(crate) struct DeltaMockState {
    pub(crate) next_delta: Vec<u8>,
    pub(crate) full_blob: Vec<u8>,
    pub(crate) legacy_export_only: bool,
    pub(crate) delta_export_calls: usize,
    pub(crate) full_export_calls: usize,
    pub(crate) batch_import_calls: Vec<Vec<Vec<u8>>>,
    pub(crate) single_import_calls: Vec<Vec<u8>>,
    pub(crate) merge_blob_calls: Vec<Vec<Vec<u8>>>,
    pub(crate) fail_batch_import: bool,
    pub(crate) reject_single_import_payload: Option<Vec<u8>>,
}

pub(crate) struct DeltaMockDevice {
    caps: GpuCapabilities,
    state: ConsistentCell<DeltaMockState>,
}

impl DeltaMockDevice {
    pub(crate) fn new(id: PipelineCacheIdentity) -> Arc<Self> {
        let features = GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::DYNAMIC_RENDERING;
        Arc::new(Self {
            caps: mock_gpu_capabilities(features, id),
            state: ConsistentCell::new(DeltaMockState::default()),
        })
    }

    pub(crate) fn update(&self, f: impl FnOnce(&mut DeltaMockState)) {
        self.state.modify(|cur| {
            let mut next = cur.clone();
            f(&mut next);
            (next, ())
        });
    }

    pub(crate) fn snapshot(&self) -> DeltaMockState {
        (*self.state.read()).clone()
    }
}

impl GraphicsDevice for DeltaMockDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        Ok(MemoryBudgetSnapshot {
            budgets: None,
            pressure: None,
        })
    }
    fn create_swapchain(&self, _: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        Ok(MemoryPoolStats::default())
    }
    fn create_buffer(&self, _: &BufferDesc) -> Result<BufferHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_buffer(&self, _: BufferHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn buffer_device_address(&self, _: BufferHandle) -> Result<u64, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn create_image(&self, _: &ImageDesc) -> Result<ImageHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_image(&self, _: ImageHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_sampler_heap_set(&self, _: u32) -> Result<SamplerHeapSetHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn update_sampler_heap_set(
        &self,
        _: SamplerHeapSetHandle,
        _: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        Ok(())
    }
    fn destroy_sampler_heap_set(&self, _: SamplerHeapSetHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_resource_heap_set(&self, _: u32) -> Result<ResourceHeapSetHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn update_resource_heap_set(
        &self,
        _: ResourceHeapSetHandle,
        _: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        Ok(())
    }
    fn destroy_resource_heap_set(&self, _: ResourceHeapSetHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn upload_buffer(
        &self,
        _: BufferHandle,
        _: u64,
        _: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn submit_ops(
        &self,
        _: QueueRole,
        _: &[RecordedGpuOp],
        _: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn is_ticket_completed(&self, _: SubmissionTicket) -> Result<bool, GfxError> {
        Ok(true)
    }
    fn wait_ticket(&self, _: SubmissionTicket) -> Result<(), GfxError> {
        Ok(())
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn reclaim_memory(&self, _: u64) -> Result<ReclaimOutcome, GfxError> {
        Ok(ReclaimOutcome::default())
    }
    fn register_pressure_observer(
        &self,
        _: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn unregister_pressure_observer(&self, _: ObserverId) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_pipeline_layout(
        &self,
        _: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_pipeline_layout(&self, _: PipelineLayoutHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_graphics_pipeline_library(
        &self,
        _: &PipelineLibraryPart,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_pipeline_library(&self, _: PipelineLibraryHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn link_graphics_pipeline(
        &self,
        _: &[PipelineLibraryHandle],
        _: PipelineLayoutHandle,
        _: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[CompiledShaderStage],
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn create_compute_pipeline(
        &self,
        _: &CompiledShaderStage,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_pipeline(&self, _: PipelineHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        let blob = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.full_export_calls += 1;
            let out = next.full_blob.clone();
            (next, out)
        });
        Ok(blob)
    }
    fn export_pipeline_cache_delta(&self) -> Result<Option<Vec<u8>>, GfxError> {
        let out = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.delta_export_calls += 1;
            let res = if next.legacy_export_only {
                None
            } else {
                Some(std::mem::take(&mut next.next_delta))
            };
            (next, res)
        });
        Ok(out)
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        let owned = data.to_vec();
        let rejected = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.single_import_calls.push(owned.clone());
            let reject = next.reject_single_import_payload.as_deref() == Some(owned.as_slice());
            (next, reject)
        });
        if rejected {
            return Err(GfxError::DeviceUnavailable);
        }
        Ok(())
    }
    fn import_pipeline_cache_batch(&self, blobs: &[&[u8]]) -> Result<(), GfxError> {
        let owned: Vec<Vec<u8>> = blobs.iter().map(|b| b.to_vec()).collect();
        let fail = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.batch_import_calls.push(owned);
            let should_fail = next.fail_batch_import;
            (next, should_fail)
        });
        if fail {
            return Err(GfxError::DeviceUnavailable);
        }
        Ok(())
    }
    fn merge_pipeline_cache_blobs(&self, blobs: &[&[u8]]) -> Result<Option<Vec<u8>>, GfxError> {
        let owned: Vec<Vec<u8>> = blobs.iter().map(|b| b.to_vec()).collect();
        let merged = self.state.modify(|cur| {
            let mut next = cur.clone();
            next.merge_blob_calls.push(owned.clone());
            let mut combined = BTreeSet::new();
            for blob in &owned {
                combined.extend(blob.iter().copied());
            }
            (next, combined.into_iter().collect::<Vec<u8>>())
        });
        Ok(Some(merged))
    }
    fn set_pipeline_timestamps_enabled(&self, _: bool) -> Result<(), GfxError> {
        Ok(())
    }
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        Ok(Vec::new())
    }
}
