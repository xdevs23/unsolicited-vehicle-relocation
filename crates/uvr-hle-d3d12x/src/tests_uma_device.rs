// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::clear_com_vtables;
use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsBackendConsumer,
    GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor, PipelineTier,
    ResolvedPipeline, StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use crate::D3D12XModule;
use crate::abi::{D3D12_RESOURCE_DIMENSION_BUFFER, D3D12Range, D3D12ResourceDesc, DxgiSampleDesc};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};

struct StaticPipelineResolver;

impl PipelineResolver for StaticPipelineResolver {
    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1FastLinked,
            gpl_fast_linked: true,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _desc: &PipelineStateDescriptor,
        _stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let Some(two) = NonZeroU64::new(2) else {
            return Err(GfxError::HandleSpaceExhausted);
        };
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(two),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(
        &self,
        _sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }

    fn pipeline_descriptor_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_sampler_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _handle: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_sampler_table_slot_limits(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<InlineSamplerBinding>> {
        None
    }

    fn pipeline_uses_sampler_heap(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn pipeline_uses_global_va_table(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn compute_workgroup_size(&self, _handle: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

pub(crate) struct StaticPipelineResolverFactory;

struct SplitSlotResolver {
    descriptor_slots: u32,
    sampler_slots: u32,
}

impl PipelineResolver for SplitSlotResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _: &PipelineStateDescriptor,
        _: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }
    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(self.descriptor_slots)
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(self.sampler_slots)
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        Some(Vec::new())
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

pub(crate) struct SplitSlotResolverFactory {
    pub descriptor_slots: u32,
    pub sampler_slots: u32,
}

impl PipelineResolverFactory for SplitSlotResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(SplitSlotResolver {
            descriptor_slots: self.descriptor_slots,
            sampler_slots: self.sampler_slots,
        }))
    }
}

impl PipelineResolverFactory for StaticPipelineResolverFactory {
    fn create_resolver(
        &self,
        _device: Arc<dyn GraphicsDevice>,
        _config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(StaticPipelineResolver))
    }
}

#[test]
fn placed_uma_default_resource_maps_and_unmaps_to_gpu_buffer() {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let guest_mem = match GuestBuffer::new_zeroed(256) {
        Ok(buf) => buf,
        Err(err) => panic!("guest buffer allocation failed: {err}"),
    };
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let mut out_slot = 0u64;
    let placed = create_com_obj(
        &module,
        dev,
        133,
        &[
            guest_mem.addr(),
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let mut mapped_ptr = 0u64;
    assert_eq!(
        module
            .invoke_com(
                placed.iface_id,
                placed.handle,
                8,
                &[0, 0, ptr_u64(&raw mut mapped_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(mapped_ptr, guest_mem.addr());
    assert!(guest_mem.write_at(0, &[0xDE, 0xAD, 0xBE, 0xEF]));
    let range = D3D12Range { begin: 0, end: 4 };
    assert_eq!(
        module
            .invoke_com(
                placed.iface_id,
                placed.handle,
                9,
                &[0, ptr_u64(&raw const range)],
            )
            .return_value,
        HRESULT_S_OK
    );
    let guard = match mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.uploads.len(), 1);
    assert_eq!(guard.uploads[0].1, 0);
    assert_eq!(guard.uploads[0].2, vec![0xDE, 0xAD, 0xBE, 0xEF]);
    drop(guard);
    module.release_com(placed.iface_id, placed.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn device_open_falls_back_when_presentation_extensions_unavailable() {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    match mock_state.lock() {
        Ok(mut g) => g.fail_presentation_open = true,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let guard = match mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.open_requests, vec![true, false]);
    drop(guard);
    module.release_com(dev.iface_id, dev.handle);
}
