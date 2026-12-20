// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor, PipelineTier,
    ResolvedPipeline, StageBytecodeRef,
};

struct ConfiguredSlotLimitResolver {
    descriptor_slots: Option<u32>,
    table_slot_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolver for ConfiguredSlotLimitResolver {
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
        self.descriptor_slots
    }

    fn pipeline_sampler_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _handle: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.table_slot_limits.clone()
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

pub(super) struct ConfiguredSlotLimitFactory {
    pub descriptor_slots: Option<u32>,
    pub table_slot_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolverFactory for ConfiguredSlotLimitFactory {
    fn create_resolver(
        &self,
        _device: Arc<dyn GraphicsDevice>,
        _config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(ConfiguredSlotLimitResolver {
            descriptor_slots: self.descriptor_slots,
            table_slot_limits: self.table_slot_limits.clone(),
        }))
    }
}
