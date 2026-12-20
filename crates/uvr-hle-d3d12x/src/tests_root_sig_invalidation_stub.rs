// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor, PipelineTier,
    ResolvedPipeline, StageBytecodeRef,
};

struct TableLimitsResolver {
    descriptor_slots: Option<u32>,
    table_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolver for TableLimitsResolver {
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
        self.descriptor_slots
    }

    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.table_limits.clone()
    }

    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        None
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

pub(super) struct TableLimitsResolverFactory {
    pub(super) descriptor_slots: Option<u32>,
    pub(super) table_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolverFactory for TableLimitsResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(TableLimitsResolver {
            descriptor_slots: self.descriptor_slots,
            table_limits: self.table_limits.clone(),
        }))
    }
}
