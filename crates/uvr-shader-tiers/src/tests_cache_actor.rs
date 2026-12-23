// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use uvr_actor::{AskError, Latest};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, ContentDigest, CreatedPipeline,
    CreatedPipelineLibrary, DrawVariantKey, GfxError, GpuCapabilities, GpuPressureObserver,
    GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats, ObserverId,
    PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle,
    PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor, PipelineTier,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult,
    SubmissionTicket, Swapchain, SwapchainConfig, TimelinePoint,
};
use uvr_shader_core::{LoweringProfile, LoweringTarget};

use crate::cache::{
    LibraryKind, PipelineCacheKind, PipelineInsertOrigin, PipelineMetadata, ReadyPipelineInsert,
    ResolverCache,
};
use crate::cache_actor::CacheStore;
use crate::cost_model::{IrCharacteristics, Tier2Key};
use crate::disk_cache::{StartupCacheData, Tier2Strategy};
use crate::gpl_build::{LiftedIrRetention, PipelineBuilder};
use crate::tests_fixtures::{SampleGraphicsInput, build_tools, gpl_features, sample_identity};
use crate::tests_mock::MockDevice;
use crate::tier2_build::build_graphics_tier2_template;
use crate::worker::{CompletedTier2, WorkerDrain};

fn nz(v: u64) -> NonZeroU64 {
    let Some(nz) = NonZeroU64::new(v) else {
        panic!("expected non-zero u64");
    };
    nz
}

pub(crate) fn empty_metadata() -> PipelineMetadata {
    PipelineMetadata {
        descriptor_slot_count: 1,
        sampler_slot_count: 0,
        table_slot_limits: Vec::new(),
        sampler_table_slot_limits: Vec::new(),
        inline_samplers: Vec::new(),
        fixed_sampled_image_bindings: Vec::new(),
        fixed_storage_image_bindings: Vec::new(),
        layout_flags: crate::cache_types::PipelineLayoutFlags::default(),
        compute_workgroup_size: None,
    }
}

fn graphics_ticket(point: u64) -> SubmissionTicket {
    SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(nz(point)),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StopTrigger {
    CreateLayout,
    CreateLibrary,
}

struct StopCacheOnOpDevice {
    inner: Arc<MockDevice>,
    cache: Arc<CacheStore>,
    trigger: StopTrigger,
}

impl GraphicsDevice for StopCacheOnOpDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        self.inner.capabilities()
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        self.inner.refresh_memory_budgets()
    }
    fn create_swapchain(&self, cfg: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        self.inner.create_swapchain(cfg)
    }
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        self.inner.memory_stats()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        self.inner.destroy_buffer(handle)
    }
    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.inner.buffer_device_address(handle)
    }
    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        self.inner.create_image(desc)
    }
    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError> {
        self.inner.destroy_image(handle)
    }
    fn create_sampler_heap_set(&self, count: u32) -> Result<SamplerHeapSetHandle, GfxError> {
        self.inner.create_sampler_heap_set(count)
    }
    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_sampler_heap_set(handle, updates)
    }
    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_sampler_heap_set(handle)
    }
    fn create_resource_heap_set(&self, count: u32) -> Result<ResourceHeapSetHandle, GfxError> {
        self.inner.create_resource_heap_set(count)
    }
    fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_resource_heap_set(handle, updates)
    }
    fn destroy_resource_heap_set(&self, handle: ResourceHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_resource_heap_set(handle)
    }
    fn upload_buffer(
        &self,
        handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        self.inner.upload_buffer(handle, offset, data)
    }
    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        waits: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        self.inner.submit_ops(role, ops, waits)
    }
    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        self.inner.is_ticket_completed(ticket)
    }
    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError> {
        self.inner.wait_ticket(ticket)
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        self.inner.wait_idle()
    }
    fn reclaim_memory(&self, target_bytes: u64) -> Result<ReclaimOutcome, GfxError> {
        self.inner.reclaim_memory(target_bytes)
    }
    fn register_pressure_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        self.inner.register_pressure_observer(observer)
    }
    fn unregister_pressure_observer(&self, id: ObserverId) -> Result<(), GfxError> {
        self.inner.unregister_pressure_observer(id)
    }
    fn create_pipeline_layout(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        let handle = self.inner.create_pipeline_layout(desc)?;
        if self.trigger == StopTrigger::CreateLayout
            && let Err(err) = self.cache.shutdown_and_take_handles()
        {
            panic!("failed stopping cache actor during create_pipeline_layout: {err}");
        }
        Ok(handle)
    }
    fn destroy_pipeline_layout(&self, handle: PipelineLayoutHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_layout(handle)
    }
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        let created = self.inner.create_graphics_pipeline_library(part, layout)?;
        if self.trigger == StopTrigger::CreateLibrary {
            match self.cache.shutdown_and_take_handles() {
                Ok(handles) => {
                    for layout_handle in handles.layouts {
                        if let Err(err) = self.inner.destroy_pipeline_layout(layout_handle) {
                            panic!("failed destroying layout on test teardown: {err}");
                        }
                    }
                }
                Err(err) => {
                    panic!("failed stopping cache actor during create_library: {err}");
                }
            }
        }
        Ok(created)
    }
    fn destroy_pipeline_library(&self, handle: PipelineLibraryHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_library(handle)
    }
    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.link_graphics_pipeline(libraries, layout, mode)
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .create_monolithic_graphics_pipeline(desc, variant, stages, layout)
    }
    fn create_compute_pipeline(
        &self,
        stage: &CompiledShaderStage,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.create_compute_pipeline(stage, layout)
    }
    fn destroy_pipeline(&self, handle: PipelineHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline(handle)
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        self.inner.export_pipeline_cache()
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        self.inner.import_pipeline_cache(data)
    }
    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.inner.set_pipeline_timestamps_enabled(enabled)
    }
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.inner.drain_pipeline_timestamps()
    }
}

#[test]
fn cache_store_shutdown_and_take_handles_returns_error_after_actor_stop() {
    let saved = Latest::new(0);
    let (mock_dev, _) = MockDevice::with_identity(gpl_features(), sample_identity(0x11, 1));
    let cache = match CacheStore::spawn(
        Arc::clone(&mock_dev) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(
            mock_dev.capabilities(),
            true,
            false,
            StartupCacheData::default(),
        ),
        saved.reader(),
    ) {
        Ok(store) => store,
        Err(err) => panic!("failed spawning CacheStore: {err}"),
    };
    let key = ContentDigest::from_bytes([0x11; 32]);
    let layout = PipelineLayoutHandle::new(nz(10));
    let lib = PipelineLibraryHandle::new(nz(11));
    let pipe = PipelineHandle::new(nz(12));

    assert_eq!(cache.insert_layout(key, layout), Ok(None));
    assert_eq!(
        cache.insert_library(LibraryKind::VertexInput, key, lib),
        Ok(Ok(lib))
    );
    assert!(
        cache
            .insert_pipeline_ready(
                PipelineCacheKind::Graphics,
                key,
                ReadyPipelineInsert {
                    handle: pipe,
                    tier: PipelineTier::Tier1FastLinked,
                    driver_cache_hit: false,
                    compile_nanos: 0,
                    tier2_template: None,
                    metadata: empty_metadata(),
                    observed: None,
                    origin: PipelineInsertOrigin::SyncDraw,
                    already_observed: false,
                },
            )
            .is_ok()
    );
    assert!(
        cache
            .lookup_published_pipeline(PipelineCacheKind::Graphics, key)
            .is_some()
    );
    assert_eq!(cache.stats().cache_hits, 1);

    let handles = match cache.shutdown_and_take_handles() {
        Ok(h) => h,
        Err(err) => panic!("first shutdown_and_take_handles failed: {err}"),
    };
    assert_eq!(handles.layouts, vec![layout]);
    assert_eq!(handles.libraries, vec![lib]);
    assert_eq!(handles.pipelines, vec![pipe]);
    assert!(
        cache
            .lookup_published_pipeline(PipelineCacheKind::Graphics, key)
            .is_none()
    );
    assert!(matches!(
        cache.shutdown_and_take_handles(),
        Err(AskError::ActorStopped)
    ));
    assert_eq!(cache.get_layout(key), Err(AskError::ActorStopped));
    assert!(matches!(
        cache.lookup_pipeline(PipelineCacheKind::Graphics, key),
        Err(AskError::ActorStopped)
    ));
}

#[test]
fn insert_failure_after_cache_stop_destroys_fresh_handles_without_leaks() {
    for trigger in [StopTrigger::CreateLayout, StopTrigger::CreateLibrary] {
        let (mock_dev, counters) = MockDevice::new(true);
        let saved = Latest::new(0);
        let cache = match CacheStore::spawn(
            Arc::clone(&mock_dev) as Arc<dyn GraphicsDevice>,
            ResolverCache::new(
                mock_dev.capabilities(),
                true,
                false,
                StartupCacheData::default(),
            ),
            saved.reader(),
        ) {
            Ok(store) => Arc::new(store),
            Err(err) => panic!("failed spawning CacheStore: {err}"),
        };
        let target = LoweringTarget::from_gpu_capabilities(mock_dev.capabilities());
        let (tools, _) = build_tools();
        let wrapper = StopCacheOnOpDevice {
            inner: mock_dev,
            cache: Arc::clone(&cache),
            trigger,
        };
        let builder = PipelineBuilder {
            device: &wrapper,
            tools: &tools,
            target: &target,
            target_fingerprint: ContentDigest::default(),
            compiler_fingerprint: ContentDigest::default(),
            cache_dir: None,
            persist_stage_artifacts: false,
            lifted_ir_retention: LiftedIrRetention::RetainInRam,
            gpl_active: true,
            capture_tier2_template: false,
            cache: &cache,
        };
        let input = SampleGraphicsInput::new(33);
        let stages = input.stages();
        let res = builder.build_graphics_pipeline(&input.desc, &input.variant, &stages);
        assert!(matches!(res, Err(GfxError::CompletionActorStopped)));
        let snap = counters.snapshot();
        assert_eq!(snap.layouts_created, snap.layouts_destroyed);
        assert_eq!(
            snap.vi_libs_created
                + snap.pr_libs_created
                + snap.fs_libs_created
                + snap.fo_libs_created,
            snap.libs_destroyed
        );
    }
}

fn sample_completed_tier2(
    digest: ContentDigest,
    handle: PipelineHandle,
    build_us: u64,
    profile: LoweringProfile,
) -> CompletedTier2 {
    CompletedTier2 {
        key: Tier2Key {
            kind: PipelineCacheKind::Graphics,
            digest,
        },
        handle,
        compile_duration: Duration::from_micros(build_us),
        strategy: Tier2Strategy::LinkTimeOptimized,
        profile,
        ir_chars: IrCharacteristics::default(),
    }
}

#[test]
fn take_retiring_pipelines_cleans_pipeline_meta_and_preserves_newer_tickets() {
    let saved = Latest::new(0);
    let (mock_dev, _) = MockDevice::with_identity(gpl_features(), sample_identity(0x61, 1));
    let caps = mock_dev.capabilities().clone();
    let profile =
        LoweringProfile::from_gpu_capabilities(&caps).for_tier(PipelineTier::Tier2Optimized);
    let cache = match CacheStore::spawn(
        Arc::clone(&mock_dev) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(&caps, true, true, StartupCacheData::default()),
        saved.reader(),
    ) {
        Ok(store) => store,
        Err(err) => panic!("failed spawning CacheStore: {err}"),
    };
    let first_key = ContentDigest::from_bytes([0x61; 32]);
    let second_key = ContentDigest::from_bytes([0x62; 32]);
    let first_old = PipelineHandle::new(nz(101));
    let first_new = PipelineHandle::new(nz(102));
    let second_old = PipelineHandle::new(nz(201));
    let second_new = PipelineHandle::new(nz(202));

    for (tag, key, handle) in [(61u8, first_key, first_old), (62u8, second_key, second_old)] {
        let input = SampleGraphicsInput::new(tag);
        let stages = input.stages();
        assert!(
            cache
                .insert_pipeline_ready(
                    PipelineCacheKind::Graphics,
                    key,
                    ReadyPipelineInsert {
                        handle,
                        tier: PipelineTier::Tier1FastLinked,
                        driver_cache_hit: false,
                        compile_nanos: 1_000,
                        tier2_template: Some(build_graphics_tier2_template(
                            PipelineLayoutHandle::new(nz(1)),
                            None,
                            &input.desc,
                            &input.variant,
                            &stages,
                            Vec::new(),
                        )),
                        metadata: empty_metadata(),
                        observed: None,
                        origin: PipelineInsertOrigin::SyncDraw,
                        already_observed: false,
                    },
                )
                .is_ok()
        );
        assert!(
            cache
                .lookup_pipeline(PipelineCacheKind::Graphics, key)
                .is_ok()
        );
    }

    let drain_first = match cache.apply_worker_drain(
        WorkerDrain {
            completed: vec![sample_completed_tier2(first_key, first_new, 100, profile)],
            failed: Vec::new(),
            cancelled: Vec::new(),
        },
        None,
    ) {
        Ok(outcome) => outcome,
        Err(err) => panic!("apply_worker_drain failed: {err}"),
    };
    let in_flight_ticket = graphics_ticket(77);
    assert!(
        cache
            .finish_frame_boundary(
                1,
                HashSet::new(),
                WorkerDrain {
                    completed: vec![sample_completed_tier2(second_key, second_new, 120, profile)],
                    failed: Vec::new(),
                    cancelled: Vec::new(),
                },
                Vec::new(),
                Some(in_flight_ticket),
            )
            .is_ok()
    );

    let taken = match cache.take_retiring_pipelines_through(drain_first.retiring_watermark) {
        Ok(handles) => handles,
        Err(err) => panic!("take_retiring_pipelines_through failed: {err}"),
    };
    assert_eq!(taken, vec![first_old]);
    assert!(cache.pipeline_meta(first_old).is_none());
    assert!(cache.pipeline_meta(first_new).is_some());
    assert!(cache.pipeline_meta(second_old).is_some());
    assert!(cache.pipeline_meta(second_new).is_some());
    assert_eq!(
        cache.retiring_tickets(),
        Ok(HashSet::from([in_flight_ticket]))
    );
    assert!(cache.shutdown_and_take_handles().is_ok());
}
