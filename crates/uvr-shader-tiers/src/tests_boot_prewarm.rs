// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, reply_channel, spawn};
use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, GraphicsDevice, PipelineCacheIdentity, PipelineKind,
    PipelineResolver, PipelineResolverConfig, PipelineStageMask, PipelineStateDescriptor,
    ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_shader_core::{
    IrModule, LoweringTarget, ShaderError, ShaderStageTools, SpirvBinary, SpirvEmitter,
};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache_types::PipelineCacheKind;
use crate::disk_cache::cache_paths_for;
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::stage_cache::{StageArtifactKey, load_stage_artifact, stage_compiler_fingerprint};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, build_tools, make_graphics_desc};
use crate::tests_mock::MockDevice;
use crate::worker::{
    CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime, PsoWarmKind,
};

fn digest(tag: u8) -> ContentDigest {
    ContentDigest::from_bytes([tag; 32])
}

fn non_zero(n: usize) -> NonZeroUsize {
    match NonZeroUsize::new(n) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

fn spawn_pool(workers: usize) -> CompileWorkerPool {
    let (device, _) = MockDevice::new(true);
    match CompileWorkerPool::spawn_with_workers(
        device as Arc<dyn GraphicsDevice>,
        non_zero(workers),
    ) {
        Ok(p) => p,
        Err(err) => panic!("spawn pool failed: {err}"),
    }
}

fn sample_identity(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0xE2; 16],
        driver_version,
    }
}

fn gpl_features() -> GpuFeatureFlags {
    GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING
}

fn owned_stages(stages: &[StageBytecodeRef<'_>]) -> Vec<StageBytecodeOwned> {
    stages
        .iter()
        .map(|s| StageBytecodeOwned {
            stage: s.stage,
            digest: s.digest,
            bytes: Arc::from(s.bytes),
        })
        .collect()
}

fn sample_compute_input(tag: u8) -> (PipelineStateDescriptor, [u8; 4], ContentDigest) {
    let cs_bytes = [3u8, 0xFE, tag, 0x5A];
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let base = make_graphics_desc(tag, false, cs_digest, cs_digest);
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([tag; 32]),
        kind: PipelineKind::Compute,
        stages: PipelineStageMask::COMPUTE,
        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
        color_formats: Vec::new(),
        ..base
    };
    (desc, cs_bytes, cs_digest)
}

fn task_job(
    key: CompileKey,
    priority: CompilePriority,
    work: impl FnOnce() + Send + 'static,
) -> CompileJob {
    CompileJob {
        key,
        priority,
        secondary_rank: 0,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline: false,
        pso_warm_permit: None,
        work: Box::new(move || {
            work();
            None
        }),
    }
}

struct NotifyActor {
    target_count: usize,
    seen: usize,
    waiter: Option<ReplySender<()>>,
}

impl Actor for NotifyActor {
    type Message = ();

    fn handle(&mut self, (): ()) -> Flow {
        self.seen = self.seen.saturating_add(1);
        if self.seen >= self.target_count
            && let Some(tx) = self.waiter.take()
        {
            tx.send(());
        }
        Flow::Continue
    }
}

struct NotifyingEmitter {
    emits: Arc<AtomicUsize>,
    target_stage: Option<ShaderStage>,
    notify: ActorHandle<()>,
}

impl SpirvEmitter for NotifyingEmitter {
    fn emit(&self, module: &IrModule, _: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
        assert!(self.emits.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        if self.target_stage.is_none_or(|st| st == module.stage) {
            assert!(self.notify.tell(()).is_ok());
        }
        Ok(SpirvBinary {
            stage: module.stage,
            words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

fn build_notifying_tools(
    target_stage: Option<ShaderStage>,
    target_count: usize,
) -> (
    ShaderStageTools,
    Arc<AtomicUsize>,
    uvr_actor::ReplyReceiver<()>,
) {
    let (mut tools, _) = build_tools();
    let emits = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = reply_channel();
    let notify = match spawn(
        "test-emit-notify",
        Intake::unbounded(),
        NotifyActor {
            target_count,
            seen: 0,
            waiter: Some(tx),
        },
    ) {
        Ok(handle) => handle,
        Err(err) => panic!("spawn notify actor failed: {err}"),
    };
    tools.emitter = Box::new(NotifyingEmitter {
        emits: Arc::clone(&emits),
        target_stage,
        notify,
    });
    (tools, emits, rx)
}

#[test]
fn boot_observed_prewarm_bounds_concurrency_to_one_and_scales_on_open() {
    let pool = spawn_pool(3);
    let (obs1_started_tx, obs1_started_rx) = reply_channel();
    let (obs1_go_tx, obs1_go_rx) = reply_channel();
    let (obs2_started_tx, obs2_started_rx) = reply_channel();
    let (obs2_go_tx, obs2_go_rx) = reply_channel();
    let (spec_started_tx, spec_started_rx) = reply_channel();
    let (spec_go_tx, spec_go_rx) = reply_channel();

    let obs2_flag = Arc::new(AtomicUsize::new(0));
    let obs2_flag_clone = Arc::clone(&obs2_flag);
    let spec_flag = Arc::new(AtomicUsize::new(0));
    let spec_flag_clone = Arc::clone(&spec_flag);

    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(1)),
            CompilePriority::ObservedPrewarm,
            move || {
                obs1_started_tx.send(());
                assert_eq!(obs1_go_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(2)),
            CompilePriority::ObservedPrewarm,
            move || {
                assert!(obs2_flag_clone.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                obs2_started_tx.send(());
                assert_eq!(obs2_go_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::PsoStages(digest(3)),
            CompilePriority::SpeculativeGraphicsStageWarm,
            move || {
                assert!(spec_flag_clone.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                spec_started_tx.send(());
                assert_eq!(spec_go_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );

    assert_eq!(obs1_started_rx.recv(), Ok(()));
    assert!(pool.set_regime_and_drain(HeadroomRegime::Boot).is_ok());
    assert_eq!(obs2_flag.load(Ordering::SeqCst), 0);
    assert_eq!(spec_flag.load(Ordering::SeqCst), 0);

    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 3 })
            .is_ok()
    );
    assert_eq!(obs2_started_rx.recv(), Ok(()));
    assert_eq!(spec_started_rx.recv(), Ok(()));

    obs1_go_tx.send(());
    obs2_go_tx.send(());
    spec_go_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn speculative_graphics_permits_and_priority_never_starve_compute_warm() {
    let pool = spawn_pool(2);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let spec_ran = Arc::new(AtomicUsize::new(0));
    for idx in 0u16..64 {
        let mut bytes = [0u8; 32];
        bytes[0..2].copy_from_slice(&idx.to_le_bytes());
        let counter = Arc::clone(&spec_ran);
        match pool.try_enqueue_pso_warm(PsoWarmKind::SpeculativeGraphicsStages, || {
            task_job(
                CompileKey::PsoStages(ContentDigest::from_bytes(bytes)),
                CompilePriority::SpeculativeGraphicsStageWarm,
                move || {
                    assert!(counter.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                },
            )
        }) {
            Ok(true) => accepted += 1,
            Ok(false) => rejected += 1,
            Err(err) => panic!("speculative enqueue failed: {err}"),
        }
    }
    assert_eq!(accepted, 2);
    assert_eq!(rejected, 62);
    assert!(pool.set_regime_and_drain(HeadroomRegime::Boot).is_ok());
    assert_eq!(spec_ran.load(Ordering::SeqCst), 0);

    let (compute_tx, compute_rx) = reply_channel();
    let compute_accepted = pool.try_enqueue_pso_warm(PsoWarmKind::Compute, || {
        task_job(
            CompileKey::Pipeline(PipelineCacheKind::Compute, digest(0xAA)),
            CompilePriority::PsoRegistrationWarm,
            move || {
                compute_tx.send(());
            },
        )
    });
    assert_eq!(compute_accepted, Ok(true));
    assert_eq!(compute_rx.recv(), Ok(()));
    assert_eq!(spec_ran.load(Ordering::SeqCst), 0);

    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(spec_ran.load(Ordering::SeqCst), 2);
}

#[test]
fn graphics_pso_registration_warms_memory_only_under_async_graphics_when_open() {
    let temp = TempCacheDir::new("prewarm_async_gfx_open");
    let id = sample_identity(1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: true,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let target = LoweringTarget::from_gpu_capabilities(dev.capabilities());
    let target_fp = lowering_target_fingerprint(&target);
    let (tools, emits, emits_ready_rx) = build_notifying_tools(None, 2);
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(92);
    let stages = gfx.stages();
    resolver.hint_pipeline_registered(&Arc::new(gfx.desc.clone()), &owned_stages(&stages));

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Boot)
            .is_ok()
    );
    assert_eq!(emits.load(Ordering::SeqCst), 0);

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert_eq!(emits_ready_rx.recv(), Ok(()));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(emits.load(Ordering::SeqCst), 2);
    assert_eq!(stats.prewarm_queued, 0);
    assert_eq!(stats.prewarm_completed, 0);
    assert_eq!(counters.snapshot().fast_links, 0);
    assert!(load_observed_manifest(&temp.path, &id).is_empty());

    let compiler_fp = stage_compiler_fingerprint();
    for stage in &stages {
        let key = StageArtifactKey {
            stage_digest: stage.digest,
            target_fingerprint: target_fp,
            compiler_fingerprint: compiler_fp,
        };
        assert!(load_stage_artifact(&temp.path, &id, key).is_none());
    }
    let paths = cache_paths_for(&temp.path, &id);
    assert!(!paths.stages_dir.exists());

    let pipeline = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve_graphics failed: {err}"),
    };
    assert!(!pipeline.cache_hit);
    assert_eq!(emits.load(Ordering::SeqCst), 2);
    assert_eq!(counters.snapshot().fast_links, 1);
}

#[test]
fn speculative_graphics_burst_does_not_starve_compute_registration_in_resolver() {
    let id = sample_identity(2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, _, compute_emitted_rx) = build_notifying_tools(Some(ShaderStage::Compute), 1);
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    for idx in 1u8..=64 {
        let gfx = SampleGraphicsInput::new(idx);
        let stages = owned_stages(&gfx.stages());
        resolver.hint_pipeline_registered(&Arc::new(gfx.desc), &stages);
    }

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0xCC);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    resolver.hint_pipeline_registered(&Arc::new(cs_desc.clone()), &owned_stages(&[cs_stage]));

    assert_eq!(compute_emitted_rx.recv(), Ok(()));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(counters.snapshot().compute_created, 1);

    let outcome = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("resolve_compute failed: {err}"),
    };
    assert!(outcome.cache_hit);
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.prewarm_hits, 1);
}
