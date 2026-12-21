// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, ReplyReceiver, ReplySender, reply_channel, spawn,
};
use uvr_gfx_core::{
    ContentDigest, GraphicsDevice, PipelineResolver, PipelineResolverConfig, ShaderStage,
};
use uvr_shader_core::{
    IrModule, LoweringProfile, LoweringTarget, ShaderError, ShaderStageTools, SpirvBinary,
    SpirvEmitter,
};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache_types::PipelineCacheKind;
use crate::disk_cache::cache_paths_for;
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::stage_cache::{StageArtifactKey, load_stage_artifact, stage_compiler_fingerprint};
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, build_tools, gpl_features, owned_stages, sample_identity,
};
use crate::tests_mock::MockDevice;
use crate::tests_prewarm::resolver_stats;
use crate::tests_worker_pool::{digest, spawn_pool, task_job};
use crate::worker::{
    CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime, derive_pool_worker_count,
};

pub(crate) fn while_workers_fenced(
    pool: &CompileWorkerPool,
    idle_count: usize,
    tag_base: u8,
    check: impl FnOnce(),
) {
    let mut started_rxs = Vec::with_capacity(idle_count);
    let mut go_txs = Vec::with_capacity(idle_count);
    let mut done_rxs = Vec::with_capacity(idle_count);
    for offset in 0..idle_count {
        let (started_tx, started_rx) = reply_channel();
        let (go_tx, go_rx) = reply_channel();
        let (done_tx, done_rx) = reply_channel();
        let tag = tag_base.wrapping_add(u8::try_from(offset).unwrap_or(0));
        assert_eq!(
            pool.enqueue(task_job(
                CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
                CompilePriority::UrgentAsyncDraw,
                0,
                false,
                move || {
                    started_tx.send(());
                    assert_eq!(go_rx.recv(), Ok(()));
                    done_tx.send(());
                },
            )),
            Ok(())
        );
        started_rxs.push(started_rx);
        go_txs.push(go_tx);
        done_rxs.push(done_rx);
    }
    for started_rx in started_rxs {
        assert_eq!(started_rx.recv(), Ok(()));
    }
    check();
    for go_tx in go_txs {
        go_tx.send(());
    }
    for done_rx in done_rxs {
        assert_eq!(done_rx.recv(), Ok(()));
    }
}

fn enqueue_gated(
    pool: &CompileWorkerPool,
    key: CompileKey,
    priority: CompilePriority,
    counter: Option<&Arc<AtomicUsize>>,
) -> (ReplyReceiver<()>, ReplySender<()>) {
    let (started_tx, started_rx) = reply_channel();
    let (go_tx, go_rx) = reply_channel();
    let flag = counter.map(Arc::clone);
    assert_eq!(
        pool.enqueue(task_job(key, priority, 0, false, move || {
            if let Some(c) = flag {
                assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            }
            started_tx.send(());
            assert_eq!(go_rx.recv(), Ok(()));
        })),
        Ok(())
    );
    (started_rx, go_tx)
}

fn enqueue_counted(
    pool: &CompileWorkerPool,
    key: CompileKey,
    priority: CompilePriority,
    counts_as_prewarm: bool,
    counter: &Arc<AtomicUsize>,
    done_tx: Option<ReplySender<()>>,
) {
    let flag = Arc::clone(counter);
    assert_eq!(
        pool.enqueue(task_job(key, priority, 0, counts_as_prewarm, move || {
            assert!(flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            if let Some(tx) = done_tx {
                tx.send(());
            }
        })),
        Ok(())
    );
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
    fn emit_with_profile(
        &self,
        module: &IrModule,
        _: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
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

pub(crate) fn build_notifying_tools(
    target_stage: Option<ShaderStage>,
    target_count: usize,
) -> (ShaderStageTools, Arc<AtomicUsize>, ReplyReceiver<()>) {
    let (mut tools, base_counts) = build_tools();
    assert_eq!(base_counts.emits.load(Ordering::SeqCst), 0);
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
    let pool = spawn_pool(4);
    let obs2_flag = Arc::new(AtomicUsize::new(0));
    let spec_flag = Arc::new(AtomicUsize::new(0));

    let (obs1_started_rx, obs1_go_tx) = enqueue_gated(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(1)),
        CompilePriority::ObservedPrewarm,
        None,
    );
    let (obs2_started_rx, obs2_go_tx) = enqueue_gated(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(2)),
        CompilePriority::ObservedPrewarm,
        Some(&obs2_flag),
    );
    let (spec_started_rx, spec_go_tx) = enqueue_gated(
        &pool,
        CompileKey::PsoStages(digest(3)),
        CompilePriority::SpeculativeGraphicsStageWarm,
        Some(&spec_flag),
    );

    assert_eq!(obs1_started_rx.recv(), Ok(()));
    while_workers_fenced(&pool, 3, 0x80, || {
        assert_eq!(obs2_flag.load(Ordering::SeqCst), 0);
        assert_eq!(spec_flag.load(Ordering::SeqCst), 0);
    });

    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 4 })
            .is_ok()
    );
    assert_eq!(obs2_started_rx.recv(), Ok(()));
    assert_eq!(spec_started_rx.recv(), Ok(()));
    while_workers_fenced(&pool, 1, 0x88, || {});

    obs1_go_tx.send(());
    obs2_go_tx.send(());
    spec_go_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn single_worker_pool_defers_boot_prewarm_for_urgent_draw_until_open() {
    let pool = spawn_pool(1);
    let bg_ran = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = reply_channel();

    enqueue_counted(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(11)),
        CompilePriority::ObservedPrewarm,
        true,
        &bg_ran,
        None,
    );
    enqueue_counted(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Compute, digest(12)),
        CompilePriority::PsoRegistrationWarm,
        true,
        &bg_ran,
        Some(done_tx),
    );

    while_workers_fenced(&pool, 1, 0x90, || {
        assert_eq!(bg_ran.load(Ordering::SeqCst), 0);
    });

    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert_eq!(done_rx.recv(), Ok(()));
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(bg_ran.load(Ordering::SeqCst), 2);
}

#[test]
fn tight_regime_urgent_async_draw_is_not_starved_by_in_flight_speculative_warm() {
    let pool = spawn_pool(2);
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 2 })
            .is_ok()
    );

    let (spec_started_rx, spec_go_tx) = enqueue_gated(
        &pool,
        CompileKey::PsoStages(digest(21)),
        CompilePriority::SpeculativeGraphicsStageWarm,
        None,
    );
    let (spec2_ran_tx, spec2_ran_rx) = reply_channel();
    let spec2_flag = Arc::new(AtomicUsize::new(0));
    enqueue_counted(
        &pool,
        CompileKey::PsoStages(digest(22)),
        CompilePriority::SpeculativeGraphicsStageWarm,
        false,
        &spec2_flag,
        Some(spec2_ran_tx),
    );
    assert_eq!(spec_started_rx.recv(), Ok(()));
    while_workers_fenced(&pool, 1, 0x94, || {
        assert_eq!(spec2_flag.load(Ordering::SeqCst), 0);
    });

    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());

    let (u1_started_rx, u1_go_tx) = enqueue_gated(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(23)),
        CompilePriority::UrgentAsyncDraw,
        None,
    );
    let (u2_done_tx, u2_done_rx) = reply_channel();
    let u2_flag = Arc::new(AtomicUsize::new(0));
    enqueue_counted(
        &pool,
        CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(24)),
        CompilePriority::UrgentAsyncDraw,
        false,
        &u2_flag,
        Some(u2_done_tx),
    );

    assert_eq!(u1_started_rx.recv(), Ok(()));
    spec_go_tx.send(());
    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    assert_eq!(u2_flag.load(Ordering::SeqCst), 0);

    u1_go_tx.send(());
    assert_eq!(u2_done_rx.recv(), Ok(()));
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(spec2_flag.load(Ordering::SeqCst), 0);
    assert!(spec2_ran_rx.recv().is_err());
}

#[test]
fn speculative_graphics_permits_cap_total_and_flush_drops_pending_speculative() {
    let pool = spawn_pool(2);
    let spec_ran = Arc::new(AtomicUsize::new(0));
    let (mut accepted, mut rejected) = (0usize, 0usize);
    for idx in 0u16..64 {
        let mut bytes = [0u8; 32];
        bytes[0..2].copy_from_slice(&idx.to_le_bytes());
        let ran = Arc::clone(&spec_ran);
        match pool.try_enqueue_warm_job(
            CompileKey::PsoStages(ContentDigest::from_bytes(bytes)),
            CompilePriority::SpeculativeGraphicsStageWarm,
            false,
            || {
                Box::new(move || {
                    assert!(ran.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                    None
                })
            },
        ) {
            Ok(true) => accepted += 1,
            Ok(false) => rejected += 1,
            Err(err) => panic!("speculative enqueue failed: {err}"),
        }
    }
    assert_eq!((accepted, rejected), (1, 63));

    let (compute_started_tx, compute_started_rx) = reply_channel();
    let (compute_go_tx, compute_go_rx) = reply_channel();
    let compute_accepted = pool.try_enqueue_warm_job(
        CompileKey::Pipeline(PipelineCacheKind::Compute, digest(0xAA)),
        CompilePriority::PsoRegistrationWarm,
        true,
        || {
            Box::new(move || {
                compute_started_tx.send(());
                assert_eq!(compute_go_rx.recv(), Ok(()));
                None
            })
        },
    );
    assert_eq!(compute_accepted, Ok(true));
    assert_eq!(compute_started_rx.recv(), Ok(()));

    let extra_compute = pool.try_enqueue_warm_job(
        CompileKey::Pipeline(PipelineCacheKind::Compute, digest(0xAB)),
        CompilePriority::PsoRegistrationWarm,
        true,
        || Box::new(|| None),
    );
    assert_eq!(extra_compute, Ok(false));

    while_workers_fenced(&pool, 1, 0x98, || {
        assert_eq!(spec_ran.load(Ordering::SeqCst), 0);
    });
    compute_go_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(spec_ran.load(Ordering::SeqCst), 0);

    let reused_spec = pool.try_enqueue_warm_job(
        CompileKey::PsoStages(digest(0xAC)),
        CompilePriority::SpeculativeGraphicsStageWarm,
        false,
        || Box::new(|| None),
    );
    assert_eq!(reused_spec, Ok(true));
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn graphics_pso_registration_warms_memory_only_under_async_graphics_when_open() {
    let temp = TempCacheDir::new("prewarm_async_gfx_open");
    let id = sample_identity(0xE2, 1);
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

    while_workers_fenced(
        &resolver.worker,
        derive_pool_worker_count().get(),
        0xC0,
        || {
            assert_eq!(emits.load(Ordering::SeqCst), 0);
        },
    );

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert_eq!(emits_ready_rx.recv(), Ok(()));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let stats = resolver_stats(&resolver);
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
