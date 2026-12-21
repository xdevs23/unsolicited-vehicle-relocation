// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::thread;

use uvr_actor::{AskError, Latest, reply_channel};
use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, GraphicsDevice, PipelineCacheIdentity, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineResolverConfig, PipelineTier,
};
use uvr_shader_core::LoweringProfile;

use crate::cache::{PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert, ResolverCache};
use crate::cache_actor::CacheStore;
use crate::cost_model::{Tier2Candidate, Tier2Key};
use crate::disk_cache::{StartupCacheData, Tier2Strategy};
use crate::tests_cache_actor::empty_metadata;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, build_tools, create_resolver_with, gpl_features,
    sample_identity,
};
use crate::tests_mock::{MockDevice, MockLtoBehavior};
use crate::tier2_build::{Tier2BuildEnv, build_graphics_tier2_template};
use crate::worker::{CompileWorkerPool, HeadroomRegime, Tier2Job};

fn nz(v: u64) -> NonZeroU64 {
    let Some(nz) = NonZeroU64::new(v) else {
        panic!("expected non-zero u64");
    };
    nz
}

fn sample_tier2_env(device: &Arc<MockDevice>) -> Tier2BuildEnv {
    let saved = Latest::new(0);
    let cache = match CacheStore::spawn(
        Arc::clone(device) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(
            device.capabilities(),
            true,
            true,
            StartupCacheData::default(),
        ),
        saved.reader(),
    ) {
        Ok(store) => Arc::new(store),
        Err(err) => panic!("failed spawning CacheStore: {err}"),
    };
    let (tools, _) = build_tools();
    Tier2BuildEnv {
        device: Arc::clone(device) as Arc<dyn GraphicsDevice>,
        tools: Arc::new(tools),
        cache,
    }
}

fn sample_tier2_job(device: &MockDevice, tag: u8, touch_count: u64) -> Tier2Job {
    let input = SampleGraphicsInput::new(tag);
    let stages = input.stages();
    let template = build_graphics_tier2_template(
        PipelineLayoutHandle::new(nz(1)),
        Some([
            PipelineLibraryHandle::new(nz(2)),
            PipelineLibraryHandle::new(nz(3)),
            PipelineLibraryHandle::new(nz(4)),
            PipelineLibraryHandle::new(nz(5)),
        ]),
        &input.desc,
        &input.variant,
        &stages,
        Vec::new(),
    );
    let profile = LoweringProfile::from_gpu_capabilities(device.capabilities())
        .for_tier(PipelineTier::Tier2Optimized);
    Tier2Job {
        key: Tier2Key {
            kind: PipelineCacheKind::Graphics,
            digest: ContentDigest::from_bytes([tag; 32]),
        },
        template,
        candidate: Tier2Candidate {
            profile,
            strategy: Tier2Strategy::LinkTimeOptimized,
        },
        secondary_rank: touch_count,
        tertiary_rank: 0,
    }
}

#[test]
fn concurrent_duplicate_key_resolution_destroys_duplicate_handles_without_leaks() {
    let (device, counters) = MockDevice::new(true);
    counters.update(|c| {
        c.fast_link_rendezvous = 2;
    });
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = create_resolver_with(device, &config);

    let r1 = Arc::clone(&resolver);
    let r2 = Arc::clone(&resolver);
    let t1 = thread::spawn(move || {
        let input = SampleGraphicsInput::new(41);
        let stages = input.stages();
        r1.resolve_graphics(&input.desc, &input.variant, &stages)
    });
    let t2 = thread::spawn(move || {
        let input = SampleGraphicsInput::new(41);
        let stages = input.stages();
        r2.resolve_graphics(&input.desc, &input.variant, &stages)
    });
    let res1 = match t1.join() {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => panic!("thread 1 resolve failed: {err}"),
        Err(err) => panic!("thread 1 panicked: {err:?}"),
    };
    let res2 = match t2.join() {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => panic!("thread 2 resolve failed: {err}"),
        Err(err) => panic!("thread 2 panicked: {err:?}"),
    };
    assert_eq!(res1.handle, res2.handle);
    assert_ne!(res1.cache_hit, res2.cache_hit);

    let mid = counters.snapshot();
    assert_eq!(mid.fast_links, 2);
    assert_eq!(mid.pipelines_destroyed, 1);

    let input = SampleGraphicsInput::new(41);
    let stages = input.stages();
    let warm = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("warm resolve failed: {err}"),
    };
    assert_eq!(warm.handle, res1.handle);
    assert!(warm.cache_hit);
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.fast_linked_pipelines, 1);
    assert_eq!(stats.cache_hits, 2);

    drop(resolver);
    let end = counters.snapshot();
    assert_eq!(end.pipelines_destroyed, end.fast_links);
    assert_eq!(end.layouts_destroyed, end.layouts_created);
    assert_eq!(
        end.libs_destroyed,
        end.vi_libs_created + end.pr_libs_created + end.fs_libs_created + end.fo_libs_created
    );
}

#[test]
fn cancel_pending_and_wait_racing_flush_and_drain() {
    let (dev_a, counters_a) = MockDevice::new(true);
    counters_a.update(|c| {
        c.lto_behavior = MockLtoBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    });
    let worker_a = match CompileWorkerPool::spawn(Arc::clone(&dev_a) as Arc<dyn GraphicsDevice>) {
        Ok(w) => Arc::new(w),
        Err(err) => panic!("failed spawning compile pool A: {err}"),
    };
    let env_a = sample_tier2_env(&dev_a);
    let job1 = sample_tier2_job(&dev_a, 51, 10);
    let job2 = sample_tier2_job(&dev_a, 52, 5);
    let key1 = job1.key;
    let key2 = job2.key;
    assert_eq!(worker_a.enqueue_tier2(env_a.clone(), job1), Ok(()));
    assert_eq!(worker_a.enqueue_tier2(env_a, job2), Ok(()));
    assert!(
        worker_a
            .set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    counters_a.wait_for_lto_count(1);

    let (f_tx, f_rx) = reply_channel();
    let w_flush = Arc::clone(&worker_a);
    let t_flush = thread::spawn(move || {
        f_tx.send(());
        w_flush.flush_and_drain()
    });
    let (c_tx, c_rx) = reply_channel();
    let w_cancel = Arc::clone(&worker_a);
    let t_cancel = thread::spawn(move || {
        c_tx.send(());
        w_cancel.cancel_pending_and_wait_in_flight()
    });
    assert_eq!(f_rx.recv(), Ok(()));
    assert_eq!(c_rx.recv(), Ok(()));
    counters_a.update(|c| {
        c.lto_behavior = MockLtoBehavior::Normal;
    });
    let drain_flush = match t_flush.join() {
        Ok(Ok(d)) => d,
        Ok(Err(err)) => panic!("flush_and_drain failed: {err}"),
        Err(err) => panic!("flush thread panicked: {err:?}"),
    };
    let drain_cancel = match t_cancel.join() {
        Ok(Ok(d)) => d,
        Ok(Err(err)) => panic!("cancel_pending_and_wait failed: {err}"),
        Err(err) => panic!("cancel thread panicked: {err:?}"),
    };
    let mut seen = HashSet::new();
    for item in drain_flush
        .completed
        .into_iter()
        .chain(drain_cancel.completed)
    {
        assert!(seen.insert(item.key));
        assert_eq!(dev_a.destroy_pipeline(item.handle), Ok(()));
    }
    for key in drain_flush
        .cancelled
        .into_iter()
        .chain(drain_cancel.cancelled)
    {
        assert!(seen.insert(key));
    }
    assert!(drain_flush.failed.is_empty() && drain_cancel.failed.is_empty());
    assert_eq!(seen, HashSet::from([key1, key2]));
    drop(worker_a);
    let snap_a = counters_a.snapshot();
    assert_eq!(snap_a.pipelines_destroyed, snap_a.lto_links);
}

#[test]
fn cancel_pending_and_wait_racing_shutdown() {
    let (dev_b, counters_b) = MockDevice::new(true);
    counters_b.update(|c| {
        c.lto_behavior = MockLtoBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    });
    let worker_b = match CompileWorkerPool::spawn(Arc::clone(&dev_b) as Arc<dyn GraphicsDevice>) {
        Ok(w) => Arc::new(w),
        Err(err) => panic!("failed spawning compile pool B: {err}"),
    };
    let env_b = sample_tier2_env(&dev_b);
    assert_eq!(
        worker_b.enqueue_tier2(env_b.clone(), sample_tier2_job(&dev_b, 53, 10)),
        Ok(())
    );
    assert_eq!(
        worker_b.enqueue_tier2(env_b, sample_tier2_job(&dev_b, 54, 5)),
        Ok(())
    );
    assert!(
        worker_b
            .set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    counters_b.wait_for_lto_count(1);

    let (cs_tx, cs_rx) = reply_channel();
    let w_cancel_b = Arc::clone(&worker_b);
    let t_cancel_b = thread::spawn(move || {
        cs_tx.send(());
        w_cancel_b.cancel_pending_and_wait_in_flight()
    });
    let (sh_tx, sh_rx) = reply_channel();
    let w_shut_b = Arc::clone(&worker_b);
    let t_shut_b = thread::spawn(move || {
        sh_tx.send(());
        w_shut_b.shutdown_and_join()
    });
    assert_eq!(cs_rx.recv(), Ok(()));
    assert_eq!(sh_rx.recv(), Ok(()));
    counters_b.update(|c| {
        c.lto_behavior = MockLtoBehavior::Normal;
    });
    match t_cancel_b.join() {
        Ok(Ok(drain)) => {
            for item in drain.completed {
                assert_eq!(dev_b.destroy_pipeline(item.handle), Ok(()));
            }
        }
        Ok(Err(AskError::ActorStopped)) => {}
        Ok(Err(err)) => panic!("unexpected cancel error: {err}"),
        Err(err) => panic!("cancel_b thread panicked: {err:?}"),
    }
    let unapplied = match t_shut_b.join() {
        Ok(u) => u,
        Err(err) => panic!("shutdown_b thread panicked: {err:?}"),
    };
    for item in unapplied {
        assert_eq!(dev_b.destroy_pipeline(item.handle), Ok(()));
    }
    drop(worker_b);
    let snap_b = counters_b.snapshot();
    assert_eq!(snap_b.pipelines_destroyed, snap_b.lto_links);
}

#[test]
fn tier2_worker_drop_destroys_unapplied_and_dead_worker_resets_pending() {
    let (dev, counters) = MockDevice::new(true);
    let worker = match CompileWorkerPool::spawn(Arc::clone(&dev) as Arc<dyn GraphicsDevice>) {
        Ok(w) => w,
        Err(err) => panic!("failed spawning compile pool: {err}"),
    };
    let env = sample_tier2_env(&dev);
    assert_eq!(
        worker.enqueue_tier2(env, sample_tier2_job(&dev, 71, 8)),
        Ok(())
    );
    assert!(
        worker
            .set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    counters.wait_for_lto_count(1);
    drop(worker);
    let snap = counters.snapshot();
    assert_eq!(snap.lto_links, 1);
    assert_eq!(snap.pipelines_destroyed, 1);
    assert!(snap.wait_idle_calls >= 1);

    let (stopped_dev, _) = MockDevice::new(true);
    let stopped_env = sample_tier2_env(&stopped_dev);
    let stopped_job = sample_tier2_job(&stopped_dev, 73, 2);
    let stopped_worker = match CompileWorkerPool::spawn(stopped_dev as Arc<dyn GraphicsDevice>) {
        Ok(w) => w,
        Err(err) => panic!("failed spawning compile pool: {err}"),
    };
    assert!(stopped_worker.shutdown_and_join().is_empty());
    assert_eq!(
        stopped_worker.enqueue_tier2(stopped_env, stopped_job),
        Err(AskError::ActorStopped)
    );

    let saved = Latest::new(0);
    let (mock_dev, _) = MockDevice::with_identity(gpl_features(), sample_identity(0x72, 1));
    let resolver_cache = ResolverCache::new(
        mock_dev.capabilities(),
        true,
        true,
        StartupCacheData::default(),
    );
    let Ok(cache) = CacheStore::spawn(mock_dev, resolver_cache, saved.reader()) else {
        panic!("failed spawning CacheStore");
    };
    let key = ContentDigest::from_bytes([0x72; 32]);
    let handle = PipelineHandle::new(nz(301));
    let input = SampleGraphicsInput::new(72);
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
            .lookup_published_pipeline(PipelineCacheKind::Graphics, key)
            .is_none()
    );
    let second = match cache.lookup_pipeline(PipelineCacheKind::Graphics, key) {
        Ok(Some(outcome)) => outcome,
        Ok(None) => panic!("expected cache hit on second lookup"),
        Err(err) => panic!("lookup_pipeline failed: {err}"),
    };
    assert!(second.tier2_job.is_some());
    assert_eq!(cache.stats().tier2_pending, 1);
    assert_eq!(
        cache.mark_tier2_enqueue_failed(Tier2Key {
            kind: PipelineCacheKind::Graphics,
            digest: key,
        }),
        Ok(())
    );
    assert_eq!(cache.stats().tier2_pending, 0);
    assert!(
        cache
            .lookup_published_pipeline(PipelineCacheKind::Graphics, key)
            .is_some()
    );
    assert!(cache.shutdown_and_take_handles().is_ok());
}

#[test]
fn snapshot_sync_runs_on_caller_thread_at_normal_priority() {
    let temp = TempCacheDir::new("snap_sync_prio");
    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0x9A; 16],
        driver_version: 1,
    };
    let features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(features, id);
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    counters.wait_for_export_calls(1);
    let caller_tid = thread::current().id();
    let caller_nice = rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();
    counters.update(|c| {
        c.exported_cache_blob = b"SYNC-NORMAL-PRIORITY-BLOB".to_vec();
    });
    let saved = match resolver.persist_cache_snapshot() {
        Ok(n) => n,
        Err(err) => panic!("persist_cache_snapshot failed: {err}"),
    };
    assert!(saved > 0);
    let callers = counters.snapshot().export_callers;
    assert_eq!(callers.len(), 2);
    assert_ne!(callers[0].0, caller_tid);
    if caller_nice.is_some_and(|n| n < 19) {
        assert_eq!(callers[0].1, Some(19));
    }
    assert_eq!(callers[1].0, caller_tid);
    assert_eq!(callers[1].1, caller_nice);
}
