// SPDX-License-Identifier: MIT

use std::fs;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use uvr_gfx_core::{GfxError, GpuFeatureFlags, PipelineCacheIdentity, PipelineResolverConfig};

use crate::cache::ResolverCache;
use crate::disk_cache::{StartupCacheData, cache_paths_for, decode_vkcache, encode_vkcache};
use crate::snapshot_worker::{CacheSnapshotContext, CacheSnapshotWorker, PersistedCacheState};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, create_resolver_with};
use crate::tests_mock::{MockDevice, MockDeviceCounters, MockDeviceEvent, MockExportBehavior};

fn gpl_features() -> GpuFeatureFlags {
    GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING
}

fn sample_identity(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0x6B; 16],
        driver_version,
    }
}

fn wait_for_export_calls(counters: &Arc<Mutex<MockDeviceCounters>>, target: usize) {
    let mut c = match counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    let cv = Arc::clone(&c.export_cv);
    while c.export_calls < target {
        c = match cv.wait(c) {
            Ok(g) => g,
            Err(err) => panic!("export_cv wait poisoned: {err}"),
        };
    }
}

fn set_export_behavior(counters: &Arc<Mutex<MockDeviceCounters>>, behavior: MockExportBehavior) {
    let mut c = match counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    c.export_behavior = behavior;
    c.export_cv.notify_all();
}

#[test]
fn schedule_cache_snapshot_returns_without_blocking_on_export_and_writes_off_thread() {
    let temp = TempCacheDir::new("snap_async");
    let id = sample_identity(1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let blob = b"OFF-THREAD-SNAPSHOT-V1".to_vec();
    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&blob);
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    }
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    wait_for_export_calls(&counters, 1);
    set_export_behavior(&counters, MockExportBehavior::Normal);

    assert_eq!(resolver.persist_cache_snapshot(), Ok(0));

    let expected_len = match encode_vkcache(&id, &blob) {
        Ok(encoded) => u64::try_from(encoded.len()).unwrap_or(u64::MAX),
        Err(err) => panic!("encode blob failed: {err}"),
    };
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.disk_cache_saved_bytes, expected_len);
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.wait_idle_calls, 0);
        assert_eq!(c.export_calls, 2);
    }

    let paths = cache_paths_for(&temp.path, &id);
    let raw = match fs::read(&paths.vkcache) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed reading {}: {err}", paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(blob.as_slice()));
}

#[test]
fn schedule_cache_snapshot_coalesces_bursts_and_persists_latest_blob() {
    let temp = TempCacheDir::new("snap_coalesce");
    let id = sample_identity(2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let initial_blob = b"BURST-V1".to_vec();
    let final_blob = b"BURST-V2-LATEST-COALESCED".to_vec();
    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&initial_blob);
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    }
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    wait_for_export_calls(&counters, 1);

    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&final_blob);
    }
    for _ in 0..20 {
        assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    }

    set_export_behavior(
        &counters,
        MockExportBehavior::GateOnCall {
            target_call: 2,
            open: false,
        },
    );
    wait_for_export_calls(&counters, 2);
    set_export_behavior(&counters, MockExportBehavior::Normal);

    assert_eq!(resolver.persist_cache_snapshot(), Ok(0));

    let expected_len = match encode_vkcache(&id, &final_blob) {
        Ok(encoded) => u64::try_from(encoded.len()).unwrap_or(u64::MAX),
        Err(err) => panic!("encode final blob failed: {err}"),
    };
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.disk_cache_saved_bytes, expected_len);
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.export_calls, 3);
    }

    let paths = cache_paths_for(&temp.path, &id);
    let raw = match fs::read(&paths.vkcache) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed reading {}: {err}", paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(final_blob.as_slice()));
}

#[test]
fn schedule_cache_snapshot_is_noop_when_cache_dir_is_none() {
    let id = sample_identity(3);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    assert_eq!(resolver.persist_cache_snapshot(), Ok(0));
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.export_calls, 0);
        assert_eq!(c.wait_idle_calls, 0);
    }
    drop(resolver);
}

#[test]
fn resolver_drop_waits_for_inflight_export_before_wait_idle() {
    let temp_inflight = TempCacheDir::new("snap_drop_inflight");
    let id = sample_identity(4);
    let config_inflight = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp_inflight.path.clone()),
    };
    let input = SampleGraphicsInput::new(19);
    let stages = input.stages();

    let (dev_inflight, counters_inflight) = MockDevice::with_identity(gpl_features(), id);
    set_export_behavior(
        &counters_inflight,
        MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        },
    );
    let resolver_inflight = create_resolver_with(dev_inflight, &config_inflight);
    assert!(
        resolver_inflight
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    assert_eq!(resolver_inflight.schedule_cache_snapshot(), Ok(()));
    wait_for_export_calls(&counters_inflight, 1);

    let (drop_started_tx, drop_started_rx) = mpsc::channel();
    let drop_thread = thread::spawn(move || {
        if let Err(err) = drop_started_tx.send(()) {
            panic!("failed signaling drop start: {err}");
        }
        drop(resolver_inflight);
    });
    if let Err(err) = drop_started_rx.recv() {
        panic!("drop thread exited before signaling: {err}");
    }
    set_export_behavior(&counters_inflight, MockExportBehavior::Normal);
    if let Err(err) = drop_thread.join() {
        panic!("drop thread panicked: {err:?}");
    }
    {
        let c = match counters_inflight.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.wait_idle_calls, 1);
        assert!(!c.wait_idle_during_export);
        assert_eq!(
            c.lifecycle_events,
            vec![
                MockDeviceEvent::ExportStart,
                MockDeviceEvent::ExportEnd,
                MockDeviceEvent::WaitIdle,
            ]
        );
        assert!(c.wait_idle_before_first_destroy);
        assert!(c.pipelines_destroyed > 0);
        assert_eq!(c.export_calls, 1);
    }
}

#[test]
fn resolver_drop_flushes_queued_snapshot_and_skips_duplicate_after_shutdown_persist() {
    let id = sample_identity(4);
    let input = SampleGraphicsInput::new(19);
    let stages = input.stages();

    let temp_queued = TempCacheDir::new("snap_drop_queued");
    let config_queued = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp_queued.path.clone()),
    };
    let queued_blob = b"FLUSHED-PENDING-ON-DROP".to_vec();
    let (dev_queued, counters_queued) = MockDevice::with_identity(gpl_features(), id);
    {
        let mut c = match counters_queued.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&queued_blob);
    }
    let resolver_queued = create_resolver_with(dev_queued, &config_queued);
    assert!(
        resolver_queued
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    assert_eq!(resolver_queued.schedule_cache_snapshot(), Ok(()));
    drop(resolver_queued);
    {
        let c = match counters_queued.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.wait_idle_calls, 1);
        assert!(!c.wait_idle_during_export);
        assert!(c.export_calls >= 1);
        assert_eq!(
            c.lifecycle_events,
            vec![
                MockDeviceEvent::ExportStart,
                MockDeviceEvent::ExportEnd,
                MockDeviceEvent::WaitIdle,
            ]
        );
        assert!(c.wait_idle_before_first_destroy);
        assert!(c.pipelines_destroyed > 0);
    }
    let queued_paths = cache_paths_for(&temp_queued.path, &id);
    assert!(queued_paths.vkcache.exists());
    let raw = match fs::read(&queued_paths.vkcache) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed reading {}: {err}", queued_paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(queued_blob.as_slice()));

    let temp_clean = TempCacheDir::new("snap_drop_after_shutdown_persist");
    let config_clean = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp_clean.path.clone()),
    };
    let (dev_clean, counters_clean) = MockDevice::with_identity(gpl_features(), id);
    let resolver_clean = create_resolver_with(dev_clean, &config_clean);
    assert!(resolver_clean.persist_cache_on_shutdown().is_ok());
    drop(resolver_clean);
    {
        let c = match counters_clean.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.export_calls, 1);
    }
}

#[test]
fn schedule_returns_actor_stopped_after_worker_exit_or_panic() {
    let temp_stop = TempCacheDir::new("snap_worker_stopped");
    let id = sample_identity(5);
    let (dev_stop, _) = MockDevice::with_identity(gpl_features(), id);
    let context_stop = CacheSnapshotContext::new(
        dev_stop,
        temp_stop.path.clone(),
        Arc::new(Mutex::new(PersistedCacheState::new(None, None))),
        Arc::new(Mutex::new(ResolverCache::new(
            true,
            false,
            StartupCacheData::default(),
        ))),
    );
    let mut worker_stop = match CacheSnapshotWorker::spawn(context_stop) {
        Ok(w) => w,
        Err(err) => panic!("spawn snapshot worker failed: {err}"),
    };
    worker_stop.shutdown_and_join();
    assert_eq!(
        worker_stop.schedule(),
        Err(GfxError::CompletionActorStopped)
    );

    let temp_panic = TempCacheDir::new("snap_worker_panic");
    let (dev_panic, counters_panic) = MockDevice::with_identity(gpl_features(), id);
    set_export_behavior(&counters_panic, MockExportBehavior::Panic);
    let context_panic = CacheSnapshotContext::new(
        dev_panic,
        temp_panic.path.clone(),
        Arc::new(Mutex::new(PersistedCacheState::new(None, None))),
        Arc::new(Mutex::new(ResolverCache::new(
            true,
            false,
            StartupCacheData::default(),
        ))),
    );
    let mut worker_panic = match CacheSnapshotWorker::spawn(context_panic) {
        Ok(w) => w,
        Err(err) => panic!("spawn panicking snapshot worker failed: {err}"),
    };
    assert_eq!(worker_panic.schedule(), Ok(()));
    wait_for_export_calls(&counters_panic, 1);
    worker_panic.shutdown_and_join();
    assert_eq!(
        worker_panic.schedule(),
        Err(GfxError::CompletionActorStopped)
    );
}
