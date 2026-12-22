// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::fs;
use std::sync::Arc;
use std::thread;

use uvr_actor::{AskError, Latest, reply_channel};
use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, GraphicsDevice, PipelineCacheIdentity, PipelineResolverConfig,
    ShaderStage,
};

use crate::cache::ResolverCache;
use crate::cache_actor::CacheStore;
use crate::disk_cache::{StartupCacheData, cache_paths_for, decode_vkcache, encode_vkcache};
use crate::snapshot_worker::{CacheSnapshotContext, CacheSnapshotWorker, PersistedCacheState};
use crate::stage_cache::{StageArtifact, StageArtifactKey, load_stage_artifact};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, create_resolver_with};
use crate::tests_mock::{MockCountersHandle, MockDevice, MockDeviceEvent, MockExportBehavior};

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

fn wait_for_export_calls(counters: &MockCountersHandle, target: usize) {
    counters.wait_for_export_calls(target);
}

fn set_export_behavior(counters: &MockCountersHandle, behavior: MockExportBehavior) {
    counters.update(move |c| {
        c.export_behavior = behavior;
    });
}

#[test]
fn schedule_cache_snapshot_returns_without_blocking_on_export_and_writes_off_thread() {
    let temp = TempCacheDir::new("snap_async");
    let id = sample_identity(1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let blob = b"OFF-THREAD-SNAPSHOT-V1".to_vec();
    let blob_init = blob.clone();
    counters.update(move |c| {
        c.exported_cache_blob = blob_init;
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    });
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
        let c = counters.snapshot();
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
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let initial_blob = b"BURST-V1".to_vec();
    let final_blob = b"BURST-V2-LATEST-COALESCED".to_vec();
    counters.update(move |c| {
        c.exported_cache_blob = initial_blob;
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    });
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    wait_for_export_calls(&counters, 1);

    let final_blob_next = final_blob.clone();
    counters.update(move |c| {
        c.exported_cache_blob = final_blob_next;
    });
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
    assert_eq!(counters.snapshot().export_calls, 3);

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
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let resolver = create_resolver_with(dev, &config);

    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    assert_eq!(resolver.schedule_cache_snapshot(), Ok(()));
    assert_eq!(resolver.persist_cache_snapshot(), Ok(0));
    {
        let c = counters.snapshot();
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
        async_graphics_compile: false,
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
    wait_for_export_calls(&counters_inflight, 1);

    let (drop_started_tx, drop_started_rx) = reply_channel();
    let drop_thread = thread::spawn(move || {
        drop_started_tx.send(());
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
        let c = counters_inflight.snapshot();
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
        async_graphics_compile: false,
    };
    let queued_blob = b"FLUSHED-PENDING-ON-DROP".to_vec();
    let (dev_queued, counters_queued) = MockDevice::with_identity(gpl_features(), id);
    let queued_blob_init = queued_blob.clone();
    counters_queued.update(move |c| {
        c.exported_cache_blob = queued_blob_init;
    });
    let resolver_queued = create_resolver_with(dev_queued, &config_queued);
    assert!(
        resolver_queued
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    drop(resolver_queued);
    {
        let c = counters_queued.snapshot();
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
        async_graphics_compile: false,
    };
    let (dev_clean, counters_clean) = MockDevice::with_identity(gpl_features(), id);
    let resolver_clean = create_resolver_with(dev_clean, &config_clean);
    assert!(resolver_clean.persist_cache_on_shutdown().is_ok());
    drop(resolver_clean);
    assert_eq!(counters_clean.snapshot().export_calls, 1);
}

#[test]
fn schedule_returns_actor_stopped_after_worker_exit_or_panic() {
    let temp_stop = TempCacheDir::new("snap_worker_stopped");
    let id = sample_identity(5);
    let (dev_stop, _) = MockDevice::with_identity(gpl_features(), id);
    let saved_stop = Latest::new(0);
    let cache_stop = match CacheStore::spawn(
        Arc::clone(&dev_stop) as Arc<dyn uvr_gfx_core::GraphicsDevice>,
        ResolverCache::new(
            dev_stop.capabilities(),
            true,
            false,
            StartupCacheData::default(),
        ),
        saved_stop.reader(),
    ) {
        Ok(store) => Arc::new(store),
        Err(err) => panic!("spawn cache_stop failed: {err}"),
    };
    let context_stop = CacheSnapshotContext {
        device: dev_stop,
        cache_dir: temp_stop.path.clone(),
        target_fingerprint: ContentDigest::default(),
        persist_state: PersistedCacheState::new(None, None, None, None),
        pending_vk_deltas: VecDeque::new(),
        winners: cache_stop.winners_reader(),
        cache: Arc::clone(&cache_stop),
        saved_bytes: saved_stop,
    };
    let worker_stop = match CacheSnapshotWorker::spawn(context_stop) {
        Ok(w) => w,
        Err(err) => panic!("spawn snapshot worker failed: {err}"),
    };
    worker_stop.shutdown_and_join();
    assert_eq!(worker_stop.schedule(), Err(AskError::ActorStopped));
    assert!(cache_stop.shutdown_and_take_handles().is_ok());

    let temp_panic = TempCacheDir::new("snap_worker_panic");
    let (dev_panic, counters_panic) = MockDevice::with_identity(gpl_features(), id);
    set_export_behavior(&counters_panic, MockExportBehavior::Panic);
    let saved_panic = Latest::new(0);
    let cache_panic = match CacheStore::spawn(
        Arc::clone(&dev_panic) as Arc<dyn uvr_gfx_core::GraphicsDevice>,
        ResolverCache::new(
            dev_panic.capabilities(),
            true,
            false,
            StartupCacheData::default(),
        ),
        saved_panic.reader(),
    ) {
        Ok(store) => Arc::new(store),
        Err(err) => panic!("spawn cache_panic failed: {err}"),
    };
    let context_panic = CacheSnapshotContext {
        device: dev_panic,
        cache_dir: temp_panic.path.clone(),
        target_fingerprint: ContentDigest::default(),
        persist_state: PersistedCacheState::new(None, None, None, None),
        pending_vk_deltas: VecDeque::new(),
        winners: cache_panic.winners_reader(),
        cache: Arc::clone(&cache_panic),
        saved_bytes: saved_panic,
    };
    let worker_panic = match CacheSnapshotWorker::spawn(context_panic) {
        Ok(w) => w,
        Err(err) => panic!("spawn panicking snapshot worker failed: {err}"),
    };
    assert_eq!(worker_panic.schedule(), Ok(()));
    wait_for_export_calls(&counters_panic, 1);
    worker_panic.shutdown_and_join();
    assert_eq!(worker_panic.schedule(), Err(AskError::ActorStopped));
    assert!(cache_panic.shutdown_and_take_handles().is_ok());
}

fn sample_stage_artifact(
    tag: u8,
    target_fingerprint: ContentDigest,
    compiler_fingerprint: ContentDigest,
) -> (StageArtifactKey, StageArtifact) {
    let stage_digest = ContentDigest::from_bytes([tag; 32]);
    let key = StageArtifactKey {
        stage_digest,
        target_fingerprint,
        compiler_fingerprint,
    };
    let artifact = StageArtifact {
        stage: ShaderStage::Vertex,
        stage_digest,
        target_fingerprint,
        compiler_fingerprint,
        raw_bytecode: vec![tag, 0xAA, 0xBB, 0xCC],
        pre_remap_bindings: Vec::new(),
        compiled_variants: Vec::new(),
    };
    (key, artifact)
}

#[test]
fn schedule_stages_only_persists_stages_without_vkcache_export_and_upgrades_on_full() {
    let temp = TempCacheDir::new("snap_stages_only");
    let id = sample_identity(6);
    let target_fp = ContentDigest::from_bytes([0x11; 32]);
    let compiler_fp = ContentDigest::from_bytes([0x22; 32]);
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let saved = Latest::new(0);
    let cache = match CacheStore::spawn(
        Arc::clone(&dev) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(dev.capabilities(), true, false, StartupCacheData::default()),
        saved.reader(),
    ) {
        Ok(store) => Arc::new(store),
        Err(err) => panic!("spawn cache failed: {err}"),
    };
    let context = CacheSnapshotContext {
        device: Arc::clone(&dev) as Arc<dyn GraphicsDevice>,
        cache_dir: temp.path.clone(),
        target_fingerprint: target_fp,
        persist_state: PersistedCacheState::new(None, None, None, None),
        pending_vk_deltas: VecDeque::new(),
        winners: cache.winners_reader(),
        cache: Arc::clone(&cache),
        saved_bytes: saved,
    };
    let worker = match CacheSnapshotWorker::spawn(context) {
        Ok(w) => w,
        Err(err) => panic!("spawn snapshot worker failed: {err}"),
    };

    let (key1, art1) = sample_stage_artifact(0x71, target_fp, compiler_fp);
    cache.record_stage_artifact(art1);
    assert_eq!(worker.schedule_stages_only(), Ok(()));
    worker.shutdown_and_join();

    assert_eq!(counters.snapshot().export_calls, 0);
    let paths = cache_paths_for(&temp.path, &id);
    assert!(!paths.vkcache.exists());
    assert!(load_stage_artifact(&temp.path, &id, key1).is_some());

    let blob_v1 = b"UPGRADE-V1".to_vec();
    let blob_v2 = b"UPGRADE-V2-FULL".to_vec();
    counters.update(move |c| {
        c.exported_cache_blob = blob_v1;
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    });
    let saved2 = Latest::new(0);
    let context2 = CacheSnapshotContext {
        device: dev,
        cache_dir: temp.path.clone(),
        target_fingerprint: target_fp,
        persist_state: PersistedCacheState::new(None, None, None, None),
        pending_vk_deltas: VecDeque::new(),
        winners: cache.winners_reader(),
        cache: Arc::clone(&cache),
        saved_bytes: saved2,
    };
    let worker2 = match CacheSnapshotWorker::spawn(context2) {
        Ok(w) => w,
        Err(err) => panic!("spawn snapshot worker2 failed: {err}"),
    };

    assert_eq!(worker2.schedule(), Ok(()));
    wait_for_export_calls(&counters, 1);

    let (key2, art2) = sample_stage_artifact(0x72, target_fp, compiler_fp);
    cache.record_stage_artifact(art2);
    let blob_v2_next = blob_v2.clone();
    counters.update(move |c| {
        c.exported_cache_blob = blob_v2_next;
    });
    assert_eq!(worker2.schedule_stages_only(), Ok(()));
    assert_eq!(worker2.schedule(), Ok(()));
    assert_eq!(worker2.schedule_stages_only(), Ok(()));

    set_export_behavior(&counters, MockExportBehavior::Normal);
    worker2.shutdown_and_join();

    assert_eq!(counters.snapshot().export_calls, 2);
    assert!(load_stage_artifact(&temp.path, &id, key2).is_some());
    let raw = match fs::read(&paths.vkcache) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed reading {}: {err}", paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(blob_v2.as_slice()));
    assert!(cache.shutdown_and_take_handles().is_ok());
}
