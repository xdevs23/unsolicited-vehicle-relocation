// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread;

use uvr_gfx_core::{
    GfxError, GpuFeatureFlags, PipelineCacheIdentity, PipelineErrorKind, PipelineResolverConfig,
    PipelineTier,
};

use crate::disk_cache::{cache_paths_for, decode_vkcache, encode_vkcache, persist_disk_cache};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, create_resolver_with};
use crate::tests_mock::{MockDevice, MockExportBehavior};

fn verify_mismatch_corrupt_vkcache_and_cleanup(
    temp_dir: &Path,
    features: GpuFeatureFlags,
    id_a: PipelineCacheIdentity,
    input: &SampleGraphicsInput,
    config: &PipelineResolverConfig,
) {
    let stages = input.stages();
    let id_b = PipelineCacheIdentity {
        driver_version: 99,
        ..id_a
    };
    let (dev_mismatch, counters_mismatch) = MockDevice::with_identity(features, id_b);
    let mismatch = create_resolver_with(dev_mismatch, config);
    let mismatch_stats = match mismatch.stats() {
        Ok(s) => s,
        Err(err) => panic!("mismatch stats failed: {err}"),
    };
    assert_eq!(mismatch_stats.disk_cache_loaded_bytes, 0);
    assert_eq!(mismatch_stats.warm_winners_loaded, 0);
    {
        let c = match counters_mismatch.lock() {
            Ok(g) => g,
            Err(err) => panic!("mismatch counters poisoned: {err}"),
        };
        assert_eq!(c.imported_cache_blobs.len(), 0);
    }
    drop(mismatch);

    let paths = cache_paths_for(temp_dir, &id_a);
    let stale_tmp = temp_dir.join(".stale.vkcache.tmp.9999.0");
    if let Err(err) = fs::write(&stale_tmp, b"partial") {
        panic!("failed writing stale tmp file: {err}");
    }
    for path in [&paths.vkcache, &paths.winners] {
        let mut raw = match fs::read(path) {
            Ok(b) => b,
            Err(err) => panic!("failed reading {}: {err}", path.display()),
        };
        if let Some(last) = raw.last_mut() {
            *last ^= 0xFF;
        }
        if let Err(err) = fs::write(path, &raw) {
            panic!("failed corrupting {}: {err}", path.display());
        }
    }

    let (dev_corrupt, counters_corrupt) = MockDevice::with_identity(features, id_a);
    let corrupt = create_resolver_with(dev_corrupt, config);
    let corrupt_stats = match corrupt.stats() {
        Ok(s) => s,
        Err(err) => panic!("corrupt stats failed: {err}"),
    };
    assert_eq!(corrupt_stats.disk_cache_loaded_bytes, 0);
    assert_eq!(corrupt_stats.warm_winners_loaded, 0);
    assert!(!stale_tmp.exists());
    {
        let c = match counters_corrupt.lock() {
            Ok(g) => g,
            Err(err) => panic!("corrupt counters poisoned: {err}"),
        };
        assert_eq!(c.imported_cache_blobs.len(), 0);
    }
    assert!(
        corrupt
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );

    let blocking_file = temp_dir.join("not_a_dir");
    if let Err(err) = fs::write(&blocking_file, b"x") {
        panic!("failed writing blocking file: {err}");
    }
    let write_err = persist_disk_cache(&blocking_file, &id_a, b"payload", &BTreeMap::new());
    assert_eq!(
        write_err,
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::CacheSerializationFailed,
        })
    );
}

#[test]
fn disk_cache_round_trips_rejects_corrupt_vkcache_before_import_and_cleans_temps() {
    let temp = TempCacheDir::new("roundtrip");
    let features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let id_a = PipelineCacheIdentity {
        vendor_id: 0x8086,
        device_id: 0xE20B,
        cache_uuid: [0x5A; 16],
        driver_version: 42,
    };
    let input = SampleGraphicsInput::new(5);
    let stages = input.stages();
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
    };

    let (dev_cold, counters_cold) = MockDevice::with_identity(features, id_a);
    let cold = create_resolver_with(dev_cold, &config);
    assert!(
        cold.resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    assert!(
        cold.resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    let saved_bytes = match cold.flush_and_persist_cache() {
        Ok(n) => n,
        Err(err) => panic!("cold flush failed: {err}"),
    };
    assert!(saved_bytes > 0);
    {
        let c = match counters_cold.lock() {
            Ok(g) => g,
            Err(err) => panic!("cold counters poisoned: {err}"),
        };
        assert_eq!(c.lto_links, 1);
    }
    drop(cold);

    let (dev_warm, counters_warm) = MockDevice::with_identity(features, id_a);
    let warm = create_resolver_with(dev_warm, &config);
    let warm_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert!(warm_stats.disk_cache_loaded_bytes > 0);
    assert_eq!(warm_stats.warm_winners_loaded, 1);

    let warm_first = match warm.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("warm first resolve failed: {err}"),
    };
    assert_eq!(warm_first.tier, PipelineTier::Tier1FastLinked);
    assert!(warm.flush_and_persist_cache().is_ok());
    let warm_promoted = match warm.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("warm post-flush resolve failed: {err}"),
    };
    assert_eq!(warm_promoted.tier, PipelineTier::Tier2Optimized);
    {
        let c = match counters_warm.lock() {
            Ok(g) => g,
            Err(err) => panic!("warm counters poisoned: {err}"),
        };
        assert_eq!(c.imported_cache_blobs.len(), 1);
        assert_eq!(c.lto_links, 1);
    }
    drop(warm);

    verify_mismatch_corrupt_vkcache_and_cleanup(&temp.path, features, id_a, &input, &config);
}

#[test]
fn persist_cache_snapshot_writes_reloadable_vkcache_without_wait_idle() {
    let temp = TempCacheDir::new("snapshot");
    let features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0xA7; 16],
        driver_version: 7,
    };
    let input = SampleGraphicsInput::new(9);
    let stages = input.stages();

    let no_dir_config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: None,
    };
    let (dev_no_dir, counters_no_dir) = MockDevice::with_identity(features, id);
    let no_dir = create_resolver_with(dev_no_dir, &no_dir_config);
    assert_eq!(no_dir.persist_cache_snapshot(), Ok(0));
    {
        let c = match counters_no_dir.lock() {
            Ok(g) => g,
            Err(err) => panic!("no-dir counters poisoned: {err}"),
        };
        assert_eq!(c.wait_idle_calls, 0);
    }
    drop(no_dir);

    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
    };
    let (dev_cold, counters_cold) = MockDevice::with_identity(features, id);
    let cold = create_resolver_with(dev_cold, &config);
    assert!(
        cold.resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    let saved_bytes = match cold.persist_cache_snapshot() {
        Ok(n) => n,
        Err(err) => panic!("snapshot persist failed: {err}"),
    };
    assert!(saved_bytes > 0);
    let cold_stats = match cold.stats() {
        Ok(s) => s,
        Err(err) => panic!("cold stats failed: {err}"),
    };
    assert_eq!(cold_stats.disk_cache_saved_bytes, saved_bytes);
    {
        let c = match counters_cold.lock() {
            Ok(g) => g,
            Err(err) => panic!("cold counters poisoned: {err}"),
        };
        assert_eq!(c.wait_idle_calls, 0);
        assert_eq!(c.pipelines_destroyed, 0);
    }
    drop(cold);

    let (dev_warm, counters_warm) = MockDevice::with_identity(features, id);
    let warm = create_resolver_with(dev_warm, &config);
    let warm_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert!(warm_stats.disk_cache_loaded_bytes > 0);
    {
        let c = match counters_warm.lock() {
            Ok(g) => g,
            Err(err) => panic!("warm counters poisoned: {err}"),
        };
        assert_eq!(c.imported_cache_blobs.len(), 1);
        assert_eq!(c.imported_cache_blobs[0], c.exported_cache_blob);
    }
}

#[test]
fn persist_cache_snapshot_skips_disk_rewrite_when_unchanged_on_repeat_and_warm_boot() {
    let temp = TempCacheDir::new("dedup");
    let features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let id = PipelineCacheIdentity {
        vendor_id: 0x10DE,
        device_id: 0x2684,
        cache_uuid: [0x3C; 16],
        driver_version: 11,
    };
    let input = SampleGraphicsInput::new(14);
    let stages = input.stages();
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
    };

    let (dev_cold, counters_cold) = MockDevice::with_identity(features, id);
    let cold = create_resolver_with(dev_cold, &config);
    assert!(
        cold.resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    assert!(
        cold.resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    let initial_saved = match cold.flush_and_persist_cache() {
        Ok(n) => n,
        Err(err) => panic!("initial flush failed: {err}"),
    };
    assert!(initial_saved > 0);
    assert_eq!(cold.persist_cache_snapshot(), Ok(0));
    let cold_stats = match cold.stats() {
        Ok(s) => s,
        Err(err) => panic!("cold stats failed: {err}"),
    };
    assert_eq!(cold_stats.disk_cache_saved_bytes, initial_saved);
    {
        let c = match counters_cold.lock() {
            Ok(g) => g,
            Err(err) => panic!("cold counters poisoned: {err}"),
        };
        assert_eq!(c.export_calls, 2);
    }
    drop(cold);

    let (dev_warm, counters_warm) = MockDevice::with_identity(features, id);
    let warm = create_resolver_with(dev_warm, &config);
    let warm_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert!(warm_stats.disk_cache_loaded_bytes > 0);
    assert_eq!(warm_stats.warm_winners_loaded, 1);
    assert_eq!(warm.persist_cache_snapshot(), Ok(0));

    let updated_blob = b"MOCK-VK-PIPELINE-CACHE-V2-GROWTH".to_vec();
    {
        let mut c = match counters_warm.lock() {
            Ok(g) => g,
            Err(err) => panic!("warm counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&updated_blob);
    }
    let updated_saved = match warm.persist_cache_snapshot() {
        Ok(n) => n,
        Err(err) => panic!("updated snapshot failed: {err}"),
    };
    assert!(updated_saved > 0);
    assert_eq!(warm.persist_cache_snapshot(), Ok(0));
    let updated_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("updated stats failed: {err}"),
    };
    assert_eq!(updated_stats.disk_cache_saved_bytes, updated_saved);

    let paths = cache_paths_for(&temp.path, &id);
    let raw = match fs::read(&paths.vkcache) {
        Ok(b) => b,
        Err(err) => panic!("failed reading {}: {err}", paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(updated_blob.as_slice()));
}

fn verify_persisted_vkcache_and_reload(
    cache_dir: &Path,
    features: GpuFeatureFlags,
    id: PipelineCacheIdentity,
    config: &PipelineResolverConfig,
    expected_blob: &[u8],
) {
    let paths = cache_paths_for(cache_dir, &id);
    let raw = match fs::read(&paths.vkcache) {
        Ok(b) => b,
        Err(err) => panic!("failed reading {}: {err}", paths.vkcache.display()),
    };
    assert_eq!(decode_vkcache(&id, &raw), Ok(expected_blob));

    let entries = match fs::read_dir(cache_dir) {
        Ok(iter) => iter,
        Err(err) => panic!("failed reading temp dir: {err}"),
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => panic!("failed reading dir entry: {err}"),
        };
        assert!(!entry.file_name().to_string_lossy().contains(".tmp."));
    }

    let (dev_warm, counters_warm) = MockDevice::with_identity(features, id);
    let warm = create_resolver_with(dev_warm, config);
    {
        let mut c = match counters_warm.lock() {
            Ok(g) => g,
            Err(err) => panic!("warm counters poisoned: {err}"),
        };
        assert_eq!(c.imported_cache_blobs, vec![expected_blob.to_vec()]);
        c.exported_cache_blob = expected_blob.to_vec();
    }
    assert_eq!(warm.persist_cache_snapshot(), Ok(0));
}

#[test]
fn concurrent_persist_cache_snapshot_and_shutdown_serialize_without_stale_rollback() {
    let temp = TempCacheDir::new("concurrent");
    let features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0x7E; 16],
        driver_version: 21,
    };
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
    };

    let (dev, counters) = MockDevice::with_identity(features, id);
    let stale_blob = b"STALE-SNAPSHOT-V1".to_vec();
    let latest_blob = b"LATEST-SHUTDOWN-V2-EXTENDED".to_vec();
    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        c.exported_cache_blob.clone_from(&stale_blob);
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: false,
        };
    }
    let resolver = create_resolver_with(dev, &config);

    let snapshot_resolver = Arc::clone(&resolver);
    let snapshot_thread = thread::spawn(move || snapshot_resolver.persist_cache_snapshot());
    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        let cv = Arc::clone(&c.export_cv);
        while c.export_calls < 1 {
            c = match cv.wait(c) {
                Ok(g) => g,
                Err(err) => panic!("export_cv wait poisoned: {err}"),
            };
        }
        c.exported_cache_blob.clone_from(&latest_blob);
    }

    let shutdown_resolver = Arc::clone(&resolver);
    let shutdown_thread = thread::spawn(move || shutdown_resolver.persist_cache_on_shutdown());
    {
        let mut c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        let cv = Arc::clone(&c.export_cv);
        while c.wait_idle_calls < 1 {
            c = match cv.wait(c) {
                Ok(g) => g,
                Err(err) => panic!("export_cv wait poisoned: {err}"),
            };
        }
        assert_eq!(c.export_calls, 1);
        c.export_behavior = MockExportBehavior::GateOnCall {
            target_call: 1,
            open: true,
        };
        cv.notify_all();
    }

    let snapshot_res = match snapshot_thread.join() {
        Ok(res) => res,
        Err(err) => panic!("snapshot thread panicked: {err:?}"),
    };
    let shutdown_res = match shutdown_thread.join() {
        Ok(res) => res,
        Err(err) => panic!("shutdown thread panicked: {err:?}"),
    };
    let expected_stale_len = match encode_vkcache(&id, &stale_blob) {
        Ok(encoded) => u64::try_from(encoded.len()).unwrap_or(u64::MAX),
        Err(err) => panic!("encode stale blob failed: {err}"),
    };
    let expected_latest_len = match encode_vkcache(&id, &latest_blob) {
        Ok(encoded) => u64::try_from(encoded.len()).unwrap_or(u64::MAX),
        Err(err) => panic!("encode latest blob failed: {err}"),
    };
    assert_eq!(snapshot_res, Ok(expected_stale_len));
    assert_eq!(shutdown_res, Ok(expected_latest_len));
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.disk_cache_saved_bytes, expected_latest_len);
    drop(resolver);

    verify_persisted_vkcache_and_reload(&temp.path, features, id, &config, &latest_blob);
}
