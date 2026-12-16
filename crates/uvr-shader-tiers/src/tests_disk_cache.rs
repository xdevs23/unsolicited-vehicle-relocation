// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use uvr_gfx_core::{
    GfxError, GpuFeatureFlags, PipelineCacheIdentity, PipelineErrorKind, PipelineResolverConfig,
    PipelineTier,
};

use crate::disk_cache::{cache_paths_for, persist_disk_cache};
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, create_resolver_with};
use crate::tests_mock::MockDevice;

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
