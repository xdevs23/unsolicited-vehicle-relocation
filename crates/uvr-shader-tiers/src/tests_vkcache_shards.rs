// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use uvr_actor::Latest;
use uvr_gfx_core::{
    ContentDigest, GfxError, GraphicsDevice, PipelineCacheIdentity, PipelineErrorKind,
};

use crate::cache::ResolverCache;
use crate::cache_actor::CacheStore;
use crate::disk_cache::{
    StartupCacheData, cache_paths_for, decode_vkcache, encode_vkcache, load_startup_cache,
};
use crate::snapshot_worker::{CacheSnapshotContext, PersistedCacheState};
use crate::tests_fixtures::TempCacheDir;
use crate::tests_vkcache_mock::DeltaMockDevice;

fn make_snapshot_ctx(
    dev: Arc<DeltaMockDevice>,
    cache_dir: &Path,
    mut startup: StartupCacheData,
) -> (CacheSnapshotContext, Arc<CacheStore>) {
    let saved = Latest::new(0);
    let persist_state = PersistedCacheState::new(startup.loaded_vkcache_digest, None, None, None)
        .with_vkcache_shards(std::mem::take(&mut startup.loaded_vkcache_shards));
    let cache = match CacheStore::spawn(
        Arc::clone(&dev) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(dev.capabilities(), false, false, startup),
        saved.reader(),
    ) {
        Ok(store) => Arc::new(store),
        Err(err) => panic!("spawn cache failed: {err}"),
    };
    let ctx = CacheSnapshotContext {
        device: dev,
        cache_dir: cache_dir.to_path_buf(),
        target_fingerprint: ContentDigest::default(),
        persist_state,
        pending_vk_deltas: VecDeque::new(),
        winners: cache.winners_reader(),
        cache: Arc::clone(&cache),
        saved_bytes: saved,
    };
    (ctx, cache)
}

fn list_shard_files(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .collect();
    names.sort();
    names
}

fn test_id(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x8086,
        device_id: 0xE20B,
        cache_uuid: [0x42; 16],
        driver_version,
    }
}

#[test]
fn incremental_snapshots_write_shards_and_startup_loads_in_order_with_corrupt_isolation() {
    let temp = TempCacheDir::new("vkshards_load");
    let id = test_id(10);
    let paths = cache_paths_for(&temp.path, &id);

    let base_payload = vec![b'B'; 64];
    let encoded_base = match encode_vkcache(&id, &base_payload) {
        Ok(b) => b,
        Err(err) => panic!("encode base failed: {err}"),
    };
    assert!(fs::write(&paths.vkcache, &encoded_base).is_ok());

    let dev = DeltaMockDevice::new(id);
    let startup = load_startup_cache(&temp.path, dev.as_ref());
    assert_eq!(startup.loaded_vkcache_bytes, 64);
    assert_eq!(startup.loaded_vkcache_shards.base_bytes, 64);
    let (mut ctx, cache) = make_snapshot_ctx(Arc::clone(&dev), &temp.path, startup);

    dev.update(|s| s.next_delta = b"DELTA-1".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(ctx.write_snapshot(false), Ok(0));

    dev.update(|s| s.next_delta = b"DELTA-2".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 0);

    let shards = list_shard_files(&paths.vkshards_dir);
    assert_eq!(shards.len(), 2);
    assert!(shards[0].starts_with("0000000000000000-"));
    assert!(shards[1].starts_with("0000000000000001-"));

    let raw_base = match fs::read(&paths.vkcache) {
        Ok(b) => b,
        Err(err) => panic!("read base failed: {err}"),
    };
    assert_eq!(decode_vkcache(&id, &raw_base), Ok(base_payload.as_slice()));
    assert!(cache.shutdown_and_take_handles().is_ok());

    let corrupt_path = paths
        .vkshards_dir
        .join("0000000000000002-deadbeefdeadbeef.vkshard");
    assert!(fs::write(&corrupt_path, b"corrupt-shard").is_ok());
    let stale_paths = cache_paths_for(&temp.path, &test_id(9));
    assert!(fs::create_dir_all(&stale_paths.vkshards_dir).is_ok());
    assert!(fs::write(stale_paths.vkshards_dir.join("old.vkshard"), b"old").is_ok());

    let dev2 = DeltaMockDevice::new(id);
    let loaded2 = load_startup_cache(&temp.path, dev2.as_ref());
    assert!(!corrupt_path.exists());
    assert!(!stale_paths.vkshards_dir.exists());
    assert_eq!(loaded2.loaded_vkcache_shards.base_bytes, 64);
    assert_eq!(loaded2.loaded_vkcache_shards.shard_count, 2);
    assert_eq!(loaded2.loaded_vkcache_shards.next_shard_seq, 3);
    assert_eq!(
        dev2.snapshot().batch_import_calls,
        vec![vec![
            base_payload.clone(),
            b"DELTA-1".to_vec(),
            b"DELTA-2".to_vec()
        ]]
    );

    let dev3 = DeltaMockDevice::new(id);
    dev3.update(|s| {
        s.fail_batch_import = true;
        s.reject_single_import_payload = Some(b"DELTA-1".to_vec());
    });
    let loaded3 = load_startup_cache(&temp.path, dev3.as_ref());
    assert_eq!(loaded3.loaded_vkcache_shards.base_bytes, 64);
    assert_eq!(loaded3.loaded_vkcache_shards.shard_count, 1);
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 1);
    assert!(paths.vkcache.exists());
}

#[test]
fn lsm_compaction_handles_cases_a_b_c_and_never_runs_on_incremental_snapshot() {
    let temp = TempCacheDir::new("vkshards_lsm");
    let id = test_id(20);
    let paths = cache_paths_for(&temp.path, &id);

    let base_payload = vec![b'B'; 100];
    let encoded_base = match encode_vkcache(&id, &base_payload) {
        Ok(b) => b,
        Err(err) => panic!("encode base failed: {err}"),
    };
    assert!(fs::write(&paths.vkcache, &encoded_base).is_ok());

    let dev = DeltaMockDevice::new(id);
    let startup = load_startup_cache(&temp.path, dev.as_ref());
    let (mut ctx, cache) = make_snapshot_ctx(Arc::clone(&dev), &temp.path, startup);

    dev.update(|s| s.next_delta = b"AAA".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    dev.update(|s| s.next_delta = b"BBB".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 2);
    assert_eq!(dev.snapshot().merge_blob_calls.len(), 0);
    assert_eq!(dev.snapshot().full_export_calls, 0);

    assert!(ctx.write_snapshot(true).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 0);
    assert_eq!(dev.snapshot().merge_blob_calls.len(), 1);
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 1);
    let raw_base = match fs::read(&paths.vkcache) {
        Ok(b) => b,
        Err(err) => panic!("read base failed: {err}"),
    };
    assert_eq!(decode_vkcache(&id, &raw_base), Ok(base_payload.as_slice()));

    assert_eq!(ctx.write_snapshot(true), Ok(0));
    assert_eq!(dev.snapshot().full_export_calls, 0);
    assert_eq!(dev.snapshot().merge_blob_calls.len(), 1);

    let big_delta = vec![b'X'; 120];
    let full_promoted = vec![b'F'; 220];
    dev.update(|s| {
        s.next_delta = big_delta;
        s.full_blob = full_promoted.clone();
    });
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 0);
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 2);

    assert!(ctx.write_snapshot(true).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 1);
    assert_eq!(list_shard_files(&paths.vkshards_dir), Vec::<String>::new());
    let raw_promoted = match fs::read(&paths.vkcache) {
        Ok(b) => b,
        Err(err) => panic!("read promoted base failed: {err}"),
    };
    assert_eq!(
        decode_vkcache(&id, &raw_promoted),
        Ok(full_promoted.as_slice())
    );
    assert_eq!(ctx.write_snapshot(true), Ok(0));
    assert_eq!(dev.snapshot().full_export_calls, 1);
    assert!(cache.shutdown_and_take_handles().is_ok());
}

#[test]
fn case_c_performs_zero_shard_reads_and_compaction_preserves_unknown_shards() {
    let temp = TempCacheDir::new("vkshards_case_c_unknown");
    let id = test_id(25);
    let paths = cache_paths_for(&temp.path, &id);

    let base_payload = vec![b'B'; 100];
    let encoded_base = match encode_vkcache(&id, &base_payload) {
        Ok(b) => b,
        Err(err) => panic!("encode base failed: {err}"),
    };
    assert!(fs::write(&paths.vkcache, &encoded_base).is_ok());

    let dev = DeltaMockDevice::new(id);
    let startup = load_startup_cache(&temp.path, dev.as_ref());
    let (mut ctx, cache) = make_snapshot_ctx(Arc::clone(&dev), &temp.path, startup);

    dev.update(|s| s.next_delta = b"SMALL".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    let shards = list_shard_files(&paths.vkshards_dir);
    assert_eq!(shards.len(), 1);
    let known_shard_path = paths.vkshards_dir.join(&shards[0]);
    let saved_valid_shard = match fs::read(&known_shard_path) {
        Ok(b) => b,
        Err(err) => panic!("read shard failed: {err}"),
    };

    assert!(fs::write(&known_shard_path, b"CORRUPT-IF-READ").is_ok());
    assert_eq!(ctx.write_snapshot(true), Ok(0));
    assert_eq!(
        fs::read(&known_shard_path).ok(),
        Some(b"CORRUPT-IF-READ".to_vec())
    );
    assert_eq!(dev.snapshot().merge_blob_calls.len(), 0);
    assert_eq!(dev.snapshot().full_export_calls, 0);

    assert!(fs::write(&known_shard_path, &saved_valid_shard).is_ok());
    let unknown_shard_name = "0000000000000099-0123456789abcdef.vkshard";
    let unknown_shard_path = paths.vkshards_dir.join(unknown_shard_name);
    let unknown_encoded = match encode_vkcache(&id, b"UNKNOWN-SHARD") {
        Ok(b) => b,
        Err(err) => panic!("encode unknown shard failed: {err}"),
    };
    assert!(fs::write(&unknown_shard_path, &unknown_encoded).is_ok());

    dev.update(|s| s.next_delta = b"TINY2".to_vec());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert!(ctx.write_snapshot(true).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().merge_blob_calls.len(), 1);
    assert!(unknown_shard_path.exists());
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 2);

    dev.update(|s| {
        s.next_delta = vec![b'Z'; 150];
        s.full_blob = vec![b'P'; 250];
    });
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert!(ctx.write_snapshot(true).is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 1);
    assert!(unknown_shard_path.exists());
    assert_eq!(
        list_shard_files(&paths.vkshards_dir),
        vec![String::from(unknown_shard_name)]
    );
    assert!(cache.shutdown_and_take_handles().is_ok());
}

#[test]
fn stages_only_persists_delta_shards_and_legacy_fallback_cleans_known_shards() {
    let temp = TempCacheDir::new("vkshards_stages_legacy");
    let id = test_id(28);
    let paths = cache_paths_for(&temp.path, &id);

    let dev = DeltaMockDevice::new(id);
    let (mut ctx, cache) =
        make_snapshot_ctx(Arc::clone(&dev), &temp.path, StartupCacheData::default());

    dev.update(|s| s.next_delta = b"PREWARM-COMPUTE-DELTA".to_vec());
    assert!(ctx.write_stages_only().is_ok_and(|n| n > 0));
    assert_eq!(dev.snapshot().full_export_calls, 0);
    assert!(!paths.vkcache.exists());
    assert_eq!(list_shard_files(&paths.vkshards_dir).len(), 1);
    assert_eq!(ctx.write_stages_only(), Ok(0));
    assert!(cache.shutdown_and_take_handles().is_ok());

    let legacy_dev = DeltaMockDevice::new(id);
    legacy_dev.update(|s| {
        s.legacy_export_only = true;
        s.full_blob = b"LEGACY-FULL-CACHE".to_vec();
    });
    let startup = load_startup_cache(&temp.path, legacy_dev.as_ref());
    assert_eq!(startup.loaded_vkcache_shards.shard_count, 1);
    let (mut legacy_ctx, legacy_cache) =
        make_snapshot_ctx(Arc::clone(&legacy_dev), &temp.path, startup);

    assert_eq!(legacy_ctx.write_stages_only(), Ok(0));
    assert_eq!(legacy_dev.snapshot().full_export_calls, 0);
    assert!(legacy_ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(legacy_dev.snapshot().full_export_calls, 1);
    assert!(paths.vkcache.exists());
    assert_eq!(list_shard_files(&paths.vkshards_dir), Vec::<String>::new());
    assert!(legacy_cache.shutdown_and_take_handles().is_ok());
}

#[test]
fn pending_vk_deltas_retry_cleanly_after_transient_disk_failure() {
    let temp = TempCacheDir::new("vkshards_retry");
    let id = test_id(30);
    let paths = cache_paths_for(&temp.path, &id);
    assert!(fs::write(&paths.vkshards_dir, b"blocking-file").is_ok());

    let dev = DeltaMockDevice::new(id);
    let (mut ctx, cache) =
        make_snapshot_ctx(Arc::clone(&dev), &temp.path, StartupCacheData::default());

    dev.update(|s| s.next_delta = b"PRECIOUS-DELTA".to_vec());
    assert_eq!(
        ctx.write_snapshot(false),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::CacheSerializationFailed,
        })
    );
    assert_eq!(
        ctx.pending_vk_deltas,
        VecDeque::from([b"PRECIOUS-DELTA".to_vec()])
    );

    assert!(fs::remove_file(&paths.vkshards_dir).is_ok());
    assert!(ctx.write_snapshot(false).is_ok_and(|n| n > 0));
    assert_eq!(ctx.pending_vk_deltas, VecDeque::<Vec<u8>>::new());

    let shards = list_shard_files(&paths.vkshards_dir);
    assert_eq!(shards.len(), 1);
    let raw_shard = match fs::read(paths.vkshards_dir.join(&shards[0])) {
        Ok(b) => b,
        Err(err) => panic!("read retried shard failed: {err}"),
    };
    assert_eq!(
        decode_vkcache(&id, &raw_shard),
        Ok(b"PRECIOUS-DELTA".as_slice())
    );
    assert!(cache.shutdown_and_take_handles().is_ok());
}
