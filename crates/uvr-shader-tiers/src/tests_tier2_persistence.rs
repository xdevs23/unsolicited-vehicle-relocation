// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, FramePaceSample, PipelineHandle, PipelineLayoutHandle, PipelineResolver,
    PipelineResolverConfig, PipelineTier, ShaderStage, StageBytecodeRef,
};
use uvr_shader_core::{LoweringProfile, LoweringTarget, StageSubgroupWidth};

use crate::bin_io::{BinWriter, lowering_target_fingerprint};
use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineInsertOrigin, PipelineMetadata,
    ReadyPipelineInsert, ResolverCache,
};
use crate::cache_types::PipelineLayoutFlags;
use crate::disk_cache::{
    CacheDecodeFailure, StartupCacheData, Tier2Strategy, WinnerOutcome, WinnerRecord,
    cache_paths_for, decode_winners, digest_winners, load_startup_cache,
};
use crate::resolver::Tier1PipelineResolver;
use crate::stage_cache::stage_compiler_fingerprint;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, sample_compute_input, tier2_test_config,
};
use crate::tests_mock::MockDevice;
use crate::tests_tier2_cost_model::{
    build_recording_tools, drain_to_swap, push_timing_samples_and_advance, ticket, timestamp_caps,
};
use crate::tier2_build::{Tier2BuildTemplate, Tier2StageSource, Tier2TemplateKind};
use crate::winners_codec::{encode_winners, encode_winners_for_compiler, wrap_winners_envelope};

fn record_compute_timing_and_advance(
    resolver: &Tier1PipelineResolver,
    counters: &crate::tests_mock::MockCountersHandle,
    handle: uvr_gfx_core::PipelineHandle,
    gpu_duration_ns: u64,
    frame_ticket: u64,
    wait_for_swap: Option<u64>,
) {
    let swaps = push_timing_samples_and_advance(
        resolver,
        counters,
        handle,
        &[gpu_duration_ns, gpu_duration_ns, gpu_duration_ns],
        frame_ticket,
    );
    assert!(swaps <= 1);
    if let Some(swap_ticket) = wait_for_swap {
        drain_to_swap(resolver, Some(ticket(swap_ticket)));
    }
}

#[test]
fn compute_subgroup_winner_persists_profile_and_promotes_directly_on_warm_restart() {
    let temp = TempCacheDir::new("compute-winner");
    let caps = timestamp_caps(false, true);
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(95);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let winning_width =
        {
            let (device, counters) = MockDevice::with_capabilities(caps.clone());
            let (tools, records) = build_recording_tools();
            let resolver = match Tier1PipelineResolver::new(device, tools, &config) {
                Ok(r) => r,
                Err(err) => panic!("cold resolver init failed: {err}"),
            };
            let t1 = match resolver.resolve_compute(&cs_desc, cs_stage) {
                Ok(r) => r,
                Err(err) => panic!("cold compute resolve 1 failed: {err}"),
            };
            assert!(resolver.resolve_compute(&cs_desc, cs_stage).is_ok());

            for (step, (gpu_ns, swap_step)) in [
                (200_000_000u64, Some(10u64)),
                (80_000_000, Some(20)),
                (20_000_000, Some(30)),
                (40_000_000, None),
            ]
            .into_iter()
            .enumerate()
            {
                let active = if step == 0 {
                    t1.handle
                } else {
                    match resolver.resolve_compute(&cs_desc, cs_stage) {
                        Ok(r) => r.handle,
                        Err(err) => panic!("candidate resolve {step} failed: {err}"),
                    }
                };
                let frame_ticket = (step as u64) * 10 + 1;
                record_compute_timing_and_advance(
                    &resolver,
                    &counters,
                    active,
                    gpu_ns,
                    frame_ticket,
                    swap_step,
                );
            }
            assert!(resolver.flush_and_persist_cache().is_ok());

            let emitted = records.read();
            assert!(emitted.iter().any(|r| {
                r.profile.subgroup.compute_width == StageSubgroupWidth::PreferWidth(32)
            }));
            StageSubgroupWidth::PreferWidth(32)
        };

    let (warm_dev, _) = MockDevice::with_capabilities(caps);
    let (warm_tools, warm_records) = build_recording_tools();
    let warm = match Tier1PipelineResolver::new(warm_dev, warm_tools, &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver init failed: {err}"),
    };
    let warm_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert_eq!(warm_stats.warm_winners_loaded, 1);

    let first = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm resolve 1 failed: {err}"),
    };
    assert_eq!(first.tier, PipelineTier::Tier1Monolithic);
    assert!(warm.flush_and_persist_cache().is_ok());

    let promoted = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm post-flush resolve failed: {err}"),
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    let warm_emitted = warm_records.read();
    let tier2_record = warm_emitted
        .iter()
        .find(|r| r.profile.pipeline_tier == PipelineTier::Tier2Optimized);
    let Some(tier2_record) = tier2_record else {
        panic!("expected Tier-2 re-emission on warm boot");
    };
    assert_eq!(tier2_record.profile.subgroup.compute_width, winning_width);
}

#[test]
fn terminal_tier1_incumbent_win_persists_and_skips_retrials_on_warm_restart() {
    let temp = TempCacheDir::new("tier1-win");
    let caps = timestamp_caps(false, false);
    let config = PipelineResolverConfig {
        enable_tier2: true,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(96);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    {
        let (device, counters) = MockDevice::with_capabilities(caps.clone());
        let (tools, _records) = build_recording_tools();
        let resolver = match Tier1PipelineResolver::new(device, tools, &config) {
            Ok(r) => r,
            Err(err) => panic!("cold resolver init failed: {err}"),
        };
        let t1 = match resolver.resolve_compute(&cs_desc, cs_stage) {
            Ok(r) => r,
            Err(err) => panic!("cold resolve 1 failed: {err}"),
        };
        assert!(resolver.resolve_compute(&cs_desc, cs_stage).is_ok());
        record_compute_timing_and_advance(&resolver, &counters, t1.handle, 200_000_000, 1, Some(5));
        let t2 = match resolver.resolve_compute(&cs_desc, cs_stage) {
            Ok(r) => r,
            Err(err) => panic!("cold resolve t2 failed: {err}"),
        };
        assert_eq!(t2.tier, PipelineTier::Tier2Optimized);
        record_compute_timing_and_advance(&resolver, &counters, t2.handle, 300_000_000, 10, None);
        let settled = match resolver.resolve_compute(&cs_desc, cs_stage) {
            Ok(r) => r,
            Err(err) => panic!("cold resolve settled failed: {err}"),
        };
        assert_eq!(settled.handle, t1.handle);
        assert_eq!(settled.tier, PipelineTier::Tier1Monolithic);
        assert!(resolver.flush_and_persist_cache().is_ok());
    }

    let (warm_dev, warm_counters) = MockDevice::with_capabilities(caps);
    let (warm_tools, _warm_records) = build_recording_tools();
    let warm = match Tier1PipelineResolver::new(warm_dev, warm_tools, &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver init failed: {err}"),
    };
    let warm_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert_eq!(warm_stats.warm_winners_loaded, 1);

    let first = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm resolve 1 failed: {err}"),
    };
    assert_eq!(first.tier, PipelineTier::Tier1Monolithic);
    assert!(warm.resolve_compute(&cs_desc, cs_stage).is_ok());
    assert!(!warm_counters.snapshot().timestamps.enabled);
    assert_eq!(
        push_timing_samples_and_advance(
            &warm,
            &warm_counters,
            first.handle,
            &[80_000_000, 80_000_000, 80_000_000],
            1,
        ),
        0
    );
    let post_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm post stats failed: {err}"),
    };
    assert_eq!(post_stats.tier2_pending, 0);
    assert_eq!(post_stats.tier2_swapped, 0);
    assert_eq!(post_stats.tier2_promoted, 0);
    assert_eq!(post_stats.compute_pipelines, 1);
    let final_resolved = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm final resolve failed: {err}"),
    };
    assert_eq!(final_resolved.handle, first.handle);
    assert_eq!(final_resolved.tier, PipelineTier::Tier1Monolithic);
}

#[test]
fn winners_codec_round_trips_skips_malformed_records_and_rejects_stale_envelopes() {
    let temp = TempCacheDir::new("winners-v3");
    let caps = timestamp_caps(true, true);
    let target = LoweringTarget::from_gpu_capabilities(&caps);
    let target_fp = lowering_target_fingerprint(&target);
    let mut profile = LoweringProfile::from_target(target).for_tier(PipelineTier::Tier2Optimized);
    profile.subgroup.compute_width = StageSubgroupWidth::PreferWidth(64);
    let profile = profile.sanitized();

    let mut winners = BTreeMap::new();
    let key = ContentDigest::from_bytes([0x44; 32]);
    let t1_key = ContentDigest::from_bytes([0x55; 32]);
    winners.extend([
        (
            key,
            WinnerRecord {
                kind: PipelineCacheKind::Compute,
                outcome: WinnerOutcome::Tier2 {
                    strategy: Tier2Strategy::Monolithic,
                    profile,
                    build_us: 420,
                    gpu_exec_ns: Some(12_345),
                },
            },
        ),
        (
            t1_key,
            WinnerRecord {
                kind: PipelineCacheKind::Graphics,
                outcome: WinnerOutcome::KeepTier1 {
                    gpu_exec_ns: Some(50_000),
                },
            },
        ),
    ]);
    let encoded = match encode_winners(&caps.pipeline_cache_id, target_fp, &winners) {
        Ok(b) => b,
        Err(err) => panic!("encode_winners failed: {err}"),
    };
    let decoded = match decode_winners(&caps.pipeline_cache_id, &target, &encoded) {
        Ok(w) => w,
        Err(err) => panic!("decode_winners failed: {err}"),
    };
    assert_eq!(decoded, winners);

    let mut alt_winners = winners.clone();
    if let Some(rec) = alt_winners.get_mut(&key) {
        rec.outcome = WinnerOutcome::Tier2 {
            strategy: Tier2Strategy::Monolithic,
            profile,
            build_us: 420,
            gpu_exec_ns: Some(9_999),
        };
    }
    assert_ne!(digest_winners(&winners), digest_winners(&alt_winners));

    let mut mixed_payload = BinWriter::new();
    mixed_payload.write_digest(stage_compiler_fingerprint());
    mixed_payload.write_digest(target_fp);
    assert!(mixed_payload.write_bytes(&[99u8, 1, 2, 3]).is_ok());
    let mut valid_rec = BinWriter::new();
    valid_rec.write_u8(1);
    valid_rec.write_digest(t1_key);
    valid_rec.write_u8(0);
    valid_rec.write_u8(0);
    valid_rec.write_u8(1);
    valid_rec.write_u64(50_000);
    assert!(mixed_payload.write_bytes(&valid_rec.into_vec()).is_ok());
    let mixed_raw =
        match wrap_winners_envelope(&caps.pipeline_cache_id, 2, &mixed_payload.into_vec()) {
            Ok(b) => b,
            Err(err) => panic!("wrap_winners_envelope failed: {err}"),
        };
    let mixed_decoded = match decode_winners(&caps.pipeline_cache_id, &target, &mixed_raw) {
        Ok(w) => w,
        Err(err) => panic!("mixed decode_winners failed: {err}"),
    };
    assert_eq!(mixed_decoded.len(), 1);
    assert_eq!(mixed_decoded.get(&t1_key), winners.get(&t1_key));

    let mut other_target = target;
    other_target.subgroup_size = 16;
    assert_eq!(
        decode_winners(&caps.pipeline_cache_id, &other_target, &encoded),
        Err(CacheDecodeFailure::IdentityMismatch)
    );

    let stale = match encode_winners_for_compiler(
        &caps.pipeline_cache_id,
        ContentDigest::from_bytes([0xEE; 32]),
        target_fp,
        &winners,
    ) {
        Ok(b) => b,
        Err(err) => panic!("encode stale winners failed: {err}"),
    };
    assert_eq!(
        decode_winners(&caps.pipeline_cache_id, &target, &stale),
        Err(CacheDecodeFailure::CompilerMismatch)
    );

    let paths = cache_paths_for(&temp.path, &caps.pipeline_cache_id);
    assert!(fs::write(&paths.winners, &stale).is_ok());
    let (dev, _) = MockDevice::with_capabilities(caps);
    let startup = load_startup_cache(&temp.path, dev.as_ref());
    assert!(startup.warm_winners.is_empty());
    assert!(!paths.winners.exists());
}

#[test]
fn non_gpl_monolithic_graphics_promotes_to_tier2_under_frequency_fallback() {
    let (device, counters) = MockDevice::new(false);
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };
    let gfx = SampleGraphicsInput::new(98);
    let stages = gfx.stages();
    let first = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("first resolve failed: {err}"),
    };
    assert_eq!(first.tier, PipelineTier::Tier1Monolithic);
    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
            .is_ok()
    );
    assert!(
        resolver
            .on_frame_boundary(FramePaceSample {
                frame_duration_ns: NonZeroU64::new(4_000_000),
                target_frame_ns: NonZeroU64::new(16_666_667),
                latest_gpu_ticket: None,
            })
            .is_ok()
    );
    assert!(resolver.flush_and_persist_cache().is_ok());
    let promoted = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("post-flush resolve failed: {err}"),
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert_ne!(promoted.handle, first.handle);
    assert_eq!(counters.snapshot().monolithic_created, 2);
}

#[test]
fn prewarmed_pipeline_with_stored_tier2_winner_stays_unpublished_until_first_use() {
    let caps = timestamp_caps(false, true);
    let target = LoweringTarget::from_gpu_capabilities(&caps);
    let profile = LoweringProfile::from_target(target)
        .for_tier(PipelineTier::Tier2Optimized)
        .sanitized();
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(99);
    let pipe_key = crate::keys::compute_pipeline_key(&cs_desc, cs_digest);

    let mut startup = StartupCacheData::default();
    startup.warm_winners.extend([(
        pipe_key,
        WinnerRecord {
            kind: PipelineCacheKind::Compute,
            outcome: WinnerOutcome::Tier2 {
                strategy: Tier2Strategy::Monolithic,
                profile,
                build_us: 250,
                gpu_exec_ns: Some(10_000),
            },
        },
    )]);
    let mut cache = ResolverCache::new(&caps, false, true, startup);
    let template = Box::new(Tier2BuildTemplate {
        kind: Tier2TemplateKind::Compute,
        layout: PipelineLayoutHandle::new(NonZeroU64::MIN),
        desc: cs_desc,
        stage_sources: vec![Tier2StageSource {
            stage: ShaderStage::Compute,
            digest: cs_digest,
            bytes: Arc::from(cs_bytes),
        }],
        tier1_compiled_stages: Vec::new(),
    });
    let outcome = cache.insert_pipeline_ready(
        PipelineCacheKind::Compute,
        pipe_key,
        ReadyPipelineInsert {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: false,
            compile_nanos: 1_000_000,
            tier2_template: Some(template),
            metadata: PipelineMetadata {
                descriptor_slot_count: 0,
                sampler_slot_count: 0,
                table_slot_limits: Vec::new(),
                sampler_table_slot_limits: Vec::new(),
                inline_samplers: Vec::new(),
                fixed_sampled_image_bindings: Vec::new(),
                fixed_storage_image_bindings: Vec::new(),
                layout_flags: PipelineLayoutFlags::empty(),
                compute_workgroup_size: Some([32, 1, 1]),
            },
            observed: None,
            origin: PipelineInsertOrigin::Prewarm,
            already_observed: true,
        },
    );
    assert!(matches!(
        outcome,
        CacheInsertOutcome::Inserted {
            tier2_job: None,
            ..
        }
    ));
    assert!(
        cache
            .published_pipelines
            .get(&(PipelineCacheKind::Compute, pipe_key))
            .is_none(),
        "prewarmed pipeline with stored Tier-2 winner must remain unpublished until first use"
    );

    let Some(first_use) = cache.lookup_pipeline(PipelineCacheKind::Compute, pipe_key) else {
        panic!("expected cached prewarmed pipeline on first lookup");
    };
    assert!(
        first_use.tier2_job.is_some(),
        "first use of prewarmed pipeline with stored Tier-2 winner must trigger promotion"
    );
    assert!(
        cache
            .published_pipelines
            .get(&(PipelineCacheKind::Compute, pipe_key))
            .is_some()
    );
}
