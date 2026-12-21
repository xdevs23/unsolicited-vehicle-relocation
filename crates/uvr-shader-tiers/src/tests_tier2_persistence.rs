// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    ContentDigest, FramePaceSample, PipelineResolver, PipelineResolverConfig, PipelineTier,
    PipelineTimestampSample, ShaderStage, StageBytecodeRef,
};
use uvr_shader_core::{LoweringProfile, LoweringTarget, StageSubgroupWidth};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache::PipelineCacheKind;
use crate::disk_cache::{
    CacheDecodeFailure, Tier2Strategy, WinnerRecord, cache_paths_for, decode_winners,
    digest_winners, load_startup_cache,
};
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, sample_compute_input, tier2_test_config,
};
use crate::tests_mock::MockDevice;
use crate::tests_tier2_cost_model::{build_recording_tools, drain_to_swap, ticket, timestamp_caps};
use crate::winners_codec::{encode_winners, encode_winners_for_compiler};
use crate::worker::HeadroomRegime;

fn record_compute_timing_and_advance(
    resolver: &Tier1PipelineResolver,
    counters: &crate::tests_mock::MockCountersHandle,
    handle: uvr_gfx_core::PipelineHandle,
    gpu_duration_ns: u64,
    frame_ticket: u64,
    wait_for_swap: Option<u64>,
) {
    counters.update(move |g| {
        g.pending_timestamps.push(PipelineTimestampSample {
            handle,
            gpu_duration_ns,
            invocation_count: 1,
        });
    });
    assert!(
        resolver
            .apply_frame_boundary(
                Some(ticket(frame_ticket)),
                HeadroomRegime::Open { concurrency: 1 },
            )
            .is_ok()
    );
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
                (80_000_000u64, Some(2u64)),
                (40_000_000, Some(4)),
                (15_000_000, Some(6)),
                (25_000_000, None),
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
                let frame_ticket = (step as u64) * 2 + 1;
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
fn winners_v2_codec_round_trips_and_rejects_stale_compiler_or_target() {
    let temp = TempCacheDir::new("winners-v2");
    let caps = timestamp_caps(true, true);
    let target = LoweringTarget::from_gpu_capabilities(&caps);
    let target_fp = lowering_target_fingerprint(&target);
    let mut profile = LoweringProfile::from_target(target).for_tier(PipelineTier::Tier2Optimized);
    profile.subgroup.compute_width = StageSubgroupWidth::PreferWidth(64);
    let profile = profile.sanitized();

    let mut winners = BTreeMap::new();
    let key = ContentDigest::from_bytes([0x44; 32]);
    winners.extend([(
        key,
        WinnerRecord {
            kind: PipelineCacheKind::Compute,
            strategy: Tier2Strategy::Monolithic,
            profile,
            build_us: 420,
            gpu_exec_ns: Some(12_345),
        },
    )]);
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
        rec.gpu_exec_ns = Some(9_999);
    }
    assert_ne!(digest_winners(&winners), digest_winners(&alt_winners));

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
