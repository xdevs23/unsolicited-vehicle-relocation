// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::codec::{ProfileCodecError, decode_profile, encode_profile};
use crate::contracts::{Observation, ProfileStream};
use crate::model::{
    AdaptiveProfileModel, ContextKey, MAX_LEAD_NS, MAX_STALL_NS, PROB_SCALE, Token,
    effective_weight_fp,
};

const FILE_STREAM: ProfileStream = ProfileStream {
    name: "file-region",
    locator_version: 1,
};
const SHADER_STREAM: ProfileStream = ProfileStream {
    name: "shader-pipeline",
    locator_version: 1,
};

fn obs(stream: ProfileStream, key: u64, at_ns: u64, stall_cost_ns: u64) -> Observation {
    Observation {
        stream,
        key,
        locator: Some(key.to_le_bytes().to_vec().into_boxed_slice()),
        at_ns,
        stall_cost_ns,
        work_bytes: 4096,
    }
}

fn assert_exact_byte_accounting(model: &AdaptiveProfileModel) {
    assert_eq!(
        model.estimated_bytes(),
        model.compute_exact_estimated_bytes()
    );
}

#[test]
fn order2_backs_off_to_order1_and_phase() {
    let title = [0xAA; 32];
    let mut model = AdaptiveProfileModel::new(title);

    model.set_phase(7, 10);
    model.observe(obs(FILE_STREAM, 100, 100, 50_000));
    model.observe(obs(FILE_STREAM, 200, 200, 80_000));
    model.observe(obs(FILE_STREAM, 300, 300, 90_000));

    model.observe(obs(FILE_STREAM, 100, 1_000, 50_000));
    model.observe(obs(FILE_STREAM, 200, 1_100, 80_000));
    let o2_hints = model.predict_for_stream(FILE_STREAM, 1_100, 8);
    assert_eq!(o2_hints.first().map(|h| h.key), Some(300));

    model.observe(obs(FILE_STREAM, 999, 5_000, 10_000));
    model.observe(obs(FILE_STREAM, 200, 5_100, 10_000));
    let o1_hints = model.predict_for_stream(FILE_STREAM, 5_100, 8);
    assert_eq!(o1_hints.first().map(|h| h.key), Some(300));

    model.observe(obs(FILE_STREAM, 888, 10_000, 10_000));
    let phase_hints = model.predict_for_stream(FILE_STREAM, 10_000, 8);
    assert!(
        phase_hints
            .iter()
            .any(|h| h.key == 300 || h.key == 200 || h.key == 100)
    );
    assert_exact_byte_accounting(&model);
}

#[test]
fn lazy_decay_reduces_stale_successor_weight_and_scores_by_stall_cost() {
    let mut model = AdaptiveProfileModel::new([0x11; 32]);
    let mut t = 1_000u64;
    for _ in 0..4 {
        model.observe(obs(FILE_STREAM, 1, t, 1_000));
        t += 100;
        model.observe(obs(FILE_STREAM, 2, t, 10_000));
        t += 10_000;
    }

    let Some(stream_id) = model.lookup_stream_id(FILE_STREAM) else {
        panic!("expected interned file stream");
    };
    let ctx = ContextKey::Order1(Token { stream_id, key: 1 });
    let w_before = model
        .transitions()
        .get(&ctx)
        .and_then(|entry| {
            entry
                .successors
                .get(&Token { stream_id, key: 2 })
                .map(|s| effective_weight_fp(entry.visits, s))
        })
        .unwrap_or(0);
    assert!(w_before > PROB_SCALE / 2);

    for _ in 0..10 {
        model.observe(obs(FILE_STREAM, 1, t, 1_000));
        t += 100;
        model.observe(obs(FILE_STREAM, 3, t, 500_000));
        t += 10_000;
    }

    let w_after = model
        .transitions()
        .get(&ctx)
        .and_then(|entry| {
            entry
                .successors
                .get(&Token { stream_id, key: 2 })
                .map(|s| effective_weight_fp(entry.visits, s))
        })
        .unwrap_or(PROB_SCALE);
    assert!(w_after < w_before);

    model.observe(obs(FILE_STREAM, 1, t, 1_000));
    let hints = model.predict_for_stream(FILE_STREAM, t, 8);
    assert_eq!(hints.first().map(|h| h.key), Some(3));
    assert_exact_byte_accounting(&model);
}

#[test]
fn within_window_duplicate_successor_is_not_double_counted() {
    let mut model = AdaptiveProfileModel::new([0x19; 32]);
    model.observe(obs(FILE_STREAM, 1, 100, 10_000));
    model.observe(obs(FILE_STREAM, 2, 110, 10_000));
    model.observe(obs(FILE_STREAM, 2, 120, 10_000));
    model.observe(obs(FILE_STREAM, 2, 130, 10_000));

    let Some(stream_id) = model.lookup_stream_id(FILE_STREAM) else {
        panic!("expected interned stream");
    };
    let ctx = ContextKey::Order1(Token { stream_id, key: 1 });
    let w_fp = model
        .transitions()
        .get(&ctx)
        .and_then(|entry| entry.successors.get(&Token { stream_id, key: 2 }))
        .map_or(0, |s| s.w_fp);
    assert_eq!(w_fp, PROB_SCALE / 2);
}

#[test]
fn precision_scales_once_on_reload_and_does_not_compound_without_hints() {
    let title = [0x22; 32];
    let mut model = AdaptiveProfileModel::new(title);
    model.observe(obs(FILE_STREAM, 10, 100, 50_000));
    model.observe(obs(FILE_STREAM, 20, 200, 50_000));
    model.observe(obs(FILE_STREAM, 10, 300, 50_000));
    let hints = model.predict_for_stream(FILE_STREAM, 300, 8);
    assert_eq!(hints.len(), 1);
    assert_eq!(hints[0].key, 20);
    assert_eq!(model.hints_issued, 1);
    assert_eq!(model.hints_hit, 0);

    model.observe(obs(FILE_STREAM, 20, 350, 50_000));
    assert_eq!(model.hints_hit, 1);
    assert_eq!(model.measured_precision_fp(), Some(PROB_SCALE));

    model.observe(obs(FILE_STREAM, 10, 10_000, 50_000));
    let miss_hints = model.predict_for_stream(FILE_STREAM, 10_000, 8);
    assert_eq!(miss_hints.len(), 1);
    assert_eq!(model.hints_issued, 2);
    assert_eq!(model.measured_precision_fp(), Some(PROB_SCALE / 2));

    let encoded = match encode_profile(&model) {
        Ok(bytes) => bytes,
        Err(err) => panic!("encode_profile failed: {err}"),
    };
    let reloaded = match decode_profile(title, &encoded) {
        Ok(loaded) => loaded,
        Err(err) => panic!("decode_profile failed: {err}"),
    };
    assert_eq!(reloaded.prior_precision_fp, Some(PROB_SCALE / 2));
    assert_eq!(reloaded.measured_precision_fp(), None);
    assert_exact_byte_accounting(&reloaded);

    let Some(sid) = reloaded.lookup_stream_id(FILE_STREAM) else {
        panic!("expected file stream on reload");
    };
    let ctx = ContextKey::Order1(Token {
        stream_id: sid,
        key: 10,
    });
    let orig_w = model
        .transitions()
        .get(&ctx)
        .and_then(|e| {
            e.successors
                .get(&Token {
                    stream_id: sid,
                    key: 20,
                })
                .map(|s| effective_weight_fp(e.visits, s))
        })
        .unwrap_or(0);
    let reloaded_w = reloaded
        .transitions()
        .get(&ctx)
        .and_then(|e| {
            e.successors
                .get(&Token {
                    stream_id: sid,
                    key: 20,
                })
                .map(|s| s.w_fp)
        })
        .unwrap_or(0);
    assert_eq!(reloaded_w, orig_w / 2);

    let encoded_quiet = match encode_profile(&reloaded) {
        Ok(bytes) => bytes,
        Err(err) => panic!("encode_profile quiet failed: {err}"),
    };
    let reloaded_again = match decode_profile(title, &encoded_quiet) {
        Ok(loaded) => loaded,
        Err(err) => panic!("decode_profile quiet failed: {err}"),
    };
    assert_eq!(reloaded_again.prior_precision_fp, None);
    let second_w = reloaded_again
        .transitions()
        .get(&ctx)
        .and_then(|e| {
            e.successors
                .get(&Token {
                    stream_id: sid,
                    key: 20,
                })
                .map(|s| s.w_fp)
        })
        .unwrap_or(0);
    assert_eq!(second_w, reloaded_w);
}

#[test]
fn pressure_eviction_stops_close_to_budget_and_preserves_high_value_entries() {
    let mut model = AdaptiveProfileModel::new([0x33; 32]);
    let mut t = 1_000u64;
    for key in 1u64..=60 {
        model.observe(Observation {
            stream: FILE_STREAM,
            key,
            locator: Some(vec![0xABu8; 512].into_boxed_slice()),
            at_ns: t,
            stall_cost_ns: 10,
            work_bytes: 512,
        });
        t += 100;
    }
    for _ in 0..8 {
        model.observe(obs(SHADER_STREAM, 500, t, 1_000_000));
        t += 100;
        model.observe(obs(SHADER_STREAM, 501, t, 5_000_000));
        t += 100;
    }
    assert_exact_byte_accounting(&model);

    let before_bytes = model.estimated_bytes();
    let target_bytes = (before_bytes * 7) / 10;
    let evicted = model.evict_to_byte_budget(target_bytes);
    assert!(evicted > 0);
    assert!(model.estimated_bytes() <= target_bytes);
    assert!(model.estimated_bytes() >= target_bytes.saturating_sub(4_096));
    assert_exact_byte_accounting(&model);

    let Some(shader_sid) = model.lookup_stream_id(SHADER_STREAM) else {
        panic!("expected shader stream to remain");
    };
    let hot_ctx = ContextKey::Order1(Token {
        stream_id: shader_sid,
        key: 500,
    });
    let hot_retained = model.transitions().get(&hot_ctx).is_some_and(|e| {
        e.successors.contains_key(&Token {
            stream_id: shader_sid,
            key: 501,
        })
    });
    assert!(hot_retained);
}

#[test]
fn phase_fallback_returns_bounded_top_k_hints_only() {
    let mut model = AdaptiveProfileModel::new([0x77; 32]);
    model.set_phase(99, 100);
    let mut t = 200u64;
    for key in 1u64..=120 {
        model.observe(obs(FILE_STREAM, key, t, key * 10_000));
        t += 100;
    }
    model.observe(obs(FILE_STREAM, 9_999, t + 100_000, 1_000));
    let hints = model.predict_for_stream(FILE_STREAM, t + 100_000, 6);
    assert_eq!(hints.len(), 6);
    assert_eq!(hints[0].key, 120);
    assert_eq!(hints[5].key, 115);
    assert_exact_byte_accounting(&model);
}

fn resign_payload(payload: &[u8]) -> Vec<u8> {
    let mut out = payload.to_vec();
    let checksum = blake3::hash(payload);
    out.extend_from_slice(checksum.as_bytes());
    out
}

#[test]
fn codec_round_trip_and_header_validation() {
    let title = [0x44; 32];
    let mut model = AdaptiveProfileModel::new(title);
    model.set_phase(3, 10);
    model.observe(obs(FILE_STREAM, 1, 100, 12_000));
    model.observe(obs(SHADER_STREAM, 2, 250, 95_000));
    model.observe(obs(FILE_STREAM, 3, 400, 44_000));

    let encoded = match encode_profile(&model) {
        Ok(bytes) => bytes,
        Err(err) => panic!("encode_profile failed: {err}"),
    };
    let decoded = match decode_profile(title, &encoded) {
        Ok(loaded) => loaded,
        Err(err) => panic!("decode_profile failed: {err}"),
    };
    assert_eq!(decoded.title_key(), title);
    assert_eq!(decoded.transition_count(), model.transition_count());
    assert_exact_byte_accounting(&decoded);

    assert_eq!(
        decode_profile(title, &encoded[..10]).err(),
        Some(ProfileCodecError::Truncated)
    );
    let mut corrupted = encoded.clone();
    corrupted[20] ^= 0xFF;
    assert_eq!(
        decode_profile(title, &corrupted).err(),
        Some(ProfileCodecError::ChecksumMismatch)
    );
    assert_eq!(
        decode_profile([0x55; 32], &encoded).err(),
        Some(ProfileCodecError::TitleKeyMismatch)
    );

    let payload_len = encoded.len() - blake3::OUT_LEN;
    let mut bad_magic = encoded[..payload_len].to_vec();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_profile(title, &resign_payload(&bad_magic)).err(),
        Some(ProfileCodecError::InvalidMagic)
    );

    let mut bad_ver = encoded[..payload_len].to_vec();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        decode_profile(title, &resign_payload(&bad_ver)).err(),
        Some(ProfileCodecError::UnsupportedVersion(99))
    );
}

#[test]
fn codec_rejects_duplicates_and_non_physical_values() {
    let title = [0x44; 32];
    let mut dup_stream = Vec::new();
    dup_stream.extend_from_slice(b"UVRP");
    dup_stream.extend_from_slice(&2u32.to_le_bytes());
    dup_stream.extend_from_slice(&0x0102_0304u32.to_le_bytes());
    dup_stream.extend_from_slice(&title);
    dup_stream.push(0);
    dup_stream.extend_from_slice(&PROB_SCALE.to_le_bytes());
    dup_stream.extend_from_slice(&2u32.to_le_bytes());
    for id in 0u16..2 {
        dup_stream.extend_from_slice(&id.to_le_bytes());
        dup_stream.extend_from_slice(&1u16.to_le_bytes());
        dup_stream.extend_from_slice(&4u32.to_le_bytes());
        dup_stream.extend_from_slice(b"same");
    }
    dup_stream.extend_from_slice(&0u32.to_le_bytes());
    dup_stream.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        decode_profile(title, &resign_payload(&dup_stream)).err(),
        Some(ProfileCodecError::MalformedPayload("duplicate stream name"))
    );

    let build_single_ctx = |lead: u64, stall: u64, duplicate_succ: bool| -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"UVRP");
        p.extend_from_slice(&2u32.to_le_bytes());
        p.extend_from_slice(&0x0102_0304u32.to_le_bytes());
        p.extend_from_slice(&title);
        p.push(0);
        p.extend_from_slice(&PROB_SCALE.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&1u16.to_le_bytes());
        p.extend_from_slice(&4u32.to_le_bytes());
        p.extend_from_slice(b"test");
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.push(2);
        p.extend_from_slice(&7u64.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&1u64.to_le_bytes());
        let succ_count = if duplicate_succ { 2u32 } else { 1u32 };
        p.extend_from_slice(&succ_count.to_le_bytes());
        for _ in 0..succ_count {
            p.extend_from_slice(&0u16.to_le_bytes());
            p.extend_from_slice(&42u64.to_le_bytes());
            p.extend_from_slice(&(PROB_SCALE / 2).to_le_bytes());
            p.extend_from_slice(&lead.to_le_bytes());
            p.extend_from_slice(&stall.to_le_bytes());
            p.extend_from_slice(&1u32.to_le_bytes());
        }
        resign_payload(&p)
    };

    assert_eq!(
        decode_profile(title, &build_single_ctx(1_000, 1_000, true)).err(),
        Some(ProfileCodecError::MalformedPayload(
            "duplicate successor token"
        ))
    );
    assert_eq!(
        decode_profile(title, &build_single_ctx(MAX_LEAD_NS + 1, 1_000, false)).err(),
        Some(ProfileCodecError::MalformedPayload(
            "successor lead_ns_ema out of range"
        ))
    );
    assert_eq!(
        decode_profile(title, &build_single_ctx(1_000, MAX_STALL_NS + 1, false)).err(),
        Some(ProfileCodecError::MalformedPayload(
            "successor stall_ns_ema out of range"
        ))
    );
}
