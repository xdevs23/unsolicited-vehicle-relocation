// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::mem::size_of;

pub(crate) const PROB_SHIFT: u32 = 30;
pub(crate) const PROB_SCALE: u32 = 1u32 << PROB_SHIFT;
pub(crate) const PRECISION_FLOOR_FP: u32 = PROB_SCALE / 10;
pub(crate) const MIN_PREDICTION_PROB_FP: u32 = PROB_SCALE / 20;
pub(crate) const MAX_LEAD_NS: u64 = 3_600_000_000_000;
pub(crate) const MAX_STALL_NS: u64 = 60_000_000_000;

pub(crate) const STREAM_ENTRY_OVERHEAD: usize =
    size_of::<(String, u16)>() + size_of::<(Box<str>, (u16, u16))>();
pub(crate) const LOCATOR_ENTRY_OVERHEAD: usize = size_of::<(Token, Box<[u8]>)>();
pub(crate) const CONTEXT_ENTRY_OVERHEAD: usize = size_of::<(ContextKey, ContextEntry)>();
pub(crate) const SUCCESSOR_ENTRY_BYTES: usize = size_of::<(Token, SuccessorStats)>();
pub(crate) const SUCCESSOR_REF_ENTRY_BYTES: usize = size_of::<(Token, u32)>();
pub(crate) const RECENT_CONTEXT_BYTES: usize = size_of::<RecentContext>();
pub(crate) const EMITTED_ENTRY_BYTES: usize = size_of::<(Token, IssuedHint)>();

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Token {
    pub(crate) stream_id: u16,
    pub(crate) key: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ContextKey {
    Order1(Token),
    Order2(u64),
    Phase(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SuccessorStats {
    pub(crate) w_fp: u32,
    pub(crate) lead_ns_ema: u64,
    pub(crate) stall_ns_ema: u64,
    pub(crate) last_ctx_visit: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContextEntry {
    pub(crate) visits: u32,
    pub(crate) last_seen_step: u64,
    pub(crate) successors: HashMap<Token, SuccessorStats>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RecentContext {
    pub(crate) ctx: ContextKey,
    pub(crate) at_ns: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IssuedHint {
    pub(crate) deadline_ns: u64,
    pub(crate) hit: bool,
}

#[must_use]
pub(crate) fn order2_context_hash(prev: Token, curr: Token) -> u64 {
    let mut input = [0u8; 33];
    input[0..13].copy_from_slice(b"uvr-pgo-o2-v1");
    input[13..15].copy_from_slice(&prev.stream_id.to_le_bytes());
    input[15..23].copy_from_slice(&prev.key.to_le_bytes());
    input[23..25].copy_from_slice(&curr.stream_id.to_le_bytes());
    input[25..33].copy_from_slice(&curr.key.to_le_bytes());
    let digest = blake3::hash(&input);
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[must_use]
pub(crate) fn decay_fp(one_minus_alpha_fp: u32, mut exp: u32) -> u32 {
    let mut acc = u64::from(PROB_SCALE);
    let mut base = u64::from(one_minus_alpha_fp);
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) >> PROB_SHIFT;
        }
        exp >>= 1;
        if exp > 0 {
            base = (base * base) >> PROB_SHIFT;
        }
    }
    u32::try_from(acc).unwrap_or(PROB_SCALE)
}

#[must_use]
pub(crate) fn effective_weight_fp(entry_visits: u32, succ: &SuccessorStats) -> u32 {
    let gap = entry_visits.saturating_sub(succ.last_ctx_visit);
    if gap == 0 {
        return succ.w_fp;
    }
    let alpha_fp =
        u32::try_from(u64::from(PROB_SCALE) / (u64::from(entry_visits) + 1)).unwrap_or(PROB_SCALE);
    let factor = decay_fp(PROB_SCALE.saturating_sub(alpha_fp), gap);
    u32::try_from((u64::from(succ.w_fp) * u64::from(factor)) >> PROB_SHIFT).unwrap_or(PROB_SCALE)
}

#[must_use]
pub(crate) fn ema_u64(prev: u64, sample: u64, count: u32) -> u64 {
    let n = u128::from(count);
    let num = n
        .saturating_mul(u128::from(prev))
        .saturating_add(u128::from(sample));
    u64::try_from(num / (n + 1)).unwrap_or(u64::MAX)
}

pub(crate) fn update_successor_in_entry(
    entry: &mut ContextEntry,
    target: Token,
    lead_ns: u64,
    stall_cost_ns: u64,
) -> bool {
    let visits = entry.visits.max(1);
    let alpha_fp =
        u32::try_from(u64::from(PROB_SCALE) / (u64::from(visits) + 1)).unwrap_or(PROB_SCALE);
    let clamped_lead = lead_ns.min(MAX_LEAD_NS);
    let clamped_stall = stall_cost_ns.min(MAX_STALL_NS);

    if let Some(existing) = entry.successors.get_mut(&target) {
        if existing.last_ctx_visit == visits {
            return false;
        }
        let gap = visits.saturating_sub(existing.last_ctx_visit);
        let factor = decay_fp(PROB_SCALE.saturating_sub(alpha_fp), gap);
        let decayed = u32::try_from((u64::from(existing.w_fp) * u64::from(factor)) >> PROB_SHIFT)
            .unwrap_or(PROB_SCALE);
        existing.w_fp = decayed.saturating_add(alpha_fp).min(PROB_SCALE);
        existing.lead_ns_ema = ema_u64(existing.lead_ns_ema, clamped_lead, visits);
        existing.stall_ns_ema = ema_u64(existing.stall_ns_ema, clamped_stall, visits);
        existing.last_ctx_visit = visits;
        return false;
    }
    entry.successors.extend([(
        target,
        SuccessorStats {
            w_fp: alpha_fp,
            lead_ns_ema: clamped_lead,
            stall_ns_ema: clamped_stall,
            last_ctx_visit: visits,
        },
    )]);
    true
}
