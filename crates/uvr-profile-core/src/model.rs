// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem::size_of;

use crate::contracts::{Observation, ProfileStream};
pub(crate) use crate::model_math::{
    CONTEXT_ENTRY_OVERHEAD, ContextEntry, ContextKey, EMITTED_ENTRY_BYTES, IssuedHint,
    LOCATOR_ENTRY_OVERHEAD, MAX_LEAD_NS, MAX_STALL_NS, PRECISION_FLOOR_FP, PROB_SCALE, PROB_SHIFT,
    RECENT_CONTEXT_BYTES, RecentContext, STREAM_ENTRY_OVERHEAD, SUCCESSOR_ENTRY_BYTES,
    SUCCESSOR_REF_ENTRY_BYTES, SuccessorStats, Token, effective_weight_fp, ema_u64,
    order2_context_hash, update_successor_in_entry,
};

#[derive(Debug, Clone)]
pub struct AdaptiveProfileModel {
    title_key: [u8; 32],
    pub(crate) prior_precision_fp: Option<u32>,
    pub(crate) streams: Vec<(String, u16)>,
    stream_ids: HashMap<Box<str>, (u16, u16)>,
    pub(crate) locators: HashMap<Token, Box<[u8]>>,
    pub(crate) transitions: HashMap<ContextKey, ContextEntry>,
    pub(crate) successor_refs: HashMap<Token, u32>,
    pub(crate) prev_prev_token: Option<Token>,
    pub(crate) prev_token: Option<Token>,
    pub(crate) current_order2: Option<u64>,
    last_event_at_ns: Option<u64>,
    pub(crate) current_phase: Option<u64>,
    phase_entered_at_ns: u64,
    pub(crate) recent_contexts: VecDeque<RecentContext>,
    lead_ema_ns: u64,
    lead_samples: u32,
    pub(crate) adaptive_window_ns: u64,
    pub(crate) step_counter: u64,
    pub(crate) emitted: HashMap<Token, IssuedHint>,
    pub(crate) hints_issued: u64,
    pub(crate) hints_hit: u64,
    pub(crate) estimated_bytes: usize,
    scratch_updated_contexts: HashSet<ContextKey>,
}

impl AdaptiveProfileModel {
    #[must_use]
    pub fn new(title_key: [u8; 32]) -> Self {
        Self {
            title_key,
            prior_precision_fp: None,
            streams: Vec::new(),
            stream_ids: HashMap::new(),
            locators: HashMap::new(),
            transitions: HashMap::new(),
            successor_refs: HashMap::new(),
            prev_prev_token: None,
            prev_token: None,
            current_order2: None,
            last_event_at_ns: None,
            current_phase: None,
            phase_entered_at_ns: 0,
            recent_contexts: VecDeque::new(),
            lead_ema_ns: 0,
            lead_samples: 0,
            adaptive_window_ns: 0,
            step_counter: 0,
            emitted: HashMap::new(),
            hints_issued: 0,
            hints_hit: 0,
            estimated_bytes: size_of::<Self>(),
            scratch_updated_contexts: HashSet::new(),
        }
    }

    #[must_use]
    pub(crate) fn from_persisted(
        title_key: [u8; 32],
        prior_precision_fp: Option<u32>,
        streams: Vec<(String, u16)>,
        locators: HashMap<Token, Box<[u8]>>,
        mut transitions: HashMap<ContextKey, ContextEntry>,
    ) -> Self {
        let clamped_precision = prior_precision_fp.map(|p| p.clamp(PRECISION_FLOOR_FP, PROB_SCALE));
        let mut max_step = 0u64;
        let mut successor_refs: HashMap<Token, u32> = HashMap::new();
        for entry in transitions.values_mut() {
            max_step = max_step.max(entry.last_seen_step);
            for (&tok, succ) in &mut entry.successors {
                let eff = effective_weight_fp(entry.visits, succ);
                succ.w_fp = match clamped_precision {
                    Some(prec) => u32::try_from((u64::from(eff) * u64::from(prec)) >> PROB_SHIFT)
                        .unwrap_or(PROB_SCALE),
                    None => eff,
                };
                succ.last_ctx_visit = entry.visits;
                let count = successor_refs.entry(tok).or_insert(0);
                *count = count.saturating_add(1);
            }
        }
        let mut model = Self::new(title_key);
        model.prior_precision_fp = clamped_precision;
        for (idx, (name, ver)) in streams.iter().enumerate() {
            if let Ok(id) = u16::try_from(idx) {
                model
                    .stream_ids
                    .extend([(name.clone().into_boxed_str(), (id, *ver))]);
            }
        }
        model.streams = streams;
        model.locators = locators;
        model.transitions = transitions;
        model.successor_refs = successor_refs;
        model.step_counter = max_step;
        model.estimated_bytes = model.compute_exact_estimated_bytes();
        model
    }

    #[must_use]
    pub const fn title_key(&self) -> [u8; 32] {
        self.title_key
    }

    #[must_use]
    pub const fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    #[must_use]
    pub fn transition_count(&self) -> usize {
        self.transitions
            .values()
            .map(|entry| entry.successors.len())
            .sum()
    }

    #[must_use]
    pub(crate) fn measured_precision_fp(&self) -> Option<u32> {
        if self.hints_issued == 0 {
            return None;
        }
        let scaled = u128::from(self.hints_hit).saturating_mul(u128::from(PROB_SCALE))
            / u128::from(self.hints_issued);
        let raw = u32::try_from(scaled).unwrap_or(PROB_SCALE);
        Some(raw.clamp(PRECISION_FLOOR_FP, PROB_SCALE))
    }

    #[must_use]
    pub(crate) fn streams(&self) -> &[(String, u16)] {
        &self.streams
    }

    #[must_use]
    pub(crate) fn locators(&self) -> &HashMap<Token, Box<[u8]>> {
        &self.locators
    }

    #[must_use]
    pub(crate) fn transitions(&self) -> &HashMap<ContextKey, ContextEntry> {
        &self.transitions
    }

    #[must_use]
    pub(crate) fn lookup_stream_id(&self, stream: ProfileStream) -> Option<u16> {
        self.stream_ids
            .get(stream.name)
            .filter(|&&(_, ver)| ver == stream.locator_version)
            .map(|&(id, _)| id)
    }

    fn intern_stream(&mut self, stream: ProfileStream) -> Option<u16> {
        if let Some(&(id, ver)) = self.stream_ids.get(stream.name) {
            return (ver == stream.locator_version).then_some(id);
        }
        let id = u16::try_from(self.streams.len()).ok()?;
        let owned = stream.name.to_owned();
        let name_bytes = owned.len();
        self.streams.push((owned.clone(), stream.locator_version));
        self.stream_ids
            .extend([(owned.into_boxed_str(), (id, stream.locator_version))]);
        self.estimated_bytes = self
            .estimated_bytes
            .saturating_add(STREAM_ENTRY_OVERHEAD)
            .saturating_add(name_bytes.saturating_mul(2));
        Some(id)
    }

    fn insert_locator(&mut self, token: Token, locator: Box<[u8]>) {
        let new_len = locator.len();
        if let Some(existing) = self.locators.get_mut(&token) {
            let old_len = existing.len();
            *existing = locator;
            self.estimated_bytes = self
                .estimated_bytes
                .saturating_sub(old_len)
                .saturating_add(new_len);
            return;
        }
        self.locators.extend([(token, locator)]);
        self.estimated_bytes = self
            .estimated_bytes
            .saturating_add(LOCATOR_ENTRY_OVERHEAD)
            .saturating_add(new_len);
    }

    pub(crate) fn inc_successor_ref(&mut self, token: Token) {
        if let Some(count) = self.successor_refs.get_mut(&token) {
            *count = count.saturating_add(1);
            return;
        }
        self.successor_refs.extend([(token, 1)]);
        self.estimated_bytes = self
            .estimated_bytes
            .saturating_add(SUCCESSOR_REF_ENTRY_BYTES);
    }

    fn bump_context_visit(&mut self, ctx: ContextKey) {
        let step = self.step_counter;
        if let Some(entry) = self.transitions.get_mut(&ctx) {
            entry.visits = entry.visits.saturating_add(1);
            entry.last_seen_step = step;
            return;
        }
        self.transitions.extend([(
            ctx,
            ContextEntry {
                visits: 1,
                last_seen_step: step,
                successors: HashMap::new(),
            },
        )]);
        self.estimated_bytes = self.estimated_bytes.saturating_add(CONTEXT_ENTRY_OVERHEAD);
    }

    fn record_successor(&mut self, ctx: ContextKey, target: Token, lead_ns: u64, stall_ns: u64) {
        let step = self.step_counter;
        let inserted = match self.transitions.get_mut(&ctx) {
            Some(entry) => {
                entry.last_seen_step = step;
                update_successor_in_entry(entry, target, lead_ns, stall_ns)
            }
            None => false,
        };
        if inserted {
            self.estimated_bytes = self.estimated_bytes.saturating_add(SUCCESSOR_ENTRY_BYTES);
            self.inc_successor_ref(target);
        }
    }

    fn push_recent_context(&mut self, recent: RecentContext) {
        self.recent_contexts.push_back(recent);
        self.estimated_bytes = self.estimated_bytes.saturating_add(RECENT_CONTEXT_BYTES);
    }

    fn pop_expired_recent_contexts(&mut self, min_ctx_ns: u64) {
        while self.recent_contexts.len() > 2
            && self
                .recent_contexts
                .front()
                .is_some_and(|front| front.at_ns < min_ctx_ns)
        {
            if self.recent_contexts.pop_front().is_some() {
                self.estimated_bytes = self.estimated_bytes.saturating_sub(RECENT_CONTEXT_BYTES);
            }
        }
    }

    fn update_adaptive_window(&mut self, at_ns: u64) {
        if let Some(prev_at) = self.last_event_at_ns {
            let dt = at_ns.saturating_sub(prev_at).min(MAX_LEAD_NS);
            if dt > 0 {
                self.lead_samples = self.lead_samples.saturating_add(1);
                self.lead_ema_ns = if self.lead_samples == 1 {
                    dt
                } else {
                    ema_u64(self.lead_ema_ns, dt, self.lead_samples.min(32))
                };
                self.adaptive_window_ns = self
                    .lead_ema_ns
                    .saturating_mul(4)
                    .max(dt.saturating_mul(2))
                    .clamp(1, MAX_LEAD_NS);
            }
        }
        self.last_event_at_ns = Some(at_ns);
    }

    fn record_hit_if_predicted(&mut self, token: Token, at_ns: u64) {
        if let Some(issued) = self.emitted.get_mut(&token)
            && !issued.hit
            && at_ns <= issued.deadline_ns
        {
            issued.hit = true;
            self.hints_hit = self.hints_hit.saturating_add(1);
        }
    }

    pub fn set_phase(&mut self, phase_key: u64, at_ns: u64) {
        self.step_counter = self.step_counter.saturating_add(1);
        self.current_phase = Some(phase_key);
        self.phase_entered_at_ns = at_ns;
        self.bump_context_visit(ContextKey::Phase(phase_key));
    }

    pub fn observe(&mut self, obs: Observation) {
        self.step_counter = self.step_counter.saturating_add(1);
        let Some(stream_id) = self.intern_stream(obs.stream) else {
            return;
        };
        let token = Token {
            stream_id,
            key: obs.key,
        };
        if let Some(locator) = obs.locator {
            self.insert_locator(token, locator);
        }

        self.record_hit_if_predicted(token, obs.at_ns);
        self.update_adaptive_window(obs.at_ns);

        let window = self.adaptive_window_ns;
        let min_ctx_ns = obs.at_ns.saturating_sub(window);
        let recent_len = self.recent_contexts.len();
        let immediate_start = recent_len.saturating_sub(2);
        self.scratch_updated_contexts.clear();

        for idx in 0..recent_len {
            let recent = self.recent_contexts[idx];
            let within_window = recent.at_ns >= min_ctx_ns || idx >= immediate_start;
            if !within_window {
                continue;
            }
            if matches!(recent.ctx, ContextKey::Order1(prev_tok) if prev_tok == token) {
                continue;
            }
            if !self.scratch_updated_contexts.insert(recent.ctx) {
                continue;
            }
            let lead_ns = obs.at_ns.saturating_sub(recent.at_ns);
            self.record_successor(recent.ctx, token, lead_ns, obs.stall_cost_ns);
        }

        if let Some(phase_key) = self.current_phase {
            let phase_ctx = ContextKey::Phase(phase_key);
            if !self.transitions.contains_key(&phase_ctx) {
                self.bump_context_visit(phase_ctx);
            }
            let phase_lead = obs.at_ns.saturating_sub(self.phase_entered_at_ns);
            self.record_successor(phase_ctx, token, phase_lead, obs.stall_cost_ns);
        }

        let order1 = ContextKey::Order1(token);
        self.bump_context_visit(order1);
        self.push_recent_context(RecentContext {
            ctx: order1,
            at_ns: obs.at_ns,
        });

        if let Some(prev) = self.prev_token {
            let order2_hash = order2_context_hash(prev, token);
            let order2 = ContextKey::Order2(order2_hash);
            self.bump_context_visit(order2);
            self.push_recent_context(RecentContext {
                ctx: order2,
                at_ns: obs.at_ns,
            });
            self.current_order2 = Some(order2_hash);
        } else {
            self.current_order2 = None;
        }

        self.prev_prev_token = self.prev_token;
        self.prev_token = Some(token);
        self.pop_expired_recent_contexts(min_ctx_ns);
    }
}
