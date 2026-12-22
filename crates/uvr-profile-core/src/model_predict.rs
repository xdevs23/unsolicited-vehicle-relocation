// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::contracts::{ProfileHint, ProfileStream};
use crate::model::AdaptiveProfileModel;
use crate::model_math::{
    ContextKey, EMITTED_ENTRY_BYTES, IssuedHint, MAX_LEAD_NS, MIN_PREDICTION_PROB_FP, PROB_SHIFT,
    Token, effective_weight_fp,
};

impl AdaptiveProfileModel {
    fn collect_hints_for_context(
        &self,
        ctx: ContextKey,
        target_stream_id: u16,
        max_hints: usize,
    ) -> Vec<(Token, ProfileHint)> {
        let Some(entry) = self.transitions.get(&ctx) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (&tok, succ) in &entry.successors {
            if tok.stream_id != target_stream_id {
                continue;
            }
            if self.prev_token == Some(tok) || self.emitted.contains_key(&tok) {
                continue;
            }
            let Some(locator) = self.locators.get(&tok) else {
                continue;
            };
            let p_fp = effective_weight_fp(entry.visits, succ);
            if p_fp < MIN_PREDICTION_PROB_FP {
                continue;
            }
            let stall = succ.stall_ns_ema.max(1);
            let score =
                u64::try_from((u128::from(p_fp).saturating_mul(u128::from(stall))) >> PROB_SHIFT)
                    .unwrap_or(u64::MAX)
                    .max(1);
            out.push((
                tok,
                ProfileHint {
                    key: tok.key,
                    locator: locator.clone(),
                    score,
                    lead_ns: succ.lead_ns_ema,
                },
            ));
        }
        let cmp = |left: &(Token, ProfileHint), right: &(Token, ProfileHint)| {
            right
                .1
                .score
                .cmp(&left.1.score)
                .then_with(|| left.0.key.cmp(&right.0.key))
        };
        if out.len() > max_hints {
            let (top, _, _) = out.select_nth_unstable_by(max_hints, cmp);
            top.sort_by(cmp);
            out.truncate(max_hints);
        } else {
            out.sort_by(cmp);
        }
        out
    }

    pub fn predict_for_stream(
        &mut self,
        stream: ProfileStream,
        now_ns: u64,
        max_hints: usize,
    ) -> Vec<ProfileHint> {
        let before_emitted = self.emitted.len();
        self.emitted
            .retain(|_, issued| now_ns <= issued.deadline_ns);
        let removed_emitted = before_emitted.saturating_sub(self.emitted.len());
        self.estimated_bytes = self
            .estimated_bytes
            .saturating_sub(removed_emitted.saturating_mul(EMITTED_ENTRY_BYTES));

        if max_hints == 0 {
            return Vec::new();
        }
        let Some(stream_id) = self.lookup_stream_id(stream) else {
            return Vec::new();
        };

        let mut candidates = Vec::new();
        if let Some(order2_hash) = self.current_order2 {
            candidates = self.collect_hints_for_context(
                ContextKey::Order2(order2_hash),
                stream_id,
                max_hints,
            );
        }
        if candidates.is_empty()
            && let Some(prev) = self.prev_token
        {
            candidates =
                self.collect_hints_for_context(ContextKey::Order1(prev), stream_id, max_hints);
        }
        if candidates.is_empty()
            && let Some(phase_key) = self.current_phase
        {
            candidates =
                self.collect_hints_for_context(ContextKey::Phase(phase_key), stream_id, max_hints);
        }

        let mut hints = Vec::with_capacity(candidates.len());
        for (token, hint) in candidates {
            let lead_window = hint
                .lead_ns
                .saturating_mul(2)
                .max(self.adaptive_window_ns)
                .clamp(1, MAX_LEAD_NS);
            let deadline_ns = now_ns.saturating_add(lead_window);
            if self
                .emitted
                .insert(
                    token,
                    IssuedHint {
                        deadline_ns,
                        hit: false,
                    },
                )
                .is_none()
            {
                self.estimated_bytes = self.estimated_bytes.saturating_add(EMITTED_ENTRY_BYTES);
            }
            self.hints_issued = self.hints_issued.saturating_add(1);
            hints.push(hint);
        }
        hints
    }
}
