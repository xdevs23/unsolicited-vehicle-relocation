// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::mem::size_of;

use crate::model::{
    AdaptiveProfileModel, CONTEXT_ENTRY_OVERHEAD, ContextKey, EMITTED_ENTRY_BYTES,
    LOCATOR_ENTRY_OVERHEAD, RECENT_CONTEXT_BYTES, STREAM_ENTRY_OVERHEAD, SUCCESSOR_ENTRY_BYTES,
    SUCCESSOR_REF_ENTRY_BYTES, Token, effective_weight_fp,
};

impl AdaptiveProfileModel {
    #[must_use]
    pub(crate) fn compute_exact_estimated_bytes(&self) -> usize {
        let streams_bytes: usize = self
            .streams
            .iter()
            .map(|(name, _)| STREAM_ENTRY_OVERHEAD + name.len().saturating_mul(2))
            .sum();
        let locators_bytes: usize = self
            .locators
            .values()
            .map(|buf| LOCATOR_ENTRY_OVERHEAD + buf.len())
            .sum();
        let transitions_bytes: usize = self
            .transitions
            .values()
            .map(|entry| {
                CONTEXT_ENTRY_OVERHEAD
                    + entry.successors.len().saturating_mul(SUCCESSOR_ENTRY_BYTES)
            })
            .sum();
        let refs_bytes = self
            .successor_refs
            .len()
            .saturating_mul(SUCCESSOR_REF_ENTRY_BYTES);
        let recent_bytes = self
            .recent_contexts
            .len()
            .saturating_mul(RECENT_CONTEXT_BYTES);
        let emitted_bytes = self.emitted.len().saturating_mul(EMITTED_ENTRY_BYTES);
        size_of::<Self>()
            .saturating_add(streams_bytes)
            .saturating_add(locators_bytes)
            .saturating_add(transitions_bytes)
            .saturating_add(refs_bytes)
            .saturating_add(recent_bytes)
            .saturating_add(emitted_bytes)
    }

    fn is_pinned_token(&self, token: Token) -> bool {
        self.prev_token == Some(token) || self.prev_prev_token == Some(token)
    }

    fn remove_locator_if_present(&mut self, token: Token) {
        if let Some(removed) = self.locators.remove(&token) {
            self.estimated_bytes = self
                .estimated_bytes
                .saturating_sub(LOCATOR_ENTRY_OVERHEAD.saturating_add(removed.len()));
        }
    }

    fn decrement_successor_ref_and_prune_locator(&mut self, token: Token) {
        let dropped_to_zero = if let Some(count) = self.successor_refs.get_mut(&token) {
            let next = count.saturating_sub(1);
            if next == 0 {
                true
            } else {
                *count = next;
                false
            }
        } else {
            true
        };
        if dropped_to_zero {
            if self.successor_refs.remove(&token).is_some() {
                self.estimated_bytes = self
                    .estimated_bytes
                    .saturating_sub(SUCCESSOR_REF_ENTRY_BYTES);
            }
            if !self.is_pinned_token(token) {
                self.remove_locator_if_present(token);
            }
        }
    }

    fn prune_orphan_locators_to_budget(&mut self, max_bytes: usize) {
        if self.estimated_bytes <= max_bytes {
            return;
        }
        let orphans: Vec<Token> = self
            .locators
            .keys()
            .copied()
            .filter(|tok| !self.successor_refs.contains_key(tok) && !self.is_pinned_token(*tok))
            .collect();
        for tok in orphans {
            if self.estimated_bytes <= max_bytes {
                break;
            }
            self.remove_locator_if_present(tok);
        }
    }

    fn prune_empty_contexts_to_budget(&mut self, max_bytes: usize) {
        if self.estimated_bytes <= max_bytes {
            return;
        }
        let empty_ctxs: Vec<ContextKey> = self
            .transitions
            .iter()
            .filter(|(_, entry)| entry.successors.is_empty())
            .map(|(&ctx, _)| ctx)
            .collect();
        for ctx in empty_ctxs {
            if self.estimated_bytes <= max_bytes {
                break;
            }
            if self.transitions.remove(&ctx).is_some() {
                self.estimated_bytes = self.estimated_bytes.saturating_sub(CONTEXT_ENTRY_OVERHEAD);
            }
        }
    }

    pub fn evict_to_byte_budget(&mut self, max_bytes: usize) -> usize {
        if self.estimated_bytes <= max_bytes {
            return 0;
        }
        self.prune_orphan_locators_to_budget(max_bytes);
        self.prune_empty_contexts_to_budget(max_bytes);
        if self.estimated_bytes <= max_bytes {
            return 0;
        }

        let step_now = self.step_counter;
        let mut ranked: Vec<(u128, ContextKey, Token)> = Vec::new();
        for (&ctx, entry) in &self.transitions {
            let age = step_now.saturating_sub(entry.last_seen_step);
            let denom = 1u128.saturating_add(u128::from(age));
            for (&token, succ) in &entry.successors {
                let w_fp = effective_weight_fp(entry.visits, succ);
                let ev =
                    u128::from(w_fp).saturating_mul(u128::from(succ.stall_ns_ema.max(1))) / denom;
                ranked.push((ev, ctx, token));
            }
        }
        ranked.sort_by(|left, right| {
            let ord = left.0.cmp(&right.0);
            if ord == Ordering::Equal {
                left.1.cmp(&right.1).then_with(|| left.2.cmp(&right.2))
            } else {
                ord
            }
        });

        let mut evicted = 0usize;
        for (_, ctx, token) in ranked {
            if self.estimated_bytes <= max_bytes {
                break;
            }
            let (removed_succ, remove_ctx) = match self.transitions.get_mut(&ctx) {
                Some(entry) => {
                    let removed = entry.successors.remove(&token).is_some();
                    (removed, entry.successors.is_empty())
                }
                None => (false, false),
            };
            if removed_succ {
                evicted = evicted.saturating_add(1);
                self.estimated_bytes = self.estimated_bytes.saturating_sub(SUCCESSOR_ENTRY_BYTES);
                self.decrement_successor_ref_and_prune_locator(token);
            }
            if remove_ctx && self.transitions.remove(&ctx).is_some() {
                self.estimated_bytes = self.estimated_bytes.saturating_sub(CONTEXT_ENTRY_OVERHEAD);
            }
        }

        if self.estimated_bytes > max_bytes && !self.emitted.is_empty() {
            let count = self.emitted.len();
            self.emitted.clear();
            self.estimated_bytes = self
                .estimated_bytes
                .saturating_sub(count.saturating_mul(EMITTED_ENTRY_BYTES));
        }
        evicted
    }
}
