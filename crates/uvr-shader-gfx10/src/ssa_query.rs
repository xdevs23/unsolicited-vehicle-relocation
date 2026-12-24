// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use rustc_hash::FxHashSet;
use uvr_shader_core::{IrOp, ValueId};

use super::{SsaBuilder, block_idx};
use crate::ssa_fold::RegKey;

pub(crate) enum PhiOperands {
    Complete(Vec<ValueId>),
    Incomplete {
        incoming: Vec<ValueId>,
        has_entry_default: bool,
    },
}

impl SsaBuilder {
    #[must_use]
    pub fn resolve_value(&self, val: ValueId) -> ValueId {
        self.resolve_val(val)
    }

    #[must_use]
    pub(crate) fn phi_operands(&self, val: ValueId) -> Option<PhiOperands> {
        let resolved = self.resolve_val(val);
        if let Some((b_idx, incoming)) = self.phis.phi_slot_info(resolved) {
            if !incoming.is_empty() {
                return Some(PhiOperands::Complete(
                    incoming.iter().map(|&(_, v)| self.resolve_val(v)).collect(),
                ));
            }
            if !self.sealed[b_idx]
                && let Some(&(reg, _)) = self.incomplete_phis[b_idx]
                    .iter()
                    .find(|&&(_, phi)| self.resolve_val(phi) == resolved)
            {
                let (incoming, has_entry_default) =
                    self.collect_incomplete_phi_incoming(b_idx, reg, resolved);
                return Some(PhiOperands::Incomplete {
                    incoming,
                    has_entry_default,
                });
            }
            return Some(PhiOperands::Incomplete {
                incoming: Vec::new(),
                has_entry_default: false,
            });
        }
        if let Some(IrOp::Phi { incoming }) = self.inst_op(resolved) {
            return Some(PhiOperands::Complete(
                incoming.iter().map(|&(_, v)| self.resolve_val(v)).collect(),
            ));
        }
        None
    }

    fn collect_incomplete_phi_incoming(
        &self,
        header_idx: usize,
        reg: RegKey,
        phi: ValueId,
    ) -> (Vec<ValueId>, bool) {
        let mut visited_blocks = FxHashSet::default();
        visited_blocks.extend([header_idx]);
        let mut queue: VecDeque<usize> = self.preds[header_idx]
            .iter()
            .map(|&b| block_idx(b))
            .collect();
        let mut incoming = Vec::new();
        let mut has_entry_default = false;
        while let Some(pred_idx) = queue.pop_front() {
            if !visited_blocks.insert(pred_idx) {
                continue;
            }
            if let Some(val) = self.current_def.get(reg, pred_idx) {
                let resolved = self.resolve_val(val);
                if resolved != phi && !incoming.contains(&resolved) {
                    incoming.push(resolved);
                }
            } else if self.preds[pred_idx].is_empty() {
                has_entry_default = true;
            } else {
                for &pp in &self.preds[pred_idx] {
                    queue.push_back(block_idx(pp));
                }
            }
        }
        (incoming, has_entry_default)
    }
}
