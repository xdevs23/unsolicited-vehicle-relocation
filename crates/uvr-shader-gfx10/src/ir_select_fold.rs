// SPDX-License-Identifier: MIT

use std::collections::{BinaryHeap, HashMap};

use uvr_shader_core::{
    BinaryOp, BlockId, IrInst, IrModule, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::cfg_graph::compute_rpo_from_entry;
use crate::ir_dce::{eliminate_dead_instructions, val_idx};
use crate::ir_select_cse::{CseOp, SimplifyOutcome, cse_key, simplify_inst};
use crate::ir_select_guard::{Guard, compute_demand_guards, rewrite_guarded_uses};
use crate::ssa_rewrite::map_uses_in_op;

pub(crate) struct ValueGraph {
    pub(crate) def_loc: Vec<Option<(usize, usize)>>,
    def_order: Vec<Option<u32>>,
    scalar_bool: Vec<bool>,
    const_val: Vec<Option<(ScalarType, u64)>>,
    select_def: Vec<Option<(ValueId, ValueId, ValueId)>>,
    bool_and: Vec<Option<(ValueId, ValueId)>>,
    bool_not: Vec<Option<ValueId>>,
    replacements: Vec<Option<ValueId>>,
}

impl ValueGraph {
    fn new(max_val: usize) -> Self {
        Self {
            def_loc: vec![None; max_val],
            def_order: vec![None; max_val],
            scalar_bool: vec![false; max_val],
            const_val: vec![None; max_val],
            select_def: vec![None; max_val],
            bool_and: vec![None; max_val],
            bool_not: vec![None; max_val],
            replacements: vec![None; max_val],
        }
    }

    fn clear(&mut self) {
        self.def_loc.fill(None);
        self.def_order.fill(None);
        self.scalar_bool.fill(false);
        self.const_val.fill(None);
        self.select_def.fill(None);
        self.bool_and.fill(None);
        self.bool_not.fill(None);
        self.replacements.fill(None);
    }

    pub(crate) fn is_scalar_bool(&self, id: ValueId) -> bool {
        val_idx(id)
            .and_then(|i| self.scalar_bool.get(i).copied())
            .unwrap_or(false)
    }

    fn resolve(&self, mut id: ValueId) -> ValueId {
        while let Some(next) = val_idx(id).and_then(|i| self.replacements.get(i).copied().flatten())
        {
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    fn record_replacement(&mut self, from: ValueId, to: ValueId) {
        let to = self.resolve(to);
        if from == to {
            return;
        }
        if let Some(slot) = val_idx(from).and_then(|i| self.replacements.get_mut(i)) {
            *slot = Some(to);
        }
    }

    fn order_of(&self, id: ValueId) -> Option<u32> {
        val_idx(id).and_then(|i| self.def_order.get(i).copied().flatten())
    }

    fn is_strictly_earlier(&self, operand: ValueId, def_ord: u32) -> bool {
        self.order_of(operand).is_some_and(|ord| ord < def_ord)
    }

    pub(crate) fn const_bool(&self, id: ValueId) -> Option<bool> {
        val_idx(id)
            .and_then(|i| self.const_val.get(i).copied().flatten())
            .and_then(|(s, bits)| (s == ScalarType::Bool).then_some(bits != 0))
    }

    pub(crate) fn const_bits(&self, id: ValueId, expected_scalar: ScalarType) -> Option<u64> {
        val_idx(id)
            .and_then(|i| self.const_val.get(i).copied().flatten())
            .and_then(|(s, bits)| (s == expected_scalar).then_some(bits))
    }

    pub(crate) fn select_of(&self, id: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        val_idx(id).and_then(|i| self.select_def.get(i).copied().flatten())
    }

    fn bool_and_of(&self, id: ValueId) -> Option<(ValueId, ValueId)> {
        val_idx(id).and_then(|i| self.bool_and.get(i).copied().flatten())
    }

    pub(crate) fn bool_not_of(&self, id: ValueId) -> Option<ValueId> {
        val_idx(id).and_then(|i| self.bool_not.get(i).copied().flatten())
    }

    fn is_not_of(&self, a: ValueId, b: ValueId) -> bool {
        self.bool_not_of(a) == Some(b) || self.bool_not_of(b) == Some(a)
    }

    pub(crate) fn implies_true(&self, from: ValueId, target: ValueId) -> bool {
        if from == target {
            return true;
        }
        let Some(target_ord) = self.order_of(target) else {
            return false;
        };
        if self.order_of(from).is_none_or(|ord| ord <= target_ord) {
            return false;
        }
        let Some((l, r)) = self.bool_and_of(from) else {
            return false;
        };
        if l == target || r == target {
            return true;
        }
        let mut stack = Vec::new();
        for child in [l, r] {
            if self.order_of(child).is_some_and(|ord| ord > target_ord) {
                stack.push(child);
            }
        }
        if stack.is_empty() {
            return false;
        }
        let mut seen = Vec::new();
        while let Some(cur) = stack.pop() {
            if seen.contains(&cur) {
                continue;
            }
            seen.push(cur);
            if let Some((cl, cr)) = self.bool_and_of(cur) {
                if cl == target || cr == target {
                    return true;
                }
                for child in [cl, cr] {
                    if self.order_of(child).is_some_and(|ord| ord > target_ord) {
                        stack.push(child);
                    }
                }
            }
        }
        false
    }

    fn has_direct_contradiction(&self, negated_holder: ValueId, positive_holder: ValueId) -> bool {
        if let Some(inner) = self.bool_not_of(negated_holder)
            && self.implies_true(positive_holder, inner)
        {
            return true;
        }
        if let Some((l, r)) = self.bool_and_of(negated_holder) {
            for child in [l, r] {
                if let Some(inner) = self.bool_not_of(child)
                    && self.implies_true(positive_holder, inner)
                {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn implies_false(&self, from: ValueId, target: ValueId) -> bool {
        if self.is_not_of(from, target) {
            return true;
        }
        self.has_direct_contradiction(from, target) || self.has_direct_contradiction(target, from)
    }

    pub(crate) fn join_pred(&self, a: ValueId, b: ValueId) -> Option<ValueId> {
        if a == b || self.implies_true(b, a) {
            return Some(a);
        }
        if self.implies_true(a, b) {
            return Some(b);
        }
        if self.bool_and_of(a).is_none() || self.bool_and_of(b).is_none() {
            return None;
        }
        let oa = self.order_of(a)?;
        let ob = self.order_of(b)?;
        let mut heap_a: BinaryHeap<(u32, ValueId)> = BinaryHeap::from([(oa, a)]);
        let mut heap_b: BinaryHeap<(u32, ValueId)> = BinaryHeap::from([(ob, b)]);
        let mut seen_a: Vec<ValueId> = vec![a];
        let mut seen_b: Vec<ValueId> = vec![b];

        while let (Some(&(ord_a, va)), Some(&(ord_b, vb))) = (heap_a.peek(), heap_b.peek()) {
            if va == vb {
                return Some(va);
            }
            if ord_a >= ord_b {
                if let Some((_, cur)) = heap_a.pop() {
                    if seen_b.contains(&cur) {
                        return Some(cur);
                    }
                    if let Some((l, r)) = self.bool_and_of(cur) {
                        for child in [l, r] {
                            if !seen_a.contains(&child) {
                                seen_a.push(child);
                                if let Some(ord) = self.order_of(child) {
                                    heap_a.push((ord, child));
                                }
                            }
                        }
                    }
                }
            } else if let Some((_, cur)) = heap_b.pop() {
                if seen_a.contains(&cur) {
                    return Some(cur);
                }
                if let Some((l, r)) = self.bool_and_of(cur) {
                    for child in [l, r] {
                        if !seen_b.contains(&child) {
                            seen_b.push(child);
                            if let Some(ord) = self.order_of(child) {
                                heap_b.push((ord, child));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    pub(crate) fn unwrap_under_pred(&self, mut val: ValueId, pred: ValueId) -> ValueId {
        while let Some((cond, if_true, if_false)) = self.select_of(val) {
            if self.implies_true(pred, cond) {
                val = if_true;
            } else if self.implies_false(pred, cond) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn unwrap_under_neg_pred(&self, mut val: ValueId, pred: ValueId) -> ValueId {
        while let Some((cond, _, if_false)) = self.select_of(val) {
            if self.implies_true(cond, pred) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn unwrap_under_guard(&self, mut val: ValueId, guard: &Guard) -> ValueId {
        let Guard::Pred(preds) = guard else {
            return val;
        };
        while let Some((cond, if_true, if_false)) = self.select_of(val) {
            if preds.iter().any(|&p| self.implies_true(p, cond)) {
                val = if_true;
            } else if preds.iter().any(|&p| self.implies_false(p, cond)) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn ordered_bool_pair(&self, a: ValueId, b: ValueId) -> Option<(ValueId, ValueId)> {
        let oa = self.order_of(a)?;
        let ob = self.order_of(b)?;
        match oa.cmp(&ob) {
            std::cmp::Ordering::Less => Some((a, b)),
            std::cmp::Ordering::Greater => Some((b, a)),
            std::cmp::Ordering::Equal => None,
        }
    }

    fn record_def(&mut self, b_idx: usize, i_idx: usize, ord: u32, inst: &IrInst) {
        let Some(res) = inst.result else {
            return;
        };
        let Some(idx) = val_idx(res) else {
            return;
        };
        if idx >= self.def_loc.len() {
            return;
        }
        self.def_loc[idx] = Some((b_idx, i_idx));
        self.def_order[idx] = Some(ord);
        self.scalar_bool[idx] = inst.result_type == IrType::Scalar(ScalarType::Bool);
        match inst.op {
            IrOp::Const { bits } => {
                if let IrType::Scalar(s) = inst.result_type {
                    self.const_val[idx] = Some((s, bits));
                }
            }
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } if self.is_scalar_bool(cond)
                && self.is_strictly_earlier(if_true, ord)
                && self.is_strictly_earlier(if_false, ord) =>
            {
                self.select_def[idx] = Some((cond, if_true, if_false));
            }
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } if inst.result_type == IrType::Scalar(ScalarType::Bool)
                && self.is_strictly_earlier(lhs, ord)
                && self.is_strictly_earlier(rhs, ord) =>
            {
                self.bool_and[idx] = Some((lhs, rhs));
            }
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            } if inst.result_type == IrType::Scalar(ScalarType::Bool)
                && self.is_strictly_earlier(value, ord) =>
            {
                self.bool_not[idx] = Some(value);
            }
            _ => {}
        }
    }
}

fn compute_rpo(module: &IrModule) -> Vec<usize> {
    let max_blk = module
        .blocks
        .iter()
        .filter_map(|b| usize::try_from(b.id.0).ok().map(|i| i.saturating_add(1)))
        .max()
        .unwrap_or(0);
    let mut id_to_idx: Vec<Option<usize>> = vec![None; max_blk];
    for (idx, block) in module.blocks.iter().enumerate() {
        if let Ok(b_idx) = usize::try_from(block.id.0) {
            id_to_idx[b_idx] = Some(idx);
        }
    }
    let lookup = |id: BlockId| {
        usize::try_from(id.0)
            .ok()
            .and_then(|i| id_to_idx.get(i).copied().flatten())
    };
    let Some(entry_idx) = lookup(module.entry_block) else {
        return Vec::new();
    };
    let succs: Vec<Vec<usize>> = module
        .blocks
        .iter()
        .map(|block| {
            let mut out = Vec::new();
            for inst in &block.instructions {
                match inst.op {
                    IrOp::Branch { target } => {
                        if let Some(t) = lookup(target) {
                            out.push(t);
                        }
                    }
                    IrOp::BranchConditional {
                        true_target,
                        false_target,
                        ..
                    } => {
                        for target in [true_target, false_target] {
                            if let Some(t) = lookup(target) {
                                out.push(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        })
        .collect();
    compute_rpo_from_entry(entry_idx, &succs)
}

fn run_forward_pass(module: &mut IrModule, rpo: &[usize], graph: &mut ValueGraph) -> bool {
    let entry_id = module.entry_block;
    let mut entry_cse: HashMap<(IrType, CseOp), ValueId> = HashMap::new();
    let mut block_cse: HashMap<(IrType, CseOp), ValueId> = HashMap::new();
    let mut changed = false;
    let mut next_order = 0u32;

    for &b_idx in rpo {
        let is_entry = module.blocks[b_idx].id == entry_id;
        block_cse.clear();
        for (i_idx, inst) in module.blocks[b_idx].instructions.iter_mut().enumerate() {
            map_uses_in_op(&mut inst.op, &mut |u| {
                let resolved = graph.resolve(*u);
                if resolved != *u {
                    *u = resolved;
                    changed = true;
                }
            });
            match simplify_inst(graph, inst) {
                SimplifyOutcome::Folded(replacement) => {
                    if let Some(res) = inst.result {
                        graph.record_replacement(res, replacement);
                    }
                    continue;
                }
                SimplifyOutcome::Rewritten => changed = true,
                SimplifyOutcome::Unchanged => {}
            }
            if let Some(res) = inst.result
                && let Some(key) = cse_key(inst.result_type, &inst.op)
            {
                if let Some(&existing) = entry_cse.get(&key).or_else(|| block_cse.get(&key)) {
                    graph.record_replacement(res, existing);
                    continue;
                }
                if is_entry {
                    entry_cse.extend([(key, res)]);
                } else {
                    block_cse.extend([(key, res)]);
                }
            }
            let ord = next_order;
            next_order = next_order.saturating_add(1);
            graph.record_def(b_idx, i_idx, ord, inst);
        }
    }

    if graph.replacements.iter().any(Option::is_some) {
        for inst in module.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
            map_uses_in_op(&mut inst.op, &mut |u| {
                let resolved = graph.resolve(*u);
                if resolved != *u {
                    *u = resolved;
                    changed = true;
                }
            });
        }
    }
    changed
}

pub fn fold_select_chains(module: &mut IrModule) {
    if module.blocks.is_empty() {
        return;
    }
    let max_val = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| i.result.and_then(val_idx).map(|idx| idx.saturating_add(1)))
        .max()
        .unwrap_or(0);
    if max_val == 0 {
        return;
    }
    let rpo = compute_rpo(module);
    if rpo.is_empty() {
        return;
    }
    let mut graph = ValueGraph::new(max_val);
    loop {
        graph.clear();
        let fwd_changed = run_forward_pass(module, &rpo, &mut graph);
        let guards = compute_demand_guards(module, &graph);
        let bwd_changed = rewrite_guarded_uses(module, &graph, &guards);
        if !fwd_changed && !bwd_changed {
            break;
        }
        eliminate_dead_instructions(module);
    }
}
