// SPDX-License-Identifier: MIT

use std::collections::{BinaryHeap, HashMap, HashSet};

use uvr_shader_core::{
    BinaryOp, BlockId, IrInst, IrModule, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::ir_dce::eliminate_dead_instructions;
use crate::ir_select_cse::{CseOp, cse_key, simplify_inst};
use crate::ir_select_guard::{Guard, compute_demand_guards, rewrite_guarded_uses};
use crate::ssa_rewrite::map_uses_in_op;

pub(crate) fn val_idx(val: ValueId) -> Option<usize> {
    usize::try_from(val.0).ok()
}

pub(crate) struct ValueGraph {
    pub(crate) def_loc: Vec<Option<(usize, usize)>>,
    def_order: Vec<Option<u32>>,
    const_val: Vec<Option<(ScalarType, u64)>>,
    select_def: Vec<Option<(ValueId, ValueId, ValueId)>>,
    bool_and: Vec<Option<(ValueId, ValueId)>>,
    bool_not: Vec<Option<ValueId>>,
    replacements: Vec<Option<ValueId>>,
    has_replacements: bool,
}

impl ValueGraph {
    fn new(max_val: usize) -> Self {
        Self {
            def_loc: vec![None; max_val],
            def_order: vec![None; max_val],
            const_val: vec![None; max_val],
            select_def: vec![None; max_val],
            bool_and: vec![None; max_val],
            bool_not: vec![None; max_val],
            replacements: vec![None; max_val],
            has_replacements: false,
        }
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
            self.has_replacements = true;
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
        let mut seen = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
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
        let mut seen_a: HashSet<ValueId> = HashSet::from([a]);
        let mut seen_b: HashSet<ValueId> = HashSet::from([b]);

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
                            if seen_a.insert(child)
                                && let Some(ord) = self.order_of(child)
                            {
                                heap_a.push((ord, child));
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
                        if seen_b.insert(child)
                            && let Some(ord) = self.order_of(child)
                        {
                            heap_b.push((ord, child));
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
            } if self.is_strictly_earlier(if_true, ord)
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
    let count = module.blocks.len();
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(count);
    for (idx, block) in module.blocks.iter().enumerate() {
        id_to_idx.extend([(block.id, idx)]);
    }
    let entry_idx = id_to_idx.get(&module.entry_block).copied().unwrap_or(0);
    let mut visited = vec![false; count];
    let mut postorder = Vec::with_capacity(count);
    let mut stack: Vec<(usize, bool)> = vec![(entry_idx, false)];

    while let Some((b_idx, expanded)) = stack.pop() {
        if expanded {
            postorder.push(b_idx);
            continue;
        }
        if visited[b_idx] {
            continue;
        }
        visited[b_idx] = true;
        stack.push((b_idx, true));
        for inst in &module.blocks[b_idx].instructions {
            match inst.op {
                IrOp::Branch { target } => {
                    if let Some(&t) = id_to_idx.get(&target)
                        && !visited[t]
                    {
                        stack.push((t, false));
                    }
                }
                IrOp::BranchConditional {
                    true_target,
                    false_target,
                    ..
                } => {
                    for target in [false_target, true_target] {
                        if let Some(&t) = id_to_idx.get(&target)
                            && !visited[t]
                        {
                            stack.push((t, false));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    postorder.reverse();
    for (idx, &seen) in visited.iter().enumerate() {
        if !seen {
            postorder.push(idx);
        }
    }
    postorder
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
            let (inst_changed, folded) = simplify_inst(graph, inst);
            if let Some(replacement) = folded {
                if let Some(res) = inst.result {
                    graph.record_replacement(res, replacement);
                }
                continue;
            }
            if inst_changed {
                changed = true;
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

    if graph.has_replacements {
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
    loop {
        let mut graph = ValueGraph::new(max_val);
        let fwd_changed = run_forward_pass(module, &rpo, &mut graph);
        let guards = compute_demand_guards(module, &graph);
        let bwd_changed = rewrite_guarded_uses(module, &graph, &guards);
        if !fwd_changed && !bwd_changed {
            break;
        }
        eliminate_dead_instructions(module);
    }
}
