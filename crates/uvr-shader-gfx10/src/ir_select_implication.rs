// SPDX-License-Identifier: MIT

use std::collections::BinaryHeap;

use uvr_shader_core::ValueId;

use crate::ir_select_fold::ValueGraph;

struct ConjunctWalk<'a> {
    graph: &'a ValueGraph,
    lowest_order: u32,
    pending: BinaryHeap<(u32, ValueId)>,
    last_visited: Option<(u32, ValueId)>,
}

impl<'a> ConjunctWalk<'a> {
    fn new(graph: &'a ValueGraph, root: ValueId, lowest_order: u32) -> Self {
        let mut walk = Self {
            graph,
            lowest_order,
            pending: BinaryHeap::new(),
            last_visited: None,
        };
        walk.push(root);
        walk
    }

    fn push(&mut self, value: ValueId) {
        if let Some(order) = self.graph.order_of(value)
            && order >= self.lowest_order
        {
            self.pending.push((order, value));
        }
    }
}

impl Iterator for ConjunctWalk<'_> {
    type Item = (u32, ValueId);

    fn next(&mut self) -> Option<Self::Item> {
        let mut current = self.pending.pop()?;
        while self.last_visited == Some(current) {
            current = self.pending.pop()?;
        }
        self.last_visited = Some(current);
        if let Some((lhs, rhs)) = self.graph.bool_and_of(current.1) {
            self.push(lhs);
            self.push(rhs);
        }
        Some(current)
    }
}

impl ValueGraph {
    pub(crate) fn implies_true(&self, from: ValueId, target: ValueId) -> bool {
        if from == target {
            return true;
        }
        let Some((lhs, rhs)) = self.bool_and_of(from) else {
            return false;
        };
        let Some(target_order) = self.order_of(target) else {
            return false;
        };
        if self
            .order_of(from)
            .is_none_or(|order| order <= target_order)
        {
            return false;
        }
        if lhs == target || rhs == target {
            return true;
        }
        let may_contain_target = |operand: ValueId| {
            self.bool_and_of(operand).is_some()
                && self
                    .order_of(operand)
                    .is_some_and(|order| order > target_order)
        };
        (may_contain_target(lhs) || may_contain_target(rhs))
            && ConjunctWalk::new(self, from, target_order).any(|(_, conjunct)| conjunct == target)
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
        let mut a_conjuncts = ConjunctWalk::new(self, a, 0);
        let mut b_conjuncts = ConjunctWalk::new(self, b, 0);
        let mut from_a = a_conjuncts.next()?;
        let mut from_b = b_conjuncts.next()?;
        while from_a != from_b {
            if from_a.0 >= from_b.0 {
                from_a = a_conjuncts.next()?;
            } else {
                from_b = b_conjuncts.next()?;
            }
        }
        Some(from_a.1)
    }
}
