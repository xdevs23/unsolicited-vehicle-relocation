// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use uvr_shader_core::{ExprId, ImageDim, IrModule, ScalarType, ValueEquiv, ValueId};

use crate::policy_scan::{ResourceHeapStorageKey, const_uint_value};
use crate::policy_scan_image::{HeapLoadedImage, HeapQueriedImage, HeapStorageWrite};

const IMAGE_DIM_COUNT: usize = 8;

const fn dim_slot(dim: ImageDim) -> usize {
    match dim {
        ImageDim::D1 => 0,
        ImageDim::D2 => 1,
        ImageDim::D3 => 2,
        ImageDim::Cube => 3,
        ImageDim::D1Array => 4,
        ImageDim::D2Array => 5,
        ImageDim::D2Msaa => 6,
        ImageDim::D2MsaaArray => 7,
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct UavMatchSummary {
    any_match: bool,
    non_atomic_match: bool,
    by_dim: [Option<ResourceHeapStorageKey>; IMAGE_DIM_COUNT],
}

impl UavMatchSummary {
    fn add_key(&mut self, key: ResourceHeapStorageKey) {
        self.any_match = true;
        if !key.is_atomic {
            self.non_atomic_match = true;
        }
        let slot = dim_slot(key.dim);
        let replace = match self.by_dim[slot] {
            None => true,
            Some(existing) => {
                (key.is_atomic, key.sampled_scalar) < (existing.is_atomic, existing.sampled_scalar)
            }
        };
        if replace {
            self.by_dim[slot] = Some(key);
        }
    }

    fn add_from(&mut self, other: &Self) {
        if !other.any_match {
            return;
        }
        self.any_match = true;
        self.non_atomic_match |= other.non_atomic_match;
        for key in other.by_dim.into_iter().flatten() {
            self.add_key(key);
        }
    }

    fn merge_dim_key(&mut self, key: ResourceHeapStorageKey) -> bool {
        let slot = dim_slot(key.dim);
        match self.by_dim[slot] {
            None => {
                self.by_dim[slot] = Some(key);
                true
            }
            Some(existing)
                if (key.is_atomic, key.sampled_scalar)
                    < (existing.is_atomic, existing.sampled_scalar) =>
            {
                self.by_dim[slot] = Some(key);
                true
            }
            Some(_) => false,
        }
    }

    fn merge_key(&mut self, key: ResourceHeapStorageKey) -> bool {
        let mut changed = !self.any_match;
        self.any_match = true;
        if !key.is_atomic && !self.non_atomic_match {
            self.non_atomic_match = true;
            changed = true;
        }
        if self.merge_dim_key(key) {
            changed = true;
        }
        changed
    }

    fn merge_from(&mut self, other: &Self) -> bool {
        if !other.any_match {
            return false;
        }
        let mut changed = !self.any_match;
        self.any_match = true;
        if other.non_atomic_match && !self.non_atomic_match {
            self.non_atomic_match = true;
            changed = true;
        }
        for key in other.by_dim.into_iter().flatten() {
            if self.merge_dim_key(key) {
                changed = true;
            }
        }
        changed
    }

    fn resolve_key(
        &self,
        dim: ImageDim,
        sampled_scalar: Option<ScalarType>,
    ) -> Option<ResourceHeapStorageKey> {
        if !self.any_match {
            return None;
        }
        let matching_dim_key = self.by_dim[dim_slot(dim)];
        match sampled_scalar {
            Some(scalar) => {
                if !self.non_atomic_match
                    && let Some(atomic_key) = matching_dim_key.filter(|k| k.is_atomic)
                {
                    return Some(atomic_key);
                }
                Some(ResourceHeapStorageKey {
                    dim,
                    sampled_scalar: scalar,
                    is_atomic: false,
                })
            }
            None => Some(matching_dim_key.unwrap_or(ResourceHeapStorageKey {
                dim,
                sampled_scalar: ScalarType::F32,
                is_atomic: false,
            })),
        }
    }
}

pub(crate) struct HeapUavIndex {
    resolved: HashMap<ValueId, UavMatchSummary>,
}

fn propagate_downward(
    equiv: &ValueEquiv,
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    writes: &[HeapStorageWrite],
) -> (
    HashMap<ExprId, UavMatchSummary>,
    HashMap<u64, UavMatchSummary>,
) {
    let mut down: HashMap<ValueId, UavMatchSummary> = HashMap::new();
    let mut by_const: HashMap<u64, UavMatchSummary> = HashMap::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    let mut in_queue: HashSet<ValueId> = HashSet::new();

    for w in writes {
        if let Some(c) = w.const_val {
            by_const.entry(c).or_default().add_key(w.key);
        }
        if down.entry(w.index).or_default().merge_key(w.key) && in_queue.insert(w.index) {
            queue.push_back(w.index);
        }
    }

    while let Some(node) = queue.pop_front() {
        if !in_queue.remove(&node) {
            continue;
        }
        let Some(&summary) = down.get(&node) else {
            continue;
        };
        for &input in equiv.join_inputs(node) {
            if down.entry(input).or_default().merge_from(&summary) && in_queue.insert(input) {
                queue.push_back(input);
            }
        }
    }

    let mut by_expr: HashMap<ExprId, UavMatchSummary> = HashMap::new();
    for (&node, &summary) in &down {
        by_expr
            .entry(equiv.expr_of(node))
            .or_default()
            .add_from(&summary);
        if let Some(c) = equiv
            .const_uint(node)
            .or_else(|| const_uint_value(const_ints, node))
        {
            by_const.entry(c).or_default().add_from(&summary);
        }
    }
    (by_expr, by_const)
}

fn propagate_upward(
    equiv: &ValueEquiv,
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    by_expr: &HashMap<ExprId, UavMatchSummary>,
    by_const: &HashMap<u64, UavMatchSummary>,
    loaded_images: &[HeapLoadedImage],
    queried_images: &[HeapQueriedImage],
) -> HashMap<ValueId, UavMatchSummary> {
    let mut rev_joins: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut candidates: HashSet<ValueId> = HashSet::new();
    for (result, inputs) in equiv.join_entries() {
        candidates.extend([result]);
        for &input in inputs {
            candidates.extend([input]);
            rev_joins.entry(input).or_default().push(result);
        }
    }
    for loaded in loaded_images {
        candidates.extend([loaded.index]);
    }
    for queried in queried_images {
        candidates.extend([queried.index]);
    }

    let mut resolved: HashMap<ValueId, UavMatchSummary> = HashMap::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    let mut in_queue: HashSet<ValueId> = HashSet::new();
    for node in candidates {
        let mut summary = UavMatchSummary::default();
        if let Some(expr_summary) = by_expr.get(&equiv.expr_of(node)) {
            summary.add_from(expr_summary);
        }
        if let Some(c) = equiv
            .const_uint(node)
            .or_else(|| const_uint_value(const_ints, node))
            && let Some(const_summary) = by_const.get(&c)
        {
            summary.add_from(const_summary);
        }
        if summary.any_match {
            resolved.extend([(node, summary)]);
            if in_queue.insert(node) {
                queue.push_back(node);
            }
        }
    }

    while let Some(node) = queue.pop_front() {
        if !in_queue.remove(&node) {
            continue;
        }
        let Some(&summary) = resolved.get(&node) else {
            continue;
        };
        if let Some(parents) = rev_joins.get(&node) {
            for &parent in parents {
                if resolved.entry(parent).or_default().merge_from(&summary)
                    && in_queue.insert(parent)
                {
                    queue.push_back(parent);
                }
            }
        }
    }
    resolved
}

impl HeapUavIndex {
    pub(crate) fn build(
        module: &IrModule,
        const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
        writes: &[HeapStorageWrite],
        loaded_images: &[HeapLoadedImage],
        queried_images: &[HeapQueriedImage],
    ) -> Self {
        let equiv = ValueEquiv::of_blocks(&module.blocks);
        let (by_expr, by_const) = propagate_downward(&equiv, const_ints, writes);
        let resolved = propagate_upward(
            &equiv,
            const_ints,
            &by_expr,
            &by_const,
            loaded_images,
            queried_images,
        );
        Self { resolved }
    }

    pub(crate) fn find_matching_key(
        &self,
        index: ValueId,
        dim: ImageDim,
        sampled_scalar: Option<ScalarType>,
    ) -> Option<ResourceHeapStorageKey> {
        self.resolved.get(&index)?.resolve_key(dim, sampled_scalar)
    }
}
