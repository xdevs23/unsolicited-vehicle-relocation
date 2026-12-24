// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use rustc_hash::FxHashMap;
use uvr_shader_core::{BinaryOp, IrInst, IrOp, ValueId};

use crate::texel_float_flow::FloatFlow;
use crate::texel_lane_paths::{TexelWrite, ValueOrigin, WrittenLanePaths};
use crate::texel_numeric::{Evidence, NumericUse, assembles_half_float, is_float};
use crate::texel_origin::classify_origin;
use crate::texel_scalar_infer::ImageKey;
use crate::texel_shared::{CellId, SharedCells};
use crate::texel_walk::{
    Carrier, FlowPath, FlowQueue, RegisterBits, ValueDefs, converts_between_register_halves,
    half_move, is_packed_16bit_vector, moves_lane_value, scalar_of,
};

pub(crate) enum TexelOrigin {
    Evidence(Evidence),
    LoadedTexel(ValueId),
    CopiedImage(ImageKey),
}

struct WriteTrace<'d, 'm> {
    defs: &'d ValueDefs<'m>,
    queue: FlowQueue,
    predicate: Option<ValueId>,
    unpacks_halves: bool,
    lane_paths: &'d WrittenLanePaths,
}

impl WriteTrace<'_, '_> {
    fn follow_choice(&mut self, inst: &IrInst, to: Carrier, path: FlowPath) -> bool {
        let Some(result) = inst.result else {
            return false;
        };
        let mut push = |value: ValueId, step: FlowPath| {
            let bits = to.bits;
            self.queue.push(Carrier { value, bits }, path.max(step));
        };
        match &inst.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                let [may_write, may_keep] = [true, false].map(|taken| {
                    self.lane_paths.may_come_from(ValueOrigin::SelectArm {
                        select: result,
                        taken,
                    })
                });
                if may_write {
                    push(*if_true, FlowPath::Straight);
                }
                if may_keep && Some(*cond) != self.predicate {
                    push(
                        *if_false,
                        if self.defs.masked_writes.contains(result) {
                            FlowPath::Overwritten
                        } else {
                            FlowPath::Straight
                        },
                    );
                }
            }
            IrOp::Phi { incoming } => {
                for &(from, value) in incoming {
                    if self
                        .lane_paths
                        .may_come_from(ValueOrigin::PhiEdge { phi: result, from })
                    {
                        push(value, FlowPath::Joined);
                    }
                }
            }
            _ => return false,
        }
        true
    }

    fn follow(&mut self, inst: &IrInst, to: Carrier, path: FlowPath) -> bool {
        let mut push = |value: ValueId, bits: RegisterBits, step: FlowPath| {
            self.queue.push(Carrier { value, bits }, path.max(step));
        };
        match &inst.op {
            IrOp::Select { .. } | IrOp::Phi { .. } => return self.follow_choice(inst, to, path),
            IrOp::Bitcast { value } => {
                if !self.unpacks_halves
                    && self
                        .defs
                        .inst(*value)
                        .is_some_and(|src| is_packed_16bit_vector(src.result_type))
                {
                    return false;
                }
                push(*value, to.bits, FlowPath::Straight);
            }
            IrOp::Construct { elements } => {
                for &element in elements {
                    push(element, to.bits, FlowPath::Straight);
                }
            }
            IrOp::Subgroup { op, args } if moves_lane_value(*op) => {
                let Some(&moved) = args.first() else {
                    return false;
                };
                push(moved, to.bits, FlowPath::Straight);
            }
            IrOp::Binary {
                op: BinaryOp::Min | BinaryOp::Max,
                lhs,
                rhs,
            } if scalar_of(inst.result_type).is_some_and(|s| !is_float(s)) => {
                push(*lhs, to.bits, FlowPath::Straight);
                push(*rhs, to.bits, FlowPath::Straight);
            }
            IrOp::Convert { value } => {
                if !self.unpacks_halves {
                    return false;
                }
                let halves = self.defs.inst(*value).is_some_and(|source| {
                    converts_between_register_halves(source.result_type, inst.result_type)
                });
                if halves && to.bits != RegisterBits::High {
                    push(*value, RegisterBits::Low, FlowPath::Straight);
                }
                return halves;
            }
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            } if self.unpacks_halves => {
                let merges_half = [*lhs, *rhs].into_iter().any(|operand| {
                    self.defs
                        .constant(operand)
                        .is_some_and(|c| assembles_half_float(BinaryOp::BitOr, to.bits.select(c)))
                });
                if merges_half {
                    return false;
                }
                push(*lhs, to.bits, FlowPath::Straight);
                push(*rhs, to.bits, FlowPath::Straight);
            }
            op if self.unpacks_halves => {
                let Some(moved) = half_move(self.defs, op) else {
                    return false;
                };
                if to.bits == moved.to {
                    push(moved.source, moved.from, FlowPath::Straight);
                }
            }
            _ => return false,
        }
        true
    }
}

const fn is_integer_use(use_kind: Option<NumericUse>) -> bool {
    matches!(
        use_kind,
        Some(NumericUse::Integer | NumericUse::Unsigned | NumericUse::Signed)
    )
}

#[derive(Clone, Default, PartialEq, Eq)]
struct CellSummary {
    combined: Option<NumericUse>,
    value_use: Option<NumericUse>,
    ordering: Option<NumericUse>,
    ordering_confirmed: bool,
    copies_texel: bool,
    copied_images: Vec<ImageKey>,
}

impl CellSummary {
    fn refresh_ordering_confirmed(&mut self) {
        if self.ordering.is_some()
            && (is_integer_use(self.value_use) || is_integer_use(self.combined))
        {
            self.ordering_confirmed = true;
        }
    }

    fn keep_float_only(&mut self) {
        self.combined = self.combined.filter(|&u| u == NumericUse::Float);
        self.value_use = self.value_use.filter(|&u| u == NumericUse::Float);
        self.ordering = None;
        self.ordering_confirmed = false;
    }

    fn merge_from(&mut self, other: &Self, vetoed_plain: bool) {
        self.combined = NumericUse::join(self.combined, other.combined);
        self.value_use = NumericUse::join(self.value_use, other.value_use);
        self.ordering = NumericUse::join(self.ordering, other.ordering);
        self.ordering_confirmed |= other.ordering_confirmed;
        self.copies_texel |= other.copies_texel;
        for &img in &other.copied_images {
            if !self.copied_images.contains(&img) {
                self.copied_images.push(img);
            }
        }
        if vetoed_plain {
            self.keep_float_only();
        } else {
            self.refresh_ordering_confirmed();
        }
    }

    fn merge_changed(&mut self, other: &Self, vetoed_plain: bool) -> bool {
        let before = (
            self.combined,
            self.value_use,
            self.ordering,
            self.ordering_confirmed,
            self.copies_texel,
            self.copied_images.len(),
        );
        self.merge_from(other, vetoed_plain);
        before
            != (
                self.combined,
                self.value_use,
                self.ordering,
                self.ordering_confirmed,
                self.copies_texel,
                self.copied_images.len(),
            )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CellKey {
    cell: CellId,
    bits: RegisterBits,
}

pub(crate) struct CellSummaryCache {
    summaries: FxHashMap<CellKey, CellSummary>,
}

impl CellSummaryCache {
    pub(crate) fn new() -> Self {
        Self {
            summaries: FxHashMap::default(),
        }
    }

    fn local_summary(
        defs: &ValueDefs<'_>,
        cells: &SharedCells,
        float_flow: &FloatFlow,
        key: CellKey,
    ) -> (CellSummary, Vec<CellKey>, bool) {
        let cell = cells.cell(key.cell);
        if cell.has_float_atomic {
            return (
                CellSummary {
                    combined: Some(NumericUse::Float),
                    ..CellSummary::default()
                },
                Vec::new(),
                false,
            );
        }
        let vetoed = float_flow.is_cell_vetoed(key.cell);
        if vetoed && cell.has_atomic_or_subdword() {
            return (CellSummary::default(), Vec::new(), false);
        }

        let mut summary = CellSummary::default();
        let mut reads = Vec::new();
        let every_path = WrittenLanePaths::default();
        let mut trace = WriteTrace {
            defs,
            queue: FlowQueue::default(),
            predicate: None,
            unpacks_halves: key.bits != RegisterBits::All,
            lane_paths: &every_path,
        };
        for &value in &cell.values {
            trace.queue.push(
                Carrier {
                    value,
                    bits: key.bits,
                },
                FlowPath::Joined,
            );
        }
        while let Some((to, path)) = trace.queue.pop() {
            let Some(inst) = defs.inst(to.value) else {
                continue;
            };
            if let Some(dep_cell) = cells.cell_of_inst(inst) {
                if path != FlowPath::Overwritten {
                    reads.push(CellKey {
                        cell: dep_cell,
                        bits: to.bits,
                    });
                }
                continue;
            }
            if trace.follow(inst, to, path) {
                continue;
            }
            if let IrOp::Extract { vector, .. } = inst.op
                && let Some(IrOp::ImageLoad { texture, .. }) =
                    defs.inst(vector).map(|source| &source.op)
            {
                if path != FlowPath::Overwritten {
                    summary.copies_texel = true;
                    let img = ImageKey::from(*texture);
                    if !summary.copied_images.contains(&img) {
                        summary.copied_images.push(img);
                    }
                }
            } else if path != FlowPath::Overwritten
                && let Some(evidence) = classify_origin(defs, float_flow, inst, to.bits)
            {
                summary.value_use = NumericUse::join(summary.value_use, Some(evidence.numeric));
            }
        }

        reads.sort_unstable();
        reads.dedup();
        if vetoed {
            summary.keep_float_only();
        } else {
            summary.combined = cell.combined;
            if key.bits == RegisterBits::All {
                summary.ordering = cell.ordering;
                summary.ordering_confirmed =
                    cell.ordering.is_some() && cell.has_integer_ordering_init(defs);
            }
            summary.refresh_ordering_confirmed();
        }
        (summary, reads, vetoed)
    }

    fn get(
        &mut self,
        defs: &ValueDefs<'_>,
        cells: &SharedCells,
        float_flow: &FloatFlow,
        root: CellKey,
    ) -> &CellSummary {
        if self.summaries.contains_key(&root) {
            return &self.summaries[&root];
        }

        let mut order: Vec<CellKey> = Vec::new();
        let mut index_of: FxHashMap<CellKey, usize> = FxHashMap::default();
        let mut local_summaries: Vec<CellSummary> = Vec::new();
        let mut local_deps: Vec<Vec<CellKey>> = Vec::new();
        let mut local_vetoed: Vec<bool> = Vec::new();
        let mut stack = vec![root];

        while let Some(key) = stack.pop() {
            if self.summaries.contains_key(&key) || index_of.contains_key(&key) {
                continue;
            }
            let idx = order.len();
            order.push(key);
            index_of.extend([(key, idx)]);
            let (summary, reads, vetoed) = Self::local_summary(defs, cells, float_flow, key);
            for &dep in &reads {
                if !self.summaries.contains_key(&dep) && !index_of.contains_key(&dep) {
                    stack.push(dep);
                }
            }
            local_summaries.push(summary);
            local_deps.push(reads);
            local_vetoed.push(vetoed);
        }

        let count = order.len();
        let mut rev_deps: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (idx, deps) in local_deps.iter().enumerate() {
            for &dep in deps {
                if let Some(&dep_idx) = index_of.get(&dep) {
                    rev_deps[dep_idx].push(idx);
                } else if let Some(cached) = self.summaries.get(&dep) {
                    local_summaries[idx].merge_from(cached, local_vetoed[idx]);
                }
            }
        }

        let mut queue: VecDeque<usize> = (0..count).collect();
        let mut in_queue = vec![true; count];
        while let Some(dep_idx) = queue.pop_front() {
            in_queue[dep_idx] = false;
            let snapshot = local_summaries[dep_idx].clone();
            for &dependent in &rev_deps[dep_idx] {
                if local_summaries[dependent].merge_changed(&snapshot, local_vetoed[dependent])
                    && !in_queue[dependent]
                {
                    in_queue[dependent] = true;
                    queue.push_back(dependent);
                }
            }
        }

        for (key, summary) in order.into_iter().zip(local_summaries) {
            self.summaries.extend([(key, summary)]);
        }
        &self.summaries[&root]
    }
}

pub(crate) fn visit_texel_origins(
    (defs, cells, float_flow): (&ValueDefs<'_>, &SharedCells, &FloatFlow),
    summaries: &mut CellSummaryCache,
    (write, lane_paths): (TexelWrite, &WrittenLanePaths),
    visit: &mut impl FnMut(TexelOrigin, FlowPath),
) {
    let TexelWrite {
        texel, predicate, ..
    } = write;
    let Some(stored) = defs.inst(texel) else {
        return;
    };
    let bits = RegisterBits::of_type(stored.result_type);
    let mut trace = WriteTrace {
        defs,
        queue: FlowQueue::default(),
        predicate,
        unpacks_halves: bits == RegisterBits::Low,
        lane_paths,
    };
    trace
        .queue
        .push(Carrier { value: texel, bits }, FlowPath::Straight);
    let mut pending_ordering = None;
    let mut copies_texel = false;
    while let Some((to, path)) = trace.queue.pop() {
        let Some(inst) = defs.inst(to.value) else {
            continue;
        };
        if let Some(cell_id) = cells.cell_of_inst(inst) {
            let summary = summaries.get(
                defs,
                cells,
                float_flow,
                CellKey {
                    cell: cell_id,
                    bits: to.bits,
                },
            );
            if path == FlowPath::Overwritten {
                if summary.combined == Some(NumericUse::Float)
                    || summary.value_use == Some(NumericUse::Float)
                {
                    visit(TexelOrigin::Evidence(NumericUse::Float.conclusive()), path);
                }
                continue;
            }
            if let Some(combined) = summary.combined {
                visit(TexelOrigin::Evidence(combined.conclusive()), path);
            }
            if let Some(value_use) = summary.value_use {
                visit(
                    TexelOrigin::Evidence(value_use.suggestive()),
                    path.max(FlowPath::Joined),
                );
            }
            if to.bits == RegisterBits::All && summary.ordering_confirmed && !summary.copies_texel {
                pending_ordering = NumericUse::join(pending_ordering, summary.ordering);
            }
            copies_texel |= summary.copies_texel;
            for &source in &summary.copied_images {
                visit(TexelOrigin::CopiedImage(source), path);
            }
            continue;
        }
        if trace.follow(inst, to, path) {
            continue;
        }
        if let IrOp::Extract { vector, .. } = inst.op
            && matches!(
                defs.inst(vector).map(|source| &source.op),
                Some(IrOp::ImageLoad { .. })
            )
        {
            copies_texel |= path != FlowPath::Overwritten;
            visit(TexelOrigin::LoadedTexel(vector), path);
        } else if let Some(evidence) = classify_origin(defs, float_flow, inst, to.bits) {
            visit(TexelOrigin::Evidence(evidence), path);
        }
    }
    if !copies_texel && let Some(ordering) = pending_ordering {
        visit(
            TexelOrigin::Evidence(ordering.suggestive()),
            FlowPath::Joined,
        );
    }
}
