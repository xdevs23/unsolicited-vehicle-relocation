// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId,
};

use crate::lane_mask::tested_lane_mask;
use crate::ssa_graph::SsaGraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WaveHalf {
    Low,
    High,
}

impl WaveHalf {
    pub(crate) const fn other(self) -> Self {
        match self {
            Self::Low => Self::High,
            Self::High => Self::Low,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum LaneTerm {
    MaskBit { mask: ValueId, half: WaveHalf },
    MaskIsEmpty(ValueId),
    Truth(ValueId),
}

impl LaneTerm {
    fn try_map(self, map: impl FnOnce(ValueId) -> Option<ValueId>) -> Option<Self> {
        Some(match self {
            Self::MaskBit { mask, half } => Self::MaskBit {
                mask: map(mask)?,
                half,
            },
            Self::MaskIsEmpty(mask) => Self::MaskIsEmpty(map(mask)?),
            Self::Truth(condition) => Self::Truth(map(condition)?),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ClauseId(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Clause<T> {
    Known(bool),
    Opaque(LaneTerm),
    Same(T),
    Not(T),
    Both([T; 2]),
    Either([T; 2]),
    BothClear([T; 2]),
}

impl<T: Copy> Clause<T> {
    fn operand_pair(&self) -> [Option<T>; 2] {
        match *self {
            Self::Known(_) | Self::Opaque(_) => [None, None],
            Self::Same(inner) | Self::Not(inner) => [Some(inner), None],
            Self::Both([lhs, rhs]) | Self::Either([lhs, rhs]) | Self::BothClear([lhs, rhs]) => {
                [Some(lhs), Some(rhs)]
            }
        }
    }

    fn try_map<U>(self, mut map: impl FnMut(T) -> Option<U>) -> Option<Clause<U>> {
        Some(match self {
            Self::Known(truth) => Clause::Known(truth),
            Self::Opaque(term) => Clause::Opaque(term),
            Self::Same(inner) => Clause::Same(map(inner)?),
            Self::Not(inner) => Clause::Not(map(inner)?),
            Self::Both([lhs, rhs]) => Clause::Both([map(lhs)?, map(rhs)?]),
            Self::Either([lhs, rhs]) => Clause::Either([map(lhs)?, map(rhs)?]),
            Self::BothClear([lhs, rhs]) => Clause::BothClear([map(lhs)?, map(rhs)?]),
        })
    }
}

fn is_scalar(graph: &SsaGraph<'_>, value: ValueId, scalars: &[ScalarType]) -> bool {
    graph.inst(value).is_some_and(
        |inst| matches!(inst.result_type, IrType::Scalar(scalar) if scalars.contains(&scalar)),
    )
}

fn is_wide(graph: &SsaGraph<'_>, value: ValueId) -> bool {
    is_scalar(graph, value, &[ScalarType::U64, ScalarType::I64])
}

fn is_integer(graph: &SsaGraph<'_>, value: ValueId) -> bool {
    is_wide(graph, value) || is_scalar(graph, value, &[ScalarType::U32, ScalarType::I32])
}

fn is_bool(graph: &SsaGraph<'_>, value: ValueId) -> bool {
    is_scalar(graph, value, &[ScalarType::Bool])
}

fn constant_word(graph: &SsaGraph<'_>, value: ValueId, half: WaveHalf) -> Option<u64> {
    let bits = graph.const_bits(value)?;
    Some(match half {
        WaveHalf::Low => bits & u64::from(u32::MAX),
        WaveHalf::High => bits >> u32::BITS,
    })
}

fn mask_bit_clause(
    graph: &SsaGraph<'_>,
    mask: ValueId,
    half: WaveHalf,
    lane_half: WaveHalf,
) -> Clause<LaneTerm> {
    let bit_of = |mask: ValueId| LaneTerm::MaskBit { mask, half };
    let other_half = |mask: ValueId, half: WaveHalf| Clause::Same(LaneTerm::MaskBit { mask, half });
    let moves_word = |amount: ValueId| graph.const_bits(amount) == Some(u64::from(u32::BITS));
    let opaque = Clause::Opaque(bit_of(mask));
    if half == WaveHalf::High && !is_wide(graph, mask) {
        return Clause::Known(false);
    }
    match graph.op(mask) {
        Some(IrOp::Const { .. }) => match constant_word(graph, mask, half) {
            Some(0) => Clause::Known(false),
            Some(word) if word == u64::from(u32::MAX) => Clause::Known(true),
            _ => opaque,
        },
        Some(&IrOp::Convert { value } | &IrOp::Bitcast { value }) => Clause::Same(bit_of(value)),
        Some(&IrOp::Unary {
            op: UnaryOp::Not,
            value,
        }) => Clause::Not(bit_of(value)),
        Some(&IrOp::Binary { op, lhs, rhs }) => match (op, half) {
            (BinaryOp::BitAnd, _) => Clause::Both([bit_of(lhs), bit_of(rhs)]),
            (BinaryOp::BitOr, _) => Clause::Either([bit_of(lhs), bit_of(rhs)]),
            (BinaryOp::BitXor, _)
                if constant_word(graph, rhs, half) == Some(u64::from(u32::MAX)) =>
            {
                Clause::Not(bit_of(lhs))
            }
            (BinaryOp::Shl, WaveHalf::Low) | (BinaryOp::ShrLogical, WaveHalf::High)
                if moves_word(rhs) =>
            {
                Clause::Known(false)
            }
            (BinaryOp::Shl, WaveHalf::High) if moves_word(rhs) => other_half(lhs, WaveHalf::Low),
            (BinaryOp::ShrLogical, WaveHalf::Low) if moves_word(rhs) => {
                other_half(lhs, WaveHalf::High)
            }
            _ => opaque,
        },
        Some(IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            args,
        }) if half == lane_half => match args.as_slice() {
            [predicate] => Clause::Same(LaneTerm::Truth(*predicate)),
            _ => opaque,
        },
        _ => opaque,
    }
}

fn truth_clause(graph: &SsaGraph<'_>, condition: ValueId, lane_half: WaveHalf) -> Clause<LaneTerm> {
    let opaque = Clause::Opaque(LaneTerm::Truth(condition));
    if let Some(mask) = tested_lane_mask(graph, condition) {
        return if lane_half == WaveHalf::High && !is_wide(graph, mask) {
            opaque
        } else {
            Clause::Same(LaneTerm::MaskBit {
                mask,
                half: lane_half,
            })
        };
    }
    match graph.op(condition) {
        Some(&IrOp::Const { bits }) => Clause::Known(bits != 0),
        Some(&IrOp::Unary {
            op: UnaryOp::Not,
            value,
        }) => Clause::Not(LaneTerm::Truth(value)),
        Some(&IrOp::Binary { op, lhs, rhs }) if is_bool(graph, lhs) => match op {
            BinaryOp::BitAnd => Clause::Both([lhs, rhs].map(LaneTerm::Truth)),
            BinaryOp::BitOr => Clause::Either([lhs, rhs].map(LaneTerm::Truth)),
            _ => opaque,
        },
        Some(&IrOp::Compare {
            predicate: predicate @ (ComparePredicate::Eq | ComparePredicate::Ne),
            lhs,
            rhs,
        }) if graph.const_bits(rhs) == Some(0) && is_integer(graph, lhs) => {
            let is_empty = LaneTerm::MaskIsEmpty(lhs);
            if predicate == ComparePredicate::Eq {
                Clause::Same(is_empty)
            } else {
                Clause::Not(is_empty)
            }
        }
        _ => opaque,
    }
}

pub(crate) struct LaneLogic<'g, 'm> {
    pub(crate) graph: &'g SsaGraph<'m>,
    lane_half: WaveHalf,
    clauses: Vec<Clause<ClauseId>>,
    ids: FxHashMap<Clause<ClauseId>, ClauseId>,
    by_term: FxHashMap<LaneTerm, ClauseId>,
    on_entry_cache: FxHashMap<(usize, BlockId, ClauseId), Option<ClauseId>>,
    dominating_cache: FxHashMap<usize, Vec<(ClauseId, bool)>>,
    entry_outcomes_cache: FxHashMap<(usize, BlockId), Vec<(ClauseId, bool)>>,
}

impl<'g, 'm> LaneLogic<'g, 'm> {
    pub(crate) fn new(graph: &'g SsaGraph<'m>, lane_half: WaveHalf) -> Self {
        Self {
            graph,
            lane_half,
            clauses: Vec::new(),
            ids: FxHashMap::default(),
            by_term: FxHashMap::default(),
            on_entry_cache: FxHashMap::default(),
            dominating_cache: FxHashMap::default(),
            entry_outcomes_cache: FxHashMap::default(),
        }
    }

    pub(crate) fn clause(&self, id: ClauseId) -> Clause<ClauseId> {
        self.clauses[id.0]
    }

    fn intern(&mut self, clause: Clause<ClauseId>) -> ClauseId {
        let clause = match clause {
            Clause::Same(inner) => return inner,
            Clause::Not(inner) => match self.clause(inner) {
                Clause::Known(truth) => Clause::Known(!truth),
                Clause::Not(original) => return original,
                _ => clause,
            },
            Clause::Both([lhs, rhs]) | Clause::Either([lhs, rhs]) => {
                let absorbing = matches!(clause, Clause::Either(_));
                match (self.clause(lhs), self.clause(rhs)) {
                    (Clause::Known(truth), _) if truth == absorbing => return lhs,
                    (Clause::Known(_), _) => return rhs,
                    (_, Clause::Known(truth)) if truth == absorbing => return rhs,
                    (_, Clause::Known(_)) => return lhs,
                    _ if lhs == rhs => return lhs,
                    _ if absorbing => Clause::Either([lhs.min(rhs), lhs.max(rhs)]),
                    _ => Clause::Both([lhs.min(rhs), lhs.max(rhs)]),
                }
            }
            Clause::Known(_) | Clause::Opaque(_) | Clause::BothClear(_) => clause,
        };
        if let Some(&id) = self.ids.get(&clause) {
            return id;
        }
        let id = ClauseId(self.clauses.len());
        self.clauses.push(clause);
        self.ids.extend([(clause, id)]);
        id
    }

    pub(crate) fn truth_of(&mut self, condition: ValueId) -> ClauseId {
        self.clause_of(LaneTerm::Truth(condition))
    }

    pub(crate) fn dominating_clauses(&mut self, node: usize) -> &[(ClauseId, bool)] {
        if !self.dominating_cache.contains_key(&node) {
            let clauses: Vec<_> = self
                .graph
                .dominating_branches(node)
                .into_iter()
                .map(|outcome| (self.truth_of(outcome.cond), outcome.taken))
                .collect();
            self.dominating_cache.extend([(node, clauses)]);
        }
        &self.dominating_cache[&node]
    }

    pub(crate) fn entry_outcome_clauses(
        &mut self,
        join: usize,
        from: BlockId,
    ) -> &[(ClauseId, bool)] {
        let key = (join, from);
        if !self.entry_outcomes_cache.contains_key(&key) {
            let clauses: Vec<_> = self
                .graph
                .outcomes_on_entry(join, from)
                .into_iter()
                .map(|outcome| (self.truth_of(outcome.cond), outcome.taken))
                .collect();
            self.entry_outcomes_cache.extend([(key, clauses)]);
        }
        &self.entry_outcomes_cache[&key]
    }

    fn clause_of(&mut self, root: LaneTerm) -> ClauseId {
        if let Some(&id) = self.by_term.get(&root) {
            return id;
        }
        let mut pending = vec![root];
        loop {
            let Some(&term) = pending.last() else {
                return self.intern(Clause::Opaque(root));
            };
            if let Some(&id) = self.by_term.get(&term) {
                pending.truncate(pending.len() - 1);
                if term == root {
                    return id;
                }
                continue;
            }
            let clause = match term {
                LaneTerm::MaskBit { mask, half } => {
                    mask_bit_clause(self.graph, mask, half, self.lane_half)
                }
                LaneTerm::MaskIsEmpty(mask) => Clause::BothClear(
                    [WaveHalf::Low, WaveHalf::High].map(|half| LaneTerm::MaskBit { mask, half }),
                ),
                LaneTerm::Truth(condition) => truth_clause(self.graph, condition, self.lane_half),
            };
            let mut pushed = false;
            for operand in clause.operand_pair().into_iter().flatten() {
                if !self.by_term.contains_key(&operand) {
                    pending.push(operand);
                    pushed = true;
                }
            }
            if pushed {
                continue;
            }
            pending.truncate(pending.len() - 1);
            let resolved = clause.try_map(|operand| self.by_term.get(&operand).copied());
            let id = self.intern(resolved.unwrap_or(Clause::Opaque(term)));
            self.by_term.extend([(term, id)]);
            if term == root {
                return id;
            }
        }
    }

    pub(crate) fn on_entry(
        &mut self,
        root: ClauseId,
        join: usize,
        from: BlockId,
    ) -> Option<ClauseId> {
        if let Some(&cached) = self.on_entry_cache.get(&(join, from, root)) {
            return cached;
        }
        let mut pending = vec![root];
        while let Some(&id) = pending.last() {
            if self.on_entry_cache.contains_key(&(join, from, id)) {
                pending.truncate(pending.len() - 1);
                continue;
            }
            let clause = self.clause(id);
            let mut pushed = false;
            for operand in clause.operand_pair().into_iter().flatten() {
                if !self.on_entry_cache.contains_key(&(join, from, operand)) {
                    pending.push(operand);
                    pushed = true;
                }
            }
            if pushed {
                continue;
            }
            pending.truncate(pending.len() - 1);
            let entry = match clause {
                Clause::Opaque(term) => {
                    let graph = self.graph;
                    term.try_map(|value| graph.value_on_entry(value, join, from))
                        .map(|term| self.clause_of(term))
                }
                _ => clause
                    .try_map(|operand| {
                        self.on_entry_cache
                            .get(&(join, from, operand))
                            .copied()
                            .flatten()
                    })
                    .map(|clause| self.intern(clause)),
            };
            self.on_entry_cache.extend([((join, from, id), entry)]);
        }
        self.on_entry_cache
            .get(&(join, from, root))
            .copied()
            .flatten()
    }
}
