// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, ComparePredicate, IrOp, UnaryOp, ValueId};

use crate::lane_mask::ActiveLanes;
use crate::ssa_graph::{BranchOutcome, SsaGraph};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ComparedValue {
    value: ValueId,
    constant: u64,
    is_equal: bool,
}

impl ComparedValue {
    fn from_branch(graph: &SsaGraph<'_>, outcome: BranchOutcome) -> Option<Self> {
        let BranchOutcome { cond, taken } = outcome;
        match *graph.op(cond)? {
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            } => Self::from_branch(
                graph,
                BranchOutcome {
                    cond: value,
                    taken: !taken,
                },
            ),
            IrOp::Compare {
                predicate: predicate @ (ComparePredicate::Eq | ComparePredicate::Ne),
                lhs,
                rhs,
            } => Some(Self {
                value: lhs,
                constant: graph.const_bits(rhs)?,
                is_equal: (predicate == ComparePredicate::Eq) == taken,
            }),
            _ => None,
        }
    }

    fn narrowed(self, graph: &SsaGraph<'_>) -> Option<Self> {
        let mut value = self.value;
        while let Some(&IrOp::Select {
            if_true, if_false, ..
        }) = graph.op(value)
        {
            value = match (self.admits(graph, if_true), self.admits(graph, if_false)) {
                (true, true) => break,
                (true, false) => if_true,
                (false, true) => if_false,
                (false, false) => return None,
            };
        }
        self.admits(graph, value).then_some(Self { value, ..self })
    }

    fn admits(self, graph: &SsaGraph<'_>, value: ValueId) -> bool {
        match graph.op(value) {
            Some(&IrOp::Const { bits }) => (bits == self.constant) == self.is_equal,
            Some(&IrOp::Select {
                if_true, if_false, ..
            }) => self.admits(graph, if_true) || self.admits(graph, if_false),
            _ => true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub(crate) struct PathFacts {
    pub(crate) lanes: ActiveLanes,
    compared: Vec<ComparedValue>,
}

impl PathFacts {
    pub(crate) fn at_node(
        graph: &SsaGraph<'_>,
        node: usize,
        lane_predicate: Option<ValueId>,
    ) -> Self {
        Self {
            lanes: lane_predicate.map_or_else(ActiveLanes::default, |predicate| {
                ActiveLanes::selected_by(graph, predicate)
            }),
            compared: graph
                .dominating_branches(node)
                .into_iter()
                .filter_map(|outcome| ComparedValue::from_branch(graph, outcome))
                .collect(),
        }
    }

    pub(crate) fn with_active_lanes(&self, graph: &SsaGraph<'_>, predicate: ValueId) -> Self {
        Self {
            lanes: ActiveLanes::selected_by(graph, predicate),
            compared: self.compared.clone(),
        }
    }

    pub(crate) fn and_active_lanes(&self, graph: &SsaGraph<'_>, predicate: ValueId) -> Self {
        Self {
            lanes: self.lanes.and_predicate(graph, predicate),
            compared: self.compared.clone(),
        }
    }

    pub(crate) fn without_lanes(&self) -> Self {
        Self {
            lanes: ActiveLanes::default(),
            compared: self.compared.clone(),
        }
    }

    pub(crate) fn on_entry(
        &self,
        graph: &SsaGraph<'_>,
        join: usize,
        from: BlockId,
    ) -> Option<Self> {
        let mut compared = Vec::with_capacity(self.compared.len());
        for &fact in &self.compared {
            let Some(value) = graph.value_on_entry(fact.value, join, from) else {
                continue;
            };
            compared.push(ComparedValue { value, ..fact }.narrowed(graph)?);
        }
        Some(Self {
            lanes: self.lanes.on_entry(graph, join, from),
            compared,
        })
    }
}
