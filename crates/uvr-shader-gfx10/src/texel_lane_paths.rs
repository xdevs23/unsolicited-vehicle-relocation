// SPDX-License-Identifier: MIT

use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{BinaryOp, BlockId, IrOp, SubgroupOp, ValueId, WaveSize};

use crate::lane_facts::LaneFacts;
use crate::lane_logic::{LaneLogic, WaveHalf};
use crate::ssa_graph::SsaGraph;
use crate::texel_walk::moves_lane_value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ValueOrigin {
    SelectArm { select: ValueId, taken: bool },
    PhiEdge { phi: ValueId, from: BlockId },
}

impl ValueOrigin {
    const fn result(self) -> ValueId {
        match self {
            Self::SelectArm { select, .. } => select,
            Self::PhiEdge { phi, .. } => phi,
        }
    }
}

const fn is_cross_half_move(op: SubgroupOp) -> bool {
    matches!(
        op,
        SubgroupOp::Broadcast | SubgroupOp::BroadcastFirst | SubgroupOp::Shuffle
    )
}

struct ReachedSource {
    origin: Option<ValueOrigin>,
    value: ValueId,
    facts: Rc<LaneFacts>,
    cross_half: bool,
}

#[derive(Default)]
struct HalfTrace {
    facts: FxHashMap<ValueId, Rc<LaneFacts>>,
    pending: Vec<ValueId>,
}

impl HalfTrace {
    fn reach(&mut self, logic: &LaneLogic<'_, '_>, value: ValueId, incoming: Rc<LaneFacts>) {
        match self.facts.get_mut(&value) {
            Some(known) => {
                if Rc::ptr_eq(known, &incoming) {
                    return;
                }
                if !Rc::make_mut(known).keep_common(logic, &incoming) {
                    return;
                }
            }
            None => self.facts.extend([(value, incoming)]),
        }
        self.pending.push(value);
    }

    fn sources(
        &self,
        logic: &mut LaneLogic<'_, '_>,
        result: ValueId,
        empty_facts: &Rc<LaneFacts>,
    ) -> Vec<ReachedSource> {
        let Some(facts) = self.facts.get(&result) else {
            return Vec::new();
        };
        let graph = logic.graph;
        let same_lane = |value: ValueId| ReachedSource {
            origin: None,
            value,
            facts: Rc::clone(facts),
            cross_half: false,
        };
        match graph.op(result) {
            Some(&IrOp::Select {
                cond,
                if_true,
                if_false,
            }) => [(if_true, true), (if_false, false)]
                .into_iter()
                .filter_map(|(value, taken)| {
                    Some(ReachedSource {
                        origin: Some(ValueOrigin::SelectArm {
                            select: result,
                            taken,
                        }),
                        value,
                        facts: LaneFacts::assuming(facts, logic, cond, taken)?,
                        cross_half: false,
                    })
                })
                .collect(),
            Some(IrOp::Phi { incoming }) => {
                let Some(join) = graph.node_of_value(result) else {
                    return Vec::new();
                };
                incoming
                    .iter()
                    .filter(|&&(from, _)| graph.node_of_block(from).is_some())
                    .filter_map(|&(from, value)| {
                        Some(ReachedSource {
                            origin: Some(ValueOrigin::PhiEdge { phi: result, from }),
                            value,
                            facts: LaneFacts::on_entry(facts, logic, join, from)?,
                            cross_half: false,
                        })
                    })
                    .collect()
            }
            Some(IrOp::Subgroup { op, args }) if moves_lane_value(*op) => args
                .first()
                .copied()
                .map(|value| ReachedSource {
                    origin: None,
                    value,
                    facts: Rc::clone(empty_facts),
                    cross_half: is_cross_half_move(*op),
                })
                .into_iter()
                .collect(),
            Some(IrOp::Construct { elements }) => elements.iter().copied().map(same_lane).collect(),
            Some(
                &IrOp::Bitcast { value }
                | &IrOp::Convert { value }
                | &IrOp::BitFieldExtract { value, .. },
            ) => vec![same_lane(value)],
            Some(&IrOp::Binary {
                op:
                    BinaryOp::Min
                    | BinaryOp::Max
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::Shl
                    | BinaryOp::ShrLogical,
                lhs,
                rhs,
            }) => [lhs, rhs].map(same_lane).into(),
            _ => Vec::new(),
        }
    }
}

pub(crate) struct LaneLogicCache<'g, 'm> {
    low: LaneLogic<'g, 'm>,
    high: Option<LaneLogic<'g, 'm>>,
}

impl<'g, 'm> LaneLogicCache<'g, 'm> {
    pub(crate) fn new(graph: &'g SsaGraph<'m>, wave_size: WaveSize) -> Self {
        Self {
            low: LaneLogic::new(graph, WaveHalf::Low),
            high: (wave_size == WaveSize::Wave64).then(|| LaneLogic::new(graph, WaveHalf::High)),
        }
    }

    fn logic_mut(&mut self, half: WaveHalf) -> Option<&mut LaneLogic<'g, 'm>> {
        match half {
            WaveHalf::Low => Some(&mut self.low),
            WaveHalf::High => self.high.as_mut(),
        }
    }

    fn graph(&self) -> &'g SsaGraph<'m> {
        self.low.graph
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TexelWrite {
    pub(crate) block: BlockId,
    pub(crate) texel: ValueId,
    pub(crate) predicate: Option<ValueId>,
}

#[derive(Default)]
pub(crate) struct WrittenLanePaths {
    traced: FxHashSet<ValueId>,
    possible: FxHashSet<ValueOrigin>,
}

impl WrittenLanePaths {
    pub(crate) fn of_write(cache: &mut LaneLogicCache<'_, '_>, write: TexelWrite) -> Self {
        let mut paths = Self::default();
        let Some(node) = cache.graph().node_of_block(write.block) else {
            return paths;
        };
        let empty_facts = Rc::new(LaneFacts::default());
        let mut low = HalfTrace::default();
        let mut high = HalfTrace::default();
        let has_high = cache.high.is_some();

        for half in [WaveHalf::Low, WaveHalf::High] {
            let Some(logic) = cache.logic_mut(half) else {
                continue;
            };
            let mut assumptions = logic.dominating_clauses(node).to_vec();
            if let Some(predicate) = write.predicate {
                assumptions.push((logic.truth_of(predicate), true));
            }
            let mut facts = LaneFacts::default();
            if !facts.assume(logic, assumptions) {
                continue;
            }
            let trace = match half {
                WaveHalf::Low => &mut low,
                WaveHalf::High => &mut high,
            };
            trace.reach(logic, write.texel, Rc::new(facts));
        }

        loop {
            let active = if let Some(result) = low.pending.pop() {
                Some((WaveHalf::Low, result))
            } else if has_high {
                high.pending.pop().map(|result| (WaveHalf::High, result))
            } else {
                None
            };
            let Some((half, result)) = active else {
                break;
            };
            let sources = {
                let Some(logic) = cache.logic_mut(half) else {
                    continue;
                };
                let trace = match half {
                    WaveHalf::Low => &low,
                    WaveHalf::High => &high,
                };
                trace.sources(logic, result, &empty_facts)
            };
            for ReachedSource {
                origin,
                value,
                facts,
                cross_half,
            } in sources
            {
                if let Some(origin) = origin {
                    paths.possible.extend([origin]);
                }
                if let Some(logic) = cache.logic_mut(half) {
                    let trace = match half {
                        WaveHalf::Low => &mut low,
                        WaveHalf::High => &mut high,
                    };
                    trace.reach(logic, value, facts);
                }
                if cross_half
                    && has_high
                    && let Some(other_logic) = cache.logic_mut(half.other())
                {
                    let other_trace = match half.other() {
                        WaveHalf::Low => &mut low,
                        WaveHalf::High => &mut high,
                    };
                    other_trace.reach(other_logic, value, Rc::clone(&empty_facts));
                }
            }
        }

        paths.traced.extend(low.facts.keys().copied());
        paths.traced.extend(high.facts.keys().copied());
        paths
    }

    pub(crate) fn may_come_from(&self, origin: ValueOrigin) -> bool {
        !self.traced.contains(&origin.result()) || self.possible.contains(&origin)
    }
}
