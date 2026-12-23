// SPDX-License-Identifier: MIT

use std::rc::Rc;

use rustc_hash::FxHashMap;
use uvr_shader_core::{IrOp, SubgroupOp, ValueId};

use crate::code_provenance::{
    LowestByteDescent, Provenance, ProvenanceMap, forwards_source_lane, unwrap_select_branch,
};
use crate::path_facts::PathFacts;

const MAX_STATES_PER_VALUE: usize = 64;
const MIN_TOTAL_STATES: usize = 4096;
const MAX_TOTAL_STATES: usize = 65_536;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FactsId(usize);

#[derive(Default)]
struct FactsInterner {
    ids: FxHashMap<Rc<PathFacts>, FactsId>,
    facts: Vec<Rc<PathFacts>>,
}

impl FactsInterner {
    fn intern(&mut self, facts: PathFacts) -> FactsId {
        if let Some(&id) = self.ids.get(&facts) {
            return id;
        }
        let id = FactsId(self.facts.len());
        let facts = Rc::new(facts);
        self.facts.push(Rc::clone(&facts));
        self.ids.extend([(facts, id)]);
        id
    }
}

enum Rule {
    Settled(Provenance),
    JoinOf {
        base: Provenance,
        sources: Vec<usize>,
    },
    TransferOf(Vec<(ValueId, usize)>),
}

struct PathValue {
    value: ValueId,
    facts: FactsId,
    rule: Rule,
    state: Provenance,
}

pub(crate) struct AddressResolver<'a, 'b> {
    map: &'a ProvenanceMap<'b>,
    interner: FactsInterner,
    slots: FxHashMap<(ValueId, FactsId), usize>,
    states_per_value: FxHashMap<ValueId, usize>,
    values: Vec<PathValue>,
    max_total_states: usize,
}

impl<'a, 'b> AddressResolver<'a, 'b> {
    pub(crate) fn new(map: &'a ProvenanceMap<'b>) -> Self {
        let max_total_states = map
            .graph
            .value_count()
            .saturating_mul(8)
            .clamp(MIN_TOTAL_STATES, MAX_TOTAL_STATES);
        Self {
            map,
            interner: FactsInterner::default(),
            slots: FxHashMap::default(),
            states_per_value: FxHashMap::default(),
            values: Vec::new(),
            max_total_states,
        }
    }

    fn slot(&mut self, value: ValueId, facts: FactsId) -> Option<usize> {
        if let Some(&existing) = self.slots.get(&(value, facts)) {
            return Some(existing);
        }
        let count_for_value = self.states_per_value.get(&value).copied().unwrap_or(0);
        if self.values.len() >= self.max_total_states || count_for_value >= MAX_STATES_PER_VALUE {
            return None;
        }
        let next = self.values.len();
        self.slots.extend([((value, facts), next)]);
        self.states_per_value.extend([(value, count_for_value + 1)]);
        self.values.push(PathValue {
            value,
            facts,
            rule: Rule::Settled(self.map.state(value)),
            state: Provenance::Unvisited,
        });
        Some(next)
    }

    fn follow_single(&mut self, value: ValueId, facts: FactsId) -> Rule {
        let settled = self.map.state(value);
        if settled != Provenance::Ambiguous {
            return Rule::Settled(settled);
        }
        self.slot(value, facts)
            .map_or(Rule::Settled(Provenance::Ambiguous), |slot| Rule::JoinOf {
                base: Provenance::Unvisited,
                sources: vec![slot],
            })
    }

    fn rule_for(&mut self, value: ValueId, facts_id: FactsId) -> Rule {
        let settled = self.map.state(value);
        if settled != Provenance::Ambiguous {
            return Rule::Settled(settled);
        }
        let graph = &self.map.graph;
        let facts = Rc::clone(&self.interner.facts[facts_id.0]);
        match graph.op(value) {
            None => Rule::Settled(settled),
            Some(IrOp::Phi { incoming }) => {
                let Some(join) = graph.node_of_value(value) else {
                    return Rule::Settled(settled);
                };
                let mut base = Provenance::Unvisited;
                let mut sources = Vec::with_capacity(incoming.len());
                for &(pred, source) in incoming {
                    if graph.node_of_block(pred).is_some()
                        && let Some(entering) = facts.on_entry(graph, join, pred)
                    {
                        let source_settled = self.map.state(source);
                        if source_settled == Provenance::Ambiguous {
                            let entering = self.interner.intern(entering);
                            let Some(slot) = self.slot(source, entering) else {
                                return Rule::Settled(Provenance::Ambiguous);
                            };
                            sources.push(slot);
                        } else {
                            base = base.join(source_settled);
                        }
                    }
                }
                if sources.is_empty() {
                    Rule::Settled(base)
                } else {
                    Rule::JoinOf { base, sources }
                }
            }
            Some(&IrOp::Select { cond, if_true, .. }) if facts.lanes.imply(graph, cond) => {
                self.follow_single(if_true, facts_id)
            }
            Some(&IrOp::Select {
                cond,
                if_true,
                if_false,
            }) => {
                let true_branch = unwrap_select_branch(graph, if_true, cond, true);
                let false_branch = unwrap_select_branch(graph, if_false, cond, false);
                let true_facts = self.interner.intern(facts.and_active_lanes(graph, cond));
                let mut base = Provenance::Unvisited;
                let mut sources = Vec::with_capacity(2);
                for (branch, branch_facts) in [(true_branch, true_facts), (false_branch, facts_id)]
                {
                    let branch_settled = self.map.state(branch);
                    if branch_settled == Provenance::Ambiguous {
                        let Some(slot) = self.slot(branch, branch_facts) else {
                            return Rule::Settled(Provenance::Ambiguous);
                        };
                        sources.push(slot);
                    } else {
                        base = base.join(branch_settled);
                    }
                }
                if sources.is_empty() {
                    Rule::Settled(base)
                } else {
                    Rule::JoinOf { base, sources }
                }
            }
            Some(IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args,
            }) if let [source, active] = args[..] => {
                let selected = facts.with_active_lanes(graph, active);
                let selected = self.interner.intern(selected);
                self.follow_single(source, selected)
            }
            Some(IrOp::Subgroup { op, args }) if forwards_source_lane(*op) => {
                let Some(&source) = args.first() else {
                    return Rule::Settled(Provenance::Foreign);
                };
                let cross_lane = self.interner.intern(facts.without_lanes());
                self.follow_single(source, cross_lane)
            }
            Some(op) => {
                let mut operands = Vec::new();
                op.visit_uses(&mut |used| {
                    if self.map.state(used) == Provenance::Ambiguous {
                        operands.push(used);
                    }
                });
                let resolved = operands
                    .into_iter()
                    .filter_map(|used| self.slot(used, facts_id).map(|slot| (used, slot)))
                    .collect();
                Rule::TransferOf(resolved)
            }
        }
    }

    fn evaluate(&self, path_value: &PathValue) -> Provenance {
        match &path_value.rule {
            Rule::Settled(settled) => *settled,
            Rule::JoinOf { base, sources } => sources.iter().fold(*base, |joined, &source| {
                joined.join(self.values[source].state)
            }),
            Rule::TransferOf(operands) => {
                self.map
                    .graph
                    .inst(path_value.value)
                    .map_or(Provenance::Ambiguous, |inst| {
                        self.map.transfer(path_value.value, inst, |used| {
                            let settled = self.map.state(used);
                            if settled != Provenance::Ambiguous {
                                return settled;
                            }
                            operands
                                .iter()
                                .find(|&&(operand, _)| operand == used)
                                .map_or(Provenance::Ambiguous, |&(_, slot)| self.values[slot].state)
                        })
                    })
            }
        }
    }

    fn solve_added_values(&mut self, first_added: usize) {
        let mut expanded = first_added;
        while let Some(&PathValue { value, facts, .. }) = self.values.get(expanded) {
            self.values[expanded].rule = self.rule_for(value, facts);
            expanded += 1;
        }
        let mut descent = LowestByteDescent::over(self.values.len() - first_added);
        let mut changed = true;
        while changed {
            changed = false;
            for slot in (first_added..self.values.len()).rev() {
                let previous = self.values[slot].state;
                let next = descent.advance(previous, self.evaluate(&self.values[slot]), |byte| {
                    self.map.data_floor(byte)
                });
                if next != previous {
                    self.values[slot].state = next;
                    changed = true;
                }
            }
            descent.finish_round();
        }
    }

    pub(crate) fn resolve(
        &mut self,
        node: usize,
        addr: ValueId,
        lane_predicate: Option<ValueId>,
    ) -> Provenance {
        let settled = self.map.state(addr);
        if settled != Provenance::Ambiguous {
            return settled;
        }
        let facts = self
            .interner
            .intern(PathFacts::at_node(&self.map.graph, node, lane_predicate));
        let first_added = self.values.len();
        let Some(root) = self.slot(addr, facts) else {
            return Provenance::Ambiguous;
        };
        self.solve_added_values(first_added);
        self.values[root].state
    }
}
