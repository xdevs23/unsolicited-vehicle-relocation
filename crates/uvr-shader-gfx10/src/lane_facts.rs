// SPDX-License-Identifier: MIT

use std::rc::Rc;

use rustc_hash::FxHashMap;
use uvr_shader_core::{BlockId, ValueId};

use crate::lane_logic::{Clause, ClauseId, LaneLogic};

#[derive(Debug, Clone, Copy)]
struct OpenChoice {
    sides: [ClauseId; 2],
    truth: bool,
}

impl OpenChoice {
    fn of_clause(clause: Clause<ClauseId>, truth: bool) -> Option<Self> {
        match clause {
            Clause::Both(sides) if !truth => Some(Self { sides, truth }),
            Clause::Either(sides) if truth => Some(Self { sides, truth }),
            _ => None,
        }
    }
}

enum Evaluation {
    Settled(Option<bool>),
    Needs([Option<ClauseId>; 2]),
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LaneFacts {
    known: FxHashMap<ClauseId, bool>,
    open_choices: Vec<OpenChoice>,
}

impl PartialEq for LaneFacts {
    fn eq(&self, other: &Self) -> bool {
        self.known == other.known
    }
}

impl Eq for LaneFacts {}

impl LaneFacts {
    fn evaluate(
        &self,
        clause: Clause<ClauseId>,
        settled: &FxHashMap<ClauseId, Option<bool>>,
    ) -> Evaluation {
        let read = |id: ClauseId| match self.known.get(&id) {
            Some(&truth) => Some(Some(truth)),
            None => settled.get(&id).copied(),
        };
        match clause {
            Clause::Known(truth) => Evaluation::Settled(Some(truth)),
            Clause::Opaque(_) => Evaluation::Settled(None),
            Clause::Same(inner) | Clause::Not(inner) => match read(inner) {
                Some(truth) => Evaluation::Settled(
                    truth.map(|truth| truth == matches!(clause, Clause::Same(_))),
                ),
                None => Evaluation::Needs([Some(inner), None]),
            },
            Clause::Both(sides) | Clause::Either(sides) | Clause::BothClear(sides) => {
                let decisive = !matches!(clause, Clause::Both(_));
                let truths = sides.map(read);
                let joined = if truths.contains(&Some(Some(decisive))) {
                    Some(decisive)
                } else if let [Some(lhs), Some(rhs)] = truths {
                    lhs.and(rhs)
                } else {
                    let [lhs, rhs] = sides;
                    let unless_read = |id: ClauseId| read(id).is_none().then_some(id);
                    return Evaluation::Needs([unless_read(lhs), unless_read(rhs)]);
                };
                Evaluation::Settled(match clause {
                    Clause::BothClear(_) => joined.filter(|&any_set| any_set).map(|_| false),
                    _ => joined,
                })
            }
        }
    }

    fn holds_with_memo(
        &self,
        logic: &LaneLogic<'_, '_>,
        root: ClauseId,
        settled: &mut FxHashMap<ClauseId, Option<bool>>,
    ) -> Option<bool> {
        if let Some(&truth) = self.known.get(&root) {
            return Some(truth);
        }
        if let Some(&truth) = settled.get(&root) {
            return truth;
        }
        let mut pending = vec![root];
        while let Some(&id) = pending.last() {
            if self.known.contains_key(&id) || settled.contains_key(&id) {
                pending.truncate(pending.len() - 1);
                continue;
            }
            match self.evaluate(logic.clause(id), settled) {
                Evaluation::Needs(operands) => pending.extend(operands.into_iter().flatten()),
                Evaluation::Settled(truth) => {
                    settled.extend([(id, truth)]);
                    pending.truncate(pending.len() - 1);
                }
            }
        }
        settled.get(&root).copied().flatten()
    }

    fn propagate(
        &mut self,
        logic: &LaneLogic<'_, '_>,
        pending: &mut Vec<(ClauseId, bool)>,
    ) -> Option<bool> {
        let mut added = false;
        while let Some((id, truth)) = pending.pop() {
            if let Some(&known) = self.known.get(&id) {
                if known != truth {
                    return None;
                }
                continue;
            }
            self.known.extend([(id, truth)]);
            added = true;
            let clause = logic.clause(id);
            self.open_choices
                .extend(OpenChoice::of_clause(clause, truth));
            match clause {
                Clause::Known(known) if known != truth => return None,
                Clause::Same(inner) => pending.push((inner, truth)),
                Clause::Not(inner) => pending.push((inner, !truth)),
                Clause::Both(sides) if truth => pending.extend(sides.map(|side| (side, true))),
                Clause::Either(sides) if !truth => {
                    pending.extend(sides.map(|side| (side, false)));
                }
                Clause::BothClear(sides) if truth => {
                    pending.extend(sides.map(|side| (side, false)));
                }
                _ => {}
            }
        }
        Some(added)
    }

    pub(crate) fn assume(
        &mut self,
        logic: &LaneLogic<'_, '_>,
        assumptions: impl IntoIterator<Item = (ClauseId, bool)>,
    ) -> bool {
        let mut pending: Vec<(ClauseId, bool)> = assumptions.into_iter().collect();
        while !pending.is_empty() {
            let Some(added) = self.propagate(logic, &mut pending) else {
                return false;
            };
            if !added || self.open_choices.is_empty() {
                break;
            }
            let mut settled: FxHashMap<ClauseId, Option<bool>> = FxHashMap::default();
            let mut choices = std::mem::take(&mut self.open_choices);
            let mut contradiction = false;
            choices.retain(|&OpenChoice { sides, truth, .. }| {
                if contradiction {
                    return false;
                }
                let [lhs, rhs] = sides.map(|side| self.holds_with_memo(logic, side, &mut settled));
                if lhs == Some(truth) || rhs == Some(truth) {
                    return false;
                }
                if lhs.is_some() && rhs.is_some() {
                    contradiction = true;
                    return false;
                }
                let forced = if lhs.is_some() {
                    Some(sides[1])
                } else {
                    rhs.map(|_| sides[0])
                };
                pending.extend(forced.map(|side| (side, truth)));
                forced.is_none()
            });
            self.open_choices = choices;
            if contradiction {
                return false;
            }
        }
        true
    }

    pub(crate) fn assuming(
        this: &Rc<Self>,
        logic: &mut LaneLogic<'_, '_>,
        condition: ValueId,
        truth: bool,
    ) -> Option<Rc<Self>> {
        let condition = logic.truth_of(condition);
        if let Some(&known) = this.known.get(&condition) {
            return (known == truth).then(|| Rc::clone(this));
        }
        let mut facts = (**this).clone();
        facts
            .assume(logic, [(condition, truth)])
            .then(|| Rc::new(facts))
    }

    pub(crate) fn on_entry(
        this: &Rc<Self>,
        logic: &mut LaneLogic<'_, '_>,
        join: usize,
        from: BlockId,
    ) -> Option<Rc<Self>> {
        let mut translated = Vec::with_capacity(this.known.len());
        let mut unchanged = true;
        for (&id, &truth) in &this.known {
            match logic.on_entry(id, join, from) {
                Some(entry) => {
                    unchanged &= entry == id;
                    translated.push((entry, truth));
                }
                None => unchanged = false,
            }
        }
        let entry_outcomes = logic.entry_outcome_clauses(join, from);
        if unchanged {
            let mut all_known = true;
            for &(cid, truth) in entry_outcomes {
                match this.known.get(&cid) {
                    Some(&known) if known == truth => {}
                    Some(_) => return None,
                    None => all_known = false,
                }
            }
            if all_known {
                return Some(Rc::clone(this));
            }
        }
        translated.extend_from_slice(entry_outcomes);
        let mut entering = Self::default();
        entering
            .assume(logic, translated)
            .then(|| Rc::new(entering))
    }

    pub(crate) fn keep_common(&mut self, logic: &LaneLogic<'_, '_>, other: &Self) -> bool {
        let before = self.known.len();
        self.known
            .retain(|id, truth| other.known.get(id) == Some(truth));
        if self.known.len() == before {
            return false;
        }
        self.open_choices = self
            .known
            .iter()
            .filter_map(|(&id, &truth)| OpenChoice::of_clause(logic.clause(id), truth))
            .collect();
        true
    }
}
