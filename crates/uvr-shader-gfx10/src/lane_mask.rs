// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, SubgroupOp, ValueId,
};

use crate::ssa_graph::SsaGraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum WordPart {
    Low,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct MaskWord {
    value: ValueId,
    part: WordPart,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub(crate) struct ActiveLanes {
    supersets_by_word: Vec<Vec<MaskWord>>,
}

fn shifts_out_word(graph: &SsaGraph<'_>, shift: ValueId) -> bool {
    graph.const_bits(shift) == Some(u64::from(u32::BITS))
}

fn mask_word(graph: &SsaGraph<'_>, value: ValueId, part: WordPart) -> MaskWord {
    let mut word = MaskWord { value, part };
    loop {
        let next = match (graph.op(word.value), word.part) {
            (Some(&IrOp::Convert { value }), WordPart::Low) => match graph.op(value) {
                Some(&IrOp::Binary {
                    op: BinaryOp::ShrLogical,
                    lhs,
                    rhs,
                }) if shifts_out_word(graph, rhs) => MaskWord {
                    value: lhs,
                    part: WordPart::High,
                },
                _ => MaskWord {
                    value,
                    part: WordPart::Low,
                },
            },
            (
                Some(&IrOp::Binary {
                    op: BinaryOp::BitOr,
                    lhs,
                    rhs,
                }),
                part,
            ) => match graph.op(rhs) {
                Some(&IrOp::Binary {
                    op: BinaryOp::Shl,
                    lhs: high,
                    rhs: shift,
                }) if shifts_out_word(graph, shift) => MaskWord {
                    value: if part == WordPart::Low { lhs } else { high },
                    part: WordPart::Low,
                },
                _ => return word,
            },
            _ => return word,
        };
        word = next;
    }
}

fn mask_words(graph: &SsaGraph<'_>, mask: ValueId) -> Vec<MaskWord> {
    let low = mask_word(graph, mask, WordPart::Low);
    let is_wide = graph
        .inst(mask)
        .is_some_and(|inst| inst.result_type == IrType::Scalar(ScalarType::U64));
    if is_wide {
        vec![low, mask_word(graph, mask, WordPart::High)]
    } else {
        vec![low]
    }
}

fn is_lane_id(graph: &SsaGraph<'_>, value: ValueId) -> bool {
    match graph.op(value) {
        Some(&IrOp::Convert { value }) => is_lane_id(graph, value),
        Some(IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        }) => true,
        _ => false,
    }
}

pub(crate) fn tested_lane_mask(graph: &SsaGraph<'_>, predicate: ValueId) -> Option<ValueId> {
    let &IrOp::Compare {
        predicate: ComparePredicate::Ne,
        lhs: lane_bit,
        rhs: zero,
    } = graph.op(predicate)?
    else {
        return None;
    };
    let &IrOp::Binary {
        op: BinaryOp::BitAnd,
        lhs: shifted,
        rhs: one,
    } = graph.op(lane_bit)?
    else {
        return None;
    };
    let &IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: mask,
        rhs: lane,
    } = graph.op(shifted)?
    else {
        return None;
    };
    (graph.const_bits(zero) == Some(0)
        && graph.const_bits(one) == Some(1)
        && is_lane_id(graph, lane))
    .then_some(mask)
}

fn is_subset(graph: &SsaGraph<'_>, subset: MaskWord, superset: MaskWord) -> bool {
    let mut visited: FxHashSet<MaskWord> = FxHashSet::default();
    let mut pending = vec![subset];
    while let Some(word) = pending.pop() {
        if word == superset {
            return true;
        }
        if !visited.insert(word) {
            continue;
        }
        if let Some(&IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        }) = graph.op(word.value)
        {
            pending.extend([lhs, rhs].map(|value| mask_word(graph, value, word.part)));
        }
    }
    false
}

fn covered_by(graph: &SsaGraph<'_>, supersets: &[MaskWord], target: MaskWord) -> bool {
    let mut visited: FxHashSet<MaskWord> = FxHashSet::default();
    let mut pending = vec![target];
    while let Some(word) = pending.pop() {
        if !visited.insert(word) || supersets.iter().any(|&known| is_subset(graph, known, word)) {
            continue;
        }
        let Some(&IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        }) = graph.op(word.value)
        else {
            return false;
        };
        pending.extend([lhs, rhs].map(|value| mask_word(graph, value, word.part)));
    }
    true
}

impl ActiveLanes {
    pub(crate) fn selected_by(graph: &SsaGraph<'_>, predicate: ValueId) -> Self {
        let mut lanes = Self::default();
        lanes.add_predicate(graph, predicate);
        lanes
    }

    pub(crate) fn and_predicate(&self, graph: &SsaGraph<'_>, predicate: ValueId) -> Self {
        let mut lanes = self.clone();
        lanes.add_predicate(graph, predicate);
        lanes
    }

    fn add_predicate(&mut self, graph: &SsaGraph<'_>, predicate: ValueId) {
        let mut pending = vec![predicate];
        while let Some(conjunct) = pending.pop() {
            if let Some(mask) = tested_lane_mask(graph, conjunct) {
                let words = mask_words(graph, mask);
                if self.supersets_by_word.len() < words.len() {
                    self.supersets_by_word.resize(words.len(), Vec::new());
                }
                for (supersets, word) in self.supersets_by_word.iter_mut().zip(words) {
                    supersets.push(word);
                    supersets.sort_unstable();
                    supersets.dedup();
                }
            } else if let Some(&IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            }) = graph.op(conjunct)
            {
                pending.extend([lhs, rhs]);
            }
        }
    }

    pub(crate) fn imply(&self, graph: &SsaGraph<'_>, condition: ValueId) -> bool {
        let mut pending = vec![condition];
        while let Some(conjunct) = pending.pop() {
            if let Some(mask) = tested_lane_mask(graph, conjunct) {
                let words = mask_words(graph, mask);
                let covered = words.len() == self.supersets_by_word.len()
                    && self
                        .supersets_by_word
                        .iter()
                        .zip(words)
                        .all(|(supersets, word)| covered_by(graph, supersets, word));
                if !covered {
                    return false;
                }
            } else if let Some(&IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            }) = graph.op(conjunct)
            {
                pending.extend([lhs, rhs]);
            } else {
                return false;
            }
        }
        true
    }

    pub(crate) fn on_entry(&self, graph: &SsaGraph<'_>, join: usize, from: BlockId) -> Self {
        let supersets_by_word = self
            .supersets_by_word
            .iter()
            .map(|supersets| {
                let mut entering = Vec::new();
                let mut visited: FxHashSet<MaskWord> = FxHashSet::default();
                let mut pending = supersets.clone();
                while let Some(word) = pending.pop() {
                    if !visited.insert(word) {
                        continue;
                    }
                    if let Some(value) = graph.value_on_entry(word.value, join, from) {
                        entering.push(mask_word(graph, value, word.part));
                    } else if let Some(&IrOp::Binary {
                        op: BinaryOp::BitAnd,
                        lhs,
                        rhs,
                    }) = graph.op(word.value)
                    {
                        pending.extend([lhs, rhs].map(|value| mask_word(graph, value, word.part)));
                    }
                }
                entering.sort_unstable();
                entering.dedup();
                entering
            })
            .collect();
        Self { supersets_by_word }
    }
}
