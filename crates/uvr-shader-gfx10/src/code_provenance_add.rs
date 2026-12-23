// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrInst, IrOp, IrType, ScalarType, SubgroupOp, ValueId,
};

use crate::dense_val::DenseValSet;
use crate::lane_mask::tested_lane_mask;
use crate::ssa_graph::SsaGraph;

const MAX_NONNEG_U32_SHIFT: u64 = 30;

fn carry_add_from_compare(graph: &SsaGraph<'_>, id: ValueId) -> Option<ValueId> {
    let &IrOp::Compare {
        predicate: ComparePredicate::Lt,
        lhs: low_add,
        rhs: low_lhs,
    } = graph.op(id)?
    else {
        return None;
    };
    let inst = graph.inst(low_add)?;
    match inst.op {
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            ..
        } if inst.result_type == IrType::Scalar(ScalarType::U32) && lhs == low_lhs => Some(low_add),
        _ => None,
    }
}

fn carry_add_from_ballot_arg(graph: &SsaGraph<'_>, id: ValueId) -> Option<ValueId> {
    if let Some(low_add) = carry_add_from_compare(graph, id) {
        return Some(low_add);
    }
    if let Some(&IrOp::Binary {
        op: BinaryOp::BitAnd,
        lhs,
        rhs,
    }) = graph.op(id)
    {
        return carry_add_from_compare(graph, lhs).or_else(|| carry_add_from_compare(graph, rhs));
    }
    None
}

fn carry_add_from_mask(graph: &SsaGraph<'_>, id: ValueId) -> Option<ValueId> {
    match graph.op(id)? {
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            args,
        } => carry_add_from_ballot_arg(graph, *args.first()?),
        &IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => carry_add_from_mask(graph, lhs).or_else(|| carry_add_from_mask(graph, rhs)),
        &IrOp::Convert { value } => carry_add_from_mask(graph, value),
        _ => None,
    }
}

fn carry_u32_source(graph: &SsaGraph<'_>, id: ValueId) -> Option<ValueId> {
    let &IrOp::Select {
        cond,
        if_true,
        if_false,
    } = graph.op(id)?
    else {
        return None;
    };
    if graph.const_bits(if_true) != Some(1) || graph.const_bits(if_false) != Some(0) {
        return None;
    }
    carry_add_from_compare(graph, cond)
        .or_else(|| tested_lane_mask(graph, cond).and_then(|mask| carry_add_from_mask(graph, mask)))
}

fn const_shift_amount(graph: &SsaGraph<'_>, id: ValueId) -> Option<u64> {
    match *graph.op(id)? {
        IrOp::Const { bits } => Some(bits),
        IrOp::Convert { value } => const_shift_amount(graph, value),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => Some(const_shift_amount(graph, lhs)? & const_shift_amount(graph, rhs)?),
        _ => None,
    }
}

fn is_zero_u32_or_select_of_zero(graph: &SsaGraph<'_>, id: ValueId, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    if graph.const_bits(id) == Some(0) {
        return true;
    }
    match graph.op(id) {
        Some(&IrOp::Convert { value } | &IrOp::Bitcast { value }) => {
            is_zero_u32_or_select_of_zero(graph, value, depth + 1)
        }
        Some(&IrOp::Select {
            if_true, if_false, ..
        }) => {
            is_zero_u32_or_select_of_zero(graph, if_true, depth + 1)
                && is_zero_u32_or_select_of_zero(graph, if_false, depth + 1)
        }
        _ => false,
    }
}

fn is_zero_high_shift(graph: &SsaGraph<'_>, id: ValueId) -> bool {
    matches!(
        graph.op(id),
        Some(&IrOp::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        }) if graph.const_bits(rhs) == Some(u64::from(u32::BITS))
            && is_zero_u32_or_select_of_zero(graph, lhs, 0)
    )
}

fn is_zero_extended_u32_to_u64(graph: &SsaGraph<'_>, id: ValueId) -> bool {
    match graph.op(id) {
        Some(&IrOp::Convert { value }) => graph
            .inst(value)
            .is_some_and(|inst| inst.result_type == IrType::Scalar(ScalarType::U32)),
        Some(&IrOp::Binary {
            op: BinaryOp::BitOr,
            lhs,
            rhs,
        }) => {
            (is_zero_extended_u32_to_u64(graph, lhs) && is_zero_high_shift(graph, rhs))
                || (is_zero_extended_u32_to_u64(graph, rhs) && is_zero_high_shift(graph, lhs))
        }
        _ => false,
    }
}

fn is_nonneg_shifted_u64_hi(graph: &SsaGraph<'_>, id: ValueId) -> bool {
    let Some(&IrOp::Convert { value: shifted_hi }) = graph.op(id) else {
        return false;
    };
    let Some(&IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: shifted,
        rhs: shift32,
    }) = graph.op(shifted_hi)
    else {
        return false;
    };
    if graph.const_bits(shift32) != Some(u64::from(u32::BITS)) {
        return false;
    }
    let Some(&IrOp::Binary {
        op: BinaryOp::Shl,
        lhs: base,
        rhs: shift,
    }) = graph.op(shifted)
    else {
        return false;
    };
    const_shift_amount(graph, shift).is_some_and(|amount| amount <= MAX_NONNEG_U32_SHIFT)
        && is_zero_extended_u32_to_u64(graph, base)
}

fn is_nonneg_hi_addend(graph: &SsaGraph<'_>, id: ValueId, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    if graph.const_bits(id) == Some(0) || is_nonneg_shifted_u64_hi(graph, id) {
        return true;
    }
    match graph.op(id) {
        Some(&IrOp::Select {
            if_true, if_false, ..
        }) => {
            is_nonneg_hi_addend(graph, if_true, depth + 1)
                && is_nonneg_hi_addend(graph, if_false, depth + 1)
        }
        _ => false,
    }
}

fn compute_nonneg_high_words(graph: &SsaGraph<'_>) -> DenseValSet {
    let instructions: Vec<(ValueId, &IrInst)> = graph
        .instructions()
        .filter_map(|inst| Some((inst.result?, inst)))
        .collect();
    let mut nonneg = DenseValSet::default();
    let mut changed = true;
    while changed {
        changed = false;
        for &(id, inst) in &instructions {
            if nonneg.contains(id) {
                continue;
            }
            let qualifies = match &inst.op {
                IrOp::Const { bits: 0 } => true,
                _ if is_nonneg_shifted_u64_hi(graph, id) => true,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs,
                    rhs,
                } => {
                    (nonneg.contains(*lhs)
                        && (nonneg.contains(*rhs) || carry_u32_source(graph, *rhs).is_some()))
                        || (nonneg.contains(*rhs) && carry_u32_source(graph, *lhs).is_some())
                }
                IrOp::Select {
                    if_true, if_false, ..
                } => nonneg.contains(*if_true) && nonneg.contains(*if_false),
                IrOp::Phi { incoming } => {
                    !incoming.is_empty()
                        && incoming.iter().all(|&(_, value)| nonneg.contains(value))
                }
                IrOp::Bitcast { value } | IrOp::Convert { value }
                    if inst.result_type == IrType::Scalar(ScalarType::U32) =>
                {
                    nonneg.contains(*value)
                }
                IrOp::Subgroup {
                    op: SubgroupOp::BroadcastFirst,
                    args,
                } => args.first().is_some_and(|&v| nonneg.contains(v)),
                _ => false,
            };
            if qualifies {
                nonneg.insert(id);
                changed = true;
            }
        }
    }
    nonneg
}

fn is_nonneg_hi_step(graph: &SsaGraph<'_>, nonneg: &DenseValSet, step1_hi: ValueId) -> bool {
    let Some(&IrOp::Binary {
        op: BinaryOp::Add,
        lhs,
        rhs,
    }) = graph.op(step1_hi)
    else {
        return false;
    };
    (is_nonneg_hi_addend(graph, lhs, 0) && nonneg.contains(rhs))
        || (is_nonneg_hi_addend(graph, rhs, 0) && nonneg.contains(lhs))
}

pub(crate) fn compute_unsigned_carry_adds(graph: &SsaGraph<'_>) -> DenseValSet {
    let nonneg = compute_nonneg_high_words(graph);
    let mut with_nonneg_hi = DenseValSet::default();
    let mut with_other_hi = DenseValSet::default();
    for inst in graph.instructions() {
        let IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } = inst.op
        else {
            continue;
        };
        let Some((step1_hi, low_add)) = carry_u32_source(graph, rhs)
            .map(|low| (lhs, low))
            .or_else(|| carry_u32_source(graph, lhs).map(|low| (rhs, low)))
        else {
            continue;
        };
        if is_nonneg_hi_step(graph, &nonneg, step1_hi) {
            with_nonneg_hi.insert(low_add);
        } else {
            with_other_hi.insert(low_add);
        }
    }
    let mut unsigned_adds = DenseValSet::default();
    for inst in graph.instructions() {
        if let Some(id) = inst.result
            && with_nonneg_hi.contains(id)
            && !with_other_hi.contains(id)
        {
            unsigned_adds.insert(id);
        }
    }
    unsigned_adds
}
