// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{BinaryOp, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId};

use crate::policy_scan::const_uint_value;
use crate::policy_scan_broadcast::{BroadcastScanGraph, WAVE32_LANE_COUNT};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ActiveMaskKind {
    Full64,
    Lo32,
    Hi32,
}

pub(crate) type ActiveMaskSet = BTreeSet<(ActiveMaskKind, ValueId)>;

fn match_u64_pair(
    graph: &BroadcastScanGraph<'_>,
    first: ValueId,
    second: ValueId,
) -> Option<(ValueId, ValueId)> {
    let zext_u32 = |id: ValueId| -> Option<ValueId> {
        let inst = graph.defs.get(&id)?;
        if inst.result_type != IrType::Scalar(ScalarType::U64) {
            return None;
        }
        match inst.op {
            IrOp::Convert { value }
                if graph.defs.get(&value)?.result_type == IrType::Scalar(ScalarType::U32) =>
            {
                Some(value)
            }
            _ => None,
        }
    };
    let check_pair = |lo_part: ValueId, hi_part: ValueId| -> Option<(ValueId, ValueId)> {
        let lo_val = zext_u32(lo_part)?;
        let (shift_lhs, shift_rhs) = graph.binary_operands(hi_part, BinaryOp::Shl)?;
        if const_uint_value(graph.const_ints, shift_rhs) != Some(WAVE32_LANE_COUNT) {
            return None;
        }
        let hi_val = zext_u32(shift_lhs)?;
        Some((lo_val, hi_val))
    };
    check_pair(first, second).or_else(|| check_pair(second, first))
}

fn mask_holds(
    graph: &BroadcastScanGraph<'_>,
    kind: ActiveMaskKind,
    id: ValueId,
    masks: &ActiveMaskSet,
    any_phi_edge: bool,
) -> bool {
    let has = |target_kind: ActiveMaskKind, val: ValueId| masks.contains(&(target_kind, val));
    let Some(&inst) = graph.defs.get(&id) else {
        return false;
    };
    match &inst.op {
        IrOp::Subgroup { op, .. } => *op == SubgroupOp::Ballot && kind != ActiveMaskKind::Hi32,
        IrOp::Const { bits: 0 } => true,
        IrOp::Bitcast { value } => has(kind, *value),
        IrOp::Convert { value } => {
            let src_ty = graph.defs.get(value).map(|def| def.result_type);
            match (kind, src_ty) {
                (ActiveMaskKind::Full64, Some(IrType::Scalar(ScalarType::U32))) => {
                    has(ActiveMaskKind::Lo32, *value)
                }
                (ActiveMaskKind::Lo32, Some(IrType::Scalar(ScalarType::U64 | ScalarType::I64))) => {
                    has(ActiveMaskKind::Full64, *value)
                }
                (ActiveMaskKind::Hi32, Some(IrType::Scalar(ScalarType::U64 | ScalarType::I64))) => {
                    graph
                        .binary_operands(*value, BinaryOp::ShrLogical)
                        .is_some_and(|(lhs, rhs)| {
                            const_uint_value(graph.const_ints, rhs) == Some(WAVE32_LANE_COUNT)
                                && has(ActiveMaskKind::Full64, lhs)
                        })
                }
                (
                    ActiveMaskKind::Lo32 | ActiveMaskKind::Hi32,
                    Some(IrType::Scalar(ScalarType::U32 | ScalarType::I32)),
                ) => has(kind, *value),
                _ => false,
            }
        }
        IrOp::Binary { op, lhs, rhs } => match op {
            BinaryOp::BitAnd => has(kind, *lhs) || has(kind, *rhs),
            BinaryOp::BitOr if kind == ActiveMaskKind::Full64 => {
                match match_u64_pair(graph, *lhs, *rhs) {
                    Some((lo_val, hi_val)) => {
                        has(ActiveMaskKind::Lo32, lo_val) && has(ActiveMaskKind::Hi32, hi_val)
                    }
                    None => has(kind, *lhs) && has(kind, *rhs),
                }
            }
            BinaryOp::BitOr | BinaryOp::BitXor => has(kind, *lhs) && has(kind, *rhs),
            _ => false,
        },
        IrOp::Select {
            if_true, if_false, ..
        } => has(kind, *if_true) && has(kind, *if_false),
        IrOp::Phi { incoming } if !incoming.is_empty() => {
            if any_phi_edge {
                incoming.iter().any(|&(_, val)| has(kind, val))
            } else {
                incoming.iter().all(|&(_, val)| has(kind, val))
            }
        }
        _ => false,
    }
}

pub(crate) fn solve_active_masks(
    graph: &BroadcastScanGraph<'_>,
    roots: &[ValueId],
) -> ActiveMaskSet {
    let mut worklist = roots.to_vec();
    let mut visited = BTreeSet::new();
    let mut candidates = ActiveMaskSet::new();
    while let Some(id) = worklist.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(&inst) = graph.defs.get(&id) else {
            continue;
        };
        match inst.result_type {
            IrType::Scalar(ScalarType::U64 | ScalarType::I64) => {
                candidates.extend([(ActiveMaskKind::Full64, id)]);
            }
            IrType::Scalar(ScalarType::U32 | ScalarType::I32) => {
                candidates.extend([(ActiveMaskKind::Lo32, id), (ActiveMaskKind::Hi32, id)]);
            }
            _ => {}
        }
        inst.op.visit_uses(&mut |used_id| worklist.push(used_id));
    }
    loop {
        let next: ActiveMaskSet = candidates
            .iter()
            .copied()
            .filter(|&(kind, id)| mask_holds(graph, kind, id, &candidates, false))
            .collect();
        if next.len() == candidates.len() {
            break;
        }
        candidates = next;
    }
    let mut grounded = ActiveMaskSet::new();
    loop {
        let newly_grounded: Vec<(ActiveMaskKind, ValueId)> = candidates
            .iter()
            .copied()
            .filter(|entry| {
                !grounded.contains(entry) && mask_holds(graph, entry.0, entry.1, &grounded, true)
            })
            .collect();
        if newly_grounded.is_empty() {
            return grounded;
        }
        grounded.extend(newly_grounded);
    }
}

fn find_lsb_operand(graph: &BroadcastScanGraph<'_>, id: ValueId) -> Option<ValueId> {
    match graph.defs.get(&id)?.op {
        IrOp::Unary {
            op: UnaryOp::FindLsb,
            value,
        } => Some(value),
        _ => None,
    }
}

pub(crate) fn is_active_lane_index(
    graph: &BroadcastScanGraph<'_>,
    lane: ValueId,
    masks: &ActiveMaskSet,
) -> bool {
    if let Some(low_mask) = find_lsb_operand(graph, lane) {
        return masks.contains(&(ActiveMaskKind::Lo32, low_mask));
    }
    let Some((low_cond, low_index, high_branch)) = graph.select_operands(lane) else {
        return false;
    };
    let Some(low_value) = find_lsb_operand(graph, low_index) else {
        return false;
    };
    if graph.compare_ne_zero_operand(low_cond) != Some(low_value)
        || !masks.contains(&(ActiveMaskKind::Lo32, low_value))
    {
        return false;
    }
    if const_uint_value(graph.const_ints, high_branch).is_some() {
        return true;
    }
    let Some((high_cond, high_add, fallback)) = graph.select_operands(high_branch) else {
        return false;
    };
    let Some((add_lhs, add_rhs)) = graph.binary_operands(high_add, BinaryOp::Add) else {
        return false;
    };
    let Some(high_lsb) = graph.other_operand_if_const(add_lhs, add_rhs, WAVE32_LANE_COUNT) else {
        return false;
    };
    let Some(high_value) = find_lsb_operand(graph, high_lsb) else {
        return false;
    };
    const_uint_value(graph.const_ints, fallback).is_some()
        && graph.compare_ne_zero_operand(high_cond) == Some(high_value)
        && masks.contains(&(ActiveMaskKind::Hi32, high_value))
}
