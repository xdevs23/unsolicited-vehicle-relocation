// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, IrModule, IrOp, IrType, ScalarType, ValueId};

use crate::ir_dce::{is_side_effecting, val_idx};
use crate::ir_select_fold::ValueGraph;
use crate::ssa_rewrite::map_uses_in_op;

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Guard {
    Unused,
    Pred(Vec<ValueId>),
    Unguarded,
}

const fn is_float_type(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
            | IrType::Vector {
                scalar: ScalarType::F16 | ScalarType::F32 | ScalarType::F64,
                ..
            }
    )
}

const fn is_pure_lane_local(result_type: IrType, op: &IrOp) -> bool {
    match op {
        IrOp::Const { .. }
        | IrOp::Unary { .. }
        | IrOp::Fma { .. }
        | IrOp::BitFieldExtract { .. }
        | IrOp::BitFieldInsert { .. }
        | IrOp::Compare { .. }
        | IrOp::Select { .. }
        | IrOp::Bitcast { .. }
        | IrOp::Construct { .. }
        | IrOp::Extract { .. }
        | IrOp::Insert { .. } => true,
        IrOp::Convert { .. } => is_float_type(result_type),
        IrOp::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
        _ => false,
    }
}

fn insert_pred(graph: &ValueGraph, preds: &mut Vec<ValueId>, cand: ValueId) {
    if preds.iter().any(|&p| graph.implies_true(p, cand)) {
        return;
    }
    preds.retain(|&p| !graph.implies_true(cand, p));
    let pos = preds.partition_point(|&p| p < cand);
    preds.insert(pos, cand);
}

fn pred_guard(graph: &ValueGraph, pred: ValueId) -> Guard {
    match graph.const_bool(pred) {
        Some(true) => Guard::Unguarded,
        Some(false) => Guard::Unused,
        None => Guard::Pred(vec![pred]),
    }
}

fn join_guard(graph: &ValueGraph, a: &Guard, b: &Guard) -> Guard {
    match (a, b) {
        (Guard::Unused, x) | (x, Guard::Unused) => x.clone(),
        (Guard::Unguarded, _) | (_, Guard::Unguarded) => Guard::Unguarded,
        (Guard::Pred(pa), Guard::Pred(pb)) => {
            if pa == pb {
                return Guard::Pred(pa.clone());
            }
            let mut out = Vec::new();
            for &a_p in pa {
                for &b_p in pb {
                    if let Some(common) = graph.join_pred(a_p, b_p) {
                        insert_pred(graph, &mut out, common);
                    }
                }
            }
            if out.is_empty() {
                Guard::Unguarded
            } else {
                Guard::Pred(out)
            }
        }
    }
}

fn strengthen_guard(graph: &ValueGraph, base: &Guard, cond: ValueId) -> Guard {
    match (base, pred_guard(graph, cond)) {
        (Guard::Unused, _) | (_, Guard::Unused) => Guard::Unused,
        (Guard::Unguarded, g) => g,
        (Guard::Pred(gp), Guard::Unguarded) => Guard::Pred(gp.clone()),
        (Guard::Pred(gp), Guard::Pred(gc)) => {
            let mut merged = gp.clone();
            for p in gc {
                insert_pred(graph, &mut merged, p);
            }
            Guard::Pred(merged)
        }
    }
}

fn push_guard(
    graph: &ValueGraph,
    val: ValueId,
    incoming: &Guard,
    guards: &mut [Guard],
    worklist: &mut Vec<ValueId>,
) {
    let Some(idx) = val_idx(val) else {
        return;
    };
    let Some(slot) = guards.get_mut(idx) else {
        return;
    };
    let next = join_guard(graph, slot, incoming);
    if next != *slot {
        *slot = next;
        worklist.push(val);
    }
}

pub(crate) fn compute_demand_guards(module: &IrModule, graph: &ValueGraph) -> Vec<Guard> {
    let mut guards = vec![Guard::Unused; graph.def_loc.len()];
    let mut worklist: Vec<ValueId> = Vec::new();

    for inst in module.blocks.iter().flat_map(|b| &b.instructions) {
        if is_side_effecting(&inst.op) {
            inst.op.visit_uses(&mut |u| {
                push_guard(graph, u, &Guard::Unguarded, &mut guards, &mut worklist);
            });
        }
    }

    while let Some(val) = worklist.pop() {
        let Some(idx) = val_idx(val) else {
            continue;
        };
        let Some(g) = guards.get(idx).cloned() else {
            continue;
        };
        let Some((b_idx, i_idx)) = graph.def_loc.get(idx).copied().flatten() else {
            continue;
        };
        let inst = &module.blocks[b_idx].instructions[i_idx];
        if is_side_effecting(&inst.op) {
            continue;
        }
        propagate_inst_guard(
            graph,
            inst.result_type,
            &inst.op,
            &g,
            &mut guards,
            &mut worklist,
        );
    }

    guards
}

fn propagate_inst_guard(
    graph: &ValueGraph,
    ty: IrType,
    op: &IrOp,
    g: &Guard,
    guards: &mut [Guard],
    worklist: &mut Vec<ValueId>,
) {
    match op {
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if !graph.is_scalar_bool(*cond) {
                push_guard(graph, *cond, &Guard::Unguarded, guards, worklist);
                push_guard(graph, *if_true, &Guard::Unguarded, guards, worklist);
                push_guard(graph, *if_false, &Guard::Unguarded, guards, worklist);
                return;
            }
            if let Guard::Pred(gp) = g {
                if gp.iter().any(|&p| graph.implies_true(p, *cond)) {
                    push_guard(graph, *if_true, g, guards, worklist);
                    return;
                }
                if gp.iter().any(|&p| graph.implies_false(p, *cond)) {
                    push_guard(graph, *if_false, g, guards, worklist);
                    return;
                }
            }
            push_guard(graph, *cond, g, guards, worklist);
            let true_g = strengthen_guard(graph, g, *cond);
            push_guard(graph, *if_true, &true_g, guards, worklist);
            push_guard(graph, *if_false, g, guards, worklist);
        }
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } if ty == IrType::Scalar(ScalarType::Bool) => {
            if let Some((cond_side, other_side)) = graph.ordered_bool_pair(*lhs, *rhs) {
                push_guard(graph, cond_side, g, guards, worklist);
                let other_g = strengthen_guard(graph, g, cond_side);
                push_guard(graph, other_side, &other_g, guards, worklist);
            } else {
                push_guard(graph, *lhs, g, guards, worklist);
                push_guard(graph, *rhs, g, guards, worklist);
            }
        }
        IrOp::Binary {
            op: BinaryOp::BitOr,
            lhs,
            rhs,
        } if ty == IrType::Scalar(ScalarType::Bool) => {
            if let Some((cond_side, other_side)) = graph.ordered_bool_pair(*lhs, *rhs)
                && let Some(inner) = graph.bool_not_of(cond_side)
            {
                push_guard(graph, cond_side, g, guards, worklist);
                let other_g = strengthen_guard(graph, g, inner);
                push_guard(graph, other_side, &other_g, guards, worklist);
            } else {
                push_guard(graph, *lhs, g, guards, worklist);
                push_guard(graph, *rhs, g, guards, worklist);
            }
        }
        pure if is_pure_lane_local(ty, pure) => {
            pure.visit_uses(&mut |u| push_guard(graph, u, g, guards, worklist));
        }
        other => {
            other.visit_uses(&mut |u| push_guard(graph, u, &Guard::Unguarded, guards, worklist));
        }
    }
}

fn rewrite_bool_pair(
    graph: &ValueGraph,
    lhs: &mut ValueId,
    rhs: &mut ValueId,
    g: &Guard,
    is_or: bool,
) -> bool {
    let Some((cond_side, _)) = graph.ordered_bool_pair(*lhs, *rhs) else {
        let nl = graph.unwrap_under_guard(*lhs, g);
        let nr = graph.unwrap_under_guard(*rhs, g);
        let changed = nl != *lhs || nr != *rhs;
        *lhs = nl;
        *rhs = nr;
        return changed;
    };
    let extra_pred = if is_or {
        graph.bool_not_of(cond_side)
    } else {
        Some(cond_side)
    };
    let (cond_slot, other_slot) = if cond_side == *lhs {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let new_cond = graph.unwrap_under_guard(*cond_slot, g);
    let other_guard = extra_pred.map_or_else(|| g.clone(), |p| strengthen_guard(graph, g, p));
    let new_other = graph.unwrap_under_guard(*other_slot, &other_guard);
    let changed = new_cond != *cond_slot || new_other != *other_slot;
    *cond_slot = new_cond;
    *other_slot = new_other;
    changed
}

pub(crate) fn rewrite_guarded_uses(
    module: &mut IrModule,
    graph: &ValueGraph,
    guards: &[Guard],
) -> bool {
    let mut changed = false;
    for inst in module.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
        if is_side_effecting(&inst.op) {
            continue;
        }
        let Some(res) = inst.result else {
            continue;
        };
        let Some(g) = val_idx(res).and_then(|i| guards.get(i)) else {
            continue;
        };
        if *g == Guard::Unused {
            continue;
        }
        let ty = inst.result_type;
        match &mut inst.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                if !graph.is_scalar_bool(*cond) {
                    continue;
                }
                let orig_cond = *cond;
                let new_cond = graph.unwrap_under_guard(*cond, g);
                let true_guard = strengthen_guard(graph, g, orig_cond);
                let new_t = graph.unwrap_under_guard(*if_true, &true_guard);
                let new_f =
                    graph.unwrap_under_neg_pred(graph.unwrap_under_guard(*if_false, g), orig_cond);
                if new_cond != *cond || new_t != *if_true || new_f != *if_false {
                    *cond = new_cond;
                    *if_true = new_t;
                    *if_false = new_f;
                    changed = true;
                }
            }
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } if ty == IrType::Scalar(ScalarType::Bool) => {
                if rewrite_bool_pair(graph, lhs, rhs, g, false) {
                    changed = true;
                }
            }
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            } if ty == IrType::Scalar(ScalarType::Bool) => {
                if rewrite_bool_pair(graph, lhs, rhs, g, true) {
                    changed = true;
                }
            }
            op if is_pure_lane_local(ty, op) => {
                if matches!(g, Guard::Pred(_)) {
                    map_uses_in_op(op, &mut |u| {
                        let next = graph.unwrap_under_guard(*u, g);
                        if next != *u {
                            *u = next;
                            changed = true;
                        }
                    });
                }
            }
            _ => {}
        }
    }
    changed
}
