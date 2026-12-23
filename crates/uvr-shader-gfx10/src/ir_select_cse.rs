// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrInst, IrOp, IrType, ResourceRef, ScalarType, UnaryOp, ValueId,
};

use crate::ir_select_fold::ValueGraph;

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum CseOp {
    Const(u64),
    BufferStride {
        buffer: ResourceRef,
        fallback_stride: u32,
    },
    Unary {
        op: UnaryOp,
        value: ValueId,
    },
    Binary {
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Fma {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    BitFieldExtract {
        value: ValueId,
        offset: ValueId,
        count: ValueId,
        signed: bool,
    },
    BitFieldInsert {
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    Compare {
        predicate: ComparePredicate,
        lhs: ValueId,
        rhs: ValueId,
    },
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    Convert(ValueId),
    LoadCodeData(ValueId),
    Bitcast(ValueId),
    Construct(Vec<ValueId>),
    Extract {
        vector: ValueId,
        index: u32,
    },
    Insert {
        vector: ValueId,
        element: ValueId,
        index: u32,
    },
}

const fn is_int_scalar(scalar: ScalarType) -> bool {
    matches!(
        scalar,
        ScalarType::I16
            | ScalarType::U16
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::I64
            | ScalarType::U64
    )
}

const fn is_int_or_bool_scalar(scalar: ScalarType) -> bool {
    is_int_scalar(scalar) || matches!(scalar, ScalarType::Bool)
}

const fn all_ones_bits(scalar: ScalarType) -> Option<u64> {
    match scalar {
        ScalarType::Bool => Some(1),
        ScalarType::I16 | ScalarType::U16 => Some(0xFFFF),
        ScalarType::I32 | ScalarType::U32 => Some(0xFFFF_FFFF),
        ScalarType::I64 | ScalarType::U64 => Some(u64::MAX),
        ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => None,
    }
}

const fn order_pair(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a.0 <= b.0 { (a, b) } else { (b, a) }
}

fn binary_cse_op(ty: IrType, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> Option<CseOp> {
    if matches!(op, BinaryOp::Div | BinaryOp::Rem) {
        return None;
    }
    let commutative = matches!(ty, IrType::Scalar(s) if is_int_or_bool_scalar(s))
        && matches!(
            op,
            BinaryOp::Add
                | BinaryOp::Mul
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Min
                | BinaryOp::Max
        );
    let (l, r) = if commutative {
        order_pair(lhs, rhs)
    } else {
        (lhs, rhs)
    };
    Some(CseOp::Binary { op, lhs: l, rhs: r })
}

pub(crate) fn cse_key(ty: IrType, op: &IrOp) -> Option<(IrType, CseOp)> {
    let key = match op {
        IrOp::Const { bits } => CseOp::Const(*bits),
        IrOp::BufferStride {
            buffer,
            fallback_stride,
        } => CseOp::BufferStride {
            buffer: *buffer,
            fallback_stride: *fallback_stride,
        },
        IrOp::Unary { op, value } => CseOp::Unary {
            op: *op,
            value: *value,
        },
        IrOp::Binary { op, lhs, rhs } => binary_cse_op(ty, *op, *lhs, *rhs)?,
        IrOp::Fma { a, b, c } => CseOp::Fma {
            a: *a,
            b: *b,
            c: *c,
        },
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => CseOp::BitFieldExtract {
            value: *value,
            offset: *offset,
            count: *count,
            signed: *signed,
        },
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => CseOp::BitFieldInsert {
            base: *base,
            insert: *insert,
            offset: *offset,
            count: *count,
        },
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (l, r) = if matches!(predicate, ComparePredicate::Eq | ComparePredicate::Ne) {
                order_pair(*lhs, *rhs)
            } else {
                (*lhs, *rhs)
            };
            CseOp::Compare {
                predicate: *predicate,
                lhs: l,
                rhs: r,
            }
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => CseOp::Select {
            cond: *cond,
            if_true: *if_true,
            if_false: *if_false,
        },
        IrOp::Convert { value } => CseOp::Convert(*value),
        IrOp::LoadCodeData { byte_offset } => CseOp::LoadCodeData(*byte_offset),
        IrOp::Bitcast { value } => CseOp::Bitcast(*value),
        IrOp::Construct { elements } => CseOp::Construct(elements.clone()),
        IrOp::Extract { vector, index } => CseOp::Extract {
            vector: *vector,
            index: *index,
        },
        IrOp::Insert {
            vector,
            element,
            index,
        } => CseOp::Insert {
            vector: *vector,
            element: *element,
            index: *index,
        },
        _ => return None,
    };
    Some((ty, key))
}

pub(crate) enum SimplifyOutcome {
    Unchanged,
    Rewritten,
    Folded(ValueId),
}

fn simplify_select(
    graph: &ValueGraph,
    ty: IrType,
    cond: ValueId,
    if_true: &mut ValueId,
    if_false: &mut ValueId,
) -> SimplifyOutcome {
    let orig_t = *if_true;
    let orig_f = *if_false;
    if graph.is_scalar_bool(cond) {
        *if_true = graph.unwrap_under_pred(*if_true, cond);
        *if_false = graph.unwrap_under_neg_pred(*if_false, cond);
    }
    let changed = *if_true != orig_t || *if_false != orig_f;

    if *if_true == *if_false {
        return SimplifyOutcome::Folded(*if_true);
    }
    if graph.is_scalar_bool(cond) {
        if let Some(b) = graph.const_bool(cond) {
            return SimplifyOutcome::Folded(if b { *if_true } else { *if_false });
        }
        if let Some((q, t2, _)) = graph.select_of(*if_false)
            && *if_true == t2
            && graph.implies_true(cond, q)
        {
            return SimplifyOutcome::Folded(*if_false);
        }
        if let Some((q, _, f2)) = graph.select_of(*if_true)
            && *if_false == f2
            && graph.implies_true(q, cond)
        {
            return SimplifyOutcome::Folded(*if_true);
        }
        if ty == IrType::Scalar(ScalarType::Bool)
            && graph.const_bool(*if_true) == Some(true)
            && graph.const_bool(*if_false) == Some(false)
        {
            return SimplifyOutcome::Folded(cond);
        }
    }
    if changed {
        SimplifyOutcome::Rewritten
    } else {
        SimplifyOutcome::Unchanged
    }
}

fn simplify_binary(
    graph: &ValueGraph,
    ty: IrType,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> Option<ValueId> {
    let IrType::Scalar(scalar) = ty else {
        return None;
    };
    if !is_int_or_bool_scalar(scalar) {
        return None;
    }
    let l_bits = graph.const_bits(lhs, scalar);
    let r_bits = graph.const_bits(rhs, scalar);
    let is_zero = |b: Option<u64>| b == Some(0);
    let is_all_ones = |b: Option<u64>| match scalar {
        ScalarType::Bool => b.is_some_and(|v| v != 0),
        _ => all_ones_bits(scalar).is_some_and(|ones| b == Some(ones)),
    };

    match op {
        BinaryOp::Add if is_int_scalar(scalar) => {
            if is_zero(l_bits) {
                Some(rhs)
            } else if is_zero(r_bits) {
                Some(lhs)
            } else {
                None
            }
        }
        BinaryOp::Sub if is_int_scalar(scalar) && is_zero(r_bits) => Some(lhs),
        BinaryOp::Mul if is_int_scalar(scalar) => {
            if r_bits == Some(1) {
                Some(lhs)
            } else if l_bits == Some(1) {
                Some(rhs)
            } else {
                None
            }
        }
        BinaryOp::BitOr => {
            if lhs == rhs || is_zero(r_bits) || is_all_ones(l_bits) {
                Some(lhs)
            } else if is_zero(l_bits) || is_all_ones(r_bits) {
                Some(rhs)
            } else {
                None
            }
        }
        BinaryOp::BitAnd => {
            if is_all_ones(r_bits) {
                Some(lhs)
            } else if is_all_ones(l_bits) {
                Some(rhs)
            } else if scalar == ScalarType::Bool {
                if lhs == rhs || is_zero(l_bits) {
                    Some(lhs)
                } else if is_zero(r_bits) {
                    Some(rhs)
                } else if graph.implies_true(lhs, rhs) {
                    Some(lhs)
                } else if graph.implies_true(rhs, lhs) {
                    Some(rhs)
                } else {
                    None
                }
            } else {
                None
            }
        }
        BinaryOp::BitXor => {
            if is_zero(r_bits) {
                Some(lhs)
            } else if is_zero(l_bits) {
                Some(rhs)
            } else {
                None
            }
        }
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith
            if is_int_scalar(scalar) && is_zero(r_bits) =>
        {
            Some(lhs)
        }
        _ => None,
    }
}

pub(crate) fn simplify_inst(graph: &ValueGraph, inst: &mut IrInst) -> SimplifyOutcome {
    let ty = inst.result_type;
    match &mut inst.op {
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => simplify_select(graph, ty, *cond, if_true, if_false),
        IrOp::Binary { op, lhs, rhs } => simplify_binary(graph, ty, *op, *lhs, *rhs)
            .map_or(SimplifyOutcome::Unchanged, SimplifyOutcome::Folded),
        IrOp::Unary {
            op: UnaryOp::Not,
            value,
        } if ty == IrType::Scalar(ScalarType::Bool) => graph
            .bool_not_of(*value)
            .map_or(SimplifyOutcome::Unchanged, SimplifyOutcome::Folded),
        _ => SimplifyOutcome::Unchanged,
    }
}
