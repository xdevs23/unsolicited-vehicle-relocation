// SPDX-License-Identifier: MIT

use crate::ir::{BinaryOp, IrInst, IrOp, ScalarType, ValueId};
use crate::ir_cfg::{scalar_bit_width, type_scalar};
use crate::ir_const_eval::scalar_mask;
use crate::ir_opt_algebra::{InstContext, SimplifyAction};

fn fold_chained_mask(
    ctx: &InstContext,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    inst: &IrInst,
    m2: u64,
    mask: u64,
) -> SimplifyAction {
    let Some(IrOp::Binary {
        op: inner_op,
        lhs: inner,
        rhs: m1_id,
    }) = ctx.def_op(lhs)
    else {
        return SimplifyAction::Keep;
    };
    if *inner_op != op {
        return SimplifyAction::Keep;
    }
    let Some(m1) = ctx.const_splat(*m1_id) else {
        return SimplifyAction::Keep;
    };
    let combined = match op {
        BinaryOp::BitAnd => m1 & m2,
        BinaryOp::BitOr => (m1 | m2) & mask,
        BinaryOp::BitXor => (m1 ^ m2) & mask,
        _ => return SimplifyAction::Keep,
    };
    if op == BinaryOp::BitXor && combined == 0 {
        return SimplifyAction::ReplaceWithValue(*inner);
    }
    if op != BinaryOp::BitXor {
        if combined == m1 {
            return SimplifyAction::ReplaceWithValue(lhs);
        }
        if combined == m2 {
            return SimplifyAction::ReplaceOp(IrOp::Binary {
                op,
                lhs: *inner,
                rhs,
            });
        }
    }
    SimplifyAction::EmitConstBinary {
        op,
        lhs: *inner,
        const_bits: combined,
        const_ty: inst.result_type,
    }
}

pub(crate) fn simplify_bitwise_binary(
    ctx: &InstContext,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    inst: &IrInst,
    scalar: ScalarType,
) -> SimplifyAction {
    let mask = scalar_mask(scalar);
    let width = scalar_bit_width(scalar);
    let lc = ctx.const_splat(lhs);
    let rc = ctx.const_splat(rhs);

    match op {
        BinaryOp::BitAnd => {
            if rc == Some(0) || lc == Some(0) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
            if rc == Some(mask) || lhs == rhs {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(mask) {
                return SimplifyAction::ReplaceWithValue(rhs);
            }
            if let Some(m2) = rc {
                return fold_chained_mask(ctx, op, lhs, rhs, inst, m2, mask);
            }
        }
        BinaryOp::BitOr => {
            if rc == Some(0) || lhs == rhs {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(0) {
                return SimplifyAction::ReplaceWithValue(rhs);
            }
            if rc == Some(mask) || lc == Some(mask) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: mask });
            }
            if let Some(m2) = rc {
                return fold_chained_mask(ctx, op, lhs, rhs, inst, m2, mask);
            }
        }
        BinaryOp::BitXor => {
            if rc == Some(0) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(0) {
                return SimplifyAction::ReplaceWithValue(rhs);
            }
            if lhs == rhs {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
            if let Some(m2) = rc {
                return fold_chained_mask(ctx, op, lhs, rhs, inst, m2, mask);
            }
        }
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith => {
            if rc == Some(0) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(0) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
            if matches!(op, BinaryOp::Shl | BinaryOp::ShrLogical)
                && let Some(s2) = rc
                && let Some(IrOp::Binary {
                    op: inner_op,
                    lhs: inner,
                    rhs: s1_id,
                }) = ctx.def_op(lhs)
                && *inner_op == op
                && let Some(s1) = ctx.const_splat(*s1_id)
                && let Some(sum) = s1.checked_add(s2)
                && sum < u64::from(width)
            {
                return SimplifyAction::EmitConstBinary {
                    op,
                    lhs: *inner,
                    const_bits: sum,
                    const_ty: inst.result_type,
                };
            }
        }
        _ => {}
    }
    SimplifyAction::Keep
}

pub(crate) fn simplify_bitfield(ctx: &InstContext, inst: &IrInst) -> SimplifyAction {
    let Some(scalar) = type_scalar(inst.result_type) else {
        return SimplifyAction::Keep;
    };
    let width = u64::from(scalar_bit_width(scalar));
    match inst.op {
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => {
            let off = ctx.const_u64(offset);
            let cnt = ctx.const_u64(count);
            if cnt == Some(0) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
            if off == Some(0) && cnt == Some(width) {
                return SimplifyAction::ReplaceWithValue(value);
            }
            if !signed
                && off == Some(0)
                && let Some(c) = cnt
                && c < width
                && let Some(IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    rhs: mask_id,
                    ..
                }) = ctx.def_op(value)
                && ctx.const_splat(*mask_id) == Some((1u64 << c) - 1)
            {
                return SimplifyAction::ReplaceWithValue(value);
            }
            if let (Some(o), Some(c)) = (off, cnt)
                && o.saturating_add(c) <= width
                && let Some(IrOp::BitFieldInsert {
                    insert,
                    offset: ins_off,
                    count: ins_cnt,
                    ..
                }) = ctx.def_op(value)
                && ctx.const_u64(*ins_off) == Some(o)
                && ctx.const_u64(*ins_cnt) == Some(c)
            {
                let ins_val = *insert;
                if o == 0 {
                    return SimplifyAction::ReplaceOp(IrOp::BitFieldExtract {
                        value: ins_val,
                        offset,
                        count,
                        signed,
                    });
                }
                if !signed && c < 64 {
                    return SimplifyAction::EmitConstBinary {
                        op: BinaryOp::BitAnd,
                        lhs: ins_val,
                        const_bits: (1u64 << c) - 1,
                        const_ty: inst.result_type,
                    };
                }
            }
            SimplifyAction::Keep
        }
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            let off = ctx.const_u64(offset);
            let cnt = ctx.const_u64(count);
            if cnt == Some(0) {
                return SimplifyAction::ReplaceWithValue(base);
            }
            if off == Some(0) && cnt == Some(width) {
                return SimplifyAction::ReplaceWithValue(insert);
            }
            SimplifyAction::Keep
        }
        _ => SimplifyAction::Keep,
    }
}
