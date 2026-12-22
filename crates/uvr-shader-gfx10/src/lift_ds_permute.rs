// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, SubgroupOp, ValueId, WaveSize};

use crate::lift::LiftContext;
use crate::lift_ds::DsArgs;
use crate::lift_mem::add_byte_stride;
use crate::lift_vop_ext::emit_bin;
use crate::ssa::RegKey;

const MAX_TRACE_DEPTH: usize = 16;

fn const_u32(ctx: &LiftContext<'_>, val: ValueId) -> Option<u32> {
    eval_const_u32(ctx, val, 0)
}

fn eval_const_u32(ctx: &LiftContext<'_>, val: ValueId, depth: usize) -> Option<u32> {
    if depth >= MAX_TRACE_DEPTH {
        return None;
    }
    if let Some(bits) = ctx.ssa.const_bits(val) {
        return u32::try_from(bits & u64::from(u32::MAX)).ok();
    }
    let next = depth + 1;
    match *ctx.ssa.inst_op(val)? {
        IrOp::Const { bits } => u32::try_from(bits & u64::from(u32::MAX)).ok(),
        IrOp::Bitcast { value } => eval_const_u32(ctx, value, next),
        IrOp::Binary { op, lhs, rhs } => {
            let l = eval_const_u32(ctx, lhs, next)?;
            let r = eval_const_u32(ctx, rhs, next)?;
            match op {
                BinaryOp::BitAnd => Some(l & r),
                BinaryOp::BitOr => Some(l | r),
                BinaryOp::BitXor => Some(l ^ r),
                BinaryOp::Add => Some(l.wrapping_add(r)),
                BinaryOp::Sub => Some(l.wrapping_sub(r)),
                BinaryOp::Shl => Some(l.wrapping_shl(r)),
                BinaryOp::ShrLogical => Some(l.wrapping_shr(r)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn pow2_shift(ctx: &LiftContext<'_>, val: ValueId) -> Option<u32> {
    let c = const_u32(ctx, val)?;
    c.is_power_of_two().then(|| c.trailing_zeros())
}

const fn width_mask(count: u32) -> u32 {
    if count >= u32::BITS {
        u32::MAX
    } else if count == 0 {
        0
    } else {
        (1u32 << count) - 1
    }
}

fn add_possible_ones(a: u32, b: u32) -> u32 {
    if (a & b) == 0 {
        return a | b;
    }
    let sum = u64::from(a) + u64::from(b);
    if sum == 0 {
        0
    } else if sum >= u64::from(u32::MAX) {
        u32::MAX
    } else {
        width_mask(sum.bit_width())
    }
}

fn possible_ones(ctx: &LiftContext<'_>, val: ValueId, depth: usize) -> u32 {
    if depth >= MAX_TRACE_DEPTH {
        return u32::MAX;
    }
    let Some(op) = ctx.ssa.inst_op(val) else {
        return u32::MAX;
    };
    let next = depth + 1;
    match *op {
        IrOp::Const { bits } => u32::try_from(bits & u64::from(u32::MAX)).unwrap_or(u32::MAX),
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        } => ctx.ssa.wave_size().lanes().saturating_sub(1),
        IrOp::Bitcast { value } => possible_ones(ctx, value, next),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => possible_ones(ctx, lhs, next) & possible_ones(ctx, rhs, next),
        IrOp::Binary {
            op: BinaryOp::BitOr | BinaryOp::BitXor,
            lhs,
            rhs,
        } => possible_ones(ctx, lhs, next) | possible_ones(ctx, rhs, next),
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        } => const_u32(ctx, rhs)
            .filter(|&s| s < u32::BITS)
            .map_or(u32::MAX, |s| {
                possible_ones(ctx, lhs, next).checked_shl(s).unwrap_or(0)
            }),
        IrOp::Binary {
            op: BinaryOp::ShrLogical,
            lhs,
            rhs,
        } => const_u32(ctx, rhs)
            .filter(|&s| s < u32::BITS)
            .map_or(u32::MAX, |s| {
                possible_ones(ctx, lhs, next).checked_shr(s).unwrap_or(0)
            }),
        IrOp::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } => {
            if let Some(s) = pow2_shift(ctx, rhs) {
                possible_ones(ctx, lhs, next).checked_shl(s).unwrap_or(0)
            } else if let Some(s) = pow2_shift(ctx, lhs) {
                possible_ones(ctx, rhs, next).checked_shl(s).unwrap_or(0)
            } else {
                u32::MAX
            }
        }
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => add_possible_ones(possible_ones(ctx, lhs, next), possible_ones(ctx, rhs, next)),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed: false,
        } => match (const_u32(ctx, offset), const_u32(ctx, count)) {
            (Some(off), Some(cnt)) if off < u32::BITS => {
                possible_ones(ctx, value, next)
                    .checked_shr(off)
                    .unwrap_or(0)
                    & width_mask(cnt)
            }
            _ => u32::MAX,
        },
        IrOp::Select {
            if_true, if_false, ..
        } => possible_ones(ctx, if_true, next) | possible_ones(ctx, if_false, next),
        _ => u32::MAX,
    }
}

fn bit_is_zero(ctx: &LiftContext<'_>, val: ValueId, bit: u32, depth: usize) -> bool {
    bit < u32::BITS && ((possible_ones(ctx, val, depth) >> bit) & 1) == 0
}

fn add_preserves_bit(
    ctx: &LiftContext<'_>,
    keep: ValueId,
    other: ValueId,
    bit: u32,
    depth: usize,
) -> bool {
    if !bit_is_zero(ctx, other, bit, depth) {
        return false;
    }
    let low_mask = width_mask(bit);
    let low_keep = u64::from(possible_ones(ctx, keep, depth) & low_mask);
    let low_other = u64::from(possible_ones(ctx, other, depth) & low_mask);
    low_keep + low_other < (1u64 << bit) && preserves_lane_bit5(ctx, keep, bit, depth)
}

fn preserves_lane_bit5(ctx: &LiftContext<'_>, val: ValueId, bit: u32, depth: usize) -> bool {
    if depth >= MAX_TRACE_DEPTH || bit >= u32::BITS {
        return false;
    }
    let Some(op) = ctx.ssa.inst_op(val) else {
        return false;
    };
    let next = depth + 1;
    match *op {
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        } => bit == 5,
        IrOp::Bitcast { value } => preserves_lane_bit5(ctx, value, bit, next),
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        } => const_u32(ctx, rhs)
            .filter(|&s| s <= bit)
            .is_some_and(|s| preserves_lane_bit5(ctx, lhs, bit - s, next)),
        IrOp::Binary {
            op: BinaryOp::ShrLogical,
            lhs,
            rhs,
        } => const_u32(ctx, rhs)
            .and_then(|s| bit.checked_add(s))
            .filter(|&src_bit| src_bit < u32::BITS)
            .is_some_and(|src_bit| preserves_lane_bit5(ctx, lhs, src_bit, next)),
        IrOp::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } => {
            if let Some(s) = pow2_shift(ctx, rhs) {
                s <= bit && preserves_lane_bit5(ctx, lhs, bit - s, next)
            } else if let Some(s) = pow2_shift(ctx, lhs) {
                s <= bit && preserves_lane_bit5(ctx, rhs, bit - s, next)
            } else {
                false
            }
        }
        IrOp::Binary {
            op: BinaryOp::BitXor | BinaryOp::BitOr,
            lhs,
            rhs,
        } => {
            (bit_is_zero(ctx, rhs, bit, next) && preserves_lane_bit5(ctx, lhs, bit, next))
                || (bit_is_zero(ctx, lhs, bit, next) && preserves_lane_bit5(ctx, rhs, bit, next))
        }
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => {
            let rhs_keeps = const_u32(ctx, rhs).is_some_and(|c| ((c >> bit) & 1) != 0);
            let lhs_keeps = const_u32(ctx, lhs).is_some_and(|c| ((c >> bit) & 1) != 0);
            (rhs_keeps && preserves_lane_bit5(ctx, lhs, bit, next))
                || (lhs_keeps && preserves_lane_bit5(ctx, rhs, bit, next))
        }
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => {
            add_preserves_bit(ctx, lhs, rhs, bit, next)
                || add_preserves_bit(ctx, rhs, lhs, bit, next)
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed: false,
        } => match (const_u32(ctx, offset), const_u32(ctx, count)) {
            (Some(off), Some(cnt)) if bit < cnt => off
                .checked_add(bit)
                .filter(|&src_bit| src_bit < u32::BITS)
                .is_some_and(|src_bit| preserves_lane_bit5(ctx, value, src_bit, next)),
            _ => false,
        },
        IrOp::Select {
            if_true, if_false, ..
        } => {
            preserves_lane_bit5(ctx, if_true, bit, next)
                && preserves_lane_bit5(ctx, if_false, bit, next)
        }
        _ => false,
    }
}

pub fn lift_ds_bpermute(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &DsArgs,
    addr: ValueId,
    offset: u32,
) {
    let byte_index = add_byte_stride(ctx, block, addr, offset);
    let two = ctx.ssa.emit_const(ScalarType::U32, 2);
    let raw_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        byte_index,
        two,
    );
    let lane_mask = ctx
        .ssa
        .emit_const(ScalarType::U32, u64::from(ctx.ssa.wave_size().lanes() - 1));
    let source_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        raw_lane,
        lane_mask,
    );
    let shuffle_op =
        if ctx.ssa.wave_size() == WaveSize::Wave64 && preserves_lane_bit5(ctx, source_lane, 5, 0) {
            SubgroupOp::IntraHalfShuffle
        } else {
            SubgroupOp::Shuffle
        };
    let shuffle = |ctx: &mut LiftContext<'_>, value: ValueId, scalar: ScalarType| {
        ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Subgroup {
                op: shuffle_op,
                args: vec![value, source_lane],
            },
        )
    };
    let source = ctx.ssa.read_reg(RegKey::Vgpr(args.data0), block);
    let gathered = shuffle(ctx, source, ScalarType::U32);
    let result = match ctx.exec_lane_mask_predicate(block) {
        Some(active) => {
            let source_active = shuffle(ctx, active, ScalarType::Bool);
            let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
            ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Select {
                    cond: source_active,
                    if_true: gathered,
                    if_false: zero,
                },
            )
        }
        None => gathered,
    };
    ctx.write_vgpr(block, args.vdst, result);
}
