// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, IrOp, IrType, ScalarType, SubgroupOp, ValueId, WaveSize,
};

use crate::dense_val::DenseValMap;
use crate::lift::LiftContext;
use crate::lift_ds::DsArgs;
use crate::lift_mem::add_byte_stride;
use crate::lift_vop_ext::emit_bin;
use crate::ssa::RegKey;

#[derive(Clone, Copy)]
enum MemoState<T> {
    Visiting,
    Done(T),
}

#[derive(Default)]
struct LaneBitMemo {
    const_u32: DenseValMap<MemoState<Option<u32>>>,
    possible_ones: DenseValMap<MemoState<u32>>,
    preserves_bit: HashMap<(ValueId, u32), MemoState<bool>>,
}

fn const_u32(ctx: &LiftContext<'_>, val: ValueId, memo: &mut LaneBitMemo) -> Option<u32> {
    if let Some(state) = memo.const_u32.get(val) {
        return match state {
            MemoState::Visiting => None,
            MemoState::Done(val) => val,
        };
    }
    memo.const_u32.insert(val, MemoState::Visiting);
    let result = if let Some(bits) = ctx.ssa.const_bits(val) {
        u32::try_from(bits & u64::from(u32::MAX)).ok()
    } else if let Some(op) = ctx.ssa.inst_op(val) {
        match *op {
            IrOp::Const { bits } => u32::try_from(bits & u64::from(u32::MAX)).ok(),
            IrOp::Bitcast { value } => const_u32(ctx, value, memo),
            IrOp::Binary { op, lhs, rhs } => const_u32(ctx, lhs, memo).and_then(|l| {
                const_u32(ctx, rhs, memo).and_then(|r| match op {
                    BinaryOp::BitAnd => Some(l & r),
                    BinaryOp::BitOr => Some(l | r),
                    BinaryOp::BitXor => Some(l ^ r),
                    BinaryOp::Add => Some(l.wrapping_add(r)),
                    BinaryOp::Sub => Some(l.wrapping_sub(r)),
                    BinaryOp::Shl => Some(l.wrapping_shl(r)),
                    BinaryOp::ShrLogical => Some(l.wrapping_shr(r)),
                    _ => None,
                })
            }),
            _ => None,
        }
    } else {
        None
    };
    memo.const_u32.insert(val, MemoState::Done(result));
    result
}

fn pow2_shift(ctx: &LiftContext<'_>, val: ValueId, memo: &mut LaneBitMemo) -> Option<u32> {
    let c = const_u32(ctx, val, memo)?;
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

fn possible_ones(ctx: &LiftContext<'_>, val: ValueId, memo: &mut LaneBitMemo) -> u32 {
    if let Some(state) = memo.possible_ones.get(val) {
        return match state {
            MemoState::Visiting => u32::MAX,
            MemoState::Done(mask) => mask,
        };
    }
    memo.possible_ones.insert(val, MemoState::Visiting);
    let result = match ctx.ssa.inst_op(val) {
        None => u32::MAX,
        Some(op) => match *op {
            IrOp::Const { bits } => u32::try_from(bits & u64::from(u32::MAX)).unwrap_or(u32::MAX),
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            }
            | IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId) => {
                ctx.ssa.wave_size().lanes().saturating_sub(1)
            }
            IrOp::Bitcast { value } => possible_ones(ctx, value, memo),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } => possible_ones(ctx, lhs, memo) & possible_ones(ctx, rhs, memo),
            IrOp::Binary {
                op: BinaryOp::BitOr | BinaryOp::BitXor,
                lhs,
                rhs,
            } => possible_ones(ctx, lhs, memo) | possible_ones(ctx, rhs, memo),
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
            } => const_u32(ctx, rhs, memo)
                .filter(|&s| s < u32::BITS)
                .map_or(u32::MAX, |s| {
                    possible_ones(ctx, lhs, memo).checked_shl(s).unwrap_or(0)
                }),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs,
                rhs,
            } => const_u32(ctx, rhs, memo)
                .filter(|&s| s < u32::BITS)
                .map_or(u32::MAX, |s| {
                    possible_ones(ctx, lhs, memo).checked_shr(s).unwrap_or(0)
                }),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            } => {
                if let Some(s) = pow2_shift(ctx, rhs, memo) {
                    possible_ones(ctx, lhs, memo).checked_shl(s).unwrap_or(0)
                } else if let Some(s) = pow2_shift(ctx, lhs, memo) {
                    possible_ones(ctx, rhs, memo).checked_shl(s).unwrap_or(0)
                } else {
                    u32::MAX
                }
            }
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            } => add_possible_ones(possible_ones(ctx, lhs, memo), possible_ones(ctx, rhs, memo)),
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                signed: false,
            } => match (const_u32(ctx, offset, memo), const_u32(ctx, count, memo)) {
                (Some(off), Some(cnt)) if off < u32::BITS => {
                    possible_ones(ctx, value, memo)
                        .checked_shr(off)
                        .unwrap_or(0)
                        & width_mask(cnt)
                }
                _ => u32::MAX,
            },
            IrOp::Select {
                if_true, if_false, ..
            } => possible_ones(ctx, if_true, memo) | possible_ones(ctx, if_false, memo),
            _ => u32::MAX,
        },
    };
    memo.possible_ones.insert(val, MemoState::Done(result));
    result
}

fn bit_is_zero(ctx: &LiftContext<'_>, val: ValueId, bit: u32, memo: &mut LaneBitMemo) -> bool {
    bit < u32::BITS && ((possible_ones(ctx, val, memo) >> bit) & 1) == 0
}

fn add_preserves_bit(
    ctx: &LiftContext<'_>,
    keep: ValueId,
    other: ValueId,
    bit: u32,
    memo: &mut LaneBitMemo,
) -> bool {
    if !bit_is_zero(ctx, other, bit, memo) {
        return false;
    }
    let low_mask = width_mask(bit);
    let low_keep = u64::from(possible_ones(ctx, keep, memo) & low_mask);
    let low_other = u64::from(possible_ones(ctx, other, memo) & low_mask);
    low_keep + low_other < (1u64 << bit) && preserves_lane_bit5(ctx, keep, bit, memo)
}

fn preserves_lane_bit5(
    ctx: &LiftContext<'_>,
    val: ValueId,
    bit: u32,
    memo: &mut LaneBitMemo,
) -> bool {
    if bit >= u32::BITS {
        return false;
    }
    if let Some(state) = memo.preserves_bit.get(&(val, bit)).copied() {
        return match state {
            MemoState::Visiting => false,
            MemoState::Done(ok) => ok,
        };
    }
    memo.preserves_bit
        .extend([((val, bit), MemoState::Visiting)]);
    let result = match ctx.ssa.inst_op(val) {
        None => false,
        Some(op) => match *op {
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            }
            | IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId) => bit == 5,
            IrOp::Bitcast { value } => preserves_lane_bit5(ctx, value, bit, memo),
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
            } => const_u32(ctx, rhs, memo)
                .filter(|&s| s <= bit)
                .is_some_and(|s| preserves_lane_bit5(ctx, lhs, bit - s, memo)),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs,
                rhs,
            } => const_u32(ctx, rhs, memo)
                .and_then(|s| bit.checked_add(s))
                .filter(|&src_bit| src_bit < u32::BITS)
                .is_some_and(|src_bit| preserves_lane_bit5(ctx, lhs, src_bit, memo)),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            } => {
                if let Some(s) = pow2_shift(ctx, rhs, memo) {
                    s <= bit && preserves_lane_bit5(ctx, lhs, bit - s, memo)
                } else if let Some(s) = pow2_shift(ctx, lhs, memo) {
                    s <= bit && preserves_lane_bit5(ctx, rhs, bit - s, memo)
                } else {
                    false
                }
            }
            IrOp::Binary {
                op: BinaryOp::BitXor | BinaryOp::BitOr,
                lhs,
                rhs,
            } => {
                (bit_is_zero(ctx, rhs, bit, memo) && preserves_lane_bit5(ctx, lhs, bit, memo))
                    || (bit_is_zero(ctx, lhs, bit, memo)
                        && preserves_lane_bit5(ctx, rhs, bit, memo))
            }
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } => {
                let rhs_keeps = const_u32(ctx, rhs, memo).is_some_and(|c| ((c >> bit) & 1) != 0);
                let lhs_keeps = const_u32(ctx, lhs, memo).is_some_and(|c| ((c >> bit) & 1) != 0);
                (rhs_keeps && preserves_lane_bit5(ctx, lhs, bit, memo))
                    || (lhs_keeps && preserves_lane_bit5(ctx, rhs, bit, memo))
            }
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            } => {
                add_preserves_bit(ctx, lhs, rhs, bit, memo)
                    || add_preserves_bit(ctx, rhs, lhs, bit, memo)
            }
            IrOp::BitFieldExtract {
                value,
                offset,
                count,
                signed: false,
            } => match (const_u32(ctx, offset, memo), const_u32(ctx, count, memo)) {
                (Some(off), Some(cnt)) if bit < cnt => off
                    .checked_add(bit)
                    .filter(|&src_bit| src_bit < u32::BITS)
                    .is_some_and(|src_bit| preserves_lane_bit5(ctx, value, src_bit, memo)),
                _ => false,
            },
            IrOp::Select {
                if_true, if_false, ..
            } => {
                preserves_lane_bit5(ctx, if_true, bit, memo)
                    && preserves_lane_bit5(ctx, if_false, bit, memo)
            }
            _ => false,
        },
    };
    memo.preserves_bit
        .extend([((val, bit), MemoState::Done(result))]);
    result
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
    let mut memo = LaneBitMemo::default();
    let shuffle_op = if ctx.ssa.wave_size() == WaveSize::Wave64
        && preserves_lane_bit5(ctx, source_lane, 5, &mut memo)
    {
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
