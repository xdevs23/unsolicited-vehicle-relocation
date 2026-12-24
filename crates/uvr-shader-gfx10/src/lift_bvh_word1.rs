// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{BinaryOp, IrOp, ValueId};

use crate::lift::LiftContext;
use crate::ssa::{PhiOperands, SsaBuilder};

pub(crate) const BOX_GROW_MASK: u64 = 0xFF << 23;
pub(crate) const BOX_SORT_ENABLE: u64 = 1 << 31;
const WORD1_ANALYSIS_DEPTH: u8 = 8;
const U32_BITS_MASK: u64 = u32::MAX as u64;

fn high_bits_mask(shift: u32) -> u64 {
    U32_BITS_MASK ^ ((1u64 << (u32::BITS - shift)) - 1)
}

fn known_one_bits_phi(
    ssa: &SsaBuilder,
    val: ValueId,
    phi_ops: PhiOperands,
    next: u8,
    visited: &mut FxHashSet<ValueId>,
    any_branch: bool,
) -> u64 {
    match phi_ops {
        PhiOperands::Complete(incoming) => {
            let mut acc = if any_branch { 0 } else { U32_BITS_MASK };
            let mut any = false;
            for inc in incoming {
                if inc == val {
                    continue;
                }
                any = true;
                let bits = known_one_bits(ssa, inc, next, visited, any_branch);
                if any_branch {
                    acc |= bits;
                } else {
                    acc &= bits;
                }
            }
            if any { acc } else { 0 }
        }
        PhiOperands::Incomplete { incoming, .. } => {
            if any_branch {
                incoming.into_iter().fold(0, |acc, inc| {
                    acc | known_one_bits(ssa, inc, next, visited, true)
                })
            } else {
                0
            }
        }
    }
}

fn known_one_bits(
    ssa: &SsaBuilder,
    val: ValueId,
    depth: u8,
    visited: &mut FxHashSet<ValueId>,
    any_branch: bool,
) -> u64 {
    let val = ssa.resolve_value(val);
    if depth == 0 || !visited.insert(val) {
        return 0;
    }
    let next = depth - 1;
    let res = if let Some(bits) = ssa.const_bits(val) {
        bits & U32_BITS_MASK
    } else if let Some(phi_ops) = ssa.phi_operands(val) {
        known_one_bits_phi(ssa, val, phi_ops, next, visited, any_branch)
    } else {
        match ssa.inst_op(val) {
            Some(&IrOp::Bitcast { value }) => known_one_bits(ssa, value, next, visited, any_branch),
            Some(&IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            }) => {
                known_one_bits(ssa, lhs, next, visited, any_branch)
                    | known_one_bits(ssa, rhs, next, visited, any_branch)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            }) => {
                known_one_bits(ssa, lhs, next, visited, any_branch)
                    & known_one_bits(ssa, rhs, next, visited, any_branch)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .filter(|&shift| shift < u32::BITS)
                .map_or(0, |shift| {
                    (known_one_bits(ssa, lhs, next, visited, any_branch) << shift) & U32_BITS_MASK
                }),
            Some(&IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .filter(|&shift| shift < u32::BITS)
                .map_or(0, |shift| {
                    known_one_bits(ssa, lhs, next, visited, any_branch) >> shift
                }),
            Some(&IrOp::Binary {
                op: BinaryOp::ShrArith,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .map_or(0, |shift| {
                    let lo = known_one_bits(ssa, lhs, next, visited, any_branch);
                    let sign_one = (lo & BOX_SORT_ENABLE) != 0;
                    if shift >= u32::BITS {
                        if sign_one { U32_BITS_MASK } else { 0 }
                    } else if sign_one {
                        (lo >> shift) | high_bits_mask(shift)
                    } else {
                        lo >> shift
                    }
                }),
            Some(&IrOp::Select {
                if_true, if_false, ..
            }) => {
                let t = known_one_bits(ssa, if_true, next, visited, any_branch);
                let f = known_one_bits(ssa, if_false, next, visited, any_branch);
                if any_branch { t | f } else { t & f }
            }
            _ => 0,
        }
    };
    let removed = visited.remove(&val);
    debug_assert!(removed);
    res
}

fn known_zero_bits(
    ssa: &SsaBuilder,
    val: ValueId,
    depth: u8,
    visited: &mut FxHashSet<ValueId>,
) -> u64 {
    let val = ssa.resolve_value(val);
    if depth == 0 || !visited.insert(val) {
        return 0;
    }
    let next = depth - 1;
    let res = if let Some(bits) = ssa.const_bits(val) {
        (!bits) & U32_BITS_MASK
    } else if let Some(phi_ops) = ssa.phi_operands(val) {
        match phi_ops {
            PhiOperands::Complete(incoming) => {
                let mut acc = U32_BITS_MASK;
                let mut any = false;
                for inc in incoming {
                    if inc == val {
                        continue;
                    }
                    any = true;
                    acc &= known_zero_bits(ssa, inc, next, visited);
                }
                if any { acc } else { 0 }
            }
            PhiOperands::Incomplete { .. } => 0,
        }
    } else {
        match ssa.inst_op(val) {
            Some(&IrOp::Bitcast { value }) => known_zero_bits(ssa, value, next, visited),
            Some(&IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            }) => {
                known_zero_bits(ssa, lhs, next, visited) | known_zero_bits(ssa, rhs, next, visited)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            }) => {
                known_zero_bits(ssa, lhs, next, visited) & known_zero_bits(ssa, rhs, next, visited)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .map_or(0, |shift| {
                    if shift >= u32::BITS {
                        U32_BITS_MASK
                    } else {
                        let low_zeros = (1u64 << shift) - 1;
                        ((known_zero_bits(ssa, lhs, next, visited) << shift) | low_zeros)
                            & U32_BITS_MASK
                    }
                }),
            Some(&IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .map_or(0, |shift| {
                    if shift >= u32::BITS {
                        U32_BITS_MASK
                    } else {
                        (known_zero_bits(ssa, lhs, next, visited) >> shift) | high_bits_mask(shift)
                    }
                }),
            Some(&IrOp::Binary {
                op: BinaryOp::ShrArith,
                lhs,
                rhs,
            }) => ssa
                .const_bits(rhs)
                .and_then(|shift| u32::try_from(shift).ok())
                .map_or(0, |shift| {
                    let lz = known_zero_bits(ssa, lhs, next, visited);
                    let sign_zero = (lz & BOX_SORT_ENABLE) != 0;
                    if shift >= u32::BITS {
                        if sign_zero { U32_BITS_MASK } else { 0 }
                    } else if sign_zero {
                        (lz >> shift) | high_bits_mask(shift)
                    } else {
                        lz >> shift
                    }
                }),
            Some(&IrOp::Select {
                if_true, if_false, ..
            }) => {
                known_zero_bits(ssa, if_true, next, visited)
                    & known_zero_bits(ssa, if_false, next, visited)
            }
            _ => 0,
        }
    };
    let removed = visited.remove(&val);
    debug_assert!(removed);
    res
}

fn is_opaque_fetched_bit31(
    ctx: &LiftContext<'_>,
    val: ValueId,
    depth: u8,
    active: &mut FxHashSet<ValueId>,
) -> bool {
    let val = ctx.ssa.resolve_value(val);
    if depth == 0 {
        return false;
    }
    if !active.insert(val) {
        return true;
    }
    let next = depth - 1;
    let res = if let Some(bits) = ctx.ssa.const_bits(val) {
        (bits & BOX_SORT_ENABLE) != 0
    } else if ctx.image_descriptor_words.is_word_read(val) {
        true
    } else if let Some(phi_ops) = ctx.ssa.phi_operands(val) {
        match phi_ops {
            PhiOperands::Complete(incoming) => {
                !incoming.is_empty()
                    && incoming
                        .iter()
                        .all(|&inc| is_opaque_fetched_bit31(ctx, inc, next, active))
            }
            PhiOperands::Incomplete {
                incoming,
                has_entry_default,
            } => {
                !has_entry_default
                    && !incoming.is_empty()
                    && incoming
                        .iter()
                        .all(|&inc| is_opaque_fetched_bit31(ctx, inc, next, active))
            }
        }
    } else {
        match ctx.ssa.inst_op(val) {
            Some(IrOp::LoadInput { .. } | IrOp::LoadRootConstant { .. }) => true,
            Some(&IrOp::Bitcast { value }) => is_opaque_fetched_bit31(ctx, value, next, active),
            Some(&IrOp::Select {
                if_true, if_false, ..
            }) => {
                is_opaque_fetched_bit31(ctx, if_true, next, active)
                    && is_opaque_fetched_bit31(ctx, if_false, next, active)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            }) => {
                is_opaque_fetched_bit31(ctx, lhs, next, active)
                    && is_opaque_fetched_bit31(ctx, rhs, next, active)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            }) => {
                is_opaque_fetched_bit31(ctx, lhs, next, active)
                    || is_opaque_fetched_bit31(ctx, rhs, next, active)
            }
            _ => false,
        }
    };
    let removed = active.remove(&val);
    debug_assert!(removed);
    res
}

pub(crate) fn is_inline_box_grow_proven_zero(ssa: &SsaBuilder, word1: ValueId) -> bool {
    let mut visited = FxHashSet::default();
    (known_zero_bits(ssa, word1, WORD1_ANALYSIS_DEPTH, &mut visited) & BOX_GROW_MASK)
        == BOX_GROW_MASK
}

pub(crate) fn has_fetched_box_grow_one(ssa: &SsaBuilder, word1: ValueId) -> bool {
    let mut visited = FxHashSet::default();
    (known_one_bits(ssa, word1, WORD1_ANALYSIS_DEPTH, &mut visited, true) & BOX_GROW_MASK) != 0
}

pub(crate) fn is_box_sort_proven_one(ssa: &SsaBuilder, word1: ValueId) -> bool {
    let mut visited = FxHashSet::default();
    (known_one_bits(ssa, word1, WORD1_ANALYSIS_DEPTH, &mut visited, false) & BOX_SORT_ENABLE) != 0
}

pub(crate) fn is_box_sort_proven_zero(ssa: &SsaBuilder, word1: ValueId) -> bool {
    let mut visited = FxHashSet::default();
    (known_zero_bits(ssa, word1, WORD1_ANALYSIS_DEPTH, &mut visited) & BOX_SORT_ENABLE) != 0
}

pub(crate) fn is_fetched_box_sort_opaque(ctx: &LiftContext<'_>, word1: ValueId) -> bool {
    let mut active = FxHashSet::default();
    is_opaque_fetched_bit31(ctx, word1, WORD1_ANALYSIS_DEPTH, &mut active)
}
