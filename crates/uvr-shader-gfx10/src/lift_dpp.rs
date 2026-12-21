// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, SubgroupOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::operand::{Dpp8Ctrl, Dpp16Ctrl, SrcModifiers, SrcOperand};
use crate::ssa::RegKey;

#[derive(Debug, Clone, Copy)]
pub struct ActiveDpp {
    pub src0_raw_u32: ValueId,
    pub write_mask: Option<ValueId>,
}

pub struct LoweredDpp {
    pub active: ActiveDpp,
    pub src0_mods: SrcModifiers,
    pub src1_mods: SrcModifiers,
}

pub fn and_opt_bool(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lhs: Option<ValueId>,
    rhs: Option<ValueId>,
) -> Option<ValueId> {
    match (lhs, rhs) {
        (Some(a), Some(b)) => Some(emit_bin(
            ctx,
            block,
            ScalarType::Bool,
            BinaryOp::BitAnd,
            a,
            b,
        )),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn emit_mask_bit(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    mask_bits: u8,
    index: ValueId,
) -> ValueId {
    let mask_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(mask_bits));
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        mask_c,
        index,
    );
    let one = ctx.ssa.emit_const(ScalarType::U32, 1);
    let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
    let bit = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, one);
    emit_cmp(ctx, block, ComparePredicate::Ne, bit, zero)
}

fn emit_src_lane_active(ctx: &mut LiftContext<'_>, block: BlockId, src_lane: ValueId) -> ValueId {
    let exec = ctx.read_exec_mask(block);
    ctx.emit_mask_bit_at_lane(block, exec, src_lane)
}

fn emit_shuffle_u32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
    src_lane: ValueId,
) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Subgroup {
            op: SubgroupOp::IntraHalfShuffle,
            args: vec![val, src_lane],
        },
    )
}

fn emit_row_base(ctx: &mut LiftContext<'_>, block: BlockId, lane: ValueId) -> ValueId {
    let c_not15 = ctx.ssa.emit_const(ScalarType::U32, u64::from(!15u32));
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c_not15)
}

fn emit_row_parts(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lane: ValueId,
) -> (ValueId, ValueId, ValueId) {
    let c15 = ctx.ssa.emit_const(ScalarType::U32, 15);
    let col = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c15);
    let row_base = emit_row_base(ctx, block, lane);
    (col, row_base, c15)
}

fn decode_dpp16_row_shift(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lane: ValueId,
    dpp_ctrl: u16,
) -> (ValueId, Option<ValueId>) {
    let (col, row_base, c15) = emit_row_parts(ctx, block, lane);
    match dpp_ctrl {
        0x101..=0x10F => {
            let n = u64::from(dpp_ctrl - 0x100);
            let c_n = ctx.ssa.emit_const(ScalarType::U32, n);
            let c_limit = ctx.ssa.emit_const(ScalarType::U32, 16 - n);
            let in_bounds = emit_cmp(ctx, block, ComparePredicate::Lt, col, c_limit);
            let sum = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, col, c_n);
            let wrapped = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, sum, c15);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                row_base,
                wrapped,
            );
            (src_lane, Some(in_bounds))
        }
        0x111..=0x11F => {
            let n = u64::from(dpp_ctrl - 0x110);
            let c_n = ctx.ssa.emit_const(ScalarType::U32, n);
            let in_bounds = emit_cmp(ctx, block, ComparePredicate::Ge, col, c_n);
            let diff = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, col, c_n);
            let wrapped = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, diff, c15);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                row_base,
                wrapped,
            );
            (src_lane, Some(in_bounds))
        }
        _ => {
            let n = u64::from(dpp_ctrl - 0x120);
            let c_add = ctx.ssa.emit_const(ScalarType::U32, 16 - n);
            let sum = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, col, c_add);
            let wrapped = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, sum, c15);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                row_base,
                wrapped,
            );
            (src_lane, None)
        }
    }
}

fn decode_dpp16_src_lane(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lane: ValueId,
    dpp_ctrl: u16,
    op: u16,
    pc: usize,
) -> Result<(ValueId, Option<ValueId>), ShaderError> {
    match dpp_ctrl {
        0x000..=0x0FF => {
            let c1 = ctx.ssa.emit_const(ScalarType::U32, 1);
            let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
            let c_not3 = ctx.ssa.emit_const(ScalarType::U32, u64::from(!3u32));
            let c_ctrl = ctx.ssa.emit_const(ScalarType::U32, u64::from(dpp_ctrl));
            let in_quad = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c3);
            let shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, in_quad, c1);
            let shifted = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::ShrLogical,
                c_ctrl,
                shift,
            );
            let perm = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, c3);
            let quad_base = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c_not3);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                quad_base,
                perm,
            );
            Ok((src_lane, None))
        }
        0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F => {
            Ok(decode_dpp16_row_shift(ctx, block, lane, dpp_ctrl))
        }
        0x140 => {
            let (col, row_base, c15) = emit_row_parts(ctx, block, lane);
            let mirrored = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, c15, col);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                row_base,
                mirrored,
            );
            Ok((src_lane, None))
        }
        0x141 => {
            let c7 = ctx.ssa.emit_const(ScalarType::U32, 7);
            let c_not7 = ctx.ssa.emit_const(ScalarType::U32, u64::from(!7u32));
            let half_base = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c_not7);
            let in_half = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c7);
            let mirrored = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, c7, in_half);
            let src_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                half_base,
                mirrored,
            );
            Ok((src_lane, None))
        }
        0x150..=0x15F => {
            let row_base = emit_row_base(ctx, block, lane);
            let c_n = ctx
                .ssa
                .emit_const(ScalarType::U32, u64::from(dpp_ctrl & 0xF));
            let src_lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, row_base, c_n);
            Ok((src_lane, None))
        }
        0x160..=0x16F => {
            let c_n = ctx
                .ssa
                .emit_const(ScalarType::U32, u64::from(dpp_ctrl & 0xF));
            let src_lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitXor, lane, c_n);
            Ok((src_lane, None))
        }
        _ => Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(op),
            offset: pc,
        }),
    }
}

fn lower_dpp8(ctx: &mut LiftContext<'_>, block: BlockId, ctrl: Dpp8Ctrl) -> LoweredDpp {
    let val = ctx.ssa.read_reg(RegKey::Vgpr(ctrl.src0), block);
    let lane = ctx.emit_lane_id();
    let c2 = ctx.ssa.emit_const(ScalarType::U32, 2);
    let c7 = ctx.ssa.emit_const(ScalarType::U32, 7);
    let c_not7 = ctx.ssa.emit_const(ScalarType::U32, u64::from(!7u32));

    let group = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c_not7);
    let in_group = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c7);

    let mut packed = 0u64;
    for (idx, &sel) in ctrl.lane_sel.iter().enumerate() {
        packed |= u64::from(sel & 7) << (idx * 4);
    }
    let c_packed = ctx.ssa.emit_const(ScalarType::U32, packed);
    let nibble_shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, in_group, c2);
    let shifted_packed = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        c_packed,
        nibble_shift,
    );
    let offset = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        shifted_packed,
        c7,
    );
    let src_lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, group, offset);
    let shifted = emit_shuffle_u32(ctx, block, val, src_lane);
    let write_mask = (!ctrl.fi).then(|| emit_src_lane_active(ctx, block, src_lane));

    LoweredDpp {
        active: ActiveDpp {
            src0_raw_u32: shifted,
            write_mask,
        },
        src0_mods: SrcModifiers::default(),
        src1_mods: SrcModifiers::default(),
    }
}

fn lower_dpp16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    ctrl: Dpp16Ctrl,
    op: u16,
    pc: usize,
) -> Result<LoweredDpp, ShaderError> {
    let lane = ctx.emit_lane_id();
    let (src_lane, in_bounds) = decode_dpp16_src_lane(ctx, block, lane, ctrl.dpp_ctrl, op, pc)?;
    let val = ctx.ssa.read_reg(RegKey::Vgpr(ctrl.src0), block);
    let shifted = emit_shuffle_u32(ctx, block, val, src_lane);

    let row_ok = match ctrl.row_mask {
        0xF => None,
        0 => Some(ctx.ssa.emit_const(ScalarType::Bool, 0)),
        mask => {
            let c4 = ctx.ssa.emit_const(ScalarType::U32, 4);
            let row = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, lane, c4);
            Some(emit_mask_bit(ctx, block, mask, row))
        }
    };
    let bank_ok = match ctrl.bank_mask {
        0xF => None,
        0 => Some(ctx.ssa.emit_const(ScalarType::Bool, 0)),
        mask => {
            let c2 = ctx.ssa.emit_const(ScalarType::U32, 2);
            let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
            let bank_raw = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, lane, c2);
            let bank = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, bank_raw, c3);
            Some(emit_mask_bit(ctx, block, mask, bank))
        }
    };
    let lane_ok = and_opt_bool(ctx, block, row_ok, bank_ok);
    let src_active = (!ctrl.fi).then(|| emit_src_lane_active(ctx, block, src_lane));
    let src_valid = and_opt_bool(ctx, block, in_bounds, src_active);

    let (src0_raw_u32, write_mask) = if ctrl.bound_ctrl {
        let raw = match src_valid {
            Some(valid) => {
                let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
                emit_sel(ctx, block, ScalarType::U32, valid, shifted, zero)
            }
            None => shifted,
        };
        (raw, lane_ok)
    } else {
        (shifted, and_opt_bool(ctx, block, lane_ok, src_valid))
    };

    Ok(LoweredDpp {
        active: ActiveDpp {
            src0_raw_u32,
            write_mask,
        },
        src0_mods: ctrl.src0_mods,
        src1_mods: ctrl.src1_mods,
    })
}

pub fn lower_dpp_src(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src0: SrcOperand,
    op: u16,
    pc: usize,
) -> Result<Option<LoweredDpp>, ShaderError> {
    match src0 {
        SrcOperand::Dpp16(ctrl) => lower_dpp16(ctx, block, ctrl, op, pc).map(Some),
        SrcOperand::Dpp8(ctrl) => Ok(Some(lower_dpp8(ctx, block, ctrl))),
        _ => Ok(None),
    }
}
