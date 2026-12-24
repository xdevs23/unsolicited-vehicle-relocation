// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId};

use crate::lift::LiftContext;
use crate::lift_dpp::{emit_quad_perm_lane, emit_shuffle_u32, emit_src_lane_active};
use crate::lift_ds::DsArgs;
use crate::lift_vop_ext::{emit_bin, emit_sel};
use crate::ssa::RegKey;

const FFT_MODE_START: u16 = 0xE000;
const ROTATE_MODE_START: u16 = 0xC000;
const QUAD_MODE_START: u16 = 0x8000;
const GROUP_LANE_BITS: u32 = 5;
const GROUP_LANE_MASK: u32 = (1 << GROUP_LANE_BITS) - 1;
const ROTATES_RIGHT: u16 = 1 << 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneSwizzle {
    QuadPerm { control: u8 },
    BitMask { and: u32, or: u32, xor: u32 },
    Rotate { kept_bits: u32, lanes: u32 },
    FftReorder { kept_bits: u32 },
}

const fn lane_field(offset: u16, first_field: u32) -> u32 {
    (u16::to_le_bytes(offset >> (first_field * GROUP_LANE_BITS))[0] as u32) & GROUP_LANE_MASK
}

impl LaneSwizzle {
    const fn decode(offset0: u8, offset1: u8) -> Self {
        let offset = u16::from_le_bytes([offset0, offset1]);
        let [low, middle, high] = [
            lane_field(offset, 0),
            lane_field(offset, 1),
            lane_field(offset, 2),
        ];
        if offset >= FFT_MODE_START {
            Self::FftReorder { kept_bits: low }
        } else if offset >= ROTATE_MODE_START {
            let lanes = if offset & ROTATES_RIGHT == 0 {
                middle
            } else {
                middle.wrapping_neg() & GROUP_LANE_MASK
            };
            Self::Rotate {
                kept_bits: low,
                lanes,
            }
        } else if offset >= QUAD_MODE_START {
            Self::QuadPerm { control: offset0 }
        } else {
            Self::BitMask {
                and: low,
                or: middle,
                xor: high,
            }
        }
    }
}

const fn quad_op(control: u8) -> Option<SubgroupOp> {
    match control {
        0b10_11_00_01 => Some(SubgroupOp::QuadSwapX),
        0b01_00_11_10 => Some(SubgroupOp::QuadSwapY),
        0b00_01_10_11 => Some(SubgroupOp::QuadSwapDiagonal),
        0b00_00_00_00 | 0b01_01_01_01 | 0b10_10_10_10 | 0b11_11_11_11 => {
            Some(SubgroupOp::QuadBroadcast)
        }
        _ => None,
    }
}

const QUAD_IDENTITY: u8 = 0b11_10_01_00;

struct LaneMath<'c, 'a> {
    ctx: &'c mut LiftContext<'a>,
    block: BlockId,
}

impl LaneMath<'_, '_> {
    fn with_constant(&mut self, op: BinaryOp, lane: ValueId, rhs: u32) -> ValueId {
        let rhs = self.ctx.ssa.emit_const(ScalarType::U32, u64::from(rhs));
        emit_bin(self.ctx, self.block, ScalarType::U32, op, lane, rhs)
    }

    fn merge(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        emit_bin(
            self.ctx,
            self.block,
            ScalarType::U32,
            BinaryOp::BitOr,
            lhs,
            rhs,
        )
    }

    fn source_lane(&mut self, swizzle: LaneSwizzle) -> ValueId {
        let lane = self.ctx.emit_lane_id();
        match swizzle {
            LaneSwizzle::QuadPerm { control } => {
                emit_quad_perm_lane(self.ctx, self.block, lane, control)
            }
            LaneSwizzle::BitMask { and, or, xor } => {
                let kept = self.with_constant(BinaryOp::BitAnd, lane, and | !GROUP_LANE_MASK);
                let set = self.with_constant(BinaryOp::BitOr, kept, or);
                self.with_constant(BinaryOp::BitXor, set, xor)
            }
            LaneSwizzle::Rotate { kept_bits, lanes } => {
                let kept = self.with_constant(BinaryOp::BitAnd, lane, kept_bits | !GROUP_LANE_MASK);
                let rotated = self.with_constant(BinaryOp::Add, lane, lanes);
                let rotated =
                    self.with_constant(BinaryOp::BitAnd, rotated, !kept_bits & GROUP_LANE_MASK);
                self.merge(kept, rotated)
            }
            LaneSwizzle::FftReorder { kept_bits } => {
                let kept = self.with_constant(BinaryOp::BitAnd, lane, kept_bits | !GROUP_LANE_MASK);
                let reversed = self.ctx.ssa.emit(
                    self.block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Unary {
                        op: UnaryOp::BitReverse,
                        value: lane,
                    },
                );
                let reversed =
                    self.with_constant(BinaryOp::ShrLogical, reversed, u32::BITS - GROUP_LANE_BITS);
                let reversed =
                    self.with_constant(BinaryOp::ShrLogical, reversed, kept_bits.count_ones());
                self.merge(kept, reversed)
            }
        }
    }
}

fn emit_quad_op(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: SubgroupOp,
    value: ValueId,
    control: u8,
) -> ValueId {
    let mut args = vec![value];
    if op == SubgroupOp::QuadBroadcast {
        args.push(
            ctx.ssa
                .emit_const(ScalarType::U32, u64::from(control & 0b11)),
        );
    }
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Subgroup { op, args },
    )
}

pub(crate) fn lift_ds_swizzle(ctx: &mut LiftContext<'_>, block: BlockId, args: &DsArgs) {
    let value = ctx.ssa.read_reg(RegKey::Vgpr(args.addr), block);
    let swizzle = LaneSwizzle::decode(args.offset0, args.offset1);
    let quad = match swizzle {
        LaneSwizzle::QuadPerm {
            control: QUAD_IDENTITY,
        } => Some(value),
        LaneSwizzle::QuadPerm { control } => {
            quad_op(control).map(|op| emit_quad_op(ctx, block, op, value, control))
        }
        _ => None,
    };
    if let Some(swizzled) = quad
        && swizzled == value
    {
        ctx.write_vgpr(block, args.vdst, swizzled);
        return;
    }
    let source_lane = LaneMath { ctx, block }.source_lane(swizzle);
    let swizzled = quad.unwrap_or_else(|| emit_shuffle_u32(ctx, block, value, source_lane));
    let source_active = emit_src_lane_active(ctx, block, source_lane);
    let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
    let result = emit_sel(ctx, block, ScalarType::U32, source_active, swizzled, zero);
    ctx.write_vgpr(block, args.vdst, result);
}
