// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrErrorKind, IrOp, IrType, ResourceRef, ScalarType,
    ShaderError, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_bvh_intersect::{BvhEmit, RayInputs};
use crate::lift_bvh_word1::{
    BOX_SORT_ENABLE, has_fetched_box_grow_one, is_box_sort_proven_one, is_box_sort_proven_zero,
    is_fetched_box_sort_opaque, is_inline_box_grow_proven_zero,
};
use crate::lift_global::{add_byte_stride_u64, add_u64};
use crate::lift_image::MimgArgs;
use crate::lift_vop_ext::emit_bin;
use crate::ssa::RegKey;

pub(crate) const NODE_TYPE_MASK: u64 = 0x7;
const NODE_POINTER_SHIFT: u64 = 3;
const BASE_ADDRESS_SHIFT: u64 = 8;
const BASE_ADDRESS_HIGH_MASK: u64 = 0xFF;
const TRIANGLE_RETURNS_BARYCENTRICS: u64 = 1 << 24;
const RESOURCE_TYPE_SHIFT: u64 = 28;
const RESOURCE_TYPE_BVH: u64 = 8;

#[derive(Clone, Copy)]
pub(crate) enum BvhNode {
    BufferOffset {
        buffer: ResourceRef,
        byte_offset: ValueId,
    },
    GuestAddress(ValueId),
}

#[derive(Clone, Copy)]
pub(crate) enum BoxHitOrder {
    NearestFirst,
    ChildSlots,
    NearestFirstIf(ValueId),
}

#[derive(Clone, Copy)]
pub(crate) enum BvhBase {
    Buffer(ResourceRef),
    GuestAddress(Option<ValueId>),
}

pub(crate) struct InlineBvhDescriptor {
    pub(crate) base: BvhBase,
    pub(crate) order: BoxHitOrder,
}

pub(crate) const fn unresolved_bvh_descriptor(
    block: BlockId,
    pc: usize,
    base_sgpr: u8,
) -> ShaderError {
    ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::UnresolvedBvhDescriptor { pc, base_sgpr },
    }
}

const fn unsupported_bvh_box_grow(block: BlockId, pc: usize, base_sgpr: u8) -> ShaderError {
    ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::UnsupportedBvhBoxGrow { pc, base_sgpr },
    }
}

fn check_inline_box_grow_zero(
    ctx: &LiftContext<'_>,
    block: BlockId,
    word1: ValueId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    if !is_inline_box_grow_proven_zero(&ctx.ssa, word1) {
        return Err(unsupported_bvh_box_grow(block, pc, args.srsrc));
    }
    Ok(())
}

fn check_fetched_box_grow_zero(
    ctx: &LiftContext<'_>,
    block: BlockId,
    word1: ValueId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    if has_fetched_box_grow_one(&ctx.ssa, word1) {
        return Err(unsupported_bvh_box_grow(block, pc, args.srsrc));
    }
    Ok(())
}

fn box_hit_order_from_word1(
    emit: &mut BvhEmit<'_, '_>,
    word1: ValueId,
    default_if_opaque: bool,
) -> BoxHitOrder {
    if is_box_sort_proven_one(&emit.ctx.ssa, word1) {
        return BoxHitOrder::NearestFirst;
    }
    if is_box_sort_proven_zero(&emit.ctx.ssa, word1) {
        return BoxHitOrder::ChildSlots;
    }
    if default_if_opaque && is_fetched_box_sort_opaque(emit.ctx, word1) {
        return BoxHitOrder::NearestFirst;
    }
    let sort_mask = emit.const_u32(BOX_SORT_ENABLE);
    let sort_bit = emit.ubin(BinaryOp::BitAnd, word1, sort_mask);
    BoxHitOrder::NearestFirstIf(emit.cmp(ComparePredicate::Eq, sort_bit, sort_mask))
}

pub(crate) fn read_fetched_bvh_order(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<BoxHitOrder, ShaderError> {
    if ctx.sgpr_descriptor_slot.contains_key(&args.srsrc) {
        return Ok(BoxHitOrder::NearestFirst);
    }
    let word1 = ctx
        .ssa
        .read_reg(RegKey::Sgpr(args.srsrc.wrapping_add(1)), block);
    check_fetched_box_grow_zero(ctx, block, word1, args, pc)?;
    let mut emit = BvhEmit {
        ctx,
        block,
        coherent: args.cache.is_coherent(),
    };
    Ok(box_hit_order_from_word1(&mut emit, word1, true))
}

pub(crate) fn read_inline_bvh_descriptor(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<Option<InlineBvhDescriptor>, ShaderError> {
    let [word0, word1, _, word3] = [0u8, 1, 2, 3].map(|word| {
        ctx.ssa
            .read_reg(RegKey::Sgpr(args.srsrc.wrapping_add(word)), block)
    });
    let Some(type_word) = ctx.ssa.const_bits(word3) else {
        return Ok(None);
    };
    if type_word >> RESOURCE_TYPE_SHIFT != RESOURCE_TYPE_BVH {
        return Ok(None);
    }
    if type_word & TRIANGLE_RETURNS_BARYCENTRICS == 0 {
        return Err(args.unsupported(pc));
    }
    check_inline_box_grow_zero(ctx, block, word1, args, pc)?;
    let word1_bits = ctx.ssa.const_bits(word1);
    let mut emit = BvhEmit {
        ctx,
        block,
        coherent: args.cache.is_coherent(),
    };
    let order = box_hit_order_from_word1(&mut emit, word1, false);
    let has_zero_base = emit.ctx.ssa.const_bits(word0) == Some(0)
        && word1_bits.is_some_and(|bits| bits & BASE_ADDRESS_HIGH_MASK == 0);
    let base = (!has_zero_base).then(|| {
        let high_mask = emit.const_u32(BASE_ADDRESS_HIGH_MASK);
        let base_high = emit.ubin(BinaryOp::BitAnd, word1, high_mask);
        let base_units = emit.ctx.concat_u64(block, word0, base_high);
        emit.u64_with_constant(BinaryOp::Shl, base_units, BASE_ADDRESS_SHIFT)
    });
    Ok(Some(InlineBvhDescriptor {
        base: BvhBase::GuestAddress(base),
        order,
    }))
}

impl BvhEmit<'_, '_> {
    fn u64_with_constant(&mut self, op: BinaryOp, lhs: ValueId, rhs: u64) -> ValueId {
        let rhs = self.ctx.ssa.emit_const(ScalarType::U64, rhs);
        emit_bin(self.ctx, self.block, ScalarType::U64, op, lhs, rhs)
    }

    fn node_byte_offset_u64(&mut self, ray: &RayInputs) -> ValueId {
        let pointer = match ray.node_ptr_hi {
            Some(hi) => self.ctx.concat_u64(self.block, ray.node_ptr_lo, hi),
            None => self.emit(
                IrType::Scalar(ScalarType::U64),
                IrOp::Convert {
                    value: ray.node_ptr_lo,
                },
            ),
        };
        let node_units = self.u64_with_constant(BinaryOp::BitAnd, pointer, !NODE_TYPE_MASK);
        self.u64_with_constant(BinaryOp::Shl, node_units, NODE_POINTER_SHIFT)
    }

    pub(crate) fn locate_node(&mut self, base: BvhBase, ray: &RayInputs) -> BvhNode {
        let node_offset = self.node_byte_offset_u64(ray);
        match base {
            BvhBase::Buffer(buffer) => BvhNode::BufferOffset {
                buffer,
                byte_offset: node_offset,
            },
            BvhBase::GuestAddress(base) => BvhNode::GuestAddress(match base {
                Some(base) => add_u64(self.ctx, self.block, base, node_offset),
                None => node_offset,
            }),
        }
    }

    pub(crate) fn node_in_active_lanes(&mut self, node: BvhNode, lane_active: ValueId) -> BvhNode {
        let inactive = self.ctx.ssa.emit_const(ScalarType::U64, 0);
        match node {
            BvhNode::BufferOffset {
                buffer,
                byte_offset,
            } => BvhNode::BufferOffset {
                buffer,
                byte_offset: self.sel(ScalarType::U64, lane_active, byte_offset, inactive),
            },
            BvhNode::GuestAddress(address) => {
                BvhNode::GuestAddress(self.sel(ScalarType::U64, lane_active, address, inactive))
            }
        }
    }

    pub(crate) fn load_node_u32(&mut self, node: BvhNode, delta: u32) -> ValueId {
        match node {
            BvhNode::BufferOffset {
                buffer,
                byte_offset,
            } => {
                let byte_offset =
                    add_byte_stride_u64(self.ctx, self.block, byte_offset, u64::from(delta));
                self.emit(
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        buffer,
                        byte_offset,
                        coherent: self.coherent,
                    },
                )
            }
            BvhNode::GuestAddress(address) => {
                let address = add_byte_stride_u64(self.ctx, self.block, address, u64::from(delta));
                self.ctx
                    .emit_lane_global_load(self.block, address, self.coherent)
            }
        }
    }
}
