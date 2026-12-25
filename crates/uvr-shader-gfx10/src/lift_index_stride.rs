// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ResourceRef, ScalarType, ValueId};

use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::lift_mem::is_constant_buffer;
use crate::lift_vop_ext::emit_bin;
use crate::ssa::RegKey;

const DESCRIPTOR_STRIDE_SHIFT: u32 = 16;
const DESCRIPTOR_STRIDE_MASK: u32 = 0x3FFF;
const CONSTANT_BUFFER_STRIDE: u64 = 16;

#[derive(Clone, Copy)]
pub(crate) enum IndexStride {
    InlineDescriptor,
    BoundView { fallback_stride: u32 },
}

impl ResourceChoices {
    pub(crate) const fn index_stride(&self, fallback_stride: u32) -> IndexStride {
        match self {
            Self::RootDescriptor(_) => IndexStride::InlineDescriptor,
            Self::Heap(_) | Self::Bindings(_) => IndexStride::BoundView { fallback_stride },
        }
    }
}

fn emit_inline_descriptor_stride(ctx: &mut LiftContext<'_>, block: BlockId, srsrc: u8) -> ValueId {
    let word1 = ctx.ssa.read_reg(RegKey::Sgpr(srsrc.wrapping_add(1)), block);
    if let Some(bits) = ctx.ssa.const_bits(word1) {
        let stride = (bits >> DESCRIPTOR_STRIDE_SHIFT) & u64::from(DESCRIPTOR_STRIDE_MASK);
        return ctx.ssa.emit_const(ScalarType::U32, stride);
    }
    let shift = ctx
        .ssa
        .emit_const(ScalarType::U32, u64::from(DESCRIPTOR_STRIDE_SHIFT));
    let mask = ctx
        .ssa
        .emit_const(ScalarType::U32, u64::from(DESCRIPTOR_STRIDE_MASK));
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        word1,
        shift,
    );
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, mask)
}

pub(crate) fn emit_buffer_index_stride(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    srsrc: u8,
    buffer: ResourceRef,
    stride: IndexStride,
) -> ValueId {
    match stride {
        IndexStride::InlineDescriptor => emit_inline_descriptor_stride(ctx, block, srsrc),
        IndexStride::BoundView { .. } if is_constant_buffer(ctx, buffer) => {
            ctx.ssa.emit_const(ScalarType::U32, CONSTANT_BUFFER_STRIDE)
        }
        IndexStride::BoundView { fallback_stride } => ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferStride {
                buffer,
                fallback_stride,
            },
        ),
    }
}
