// SPDX-License-Identifier: MIT

use uvr_gfx10_desc::decode_gfx10_buffer_format;
use uvr_shader_core::{
    BinaryOp, BlockId, IrOp, IrType, MemoryScope, ResourceKind, ResourceRef, ScalarType,
    ShaderError, ValueId,
};

use crate::buffer_format_op::{BufferFormatDirection, mtbuf_format_op, mubuf_format_op};
use crate::cache_control::CacheControl;
use crate::descriptor_track::mubuf_is_cache_op;
use crate::lift::LiftContext;
use crate::lift_atomic::{is_buffer_atomic32_op, lift_mubuf_atomic};
use crate::lift_buffer_format::{FormatSource, lift_buffer_format};
use crate::lift_dispatch::dispatch_resource;
use crate::lift_ds_sub_dword::{
    SubDwordOp, SubDwordReadSpec, SubDwordWidth, align_dword_and_bit_shift,
    classify_flat_sub_dword, extract_and_write_sub_dword, prepare_write_masks_for_shift,
};
use crate::lift_index_stride::{IndexStride, emit_buffer_index_stride};
pub use crate::lift_smem::{SmemArgs, lift_smem};
use crate::operand::SrcOperand;
use crate::ssa::RegKey;

pub struct BufferArgs {
    pub op: u8,
    pub vdata: u8,
    pub vaddr: u8,
    pub srsrc: u8,
    pub soffset: SrcOperand,
    pub offset: u16,
    pub offen: bool,
    pub idxen: bool,
    pub cache: CacheControl,
}

pub fn add_u32(ctx: &mut LiftContext<'_>, block: BlockId, lhs: ValueId, rhs: ValueId) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        },
    )
}

pub fn add_byte_stride(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    base: ValueId,
    delta: u32,
) -> ValueId {
    if delta == 0 {
        return base;
    }
    let step = ctx.ssa.emit_const(ScalarType::U32, u64::from(delta));
    add_u32(ctx, block, base, step)
}

pub(crate) fn is_constant_buffer(ctx: &LiftContext<'_>, buffer: ResourceRef) -> bool {
    match buffer {
        ResourceRef::Binding(binding_index) => ctx
            .container
            .bindings
            .iter()
            .any(|b| b.binding == binding_index && b.kind == ResourceKind::UniformBuffer),
        ResourceRef::Heap { .. } => false,
    }
}

pub fn compute_non_indexed_buffer_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
) -> ValueId {
    let mut off = ctx.ssa.emit_const(ScalarType::U32, u64::from(args.offset));
    if args.offen {
        let voff = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
        off = add_u32(ctx, block, off, voff);
    }
    if !matches!(args.soffset, SrcOperand::InlineInt(0) | SrcOperand::Null) {
        let soff = ctx.eval_src(block, args.soffset, ScalarType::U32);
        off = add_u32(ctx, block, off, soff);
    }
    off
}

pub(crate) fn compute_buffer_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    buffer: ResourceRef,
    stride: IndexStride,
) -> ValueId {
    if !args.idxen {
        return compute_non_indexed_buffer_offset(ctx, block, args);
    }
    let mut off = ctx.ssa.emit_const(ScalarType::U32, u64::from(args.offset));
    let vindex = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
    let stride_val = emit_buffer_index_stride(ctx, block, args.srsrc, buffer, stride);
    let scaled = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::Mul,
            lhs: vindex,
            rhs: stride_val,
        },
    );
    off = add_u32(ctx, block, off, scaled);
    if args.offen {
        let voff = ctx
            .ssa
            .read_reg(RegKey::Vgpr(args.vaddr.wrapping_add(1)), block);
        off = add_u32(ctx, block, off, voff);
    }
    if !matches!(args.soffset, SrcOperand::InlineInt(0) | SrcOperand::Null) {
        let soff = ctx.eval_src(block, args.soffset, ScalarType::U32);
        off = add_u32(ctx, block, off, soff);
    }
    off
}

fn lift_raw_buffer_io(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    direction: BufferFormatDirection,
    dwords: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    let is_store = direction == BufferFormatDirection::Store;
    let resource = ctx.resolve_resource(*cur_block, pc, args.srsrc, 4)?;
    let predicate = is_store
        .then(|| ctx.active_lane_predicate(*cur_block))
        .flatten();
    let store_vals: Vec<ValueId> = if is_store {
        (0..dwords)
            .map(|lane| {
                ctx.ssa
                    .read_reg(RegKey::Vgpr(args.vdata.wrapping_add(lane)), *cur_block)
            })
            .collect()
    } else {
        Vec::new()
    };
    let shared_off =
        (!args.idxen).then(|| compute_non_indexed_buffer_offset(ctx, *cur_block, args));
    let stride = resource.index_stride(u32::from(dwords) * 4);
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let base_off =
            shared_off.unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, buffer, stride));
        for lane in 0..dwords {
            let off = add_byte_stride(ctx, *blk, base_off, u32::from(lane) * 4);
            if is_store {
                ctx.ssa.emit_void(
                    *blk,
                    IrOp::BufferStore {
                        buffer,
                        byte_offset: off,
                        value: store_vals[usize::from(lane)],
                        predicate,
                        coherent: args.cache.is_coherent(),
                    },
                );
            } else {
                let val = ctx.ssa.emit(
                    *blk,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        buffer,
                        byte_offset: off,
                        coherent: args.cache.is_coherent(),
                    },
                );
                ctx.write_vgpr(*blk, args.vdata.wrapping_add(lane), val);
            }
        }
        Ok(())
    })
}

fn lift_mubuf_sub_dword_load(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    spec: SubDwordReadSpec,
    pc: usize,
) -> Result<(), ShaderError> {
    let resource = ctx.resolve_resource(*cur_block, pc, args.srsrc, 4)?;
    let shared_off =
        (!args.idxen).then(|| compute_non_indexed_buffer_offset(ctx, *cur_block, args));
    let stride = resource.index_stride(4);
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let base_off =
            shared_off.unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, buffer, stride));
        let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, *blk, base_off, spec.width);
        let word = ctx.ssa.emit(
            *blk,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferLoad {
                buffer,
                byte_offset: aligned_off,
                coherent: args.cache.is_coherent(),
            },
        );
        extract_and_write_sub_dword(ctx, *blk, word, bit_shift, args.vdata, spec);
        Ok(())
    })
}

fn lift_mubuf_sub_dword_store(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    width: SubDwordWidth,
    src_high: bool,
    pc: usize,
) -> Result<(), ShaderError> {
    let resource = ctx.resolve_resource(*cur_block, pc, args.srsrc, 4)?;
    let predicate = ctx.active_lane_predicate(*cur_block);
    let shared_off =
        (!args.idxen).then(|| compute_non_indexed_buffer_offset(ctx, *cur_block, args));
    let stride = resource.index_stride(match width {
        SubDwordWidth::B8 => 1,
        SubDwordWidth::B16 => 2,
    });
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let base_off =
            shared_off.unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, buffer, stride));
        let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, *blk, base_off, width);
        let (clear_mask, shifted_val) =
            prepare_write_masks_for_shift(ctx, *blk, bit_shift, args.vdata, width, src_high);
        ctx.ssa.emit_void(
            *blk,
            IrOp::BufferMaskedStore {
                buffer,
                byte_offset: aligned_off,
                clear_mask,
                value: shifted_val,
                predicate,
                coherent: args.cache.is_coherent(),
            },
        );
        Ok(())
    })
}

pub(crate) fn emit_device_memory_barrier(ctx: &mut LiftContext<'_>, block: BlockId) {
    ctx.ssa.emit_void(
        block,
        IrOp::Barrier {
            execution: None,
            memory: MemoryScope::Device,
        },
    );
    ctx.cse_cache.clear();
}

pub fn lift_mubuf(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if mubuf_is_cache_op(args.op) {
        emit_device_memory_barrier(ctx, *cur_block);
        return Ok(());
    }
    if is_buffer_atomic32_op(args.op) {
        return lift_mubuf_atomic(ctx, cur_block, args, pc);
    }
    if let Some(sub_op) = classify_flat_sub_dword(args.op) {
        return match sub_op {
            SubDwordOp::Read(spec) => lift_mubuf_sub_dword_load(ctx, cur_block, args, spec, pc),
            SubDwordOp::Write { width, src_high } => {
                lift_mubuf_sub_dword_store(ctx, cur_block, args, width, src_high, pc)
            }
        };
    }
    if let Some(op) = mubuf_format_op(args.op) {
        return lift_buffer_format(ctx, cur_block, args, op, FormatSource::BoundView, pc);
    }
    let (direction, dwords) = match args.op {
        0x0C => (BufferFormatDirection::Load, 1u8),
        0x0D => (BufferFormatDirection::Load, 2),
        0x0F => (BufferFormatDirection::Load, 3),
        0x0E => (BufferFormatDirection::Load, 4),
        0x1C => (BufferFormatDirection::Store, 1),
        0x1D => (BufferFormatDirection::Store, 2),
        0x1F => (BufferFormatDirection::Store, 3),
        0x1E => (BufferFormatDirection::Store, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    lift_raw_buffer_io(ctx, cur_block, args, direction, dwords, pc)
}

pub fn lift_mtbuf(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    format: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    let unsupported = |opcode| ShaderError::UnsupportedInstruction {
        opcode: u32::from(opcode),
        offset: pc,
    };
    let op = mtbuf_format_op(args.op).ok_or_else(|| unsupported(args.op))?;
    let format = decode_gfx10_buffer_format(format).ok_or_else(|| unsupported(format))?;
    match FormatSource::from_instruction(format) {
        Some(source) => lift_buffer_format(ctx, cur_block, args, op, source, pc),
        None => lift_raw_buffer_io(
            ctx,
            cur_block,
            args,
            op.direction,
            op.access.register_dwords(),
            pc,
        ),
    }
}
