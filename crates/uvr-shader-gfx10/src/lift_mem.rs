// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ResourceKind, ResourceRef, ScalarType,
    ShaderError, ValueId,
};

use crate::descriptor_track::mubuf_is_cache_op;
use crate::lift::LiftContext;
use crate::lift_atomic::{is_buffer_atomic32_op, lift_mubuf_atomic};
use crate::lift_dispatch::dispatch_resource;
use crate::lift_dpp::and_opt_bool;
use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SBYTE, FLAT_OP_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_SSHORT, FLAT_OP_LOAD_UBYTE,
    FLAT_OP_LOAD_UBYTE_D16, FLAT_OP_LOAD_USHORT, SubDwordOp, SubDwordReadSpec,
    align_dword_and_bit_shift, classify_flat_sub_dword, extract_and_write_sub_dword,
};
pub use crate::lift_smem::{SmemArgs, lift_smem};
use crate::lift_vop_ext::emit_cmp;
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
    pub glc: bool,
}

#[derive(Clone, Copy)]
enum BufferIoKind {
    Load,
    RawStore,
    FormattedStore,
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

fn emit_buffer_index_stride(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    buffer: ResourceRef,
    dwords: u8,
) -> ValueId {
    let is_cbv = match buffer {
        ResourceRef::Binding(binding_index) => ctx
            .container
            .bindings
            .iter()
            .any(|b| b.binding == binding_index && b.kind == ResourceKind::UniformBuffer),
        ResourceRef::Heap { .. } => false,
    };
    if is_cbv {
        ctx.ssa.emit_const(ScalarType::U32, 16)
    } else {
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferStride {
                buffer,
                fallback_stride: u32::from(dwords) * 4,
            },
        )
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

fn compute_buffer_offset_with_stride(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    buffer: ResourceRef,
    dwords: u8,
) -> (ValueId, Option<ValueId>) {
    if !args.idxen {
        return (compute_non_indexed_buffer_offset(ctx, block, args), None);
    }
    let mut off = ctx.ssa.emit_const(ScalarType::U32, u64::from(args.offset));
    let vindex = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
    let stride_val = emit_buffer_index_stride(ctx, block, buffer, dwords);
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
    (off, Some(stride_val))
}

pub fn compute_buffer_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    buffer: ResourceRef,
    dwords: u8,
) -> ValueId {
    compute_buffer_offset_with_stride(ctx, block, args, buffer, dwords).0
}

fn lift_buffer_io(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    kind: BufferIoKind,
    dwords: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    let is_store = !matches!(kind, BufferIoKind::Load);
    let stride_guard_lanes = matches!(kind, BufferIoKind::FormattedStore) && dwords > 1;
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
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let (base_off, idxen_stride) = match shared_off {
            Some(off) => (off, None),
            None => compute_buffer_offset_with_stride(ctx, *blk, args, buffer, dwords),
        };
        let format_stride = stride_guard_lanes.then(|| {
            idxen_stride.unwrap_or_else(|| emit_buffer_index_stride(ctx, *blk, buffer, dwords))
        });
        for lane in 0..dwords {
            let off = add_byte_stride(ctx, *blk, base_off, u32::from(lane) * 4);
            let vreg = args.vdata.wrapping_add(lane);
            if is_store {
                let lane_predicate = match format_stride {
                    Some(stride) if lane > 0 => {
                        let min_bytes = ctx
                            .ssa
                            .emit_const(ScalarType::U32, (u64::from(lane) + 1) * 4);
                        let in_stride =
                            emit_cmp(ctx, *blk, ComparePredicate::Ge, stride, min_bytes);
                        and_opt_bool(ctx, *blk, predicate, Some(in_stride))
                    }
                    _ => predicate,
                };
                let val = store_vals[usize::from(lane)];
                ctx.ssa.emit_void(
                    *blk,
                    IrOp::BufferStore {
                        buffer,
                        byte_offset: off,
                        value: val,
                        predicate: lane_predicate,
                    },
                );
            } else {
                let val = ctx.ssa.emit(
                    *blk,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        buffer,
                        byte_offset: off,
                    },
                );
                ctx.write_vgpr(*blk, vreg, val);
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
    dispatch_resource(ctx, cur_block, args.srsrc, &resource, |ctx, blk, buffer| {
        let base_off =
            shared_off.unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, buffer, 1));
        let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, *blk, base_off, spec.width);
        let word = ctx.ssa.emit(
            *blk,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferLoad {
                buffer,
                byte_offset: aligned_off,
            },
        );
        extract_and_write_sub_dword(ctx, *blk, word, bit_shift, args.vdata, spec);
        Ok(())
    })
}

pub fn lift_mubuf(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if mubuf_is_cache_op(args.op) {
        return Ok(());
    }
    if is_buffer_atomic32_op(args.op) {
        return lift_mubuf_atomic(ctx, cur_block, args, pc);
    }
    if matches!(
        args.op,
        FLAT_OP_LOAD_UBYTE
            | FLAT_OP_LOAD_SBYTE
            | FLAT_OP_LOAD_USHORT
            | FLAT_OP_LOAD_SSHORT
            | FLAT_OP_LOAD_UBYTE_D16..=FLAT_OP_LOAD_SHORT_D16_HI
    ) && let Some(SubDwordOp::Read(spec)) = classify_flat_sub_dword(args.op)
    {
        return lift_mubuf_sub_dword_load(ctx, cur_block, args, spec, pc);
    }
    let (kind, dwords) = match args.op {
        0x00 | 0x0C => (BufferIoKind::Load, 1u8),
        0x01 | 0x0D => (BufferIoKind::Load, 2),
        0x02 | 0x0F => (BufferIoKind::Load, 3),
        0x03 | 0x0E => (BufferIoKind::Load, 4),
        0x04 => (BufferIoKind::FormattedStore, 1),
        0x05 => (BufferIoKind::FormattedStore, 2),
        0x06 => (BufferIoKind::FormattedStore, 3),
        0x07 => (BufferIoKind::FormattedStore, 4),
        0x18 | 0x1A | 0x1C => (BufferIoKind::RawStore, 1),
        0x1D => (BufferIoKind::RawStore, 2),
        0x1F => (BufferIoKind::RawStore, 3),
        0x1E => (BufferIoKind::RawStore, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    lift_buffer_io(ctx, cur_block, args, kind, dwords, pc)
}

pub fn lift_mtbuf(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let (kind, dwords) = match args.op {
        0 | 8 => (BufferIoKind::Load, 1u8),
        1 | 9 => (BufferIoKind::Load, 2),
        2 | 10 => (BufferIoKind::Load, 3),
        3 | 11 => (BufferIoKind::Load, 4),
        4 | 12 => (BufferIoKind::FormattedStore, 1),
        5 | 13 => (BufferIoKind::FormattedStore, 2),
        6 | 14 => (BufferIoKind::FormattedStore, 3),
        7 | 15 => (BufferIoKind::FormattedStore, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    lift_buffer_io(ctx, cur_block, args, kind, dwords, pc)
}
