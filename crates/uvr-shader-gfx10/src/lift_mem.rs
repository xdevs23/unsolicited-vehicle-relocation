// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, IrOp, IrType, ResourceKind, ScalarType, ShaderError, SubgroupOp, ValueId,
};

use crate::descriptor_track::record_descriptor_slots;
use crate::lift::LiftContext;
use crate::lift_atomic::{
    is_buffer_atomic32_op, lift_ds_atomic, lift_flat_atomic, lift_mubuf_atomic,
};
use crate::lift_ds_permute::lift_ds_bpermute;
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};
use crate::ssa::RegKey;

pub struct SmemArgs {
    pub op: u8,
    pub sdata: ScalarDst,
    pub sbase: u8,
    pub soffset: u8,
    pub offset: i32,
}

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

pub struct DsArgs {
    pub op: u8,
    pub vdst: u8,
    pub addr: u8,
    pub data0: u8,
    pub data1: u8,
    pub offset0: u8,
    pub offset1: u8,
}

pub struct FlatArgs {
    pub op: u8,
    pub vdst: u8,
    pub addr: u8,
    pub data: u8,
    pub offset: i32,
    pub glc: bool,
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
    let step = ctx.ssa.emit_const(block, ScalarType::U32, u64::from(delta));
    add_u32(ctx, block, base, step)
}

pub fn lift_smem(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &SmemArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let dwords: u8 = match args.op {
        0x00 | 0x08 => 1,
        0x01 | 0x09 => 2,
        0x02 | 0x0A => 4,
        0x03 | 0x0B => 8,
        0x04 | 0x0C => 16,
        0x1F | 0x20 | 0x22 => return Ok(()),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };

    if let Some(kind) = ctx.descriptor_fetch_pcs.get(&pc).copied()
        && let ScalarDst::Sgpr(dst) = args.sdata
    {
        let slot = u32::try_from(args.offset).unwrap_or(0) / kind.stride_bytes();
        record_descriptor_slots(&mut ctx.sgpr_descriptor_slot, dst, dwords, kind, slot);
        return Ok(());
    }

    let imm_u32 = u32::from_ne_bytes(args.offset.to_ne_bytes());
    let mut base_off = ctx
        .ssa
        .emit_const(block, ScalarType::U32, u64::from(imm_u32));
    if args.soffset != SMEM_SOFFSET_NULL {
        let soff = ctx.ssa.read_reg(RegKey::Sgpr(args.soffset), block);
        base_off = add_u32(ctx, block, base_off, soff);
    }

    let binding_index = if (0x08..=0x0C).contains(&args.op) {
        ctx.resolve_descriptor_slot(args.sbase)
    } else {
        u32::from(args.sbase / 4)
    };
    let base_reg = match args.sdata {
        ScalarDst::Sgpr(reg) => {
            ctx.clear_descriptor_slot_range(reg, dwords);
            reg
        }
        _ => 0,
    };
    for lane in 0..dwords {
        let off = add_byte_stride(ctx, block, base_off, u32::from(lane) * 4);
        let loaded = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferLoad {
                binding_index,
                byte_offset: off,
            },
        );
        ctx.ssa
            .write_reg(RegKey::Sgpr(base_reg.wrapping_add(lane)), block, loaded);
    }
    Ok(())
}

fn buffer_index_stride_bytes(ctx: &LiftContext<'_>, binding_index: u32, dwords: u8) -> u32 {
    let is_cbv = ctx
        .container
        .bindings
        .iter()
        .any(|b| b.binding == binding_index && b.kind == ResourceKind::UniformBuffer);
    if is_cbv { 16 } else { u32::from(dwords) * 4 }
}

pub fn compute_buffer_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    binding_index: u32,
    dwords: u8,
) -> ValueId {
    let mut off = ctx
        .ssa
        .emit_const(block, ScalarType::U32, u64::from(args.offset));
    if args.idxen {
        let vindex = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
        let stride = buffer_index_stride_bytes(ctx, binding_index, dwords);
        let stride_const = ctx
            .ssa
            .emit_const(block, ScalarType::U32, u64::from(stride));
        let scaled = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs: vindex,
                rhs: stride_const,
            },
        );
        off = add_u32(ctx, block, off, scaled);
        if args.offen {
            let voff = ctx
                .ssa
                .read_reg(RegKey::Vgpr(args.vaddr.wrapping_add(1)), block);
            off = add_u32(ctx, block, off, voff);
        }
    } else if args.offen {
        let voff = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
        off = add_u32(ctx, block, off, voff);
    }
    if !matches!(args.soffset, SrcOperand::InlineInt(0) | SrcOperand::Null) {
        let soff = ctx.eval_src(block, args.soffset, ScalarType::U32);
        off = add_u32(ctx, block, off, soff);
    }
    off
}

fn lift_buffer_io(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    is_store: bool,
    dwords: u8,
) {
    let binding_index = ctx.resolve_descriptor_slot(args.srsrc);
    let base_off = compute_buffer_offset(ctx, block, args, binding_index, dwords);
    let predicate = if is_store {
        ctx.active_lane_predicate(block)
    } else {
        None
    };
    for lane in 0..dwords {
        let off = add_byte_stride(ctx, block, base_off, u32::from(lane) * 4);
        let vreg = args.vdata.wrapping_add(lane);
        if is_store {
            let val = ctx.ssa.read_reg(RegKey::Vgpr(vreg), block);
            ctx.ssa.emit_void(
                block,
                IrOp::BufferStore {
                    binding_index,
                    byte_offset: off,
                    value: val,
                    predicate,
                },
            );
        } else {
            let val = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index,
                    byte_offset: off,
                },
            );
            ctx.write_vgpr(block, vreg, val);
        }
    }
}

pub fn lift_mubuf(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if matches!(args.op, 0x71 | 0x72) {
        return Ok(());
    }
    if is_buffer_atomic32_op(args.op) {
        return lift_mubuf_atomic(ctx, block, args, pc);
    }
    let (is_store, dwords) = match args.op {
        0x00 | 0x08 | 0x0A | 0x0C => (false, 1u8),
        0x01 | 0x0D => (false, 2),
        0x02 | 0x0F => (false, 3),
        0x03 | 0x0E => (false, 4),
        0x04 | 0x18 | 0x1A | 0x1C => (true, 1),
        0x05 | 0x1D => (true, 2),
        0x06 | 0x1F => (true, 3),
        0x07 | 0x1E => (true, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    lift_buffer_io(ctx, block, args, is_store, dwords);
    Ok(())
}

pub fn lift_mtbuf(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let (is_store, dwords) = match args.op {
        0 | 8 => (false, 1u8),
        1 | 9 => (false, 2),
        2 | 10 => (false, 3),
        3 | 11 => (false, 4),
        4 | 12 => (true, 1),
        5 | 13 => (true, 2),
        6 | 14 => (true, 3),
        7 | 15 => (true, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    lift_buffer_io(ctx, block, args, is_store, dwords);
    Ok(())
}

pub fn lift_flat(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &FlatArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let vaddr = ctx.ssa.read_reg(RegKey::Vgpr(args.addr), block);
    let imm_bits = u32::from_ne_bytes(args.offset.to_ne_bytes());
    let imm = ctx
        .ssa
        .emit_const(block, ScalarType::U32, u64::from(imm_bits));
    let base_off = add_u32(ctx, block, vaddr, imm);
    let (is_store, dwords) = match args.op {
        0x30..=0x40 => return lift_flat_atomic(ctx, block, args, base_off, pc),
        0x0C => (false, 1u8),
        0x0D => (false, 2),
        0x0F => (false, 3),
        0x0E => (false, 4),
        0x1C => (true, 1),
        0x1D => (true, 2),
        0x1F => (true, 3),
        0x1E => (true, 4),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    let predicate = if is_store {
        ctx.active_lane_predicate(block)
    } else {
        None
    };

    for lane in 0..dwords {
        let off = add_byte_stride(ctx, block, base_off, u32::from(lane) * 4);
        if is_store {
            let val = ctx
                .ssa
                .read_reg(RegKey::Vgpr(args.data.wrapping_add(lane)), block);
            ctx.ssa.emit_void(
                block,
                IrOp::BufferStore {
                    binding_index: 0,
                    byte_offset: off,
                    value: val,
                    predicate,
                },
            );
        } else {
            let val = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index: 0,
                    byte_offset: off,
                },
            );
            ctx.write_vgpr(block, args.vdst.wrapping_add(lane), val);
        }
    }
    Ok(())
}

fn emit_shared_store(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_offset: ValueId,
    value: ValueId,
    predicate: Option<ValueId>,
) {
    ctx.ssa.emit_void(
        block,
        IrOp::SharedStore {
            byte_offset,
            value,
            predicate,
        },
    );
}

fn emit_ds_contiguous(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    base_addr: ValueId,
    reg_base: u8,
    dwords: u8,
    is_store: bool,
) {
    let predicate = if is_store {
        ctx.active_lane_predicate(block)
    } else {
        None
    };
    for lane in 0..dwords {
        let off = add_byte_stride(ctx, block, base_addr, u32::from(lane) * 4);
        let reg = reg_base.wrapping_add(lane);
        if is_store {
            let val = ctx.ssa.read_reg(RegKey::Vgpr(reg), block);
            emit_shared_store(ctx, block, off, val, predicate);
        } else {
            let val = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::SharedLoad { byte_offset: off },
            );
            ctx.write_vgpr(block, reg, val);
        }
    }
}

pub fn lift_ds(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &DsArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if args.op == 0x35 {
        let v = ctx.ssa.read_reg(RegKey::Vgpr(args.addr), block);
        let swizzled = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Subgroup {
                op: SubgroupOp::QuadSwapX,
                args: vec![v],
            },
        );
        ctx.write_vgpr(block, args.vdst, swizzled);
        return Ok(());
    }

    if args.op == 0x14 {
        return Ok(());
    }
    let addr = ctx.ssa.read_reg(RegKey::Vgpr(args.addr), block);
    let combined_off = u32::from(args.offset0) | (u32::from(args.offset1) << 8);
    if args.op == 0xB3 {
        lift_ds_bpermute(ctx, block, args, addr, combined_off);
        return Ok(());
    }
    if lift_ds_atomic(ctx, block, args, addr, combined_off) {
        return Ok(());
    }

    match args.op {
        0x36 | 0x76 | 0xFE | 0xFF => {
            let dwords = match args.op {
                0x36 => 1,
                0x76 => 2,
                0xFE => 3,
                _ => 4,
            };
            let base = add_byte_stride(ctx, block, addr, combined_off);
            emit_ds_contiguous(ctx, block, base, args.vdst, dwords, false);
        }
        0x37 | 0x38 => {
            let stride = if args.op == 0x38 { 256 } else { 4 };
            let off0 = add_byte_stride(ctx, block, addr, u32::from(args.offset0) * stride);
            let off1 = add_byte_stride(ctx, block, addr, u32::from(args.offset1) * stride);
            let u32_ty = IrType::Scalar(ScalarType::U32);
            let v0 = ctx
                .ssa
                .emit(block, u32_ty, IrOp::SharedLoad { byte_offset: off0 });
            let v1 = ctx
                .ssa
                .emit(block, u32_ty, IrOp::SharedLoad { byte_offset: off1 });
            ctx.write_vgpr(block, args.vdst, v0);
            ctx.write_vgpr(block, args.vdst.wrapping_add(1), v1);
        }
        0x0D | 0x4D | 0xDE | 0xDF => {
            let dwords = match args.op {
                0x0D => 1,
                0x4D => 2,
                0xDE => 3,
                _ => 4,
            };
            let base = add_byte_stride(ctx, block, addr, combined_off);
            emit_ds_contiguous(ctx, block, base, args.data0, dwords, true);
        }
        0x0E | 0x0F => {
            let stride = if args.op == 0x0F { 256 } else { 4 };
            let off0 = add_byte_stride(ctx, block, addr, u32::from(args.offset0) * stride);
            let off1 = add_byte_stride(ctx, block, addr, u32::from(args.offset1) * stride);
            let v0 = ctx.ssa.read_reg(RegKey::Vgpr(args.data0), block);
            let v1 = ctx.ssa.read_reg(RegKey::Vgpr(args.data1), block);
            let predicate = ctx.active_lane_predicate(block);
            emit_shared_store(ctx, block, off0, v0, predicate);
            emit_shared_store(ctx, block, off1, v1, predicate);
        }
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    }
    Ok(())
}
