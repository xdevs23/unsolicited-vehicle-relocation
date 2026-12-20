// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrOp, IrType, ScalarType, ShaderError, SubgroupOp, ValueId};

use crate::descriptor_track::{DS_OP_BPERMUTE_B32, DS_OP_SWIZZLE_B32};
use crate::lift::LiftContext;
use crate::lift_atomic::lift_ds_atomic;
use crate::lift_ds_permute::lift_ds_bpermute;
use crate::lift_ds_sub_dword::lift_ds_sub_dword;
use crate::lift_mem::add_byte_stride;
use crate::ssa::RegKey;

pub struct DsArgs {
    pub op: u8,
    pub vdst: u8,
    pub addr: u8,
    pub data0: u8,
    pub data1: u8,
    pub offset0: u8,
    pub offset1: u8,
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
    if args.op == DS_OP_SWIZZLE_B32 {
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
    if args.op == DS_OP_BPERMUTE_B32 {
        lift_ds_bpermute(ctx, block, args, addr, combined_off);
        return Ok(());
    }
    if lift_ds_atomic(ctx, block, args, addr, combined_off) {
        return Ok(());
    }
    if lift_ds_sub_dword(ctx, block, args, addr, combined_off) {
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
