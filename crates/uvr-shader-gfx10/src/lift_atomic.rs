// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    AtomicOp, BlockId, ImageDim, IrOp, IrType, ScalarType, ShaderError, ValueId,
};

use crate::decoder::Gfx10InstKind;
use crate::lift::LiftContext;
use crate::lift_dispatch::dispatch_bindings;
use crate::lift_ds::{DsArgs, lift_ds};
use crate::lift_global::{FlatArgs, lift_flat};
use crate::lift_image::{MimgArgs, build_coord_and_sample};
use crate::lift_mem::{BufferArgs, add_byte_stride, compute_buffer_offset};
use crate::opcodes::{DS_MAX_F32, DS_MAX_RTN_F32, DS_MIN_F32, DS_MIN_RTN_F32};
use crate::ssa::RegKey;

const fn classify_buffer_atomic32(op: u8) -> Option<AtomicOp> {
    match op {
        0x30 => Some(AtomicOp::Exchange),
        0x32 => Some(AtomicOp::Add),
        0x33 => Some(AtomicOp::Sub),
        0x34 => Some(AtomicOp::CSub),
        0x35 => Some(AtomicOp::SMin),
        0x36 => Some(AtomicOp::UMin),
        0x37 => Some(AtomicOp::SMax),
        0x38 => Some(AtomicOp::UMax),
        0x39 => Some(AtomicOp::And),
        0x3A => Some(AtomicOp::Or),
        0x3B => Some(AtomicOp::Xor),
        0x3C => Some(AtomicOp::IncWrap),
        0x3D => Some(AtomicOp::DecWrap),
        _ => None,
    }
}

pub const fn is_buffer_atomic32_op(op: u8) -> bool {
    matches!(op, 0x30..=0x3D)
}

pub fn lift_mubuf_atomic(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let bindings = ctx.resolve_descriptor_slots(pc, args.srsrc, 4)?;
    let atomic_kind = if args.op == 0x31 {
        None
    } else if let Some(op) = classify_buffer_atomic32(args.op) {
        Some(op)
    } else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    let predicate = ctx.active_lane_predicate(*cur_block);
    let value = ctx.ssa.read_reg(RegKey::Vgpr(args.vdata), *cur_block);
    let comparator = (args.op == 0x31).then(|| {
        ctx.ssa
            .read_reg(RegKey::Vgpr(args.vdata.wrapping_add(1)), *cur_block)
    });
    let shared_off = (!args.idxen).then(|| compute_buffer_offset(ctx, *cur_block, args, 0, 1));
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        &bindings,
        |ctx, blk, binding_index| {
            let base_off = shared_off
                .unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, binding_index, 1));
            let old = match (atomic_kind, comparator) {
                (None, Some(comp)) => ctx.ssa.emit(
                    *blk,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferAtomicCompareExchange {
                        binding_index,
                        byte_offset: base_off,
                        comparator: comp,
                        value,
                        predicate,
                    },
                ),
                (Some(op), _) => ctx.ssa.emit(
                    *blk,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferAtomic {
                        op,
                        binding_index,
                        byte_offset: base_off,
                        value,
                        predicate,
                    },
                ),
                (None, None) => {
                    return Err(ShaderError::UnsupportedInstruction {
                        opcode: u32::from(args.op),
                        offset: pc,
                    });
                }
            };
            if args.glc {
                ctx.write_vgpr(*blk, args.vdata, old);
            }
            Ok(())
        },
    )
}

const fn classify_ds_atomic32(op: u8) -> Option<(AtomicOp, bool)> {
    match op {
        0x00 => Some((AtomicOp::Add, false)),
        0x01 => Some((AtomicOp::Sub, false)),
        0x03 => Some((AtomicOp::IncWrap, false)),
        0x04 => Some((AtomicOp::DecWrap, false)),
        0x05 => Some((AtomicOp::SMin, false)),
        0x06 => Some((AtomicOp::SMax, false)),
        0x07 => Some((AtomicOp::UMin, false)),
        0x08 => Some((AtomicOp::UMax, false)),
        0x09 => Some((AtomicOp::And, false)),
        0x0A => Some((AtomicOp::Or, false)),
        0x0B => Some((AtomicOp::Xor, false)),
        DS_MIN_F32 => Some((AtomicOp::FMin, false)),
        DS_MAX_F32 => Some((AtomicOp::FMax, false)),
        0x20 => Some((AtomicOp::Add, true)),
        0x21 => Some((AtomicOp::Sub, true)),
        0x23 => Some((AtomicOp::IncWrap, true)),
        0x24 => Some((AtomicOp::DecWrap, true)),
        0x25 => Some((AtomicOp::SMin, true)),
        0x26 => Some((AtomicOp::SMax, true)),
        0x27 => Some((AtomicOp::UMin, true)),
        0x28 => Some((AtomicOp::UMax, true)),
        0x29 => Some((AtomicOp::And, true)),
        0x2A => Some((AtomicOp::Or, true)),
        0x2B => Some((AtomicOp::Xor, true)),
        0x2D => Some((AtomicOp::Exchange, true)),
        DS_MIN_RTN_F32 => Some((AtomicOp::FMin, true)),
        DS_MAX_RTN_F32 => Some((AtomicOp::FMax, true)),
        _ => None,
    }
}

pub fn lift_ds_atomic(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &DsArgs,
    addr: ValueId,
    combined_off: u32,
) -> bool {
    let byte_offset = add_byte_stride(ctx, block, addr, combined_off);
    let predicate = ctx.active_lane_predicate(block);
    if matches!(args.op, 0x10 | 0x30) {
        let comparator = ctx.ssa.read_reg(RegKey::Vgpr(args.data0), block);
        let value = ctx.ssa.read_reg(RegKey::Vgpr(args.data1), block);
        let old = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::SharedAtomicCompareExchange {
                byte_offset,
                comparator,
                value,
                predicate,
            },
        );
        if args.op == 0x30 {
            ctx.write_vgpr(block, args.vdst, old);
        }
        return true;
    }
    let Some((op, has_rtn)) = classify_ds_atomic32(args.op) else {
        return false;
    };
    let value = ctx.ssa.read_reg(RegKey::Vgpr(args.data0), block);
    let old = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::SharedAtomic {
            op,
            byte_offset,
            value,
            predicate,
        },
    );
    if has_rtn {
        ctx.write_vgpr(block, args.vdst, old);
    }
    true
}

const fn classify_mimg_atomic(op: u8) -> Option<AtomicOp> {
    match op {
        0x0F => Some(AtomicOp::Exchange),
        0x11 => Some(AtomicOp::Add),
        0x12 => Some(AtomicOp::Sub),
        0x14 => Some(AtomicOp::SMin),
        0x15 => Some(AtomicOp::UMin),
        0x16 => Some(AtomicOp::SMax),
        0x17 => Some(AtomicOp::UMax),
        0x18 => Some(AtomicOp::And),
        0x19 => Some(AtomicOp::Or),
        0x1A => Some(AtomicOp::Xor),
        0x1B => Some(AtomicOp::IncWrap),
        0x1C => Some(AtomicOp::DecWrap),
        _ => None,
    }
}

pub fn lift_mimg_atomic(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture_bindings: &[u32],
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let (atomic_kind, is_64bit) = if args.op == 0x10 {
        match args.dmask {
            0x3 => (None, false),
            0xF => (None, true),
            _ => {
                return Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(args.op),
                    offset: pc,
                });
            }
        }
    } else if let Some(op) = classify_mimg_atomic(args.op) {
        match args.dmask {
            0x1 => (Some(op), false),
            0x3 => (Some(op), true),
            _ => {
                return Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(args.op),
                    offset: pc,
                });
            }
        }
    } else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    let predicate = ctx.active_lane_predicate(*cur_block);
    let (coords, sample) = build_coord_and_sample(ctx, *cur_block, args.vaddrs, dim);
    let (result_ty, value, comparator) = if is_64bit {
        let value = ctx.read_pair_u64(
            *cur_block,
            RegKey::Vgpr(args.vdata),
            RegKey::Vgpr(args.vdata.wrapping_add(1)),
        );
        let comparator = (args.op == 0x10).then(|| {
            ctx.read_pair_u64(
                *cur_block,
                RegKey::Vgpr(args.vdata.wrapping_add(2)),
                RegKey::Vgpr(args.vdata.wrapping_add(3)),
            )
        });
        (IrType::Scalar(ScalarType::U64), value, comparator)
    } else {
        let value = ctx.ssa.read_reg(RegKey::Vgpr(args.vdata), *cur_block);
        let comparator = (args.op == 0x10).then(|| {
            ctx.ssa
                .read_reg(RegKey::Vgpr(args.vdata.wrapping_add(1)), *cur_block)
        });
        (IrType::Scalar(ScalarType::U32), value, comparator)
    };
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        texture_bindings,
        |ctx, blk, texture_binding| {
            let old = match (atomic_kind, comparator) {
                (None, Some(comp)) => ctx.ssa.emit(
                    *blk,
                    result_ty,
                    IrOp::ImageAtomicCompareExchange {
                        texture_binding,
                        dim,
                        coords,
                        sample,
                        comparator: comp,
                        value,
                        predicate,
                    },
                ),
                (Some(op), _) => ctx.ssa.emit(
                    *blk,
                    result_ty,
                    IrOp::ImageAtomic {
                        op,
                        texture_binding,
                        dim,
                        coords,
                        sample,
                        value,
                        predicate,
                    },
                ),
                (None, None) => {
                    return Err(ShaderError::UnsupportedInstruction {
                        opcode: u32::from(args.op),
                        offset: pc,
                    });
                }
            };
            if args.glc {
                ctx.write_vgpr(*blk, args.vdata, old);
            }
            Ok(())
        },
    )
}

const fn classify_flat_atomic32(op: u8) -> Option<AtomicOp> {
    match op {
        0x30 => Some(AtomicOp::Exchange),
        0x32 => Some(AtomicOp::Add),
        0x33 => Some(AtomicOp::Sub),
        0x35 => Some(AtomicOp::SMin),
        0x36 => Some(AtomicOp::UMin),
        0x37 => Some(AtomicOp::SMax),
        0x38 => Some(AtomicOp::UMax),
        0x39 => Some(AtomicOp::And),
        0x3A => Some(AtomicOp::Or),
        0x3B => Some(AtomicOp::Xor),
        0x3C => Some(AtomicOp::IncWrap),
        0x3D => Some(AtomicOp::DecWrap),
        0x3F => Some(AtomicOp::FMin),
        0x40 => Some(AtomicOp::FMax),
        _ => None,
    }
}

pub fn lift_flat_atomic(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &FlatArgs,
    addr: ValueId,
    pc: usize,
) -> Result<(), ShaderError> {
    let predicate = ctx.active_lane_predicate(block);
    let old = if args.op == 0x31 {
        let expected = ctx
            .ssa
            .read_reg(RegKey::Vgpr(args.data.wrapping_add(1)), block);
        let desired = ctx.ssa.read_reg(RegKey::Vgpr(args.data), block);
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::GlobalAtomicCompareExchange {
                addr,
                expected,
                desired,
                predicate,
            },
        )
    } else if let Some(atomic_op) = classify_flat_atomic32(args.op) {
        let value = ctx.ssa.read_reg(RegKey::Vgpr(args.data), block);
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::GlobalAtomic {
                op: atomic_op,
                addr,
                value,
                predicate,
            },
        )
    } else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    if args.glc {
        ctx.write_vgpr(block, args.vdst, old);
    }
    Ok(())
}

pub fn lift_ds_or_flat(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    inst: &Gfx10InstKind,
    pc: usize,
) -> Result<(), ShaderError> {
    match *inst {
        Gfx10InstKind::Ds {
            op,
            vdst,
            addr,
            data0,
            data1,
            offset0,
            offset1,
            ..
        } => lift_ds(
            ctx,
            *cur_block,
            &DsArgs {
                op,
                vdst,
                addr,
                data0,
                data1,
                offset0,
                offset1,
            },
            pc,
        ),
        Gfx10InstKind::Flat {
            segment,
            op,
            vdst,
            addr,
            data,
            saddr,
            offset,
            glc,
        } => lift_flat(
            ctx,
            cur_block,
            &FlatArgs {
                segment,
                op,
                vdst,
                addr,
                data,
                saddr,
                offset,
                glc,
            },
            pc,
        ),
        _ => Ok(()),
    }
}
