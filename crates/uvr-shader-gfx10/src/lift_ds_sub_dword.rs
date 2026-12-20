// SPDX-License-Identifier: MIT

use uvr_shader_core::{AtomicOp, BinaryOp, BlockId, IrOp, IrType, ScalarType, UnaryOp, ValueId};

use crate::lift::LiftContext;
use crate::lift_ds::DsArgs;
use crate::lift_mem::add_byte_stride;
use crate::lift_vop_ext::emit_bin;
use crate::lift_vop3_bit_and_cvt::write_vgpr_half16;
use crate::ssa::RegKey;

#[derive(Clone, Copy)]
enum SubDwordWidth {
    B8,
    B16,
}

impl SubDwordWidth {
    const fn bits(self) -> u64 {
        match self {
            Self::B8 => 8,
            Self::B16 => 16,
        }
    }

    const fn value_mask(self) -> u64 {
        match self {
            Self::B8 => 0xFF,
            Self::B16 => 0xFFFF,
        }
    }

    const fn byte_lane_mask(self) -> u64 {
        match self {
            Self::B8 => 3,
            Self::B16 => 2,
        }
    }
}

#[derive(Clone, Copy)]
enum SubDwordDst {
    Full32,
    D16Lo,
    D16Hi,
}

#[derive(Clone, Copy)]
enum SubDwordDsOp {
    Write {
        width: SubDwordWidth,
        src_high: bool,
    },
    Read {
        width: SubDwordWidth,
        signed: bool,
        dst: SubDwordDst,
    },
}

const fn classify_sub_dword_ds(op: u8) -> Option<SubDwordDsOp> {
    match op {
        0x1E => Some(SubDwordDsOp::Write {
            width: SubDwordWidth::B8,
            src_high: false,
        }),
        0x1F => Some(SubDwordDsOp::Write {
            width: SubDwordWidth::B16,
            src_high: false,
        }),
        0x39 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: true,
            dst: SubDwordDst::Full32,
        }),
        0x3A => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: false,
            dst: SubDwordDst::Full32,
        }),
        0x3B => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B16,
            signed: true,
            dst: SubDwordDst::Full32,
        }),
        0x3C => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B16,
            signed: false,
            dst: SubDwordDst::Full32,
        }),
        0xA0 => Some(SubDwordDsOp::Write {
            width: SubDwordWidth::B8,
            src_high: true,
        }),
        0xA1 => Some(SubDwordDsOp::Write {
            width: SubDwordWidth::B16,
            src_high: true,
        }),
        0xA2 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: false,
            dst: SubDwordDst::D16Lo,
        }),
        0xA3 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: false,
            dst: SubDwordDst::D16Hi,
        }),
        0xA4 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: true,
            dst: SubDwordDst::D16Lo,
        }),
        0xA5 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B8,
            signed: true,
            dst: SubDwordDst::D16Hi,
        }),
        0xA6 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B16,
            signed: false,
            dst: SubDwordDst::D16Lo,
        }),
        0xA7 => Some(SubDwordDsOp::Read {
            width: SubDwordWidth::B16,
            signed: false,
            dst: SubDwordDst::D16Hi,
        }),
        _ => None,
    }
}

fn align_dword_and_bit_shift(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    width: SubDwordWidth,
) -> (ValueId, ValueId) {
    let dword_mask = ctx.ssa.emit_const(ScalarType::U32, u64::from(!3u32));
    let aligned_off = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        byte_off,
        dword_mask,
    );
    let lane_mask = ctx.ssa.emit_const(ScalarType::U32, width.byte_lane_mask());
    let byte_in_word = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        byte_off,
        lane_mask,
    );
    let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
    let bit_shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, byte_in_word, c3);
    (aligned_off, bit_shift)
}

fn emit_ds_sub_dword_write(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    data0: u8,
    width: SubDwordWidth,
    src_high: bool,
) {
    let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, block, byte_off, width);
    let raw = ctx.ssa.read_reg(RegKey::Vgpr(data0), block);
    let src = if src_high {
        let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, raw, c16)
    } else {
        raw
    };
    let val_mask = ctx.ssa.emit_const(ScalarType::U32, width.value_mask());
    let masked = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, src, val_mask);
    let lane_mask = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::Shl,
        val_mask,
        bit_shift,
    );
    let clear_mask = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Unary {
            op: UnaryOp::Not,
            value: lane_mask,
        },
    );
    let shifted_val = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::Shl,
        masked,
        bit_shift,
    );
    let predicate = ctx.active_lane_predicate(block);
    ctx.ssa.emit_void(
        block,
        IrOp::SharedAtomic {
            op: AtomicOp::And,
            byte_offset: aligned_off,
            value: clear_mask,
            predicate,
        },
    );
    ctx.ssa.emit_void(
        block,
        IrOp::SharedAtomic {
            op: AtomicOp::Or,
            byte_offset: aligned_off,
            value: shifted_val,
            predicate,
        },
    );
}

fn emit_ds_sub_dword_read(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    vdst: u8,
    width: SubDwordWidth,
    signed: bool,
    dst: SubDwordDst,
) {
    let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, block, byte_off, width);
    let word = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::SharedLoad {
            byte_offset: aligned_off,
        },
    );
    let count = ctx.ssa.emit_const(ScalarType::U32, width.bits());
    let (extract_scalar, base_word) = if signed {
        (
            ScalarType::I32,
            ctx.ensure_scalar(block, word, ScalarType::I32),
        )
    } else {
        (ScalarType::U32, word)
    };
    let extracted = ctx.ssa.emit(
        block,
        IrType::Scalar(extract_scalar),
        IrOp::BitFieldExtract {
            value: base_word,
            offset: bit_shift,
            count,
            signed,
        },
    );
    match dst {
        SubDwordDst::Full32 => ctx.write_vgpr(block, vdst, extracted),
        SubDwordDst::D16Lo | SubDwordDst::D16Hi => {
            let as_u32 = ctx.ensure_scalar(block, extracted, ScalarType::U32);
            let low16 = if signed {
                let mask16 = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
                emit_bin(
                    ctx,
                    block,
                    ScalarType::U32,
                    BinaryOp::BitAnd,
                    as_u32,
                    mask16,
                )
            } else {
                as_u32
            };
            write_vgpr_half16(ctx, block, vdst, low16, matches!(dst, SubDwordDst::D16Hi));
        }
    }
}

pub fn lift_ds_sub_dword(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &DsArgs,
    addr: ValueId,
    combined_off: u32,
) -> bool {
    let Some(sub_op) = classify_sub_dword_ds(args.op) else {
        return false;
    };
    let byte_off = add_byte_stride(ctx, block, addr, combined_off);
    match sub_op {
        SubDwordDsOp::Write { width, src_high } => {
            emit_ds_sub_dword_write(ctx, block, byte_off, args.data0, width, src_high);
        }
        SubDwordDsOp::Read { width, signed, dst } => {
            emit_ds_sub_dword_read(ctx, block, byte_off, args.vdst, width, signed, dst);
        }
    }
    true
}
