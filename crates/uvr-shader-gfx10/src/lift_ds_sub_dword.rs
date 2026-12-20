// SPDX-License-Identifier: MIT

use uvr_shader_core::{AtomicOp, BinaryOp, BlockId, IrOp, IrType, ScalarType, UnaryOp, ValueId};

use crate::lift::LiftContext;
use crate::lift_ds::DsArgs;
use crate::lift_vop_ext::emit_bin;
use crate::lift_vop3_bit_and_cvt::write_vgpr_half16;
use crate::ssa::RegKey;

pub(crate) const FLAT_OP_LOAD_UBYTE: u8 = 0x08;
pub(crate) const FLAT_OP_LOAD_SBYTE: u8 = 0x09;
pub(crate) const FLAT_OP_LOAD_USHORT: u8 = 0x0A;
pub(crate) const FLAT_OP_LOAD_SSHORT: u8 = 0x0B;
pub(crate) const FLAT_OP_STORE_BYTE: u8 = 0x18;
pub(crate) const FLAT_OP_STORE_BYTE_D16_HI: u8 = 0x19;
pub(crate) const FLAT_OP_STORE_SHORT: u8 = 0x1A;
pub(crate) const FLAT_OP_STORE_SHORT_D16_HI: u8 = 0x1B;
pub(crate) const FLAT_OP_LOAD_UBYTE_D16: u8 = 0x20;
pub(crate) const FLAT_OP_LOAD_UBYTE_D16_HI: u8 = 0x21;
pub(crate) const FLAT_OP_LOAD_SBYTE_D16: u8 = 0x22;
pub(crate) const FLAT_OP_LOAD_SBYTE_D16_HI: u8 = 0x23;
pub(crate) const FLAT_OP_LOAD_SHORT_D16: u8 = 0x24;
pub(crate) const FLAT_OP_LOAD_SHORT_D16_HI: u8 = 0x25;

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
struct SubDwordReadSpec {
    width: SubDwordWidth,
    signed: bool,
    dst: SubDwordDst,
}

#[derive(Clone, Copy)]
enum SubDwordOp {
    Write {
        width: SubDwordWidth,
        src_high: bool,
    },
    Read(SubDwordReadSpec),
}

const fn classify_sub_dword_ds(op: u8) -> Option<SubDwordOp> {
    use SubDwordDst::{D16Hi, D16Lo, Full32};
    use SubDwordWidth::{B8, B16};
    match op {
        0x1E => Some(SubDwordOp::Write {
            width: B8,
            src_high: false,
        }),
        0x1F => Some(SubDwordOp::Write {
            width: B16,
            src_high: false,
        }),
        0x39 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: Full32,
        })),
        0x3A => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: Full32,
        })),
        0x3B => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B16,
            signed: true,
            dst: Full32,
        })),
        0x3C => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: Full32,
        })),
        0xA0 => Some(SubDwordOp::Write {
            width: B8,
            src_high: true,
        }),
        0xA1 => Some(SubDwordOp::Write {
            width: B16,
            src_high: true,
        }),
        0xA2 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: D16Lo,
        })),
        0xA3 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: D16Hi,
        })),
        0xA4 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: D16Lo,
        })),
        0xA5 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: D16Hi,
        })),
        0xA6 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: D16Lo,
        })),
        0xA7 => Some(SubDwordOp::Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: D16Hi,
        })),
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

fn prepare_sub_dword_write_masks(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    data_reg: u8,
    width: SubDwordWidth,
    src_high: bool,
) -> (ValueId, ValueId, ValueId) {
    let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, block, byte_off, width);
    let raw = ctx.ssa.read_reg(RegKey::Vgpr(data_reg), block);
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
    (aligned_off, clear_mask, shifted_val)
}

fn emit_ds_sub_dword_write(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    data0: u8,
    width: SubDwordWidth,
    src_high: bool,
) {
    let (aligned_off, clear_mask, shifted_val) =
        prepare_sub_dword_write_masks(ctx, block, byte_off, data0, width, src_high);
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

fn extract_and_write_sub_dword(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    word: ValueId,
    bit_shift: ValueId,
    vdst: u8,
    spec: SubDwordReadSpec,
) {
    let count = ctx.ssa.emit_const(ScalarType::U32, spec.width.bits());
    let (extract_scalar, base_word) = if spec.signed {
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
            signed: spec.signed,
        },
    );
    match spec.dst {
        SubDwordDst::Full32 => ctx.write_vgpr(block, vdst, extracted),
        SubDwordDst::D16Lo | SubDwordDst::D16Hi => {
            let as_u32 = ctx.ensure_scalar(block, extracted, ScalarType::U32);
            let low16 = if spec.signed {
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
            write_vgpr_half16(
                ctx,
                block,
                vdst,
                low16,
                matches!(spec.dst, SubDwordDst::D16Hi),
            );
        }
    }
}

fn emit_ds_sub_dword_read(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    byte_off: ValueId,
    vdst: u8,
    spec: SubDwordReadSpec,
) {
    let (aligned_off, bit_shift) = align_dword_and_bit_shift(ctx, block, byte_off, spec.width);
    let word = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::SharedLoad {
            byte_offset: aligned_off,
        },
    );
    extract_and_write_sub_dword(ctx, block, word, bit_shift, vdst, spec);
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
    let byte_off = if combined_off == 0 {
        addr
    } else {
        let imm = ctx.ssa.emit_const(ScalarType::U32, u64::from(combined_off));
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, addr, imm)
    };
    match sub_op {
        SubDwordOp::Write { width, src_high } => {
            emit_ds_sub_dword_write(ctx, block, byte_off, args.data0, width, src_high);
        }
        SubDwordOp::Read(spec) => {
            emit_ds_sub_dword_read(ctx, block, byte_off, args.vdst, spec);
        }
    }
    true
}

const fn classify_flat_sub_dword(op: u8) -> Option<SubDwordOp> {
    use SubDwordDst::{D16Hi, D16Lo, Full32};
    use SubDwordOp::{Read, Write};
    use SubDwordWidth::{B8, B16};
    match op {
        FLAT_OP_LOAD_UBYTE => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: Full32,
        })),
        FLAT_OP_LOAD_SBYTE => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: Full32,
        })),
        FLAT_OP_LOAD_USHORT => Some(Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: Full32,
        })),
        FLAT_OP_LOAD_SSHORT => Some(Read(SubDwordReadSpec {
            width: B16,
            signed: true,
            dst: Full32,
        })),
        FLAT_OP_STORE_BYTE => Some(Write {
            width: B8,
            src_high: false,
        }),
        FLAT_OP_STORE_BYTE_D16_HI => Some(Write {
            width: B8,
            src_high: true,
        }),
        FLAT_OP_STORE_SHORT => Some(Write {
            width: B16,
            src_high: false,
        }),
        FLAT_OP_STORE_SHORT_D16_HI => Some(Write {
            width: B16,
            src_high: true,
        }),
        FLAT_OP_LOAD_UBYTE_D16 => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: D16Lo,
        })),
        FLAT_OP_LOAD_UBYTE_D16_HI => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: false,
            dst: D16Hi,
        })),
        FLAT_OP_LOAD_SBYTE_D16 => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: D16Lo,
        })),
        FLAT_OP_LOAD_SBYTE_D16_HI => Some(Read(SubDwordReadSpec {
            width: B8,
            signed: true,
            dst: D16Hi,
        })),
        FLAT_OP_LOAD_SHORT_D16 => Some(Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: D16Lo,
        })),
        FLAT_OP_LOAD_SHORT_D16_HI => Some(Read(SubDwordReadSpec {
            width: B16,
            signed: false,
            dst: D16Hi,
        })),
        _ => None,
    }
}

pub fn lift_flat_sub_dword(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    vdst: u8,
    data: u8,
    byte_off: ValueId,
) -> bool {
    let Some(sub_op) = classify_flat_sub_dword(op) else {
        return false;
    };
    match sub_op {
        SubDwordOp::Read(spec) => {
            let (aligned_off, bit_shift) =
                align_dword_and_bit_shift(ctx, block, byte_off, spec.width);
            let word = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index: 0,
                    byte_offset: aligned_off,
                },
            );
            extract_and_write_sub_dword(ctx, block, word, bit_shift, vdst, spec);
        }
        SubDwordOp::Write { width, src_high } => {
            let (aligned_off, clear_mask, shifted_val) =
                prepare_sub_dword_write_masks(ctx, block, byte_off, data, width, src_high);
            let predicate = ctx.active_lane_predicate(block);
            ctx.ssa.emit_void(
                block,
                IrOp::BufferAtomic {
                    op: AtomicOp::And,
                    binding_index: 0,
                    byte_offset: aligned_off,
                    value: clear_mask,
                    predicate,
                },
            );
            ctx.ssa.emit_void(
                block,
                IrOp::BufferAtomic {
                    op: AtomicOp::Or,
                    binding_index: 0,
                    byte_offset: aligned_off,
                    value: shifted_val,
                    predicate,
                },
            );
        }
    }
    true
}
