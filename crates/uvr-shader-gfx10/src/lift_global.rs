// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, ShaderStage,
    SubgroupOp, UnaryOp, ValueId,
};

use crate::decoder::FlatSegment;
use crate::descriptor_track::GFX10_SGPR_COUNT;
use crate::lift::LiftContext;
use crate::lift_atomic::lift_flat_atomic;
use crate::lift_dispatch::ensure_loop_header_pre_split;
use crate::lift_ds_sub_dword::{
    SubDwordOp, SubDwordWidth, classify_flat_sub_dword, extract_and_write_sub_dword,
    prepare_write_masks_for_shift,
};
use crate::lift_mem::SmemArgs;
use crate::lift_vop_ext::emit_bin;
use crate::operand::{FLAT_SADDR_OFF, FLAT_SADDR_OFF_LEGACY, SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL};
use crate::ssa::RegKey;

pub struct FlatArgs {
    pub segment: FlatSegment,
    pub op: u8,
    pub vdst: u8,
    pub addr: u8,
    pub data: u8,
    pub saddr: u8,
    pub offset: i32,
    pub glc: bool,
}

pub fn add_u64(ctx: &mut LiftContext<'_>, block: BlockId, lhs: ValueId, rhs: ValueId) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U64),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        },
    )
}

pub fn add_byte_stride_u64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    base: ValueId,
    delta: u64,
) -> ValueId {
    if delta == 0 {
        return base;
    }
    let step = ctx.ssa.emit_const(ScalarType::U64, delta);
    add_u64(ctx, block, base, step)
}

pub fn add_signed_offset_u64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    base: ValueId,
    offset: i32,
) -> ValueId {
    if offset == 0 {
        return base;
    }
    let imm_u64 = u64::from_ne_bytes(i64::from(offset).to_ne_bytes());
    let imm = ctx.ssa.emit_const(ScalarType::U64, imm_u64);
    add_u64(ctx, block, base, imm)
}

fn align_dword_u64(ctx: &mut LiftContext<'_>, block: BlockId, addr_u64: ValueId) -> ValueId {
    let dword_mask = ctx.ssa.emit_const(ScalarType::U64, !3u64);
    emit_bin(
        ctx,
        block,
        ScalarType::U64,
        BinaryOp::BitAnd,
        addr_u64,
        dword_mask,
    )
}

fn align_dword_and_bit_shift_u64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    addr_u64: ValueId,
    width: SubDwordWidth,
) -> (ValueId, ValueId) {
    let aligned_addr = align_dword_u64(ctx, block, addr_u64);
    let addr_lo = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Convert { value: addr_u64 },
    );
    let lane_mask = ctx.ssa.emit_const(ScalarType::U32, width.byte_lane_mask());
    let byte_in_word = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        addr_lo,
        lane_mask,
    );
    let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
    let bit_shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, byte_in_word, c3);
    (aligned_addr, bit_shift)
}

#[derive(Clone, Copy)]
struct SubDwordCasInputs {
    aligned_addr: ValueId,
    clear_mask: ValueId,
    shifted_val: ValueId,
}

fn emit_global_sub_dword_cas_body(
    ctx: &mut LiftContext<'_>,
    cas_body: BlockId,
    cas_merge: BlockId,
    cas_cont: BlockId,
    inputs: SubDwordCasInputs,
    pending: ValueId,
    expected: ValueId,
) -> (ValueId, ValueId) {
    let cleared = emit_bin(
        ctx,
        cas_body,
        ScalarType::U32,
        BinaryOp::BitAnd,
        expected,
        inputs.clear_mask,
    );
    let desired = emit_bin(
        ctx,
        cas_body,
        ScalarType::U32,
        BinaryOp::BitOr,
        cleared,
        inputs.shifted_val,
    );
    let observed = ctx.ssa.emit(
        cas_body,
        IrType::Scalar(ScalarType::U32),
        IrOp::GlobalAtomicCompareExchange {
            addr: inputs.aligned_addr,
            expected,
            desired,
            predicate: Some(pending),
        },
    );
    let cas_ok = ctx.ssa.emit(
        cas_body,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Compare {
            predicate: ComparePredicate::Eq,
            lhs: observed,
            rhs: expected,
        },
    );
    let cas_retry = ctx.ssa.emit(
        cas_body,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Unary {
            op: UnaryOp::Not,
            value: cas_ok,
        },
    );
    let next_pending = emit_bin(
        ctx,
        cas_body,
        ScalarType::Bool,
        BinaryOp::BitAnd,
        pending,
        cas_retry,
    );
    let lane_done = ctx.ssa.emit(
        cas_body,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Unary {
            op: UnaryOp::Not,
            value: next_pending,
        },
    );
    let all_done = ctx.ssa.emit(
        cas_body,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Subgroup {
            op: SubgroupOp::All,
            args: vec![lane_done],
        },
    );
    ctx.ssa.emit_void(
        cas_body,
        IrOp::BranchConditional {
            cond: all_done,
            true_target: cas_merge,
            false_target: cas_cont,
            merge_block: None,
        },
    );
    (next_pending, observed)
}

fn emit_global_sub_dword_store_cas(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    inputs: SubDwordCasInputs,
) -> Result<(), ShaderError> {
    ensure_loop_header_pre_split(ctx, cur_block)?;
    let pre_block = *cur_block;
    let mut init_pending = ctx
        .active_lane_predicate(pre_block)
        .unwrap_or_else(|| ctx.ssa.emit_const(ScalarType::Bool, 1));
    if ctx.container.stage == ShaderStage::Fragment {
        let is_helper = ctx.ssa.emit(
            pre_block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::IsHelperInvocation,
        );
        let not_helper = ctx.ssa.emit(
            pre_block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Unary {
                op: UnaryOp::Not,
                value: is_helper,
            },
        );
        init_pending = emit_bin(
            ctx,
            pre_block,
            ScalarType::Bool,
            BinaryOp::BitAnd,
            init_pending,
            not_helper,
        );
    }
    let init_expected = ctx.ssa.emit(
        pre_block,
        IrType::Scalar(ScalarType::U32),
        IrOp::GlobalLoad {
            addr: inputs.aligned_addr,
        },
    );

    let cas_head = ctx.ssa.alloc_block(vec![pre_block], false)?;
    let cas_body = ctx.ssa.alloc_block(vec![cas_head], true)?;
    let cas_cont = ctx.ssa.alloc_block(vec![cas_body], true)?;
    let cas_merge = ctx.ssa.alloc_block(vec![cas_body], true)?;

    ctx.ssa
        .emit_void(pre_block, IrOp::Branch { target: cas_head });

    let pending = ctx
        .ssa
        .alloc_explicit_phi(cas_head, IrType::Scalar(ScalarType::Bool));
    let expected = ctx
        .ssa
        .alloc_explicit_phi(cas_head, IrType::Scalar(ScalarType::U32));
    ctx.ssa.emit_void(
        cas_head,
        IrOp::LoopMerge {
            merge_block: cas_merge,
            continue_block: cas_cont,
        },
    );
    ctx.ssa
        .emit_void(cas_head, IrOp::Branch { target: cas_body });

    let (next_pending, observed) = emit_global_sub_dword_cas_body(
        ctx, cas_body, cas_merge, cas_cont, inputs, pending, expected,
    );

    ctx.ssa
        .emit_void(cas_cont, IrOp::Branch { target: cas_head });
    ctx.ssa.set_explicit_phi_incoming(
        cas_head,
        pending,
        vec![(pre_block, init_pending), (cas_cont, next_pending)],
    );
    ctx.ssa.set_explicit_phi_incoming(
        cas_head,
        expected,
        vec![(pre_block, init_expected), (cas_cont, observed)],
    );
    ctx.ssa.set_block_preds(cas_head, vec![pre_block, cas_cont]);
    ctx.ssa.seal_block(cas_head);
    *cur_block = cas_merge;
    ctx.cse_cache.clear();
    Ok(())
}

fn lift_flat_sub_dword(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    op: u8,
    vdst: u8,
    data: u8,
    addr_u64: ValueId,
) -> Result<bool, ShaderError> {
    let Some(sub_op) = classify_flat_sub_dword(op) else {
        return Ok(false);
    };
    match sub_op {
        SubDwordOp::Read(spec) => {
            let block = *cur_block;
            let (aligned_addr, bit_shift) =
                align_dword_and_bit_shift_u64(ctx, block, addr_u64, spec.width);
            let word = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::GlobalLoad { addr: aligned_addr },
            );
            extract_and_write_sub_dword(ctx, block, word, bit_shift, vdst, spec);
        }
        SubDwordOp::Write { width, src_high } => {
            let block = *cur_block;
            let (aligned_addr, bit_shift) =
                align_dword_and_bit_shift_u64(ctx, block, addr_u64, width);
            let (clear_mask, shifted_val) =
                prepare_write_masks_for_shift(ctx, block, bit_shift, data, width, src_high);
            emit_global_sub_dword_store_cas(
                ctx,
                cur_block,
                SubDwordCasInputs {
                    aligned_addr,
                    clear_mask,
                    shifted_val,
                },
            )?;
        }
    }
    Ok(true)
}

fn compute_flat_addr_u64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &FlatArgs,
    pc: usize,
) -> Result<ValueId, ShaderError> {
    let base = match args.segment {
        FlatSegment::Scratch => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
        FlatSegment::Flat => ctx.read_pair_u64(
            block,
            RegKey::Vgpr(args.addr),
            RegKey::Vgpr(args.addr.wrapping_add(1)),
        ),
        FlatSegment::Global => match args.saddr {
            saddr if (saddr & 1) == 0 && usize::from(saddr) + 1 < GFX10_SGPR_COUNT => {
                let sbase = ctx.read_pair_u64(
                    block,
                    RegKey::Sgpr(saddr),
                    RegKey::Sgpr(saddr.wrapping_add(1)),
                );
                let vaddr = ctx.ssa.read_reg(RegKey::Vgpr(args.addr), block);
                let voff = ctx.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U64),
                    IrOp::Convert { value: vaddr },
                );
                add_u64(ctx, block, sbase, voff)
            }
            FLAT_SADDR_OFF | FLAT_SADDR_OFF_LEGACY => ctx.read_pair_u64(
                block,
                RegKey::Vgpr(args.addr),
                RegKey::Vgpr(args.addr.wrapping_add(1)),
            ),
            _ => {
                return Err(ShaderError::UnsupportedInstruction {
                    opcode: u32::from(args.op),
                    offset: pc,
                });
            }
        },
    };
    Ok(add_signed_offset_u64(ctx, block, base, args.offset))
}

pub fn lift_flat(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &FlatArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let addr_u64 = compute_flat_addr_u64(ctx, *cur_block, args, pc)?;
    if lift_flat_sub_dword(ctx, cur_block, args.op, args.vdst, args.data, addr_u64)? {
        return Ok(());
    }
    let block = *cur_block;
    let aligned_addr = align_dword_u64(ctx, block, addr_u64);
    let (is_store, dwords) = match args.op {
        0x30..=0x40 => return lift_flat_atomic(ctx, block, args, aligned_addr, pc),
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
        let addr = add_byte_stride_u64(ctx, block, aligned_addr, u64::from(lane) * 4);
        if is_store {
            let val = ctx
                .ssa
                .read_reg(RegKey::Vgpr(args.data.wrapping_add(lane)), block);
            ctx.ssa.emit_void(
                block,
                IrOp::GlobalStore {
                    addr,
                    value: val,
                    predicate,
                },
            );
        } else {
            let val = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::GlobalLoad { addr },
            );
            ctx.write_vgpr(block, args.vdst.wrapping_add(lane), val);
        }
    }
    Ok(())
}

pub fn try_lift_smem_global_load(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &SmemArgs,
    base_reg: u8,
    dwords: u8,
    pc: usize,
) -> Result<bool, ShaderError> {
    let base_lo = ctx.ssa.read_reg(RegKey::Sgpr(args.sbase), block);
    let base_hi = ctx
        .ssa
        .read_reg(RegKey::Sgpr(args.sbase.wrapping_add(1)), block);
    if ctx.ssa.const_bits(base_lo) == Some(0) && ctx.ssa.const_bits(base_hi) == Some(0) {
        return Ok(false);
    }
    let mut addr = ctx.concat_u64(block, base_lo, base_hi);
    if args.soffset != SMEM_SOFFSET_NULL {
        let soff_reg = if usize::from(args.soffset) < GFX10_SGPR_COUNT {
            RegKey::Sgpr(args.soffset)
        } else if args.soffset == SMEM_SOFFSET_M0 {
            RegKey::M0
        } else {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        };
        let soff = ctx.ssa.read_reg(soff_reg, block);
        let soff_u64 = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U64),
            IrOp::Convert { value: soff },
        );
        addr = add_u64(ctx, block, addr, soff_u64);
    }
    addr = add_signed_offset_u64(ctx, block, addr, args.offset);
    let aligned_addr = align_dword_u64(ctx, block, addr);
    for lane in 0..dwords {
        let lane_addr = add_byte_stride_u64(ctx, block, aligned_addr, u64::from(lane) * 4);
        let loaded = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::GlobalLoad { addr: lane_addr },
        );
        ctx.ssa
            .write_reg(RegKey::Sgpr(base_reg.wrapping_add(lane)), block, loaded);
    }
    Ok(true)
}
