// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, IrErrorKind, IrOp, IrType, ResourceKind, ScalarType, ShaderError, ValueId,
    resource_heap_fallback_binding,
};

use crate::descriptor_flow::ResolvedBindings;
use crate::descriptor_track::{
    DescriptorFetchKind, mubuf_is_cache_op, record_descriptor_slots, smem_is_cache_op,
    smem_load_dwords, smem_uses_buffer_descriptor,
};
use crate::lift::LiftContext;
use crate::lift_atomic::{is_buffer_atomic32_op, lift_mubuf_atomic};
use crate::lift_dispatch::dispatch_bindings;
use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SBYTE, FLAT_OP_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_SSHORT, FLAT_OP_LOAD_UBYTE,
    FLAT_OP_LOAD_UBYTE_D16, FLAT_OP_LOAD_USHORT, SubDwordOp, SubDwordReadSpec,
    align_dword_and_bit_shift, classify_flat_sub_dword, extract_and_write_sub_dword,
};
use crate::lift_global::try_lift_smem_global_load;
use crate::operand::{SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};
use crate::root_user_data::lift_sampler_heap_fetch;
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

fn try_lift_smem_descriptor_fetch(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &SmemArgs,
    dwords: u8,
    pc: usize,
) -> Result<bool, ShaderError> {
    let ScalarDst::Sgpr(dst) = args.sdata else {
        return Ok(false);
    };
    if ctx.descriptor_flow.is_sampler_heap_fetch(pc) {
        lift_sampler_heap_fetch(ctx, block, args, dst, dwords)?;
        return Ok(true);
    }
    if let Some(info) = ctx.descriptor_flow.table_fetch_info(ctx.cur_cfg_block, pc) {
        let slot_dwords = info.slot_dwords;
        let bindings = info.bindings.clone();
        ctx.clear_descriptor_slot_range(dst, dwords);
        for (idx, maybe_binding) in bindings.into_iter().enumerate() {
            if let Some(binding) = maybe_binding
                && let Ok(idx_u8) = u8::try_from(idx)
            {
                let reg = dst.wrapping_add(idx_u8.wrapping_mul(slot_dwords));
                let val = ctx.ssa.emit_const(ScalarType::U32, u64::from(binding));
                ctx.ssa.write_reg(RegKey::Sgpr(reg), block, val);
            }
        }
        return Ok(true);
    }
    if let Some(info) = ctx.descriptor_flow.spill_fetch_info(ctx.cur_cfg_block, pc) {
        let root_constants = info.root_constants.clone();
        ctx.clear_descriptor_slot_range(dst, dwords);
        for (lane, entry) in root_constants.into_iter().enumerate() {
            let Ok(lane_u8) = u8::try_from(lane) else {
                break;
            };
            let reg = dst.wrapping_add(lane_u8);
            let val = match entry {
                Some((parameter, dword)) => ctx.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::LoadRootConstant { parameter, dword },
                ),
                None => ctx.ssa.emit_const(ScalarType::U32, 0),
            };
            ctx.ssa.write_reg(RegKey::Sgpr(reg), block, val);
        }
        return Ok(true);
    }
    if ctx.descriptor_flow.is_resource_heap_fetch(pc) {
        ctx.clear_descriptor_slot_range(dst, dwords);
        return Ok(true);
    }
    if let Some(kind) = ctx.descriptor_fetch_pcs.get(&pc).copied() {
        let slot = u32::try_from(args.offset).unwrap_or(0) / kind.stride_bytes();
        let mapped_slot = match kind {
            DescriptorFetchKind::Resource32 => ctx.map_legacy_resource_slot(slot)?,
            DescriptorFetchKind::Sampler16 => slot,
        };
        record_descriptor_slots(
            &mut ctx.sgpr_descriptor_slot,
            dst,
            dwords,
            kind,
            mapped_slot,
        );
        return Ok(true);
    }
    Ok(false)
}

pub fn lift_smem(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &SmemArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if smem_is_cache_op(args.op) {
        return Ok(());
    }
    let dwords = smem_load_dwords(args.op);
    if dwords == 0 {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    }
    if try_lift_smem_descriptor_fetch(ctx, *cur_block, args, dwords, pc)? {
        return Ok(());
    }

    let base_reg = match args.sdata {
        ScalarDst::Sgpr(reg) => reg,
        ScalarDst::Null => return Ok(()),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };

    let bindings = if smem_uses_buffer_descriptor(args.op) {
        ctx.resolve_descriptor_slots(pc, args.sbase, 4)?
    } else {
        match ctx.descriptor_flow.resolve_descriptor_bindings(
            ctx.cur_cfg_block,
            pc,
            args.sbase,
            2,
        )? {
            ResolvedBindings::Single(binding) => vec![binding],
            ResolvedBindings::Multi(bindings) => bindings,
            ResolvedBindings::Fallback => {
                if ctx.descriptor_flow.is_resource_heap_descriptor(
                    ctx.cur_cfg_block,
                    pc,
                    args.sbase,
                    2,
                ) {
                    let binding = resource_heap_fallback_binding(u32::from(args.sbase / 4)).ok_or(
                        ShaderError::InvalidIr {
                            block: ctx.cur_cfg_block,
                            reason: IrErrorKind::DescriptorBindingOverflow,
                        },
                    )?;
                    vec![binding]
                } else if let Some(&(slot, _)) = ctx.sgpr_descriptor_slot.get(&args.sbase) {
                    vec![slot]
                } else if try_lift_smem_global_load(ctx, *cur_block, args, base_reg, dwords, pc)? {
                    ctx.clear_descriptor_slot_range(base_reg, dwords);
                    return Ok(());
                } else {
                    vec![ctx.map_legacy_resource_slot(u32::from(args.sbase / 4))?]
                }
            }
        }
    };

    ctx.clear_descriptor_slot_range(base_reg, dwords);

    let imm_u32 = u32::from_ne_bytes(args.offset.to_ne_bytes());
    let mut base_off = ctx.ssa.emit_const(ScalarType::U32, u64::from(imm_u32));
    if args.soffset != SMEM_SOFFSET_NULL {
        let soff_reg = if args.soffset == SMEM_SOFFSET_M0 {
            RegKey::M0
        } else {
            RegKey::Sgpr(args.soffset)
        };
        let soff = ctx.ssa.read_reg(soff_reg, *cur_block);
        base_off = add_u32(ctx, *cur_block, base_off, soff);
    }
    dispatch_bindings(
        ctx,
        cur_block,
        args.sbase,
        &bindings,
        |ctx, blk, binding_index| {
            for lane in 0..dwords {
                let off = add_byte_stride(ctx, *blk, base_off, u32::from(lane) * 4);
                let loaded = ctx.ssa.emit(
                    *blk,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        binding_index,
                        byte_offset: off,
                    },
                );
                ctx.ssa
                    .write_reg(RegKey::Sgpr(base_reg.wrapping_add(lane)), *blk, loaded);
            }
            Ok(())
        },
    )
}

fn emit_buffer_index_stride(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    binding_index: u32,
    dwords: u8,
) -> ValueId {
    let is_cbv = ctx
        .container
        .bindings
        .iter()
        .any(|b| b.binding == binding_index && b.kind == ResourceKind::UniformBuffer);
    if is_cbv {
        ctx.ssa.emit_const(ScalarType::U32, 16)
    } else {
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::BufferStride {
                binding_index,
                fallback_stride: u32::from(dwords) * 4,
            },
        )
    }
}

pub fn compute_buffer_offset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &BufferArgs,
    binding_index: u32,
    dwords: u8,
) -> ValueId {
    let mut off = ctx.ssa.emit_const(ScalarType::U32, u64::from(args.offset));
    if args.idxen {
        let vindex = ctx.ssa.read_reg(RegKey::Vgpr(args.vaddr), block);
        let stride_val = emit_buffer_index_stride(ctx, block, binding_index, dwords);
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
    cur_block: &mut BlockId,
    args: &BufferArgs,
    is_store: bool,
    dwords: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    let bindings = ctx.resolve_descriptor_slots(pc, args.srsrc, 4)?;
    let predicate = if is_store {
        ctx.active_lane_predicate(*cur_block)
    } else {
        None
    };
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
    let shared_off = (!args.idxen).then(|| compute_buffer_offset(ctx, *cur_block, args, 0, dwords));
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        &bindings,
        |ctx, blk, binding_index| {
            let base_off = shared_off
                .unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, binding_index, dwords));
            for lane in 0..dwords {
                let off = add_byte_stride(ctx, *blk, base_off, u32::from(lane) * 4);
                let vreg = args.vdata.wrapping_add(lane);
                if is_store {
                    let val = store_vals[usize::from(lane)];
                    ctx.ssa.emit_void(
                        *blk,
                        IrOp::BufferStore {
                            binding_index,
                            byte_offset: off,
                            value: val,
                            predicate,
                        },
                    );
                } else {
                    let val = ctx.ssa.emit(
                        *blk,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::BufferLoad {
                            binding_index,
                            byte_offset: off,
                        },
                    );
                    ctx.write_vgpr(*blk, vreg, val);
                }
            }
            Ok(())
        },
    )
}

fn lift_mubuf_sub_dword_load(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &BufferArgs,
    spec: SubDwordReadSpec,
    pc: usize,
) -> Result<(), ShaderError> {
    let bindings = ctx.resolve_descriptor_slots(pc, args.srsrc, 4)?;
    let shared_off = (!args.idxen).then(|| compute_buffer_offset(ctx, *cur_block, args, 0, 1));
    dispatch_bindings(
        ctx,
        cur_block,
        args.srsrc,
        &bindings,
        |ctx, blk, binding_index| {
            let base_off = shared_off
                .unwrap_or_else(|| compute_buffer_offset(ctx, *blk, args, binding_index, 1));
            let (aligned_off, bit_shift) =
                align_dword_and_bit_shift(ctx, *blk, base_off, spec.width);
            let word = ctx.ssa.emit(
                *blk,
                IrType::Scalar(ScalarType::U32),
                IrOp::BufferLoad {
                    binding_index,
                    byte_offset: aligned_off,
                },
            );
            extract_and_write_sub_dword(ctx, *blk, word, bit_shift, args.vdata, spec);
            Ok(())
        },
    )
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
    let (is_store, dwords) = match args.op {
        0x00 | 0x0C => (false, 1u8),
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
    lift_buffer_io(ctx, cur_block, args, is_store, dwords, pc)
}

pub fn lift_mtbuf(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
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
    lift_buffer_io(ctx, cur_block, args, is_store, dwords, pc)
}
