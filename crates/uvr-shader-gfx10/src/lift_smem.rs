// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, IrErrorKind, IrOp, IrType, ScalarType, ShaderError, resource_heap_fallback_binding,
};

use crate::descriptor_flow::ResolvedBindings;
use crate::descriptor_track::{
    DescriptorFetchKind, record_descriptor_slots, smem_is_cache_op, smem_load_dwords,
    smem_uses_buffer_descriptor,
};
use crate::lift::LiftContext;
use crate::lift_dispatch::dispatch_bindings;
use crate::lift_global::try_lift_smem_global_load;
use crate::lift_mem::{add_byte_stride, add_u32};
use crate::operand::{SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL, ScalarDst};
use crate::root_user_data::lift_sampler_heap_fetch;
use crate::ssa::RegKey;

pub struct SmemArgs {
    pub op: u8,
    pub sdata: ScalarDst,
    pub sbase: u8,
    pub soffset: u8,
    pub offset: i32,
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
        let byte_offset = u32::try_from(args.offset).map_err(|_| ShaderError::InvalidIr {
            block,
            reason: match kind {
                DescriptorFetchKind::Resource32 => IrErrorKind::InvalidDescriptorTableOffset {
                    offset: args.offset,
                },
                DescriptorFetchKind::Sampler16 => IrErrorKind::InvalidSamplerHeapOffset {
                    offset: args.offset,
                },
            },
        })?;
        let slot = byte_offset / kind.stride_bytes();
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
