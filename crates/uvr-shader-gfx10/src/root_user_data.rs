// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BlockId, DecodedContainer, IrErrorKind, IrOp, IrType, RootArgumentKind,
    RootArgumentLayout, ScalarType, ShaderError, UserSgprContent,
};

use crate::descriptor_track::GFX10_SGPR_COUNT;
use crate::lift::LiftContext;
use crate::lift_mem::{SmemArgs, add_u32};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::ssa::RegKey;

pub fn resolve_effective_root_layout(
    container: &DecodedContainer,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<RootArgumentLayout, ShaderError> {
    let all_slots = container
        .user_sgpr_layout
        .slots
        .iter()
        .chain(&container.user_sgpr_layout.spilled_slots);

    if let Some(layout) = root_layout {
        for slot in all_slots {
            if let UserSgprContent::RootConstants {
                parameter,
                dword_offset,
                count_dwords,
            } = slot.content
            {
                let valid = dword_offset
                    .checked_add(count_dwords)
                    .zip(layout.constant_count(parameter))
                    .is_some_and(|(needed, avail)| needed <= avail);
                if !valid {
                    return Err(ShaderError::InvalidIr {
                        block: BlockId(0),
                        reason: IrErrorKind::InvalidRootConstantParameter { parameter },
                    });
                }
            }
        }
        return Ok(layout.clone());
    }

    let mut rc_counts: BTreeMap<u32, u32> = BTreeMap::new();
    for slot in all_slots {
        if let UserSgprContent::RootConstants {
            parameter,
            dword_offset,
            count_dwords,
        } = slot.content
        {
            let Some(needed) = dword_offset.checked_add(count_dwords) else {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidRootConstantParameter { parameter },
                });
            };
            let entry = rc_counts.entry(parameter).or_insert(0);
            *entry = (*entry).max(needed);
        }
    }
    let Some(&max_param) = rc_counts.keys().next_back() else {
        return Ok(RootArgumentLayout::default());
    };
    let Ok(len) = usize::try_from(max_param.saturating_add(1)) else {
        return Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::InvalidRootConstantParameter {
                parameter: max_param,
            },
        });
    };
    let mut parameters = Vec::with_capacity(len);
    for param in 0..=max_param {
        if let Some(&num_32bit_values) = rc_counts.get(&param) {
            parameters.push(RootArgumentKind::RootConstants { num_32bit_values });
        } else {
            parameters.push(RootArgumentKind::DescriptorTable);
        }
    }
    Ok(RootArgumentLayout::new(parameters))
}

pub fn seed_root_constant_sgprs(ctx: &mut LiftContext<'_>, entry: BlockId) {
    let hw_limit = u32::from(ctx.container.register_contract.user_sgpr_count);
    let max_sgpr_count = u32::try_from(GFX10_SGPR_COUNT).unwrap_or(106);
    let slots = ctx.container.user_sgpr_layout.slots.clone();
    for slot in slots {
        let UserSgprContent::RootConstants {
            parameter,
            dword_offset,
            count_dwords,
        } = slot.content
        else {
            continue;
        };
        let Some(end_sgpr) = u32::from(slot.first_sgpr).checked_add(count_dwords) else {
            continue;
        };
        if end_sgpr > hw_limit || end_sgpr > max_sgpr_count {
            continue;
        }
        for i in 0..count_dwords {
            let Some(dword) = dword_offset.checked_add(i) else {
                continue;
            };
            let Some(reg_u32) = u32::from(slot.first_sgpr).checked_add(i) else {
                continue;
            };
            if reg_u32 >= max_sgpr_count {
                continue;
            }
            if let Ok(reg) = u8::try_from(reg_u32) {
                let loaded = ctx.ssa.emit(
                    entry,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::LoadRootConstant { parameter, dword },
                );
                ctx.ssa.write_reg(RegKey::Sgpr(reg), entry, loaded);
            }
        }
    }
}

pub fn lift_sampler_heap_fetch(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &SmemArgs,
    dst: u8,
    dwords: u8,
) -> Result<(), ShaderError> {
    if args.offset.rem_euclid(16) != 0 || (args.soffset == SMEM_SOFFSET_NULL && args.offset < 0) {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::InvalidSamplerHeapOffset {
                offset: args.offset,
            },
        });
    }
    let imm_u32 = u32::from_ne_bytes(args.offset.to_ne_bytes());
    let base_index = if args.soffset == SMEM_SOFFSET_NULL {
        ctx.ssa.emit_const(ScalarType::U32, u64::from(imm_u32 >> 4))
    } else {
        let soff = ctx.ssa.read_reg(RegKey::Sgpr(args.soffset), block);
        let byte_off = if args.offset == 0 {
            soff
        } else {
            let imm = ctx.ssa.emit_const(ScalarType::U32, u64::from(imm_u32));
            add_u32(ctx, block, soff, imm)
        };
        let shift4 = ctx.ssa.emit_const(ScalarType::U32, 4);
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: byte_off,
                rhs: shift4,
            },
        )
    };
    let sampler_count = dwords / 4;
    for idx in 0..sampler_count {
        let val = if idx == 0 {
            base_index
        } else {
            let delta = ctx.ssa.emit_const(ScalarType::U32, u64::from(idx));
            add_u32(ctx, block, base_index, delta)
        };
        let reg = dst.wrapping_add(idx.wrapping_mul(4));
        ctx.clear_descriptor_slot_range(reg, 4);
        ctx.ssa.write_reg(RegKey::Sgpr(reg), block, val);
    }
    Ok(())
}
