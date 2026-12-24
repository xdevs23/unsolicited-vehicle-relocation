// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{
    BinaryOp, BlockId, DecodedContainer, IndexUniformity, IrErrorKind, IrOp, IrType, ResourceRef,
    RootArgumentKind, RootArgumentLayout, ScalarType, ShaderError, UserSgprContent,
};

use crate::cfg::ControlFlowGraph;
use crate::decoder::DecodedProgram;
use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_track::GFX10_SGPR_COUNT;
use crate::image_descriptor_fields::descriptor_fetch_shape;
use crate::lift::LiftContext;
use crate::lift_mem::{SmemArgs, add_u32};
use crate::operand::{SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL};
use crate::root_user_data_sampler::detect_sampler_table_parameters;
use crate::ssa::RegKey;

fn validate_slot_against_layout(
    content: UserSgprContent,
    layout: &RootArgumentLayout,
) -> Result<(), ShaderError> {
    match content {
        UserSgprContent::RootConstants {
            parameter,
            dword_offset,
            count_dwords,
        } => {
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
        UserSgprContent::DescriptorTable { parameter, .. } => {
            if layout.table_is_sampler(parameter).is_none() {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidDescriptorTableParameter { parameter },
                });
            }
        }
        UserSgprContent::RootDescriptor { parameter } => {
            if layout.root_descriptor_binding(parameter).is_none() {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidRootDescriptorParameter { parameter },
                });
            }
        }
        UserSgprContent::ResourceHeapBase | UserSgprContent::SamplerHeapBase => {}
    }
    Ok(())
}

fn record_synthesized_param(
    params: &mut BTreeMap<u32, RootArgumentKind>,
    content: UserSgprContent,
    sampler_params: &BTreeSet<u32>,
) -> Result<(), ShaderError> {
    match content {
        UserSgprContent::RootConstants {
            parameter,
            dword_offset,
            count_dwords,
        } => {
            let Some(needed) = dword_offset.checked_add(count_dwords) else {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidRootConstantParameter { parameter },
                });
            };
            match params.get_mut(&parameter) {
                Some(RootArgumentKind::RootConstants { num_32bit_values }) => {
                    *num_32bit_values = (*num_32bit_values).max(needed);
                }
                Some(_) => {
                    return Err(ShaderError::InvalidIr {
                        block: BlockId(0),
                        reason: IrErrorKind::InvalidRootConstantParameter { parameter },
                    });
                }
                None => {
                    params.extend([(
                        parameter,
                        RootArgumentKind::RootConstants {
                            num_32bit_values: needed,
                        },
                    )]);
                }
            }
        }
        UserSgprContent::DescriptorTable {
            parameter,
            max_dword_offset,
        } => {
            let is_sampler = sampler_params.contains(&parameter);
            let stride_dwords = if is_sampler { 4u32 } else { 8u32 };
            let Some(max_slot_count) = (max_dword_offset / stride_dwords).checked_add(1) else {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidDescriptorTableParameter { parameter },
                });
            };
            match params.get_mut(&parameter) {
                Some(RootArgumentKind::DescriptorTable {
                    num_descriptors: Some(count),
                    is_sampler: existing_sampler,
                }) if *existing_sampler == is_sampler => {
                    *count = (*count).max(max_slot_count);
                }
                Some(_) => {
                    return Err(ShaderError::InvalidIr {
                        block: BlockId(0),
                        reason: IrErrorKind::InvalidDescriptorTableParameter { parameter },
                    });
                }
                None => {
                    params.extend([(
                        parameter,
                        RootArgumentKind::DescriptorTable {
                            num_descriptors: Some(max_slot_count),
                            is_sampler,
                        },
                    )]);
                }
            }
        }
        UserSgprContent::RootDescriptor { parameter } => match params.get(&parameter) {
            Some(RootArgumentKind::RootSrv) => {}
            Some(_) => {
                return Err(ShaderError::InvalidIr {
                    block: BlockId(0),
                    reason: IrErrorKind::InvalidRootDescriptorParameter { parameter },
                });
            }
            None => {
                params.extend([(parameter, RootArgumentKind::RootSrv)]);
            }
        },
        UserSgprContent::ResourceHeapBase | UserSgprContent::SamplerHeapBase => {}
    }
    Ok(())
}

pub fn find_legacy_resource_table_param(
    container: &DecodedContainer,
    root_layout: Option<&RootArgumentLayout>,
) -> Option<u32> {
    if !container.user_sgpr_layout.slots.is_empty()
        || !container.user_sgpr_layout.spilled_slots.is_empty()
    {
        return None;
    }
    let layout = root_layout?;
    (0..layout.parameters().len()).find_map(|idx| {
        let param = u32::try_from(idx).ok()?;
        (layout.table_is_sampler(param) == Some(false)).then_some(param)
    })
}

pub fn resolve_effective_root_layout(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<RootArgumentLayout, ShaderError> {
    let all_slots = container
        .user_sgpr_layout
        .slots
        .iter()
        .chain(&container.user_sgpr_layout.spilled_slots);

    if let Some(layout) = root_layout {
        for slot in all_slots {
            validate_slot_against_layout(slot.content, layout)?;
        }
        return Ok(layout.clone());
    }

    let sampler_params = detect_sampler_table_parameters(container, program, cfg);
    let mut params_by_index: BTreeMap<u32, RootArgumentKind> = BTreeMap::new();
    for slot in all_slots {
        record_synthesized_param(&mut params_by_index, slot.content, &sampler_params)?;
    }
    let Some(&max_param) = params_by_index.keys().next_back() else {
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
        let kind =
            params_by_index
                .get(&param)
                .copied()
                .unwrap_or(RootArgumentKind::DescriptorTable {
                    num_descriptors: Some(0),
                    is_sampler: false,
                });
        parameters.push(kind);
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

pub fn lift_heap_fetch(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &SmemArgs,
    dst: u8,
    dwords: u8,
    heap: DescriptorHeapKind,
) -> Result<(), ShaderError> {
    let (stride_bytes, stride_shift, slot_dwords) = match heap {
        DescriptorHeapKind::Sampler => (16i32, 4u32, 4u8),
        DescriptorHeapKind::Resource => (32i32, 5u32, 8u8),
    };
    if args.offset.rem_euclid(stride_bytes) != 0
        || (args.soffset == SMEM_SOFFSET_NULL && args.offset < 0)
    {
        let reason = match heap {
            DescriptorHeapKind::Sampler => IrErrorKind::InvalidSamplerHeapOffset {
                offset: args.offset,
            },
            DescriptorHeapKind::Resource => IrErrorKind::InvalidResourceHeapOffset {
                offset: args.offset,
            },
        };
        return Err(ShaderError::InvalidIr { block, reason });
    }
    let imm_u32 = u32::from_ne_bytes(args.offset.to_ne_bytes());
    let const_base = (args.soffset == SMEM_SOFFSET_NULL).then_some(imm_u32 >> stride_shift);
    let base_index = if let Some(base) = const_base {
        ctx.ssa.emit_const(ScalarType::U32, u64::from(base))
    } else {
        let soff_reg = if args.soffset == SMEM_SOFFSET_M0 {
            RegKey::M0
        } else {
            RegKey::Sgpr(args.soffset)
        };
        let soff = ctx.ssa.read_reg(soff_reg, block);
        let byte_off = if args.offset == 0 {
            soff
        } else {
            let imm = ctx.ssa.emit_const(ScalarType::U32, u64::from(imm_u32));
            add_u32(ctx, block, soff, imm)
        };
        let shift = ctx.ssa.emit_const(ScalarType::U32, u64::from(stride_shift));
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: byte_off,
                rhs: shift,
            },
        )
    };
    let desc_count = (dwords / slot_dwords).max(1);
    let stride_dwords = dwords.min(slot_dwords);
    let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
    ctx.clear_descriptor_slot_range(dst, dwords);
    for idx in 0..desc_count {
        let val = if idx == 0 {
            base_index
        } else if let Some(base) = const_base {
            ctx.ssa.emit_const(
                ScalarType::U32,
                u64::from(base.wrapping_add(u32::from(idx))),
            )
        } else {
            let delta = ctx.ssa.emit_const(ScalarType::U32, u64::from(idx));
            add_u32(ctx, block, base_index, delta)
        };
        let reg = dst.wrapping_add(idx.wrapping_mul(slot_dwords));
        ctx.ssa.write_reg(RegKey::Sgpr(reg), block, val);
        for lane in 1..stride_dwords {
            ctx.ssa
                .write_reg(RegKey::Sgpr(reg.wrapping_add(lane)), block, zero);
        }
        if let Some(shape) = descriptor_fetch_shape(slot_dwords, dwords) {
            let resource = ResourceRef::Heap {
                index: val,
                uniformity: IndexUniformity::NonUniform,
            };
            ctx.write_descriptor_words(block, reg, resource, val, shape);
        }
    }
    Ok(())
}
