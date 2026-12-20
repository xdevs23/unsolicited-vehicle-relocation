// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, COMPUTE_SPILL_TABLE_FIRST_SGPR, DecodedContainer, IrErrorKind, ShaderError,
    ShaderStage, UserSgprContent, UserSgprSlot,
};

use crate::decoder::Gfx10InstKind;
use crate::descriptor_flow::DescriptorFlowAnalysis;
use crate::descriptor_flow_lattice::{ConflictSources, SgprFlowState, SgprOrigin, fill_lanes};
use crate::descriptor_track::{smem_load_dwords, smem_uses_buffer_descriptor};
use crate::opcodes::{SOP2_OP_AND_B32, SOP2_OP_OR_B32};
use crate::operand::SMEM_SOFFSET_NULL;

const VA_HI_BYTE_MASK: u32 = 0xFF;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpillFetchInfo {
    pub(crate) root_constants: Vec<Option<(u32, u32)>>,
}

#[derive(Clone, Copy)]
pub(crate) struct SpillLoadSite {
    pub(crate) block: BlockId,
    pub(crate) pc: usize,
    pub(crate) dst: u8,
    pub(crate) dwords: u8,
    pub(crate) offset: i32,
}

pub(crate) fn seed_spill_table_pointer(container: &DecodedContainer, entry: &mut SgprFlowState) {
    let hw_limit = u32::from(container.register_contract.user_sgpr_count);
    if container.stage == ShaderStage::Compute
        && !container.user_sgpr_layout.spilled_slots.is_empty()
        && hw_limit >= 2
        && entry[0] == SgprOrigin::Unknown
        && entry[1] == SgprOrigin::Unknown
    {
        entry[0] = SgprOrigin::SpillTablePtrLo;
        entry[1] = SgprOrigin::SpillTablePtrHi;
    }
}

pub(crate) fn eval_sop2_bitwise_origin(op: u8, lhs: SgprOrigin, rhs: SgprOrigin) -> SgprOrigin {
    match (op, lhs, rhs) {
        (SOP2_OP_AND_B32, SgprOrigin::Const(0), _) | (SOP2_OP_AND_B32, _, SgprOrigin::Const(0)) => {
            SgprOrigin::Const(0)
        }
        (SOP2_OP_AND_B32, SgprOrigin::Const(a), SgprOrigin::Const(b)) => SgprOrigin::Const(a & b),
        (SOP2_OP_OR_B32, SgprOrigin::Const(a), SgprOrigin::Const(b)) => SgprOrigin::Const(a | b),
        (SOP2_OP_AND_B32, SgprOrigin::SpillTablePtrHi, SgprOrigin::Const(mask))
        | (SOP2_OP_AND_B32, SgprOrigin::Const(mask), SgprOrigin::SpillTablePtrHi)
            if (mask & VA_HI_BYTE_MASK) == VA_HI_BYTE_MASK =>
        {
            SgprOrigin::SpillTablePtrHi
        }
        (SOP2_OP_AND_B32, SgprOrigin::RootDescriptorHi { parameter }, SgprOrigin::Const(mask))
        | (SOP2_OP_AND_B32, SgprOrigin::Const(mask), SgprOrigin::RootDescriptorHi { parameter })
            if (mask & VA_HI_BYTE_MASK) == VA_HI_BYTE_MASK =>
        {
            SgprOrigin::RootDescriptorHi { parameter }
        }
        (SOP2_OP_OR_B32, SgprOrigin::RootDescriptorHi { parameter }, SgprOrigin::Const(mask))
        | (SOP2_OP_OR_B32, SgprOrigin::Const(mask), SgprOrigin::RootDescriptorHi { parameter })
            if (mask & VA_HI_BYTE_MASK) == 0 =>
        {
            SgprOrigin::RootDescriptorHi { parameter }
        }
        _ => SgprOrigin::Unknown,
    }
}

fn origin_touches_spill_ptr(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::SpillTablePtrLo | SgprOrigin::SpillTablePtrHi => true,
        SgprOrigin::Conflict(flags) => flags.contains(ConflictSources::SPILL_TABLE_PTR),
        _ => false,
    }
}

pub(crate) fn validate_smem_spill_fetch(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    spilled_slots: &[UserSgprSlot],
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    let Gfx10InstKind::Smem {
        op,
        sbase,
        soffset,
        offset,
        ..
    } = *kind
    else {
        return Ok(());
    };
    if smem_uses_buffer_descriptor(op) {
        return Ok(());
    }
    let lo = state
        .get(usize::from(sbase))
        .unwrap_or(&SgprOrigin::Unknown);
    let hi = state
        .get(usize::from(sbase.saturating_add(1)))
        .unwrap_or(&SgprOrigin::Unknown);
    if !origin_touches_spill_ptr(lo) && !origin_touches_spill_ptr(hi) {
        return Ok(());
    }
    let valid_dwords = matches!(smem_load_dwords(op), 1 | 2 | 4 | 8 | 16);
    let valid_offset = u32::try_from(offset).is_ok_and(|off| off.is_multiple_of(4));
    let valid_pair = *lo == SgprOrigin::SpillTablePtrLo && *hi == SgprOrigin::SpillTablePtrHi;
    if valid_pair
        && soffset == SMEM_SOFFSET_NULL
        && valid_dwords
        && valid_offset
        && !spilled_slots.is_empty()
    {
        return Ok(());
    }
    Err(ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::ConflictingDescriptorSource {
            pc,
            base_sgpr: sbase,
        },
    })
}

fn lookup_spilled_lane(
    spilled_slots: &[UserSgprSlot],
    logical_sgpr: u32,
) -> (SgprOrigin, Option<(u32, u32)>) {
    for slot in spilled_slots {
        let start = u32::from(slot.first_sgpr);
        let count = slot.sgpr_count();
        let Some(end) = start.checked_add(count) else {
            continue;
        };
        if logical_sgpr < start || logical_sgpr >= end {
            continue;
        }
        let lane = logical_sgpr - start;
        return match slot.content {
            UserSgprContent::RootDescriptor { parameter } if lane == 0 => {
                (SgprOrigin::RootDescriptorLo { parameter }, None)
            }
            UserSgprContent::RootDescriptor { parameter } => {
                (SgprOrigin::RootDescriptorHi { parameter }, None)
            }
            UserSgprContent::RootConstants {
                parameter,
                dword_offset,
                ..
            } => match dword_offset.checked_add(lane) {
                Some(dword) => (
                    SgprOrigin::UserBase(UserSgprContent::RootConstants {
                        parameter,
                        dword_offset: dword,
                        count_dwords: 1,
                    }),
                    Some((parameter, dword)),
                ),
                None => (SgprOrigin::Unknown, None),
            },
            other => (SgprOrigin::UserBase(other), None),
        };
    }
    (SgprOrigin::Unknown, None)
}

pub(crate) fn step_smem_spill_load(
    site: SpillLoadSite,
    spilled_slots: &[UserSgprSlot],
    state: &mut SgprFlowState,
    analysis: &mut Option<&mut DescriptorFlowAnalysis>,
) {
    let Some(base_logical_sgpr) = u32::try_from(site.offset)
        .ok()
        .filter(|off| off.is_multiple_of(4))
        .and_then(|off| u32::from(COMPUTE_SPILL_TABLE_FIRST_SGPR).checked_add(off / 4))
    else {
        fill_lanes(state, site.dst, site.dwords, |_| SgprOrigin::Unknown);
        return;
    };
    let mut root_constants = Vec::with_capacity(usize::from(site.dwords));
    for lane in 0..site.dwords {
        let (origin, rc) = base_logical_sgpr
            .checked_add(u32::from(lane))
            .map_or((SgprOrigin::Unknown, None), |sgpr| {
                lookup_spilled_lane(spilled_slots, sgpr)
            });
        if let Some(slot) = state.get_mut(usize::from(site.dst.saturating_add(lane))) {
            *slot = origin;
        }
        root_constants.push(rc);
    }
    if let Some(out) = analysis.as_mut() {
        out.record_spill_fetch(site.block, site.pc, SpillFetchInfo { root_constants });
    }
}
