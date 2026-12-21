// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    COMPUTE_SPILL_TABLE_FIRST_SGPR, ContainerErrorKind, ShaderError, ShaderStage, UserSgprContent,
    UserSgprLayout, UserSgprSlot,
};

use crate::console_container::{FSSM_PREFIX_LEN, MAX_SGPR_COUNT, MESH_USER_SGPR_BASE};
use crate::io::{invalid, read_u32, read_u64};

const RECORD_USER_DATA_LIMIT_REL: usize = 0x14;
const RECORD_USER_DATA_OFFSET_REL: usize = 0x28;
const RECORD_USER_DATA_COUNT_REL: usize = 0x38;
const RECORD_USER_DATA_MIN_END: usize = 0x3C;
const FSSM_USER_DATA_RECORD_LEN: usize = 20;

const MAX_SGPR_COUNT_U32: u32 = MAX_SGPR_COUNT as u32;
const MAX_DESCRIPTOR_TABLE_DWORD_OFFSET: u32 = 8_000_000;

const SENTINEL_NONE_32: u64 = 0xDEAD_BEEF;
const SENTINEL_NONE_64: u64 = 0xDEAD_BEEF_DEAD_BEEF;

const KIND_ROOT_CONSTANTS: u32 = 0x0;
const KIND_ROOT_DESCRIPTOR: u32 = 0x1;
const KIND_DESCRIPTOR_TABLE: u32 = 0x3;
const KIND_STATIC_SAMPLER: u32 = 0x4;
const KIND_RESOURCE_HEAP_BASE: u32 = 0x5;
const KIND_SAMPLER_HEAP_BASE: u32 = 0x6;

const fn is_no_user_data_table_offset(raw: u64) -> bool {
    matches!(raw, 0 | SENTINEL_NONE_32 | SENTINEL_NONE_64)
}

fn decode_record_content(
    kind: u32,
    dword_offset: u32,
    size_dwords: u32,
    root_param: u32,
    rec_err_off: usize,
) -> Result<Option<UserSgprContent>, ShaderError> {
    match kind {
        KIND_STATIC_SAMPLER => {
            if size_dwords != 0 {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(None)
        }
        KIND_ROOT_CONSTANTS => {
            if size_dwords == 0 || dword_offset.checked_add(size_dwords).is_none() {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(Some(UserSgprContent::RootConstants {
                parameter: root_param,
                dword_offset,
                count_dwords: size_dwords,
            }))
        }
        KIND_ROOT_DESCRIPTOR => {
            if size_dwords != 2 {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(Some(UserSgprContent::RootDescriptor {
                parameter: root_param,
            }))
        }
        KIND_DESCRIPTOR_TABLE => {
            if size_dwords != 1 || dword_offset > MAX_DESCRIPTOR_TABLE_DWORD_OFFSET {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(Some(UserSgprContent::DescriptorTable {
                parameter: root_param,
                max_dword_offset: dword_offset,
            }))
        }
        KIND_RESOURCE_HEAP_BASE => {
            if size_dwords != 1 {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(Some(UserSgprContent::ResourceHeapBase))
        }
        KIND_SAMPLER_HEAP_BASE => {
            if size_dwords != 1 {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            Ok(Some(UserSgprContent::SamplerHeapBase))
        }
        _ => Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader)),
    }
}

fn insert_validated_slot(
    target: &mut BTreeMap<u8, UserSgprContent>,
    first_sgpr: u8,
    content: UserSgprContent,
    rec_err_off: usize,
) -> Result<(), ShaderError> {
    if let Some(existing) = target.get_mut(&first_sgpr) {
        match (*existing, content) {
            (
                UserSgprContent::DescriptorTable {
                    parameter: existing_param,
                    max_dword_offset: existing_offset,
                },
                UserSgprContent::DescriptorTable {
                    parameter,
                    max_dword_offset,
                },
            ) if existing_param == parameter => {
                *existing = UserSgprContent::DescriptorTable {
                    parameter,
                    max_dword_offset: existing_offset.max(max_dword_offset),
                };
                return Ok(());
            }
            _ => {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
        }
    }
    let prev = target.insert(first_sgpr, content);
    debug_assert!(prev.is_none());
    Ok(())
}

fn collect_non_overlapping_slots(
    slots_by_sgpr: BTreeMap<u8, UserSgprContent>,
    err_off: usize,
) -> Result<Vec<UserSgprSlot>, ShaderError> {
    let slots: Vec<UserSgprSlot> = slots_by_sgpr
        .into_iter()
        .map(|(first_sgpr, content)| UserSgprSlot {
            first_sgpr,
            content,
        })
        .collect();
    for pair in slots.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        if u32::from(prev.first_sgpr).saturating_add(prev.sgpr_count()) > u32::from(next.first_sgpr)
        {
            return Err(invalid(err_off, ContainerErrorKind::MalformedHeader));
        }
    }
    Ok(slots)
}

pub(crate) fn parse_fssm_user_data(
    fssm: &[u8],
    stage: ShaderStage,
    hardware_user_sgpr_count: u8,
    record_offset: usize,
    code_start: usize,
    base_offset: usize,
) -> Result<UserSgprLayout, ShaderError> {
    let Some(min_header_end) = record_offset.checked_add(RECORD_USER_DATA_MIN_END) else {
        return Ok(UserSgprLayout::default());
    };
    if fssm.len() < min_header_end || code_start < min_header_end {
        return Ok(UserSgprLayout::default());
    }

    let limit_field = record_offset + RECORD_USER_DATA_LIMIT_REL;
    let offset_field = record_offset + RECORD_USER_DATA_OFFSET_REL;
    let count_field = record_offset + RECORD_USER_DATA_COUNT_REL;

    let table_off_raw = read_u64(fssm, offset_field, base_offset)?;
    let entry_count = read_u32(fssm, count_field, base_offset)?;
    if entry_count == 0 || is_no_user_data_table_offset(table_off_raw) {
        return Ok(UserSgprLayout::default());
    }

    let err_off = base_offset.saturating_add(offset_field);
    let table_rel = usize::try_from(table_off_raw)
        .map_err(|_| invalid(err_off, ContainerErrorKind::MalformedHeader))?;
    let table_start = table_rel
        .checked_add(FSSM_PREFIX_LEN)
        .ok_or_else(|| invalid(err_off, ContainerErrorKind::MalformedHeader))?;
    let count_usize = usize::try_from(entry_count).map_err(|_| {
        invalid(
            base_offset.saturating_add(count_field),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let table_bytes = count_usize
        .checked_mul(FSSM_USER_DATA_RECORD_LEN)
        .ok_or_else(|| invalid(err_off, ContainerErrorKind::MalformedHeader))?;
    let table_end = table_start
        .checked_add(table_bytes)
        .ok_or_else(|| invalid(err_off, ContainerErrorKind::MalformedHeader))?;
    if table_end > fssm.len() {
        return Err(invalid(err_off, ContainerErrorKind::MalformedHeader));
    }

    let d4_word = read_u32(fssm, limit_field, base_offset)?;
    let d4_limit = ((d4_word >> 16) & 0xFF).to_le_bytes()[0];
    let hw_limit = u32::from(hardware_user_sgpr_count);
    let total_limit = u32::from(d4_limit);
    let user_sgpr_base = if stage == ShaderStage::Mesh {
        MESH_USER_SGPR_BASE
    } else {
        0
    };

    let mut hw_slots: BTreeMap<u8, UserSgprContent> = BTreeMap::new();
    let mut spilled_slots: BTreeMap<u8, UserSgprContent> = BTreeMap::new();
    for idx in 0..count_usize {
        let rec_off = table_start + idx * FSSM_USER_DATA_RECORD_LEN;
        let rec_err_off = base_offset.saturating_add(rec_off);
        let kind = read_u32(fssm, rec_off, base_offset)?;
        let dword_offset = read_u32(fssm, rec_off + 4, base_offset)?;
        let size_dwords = read_u32(fssm, rec_off + 8, base_offset)?;
        let loc = read_u32(fssm, rec_off + 16, base_offset)?;
        if (loc >> 24) != 0 {
            return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
        }
        let user_index = (loc & 0xFF).to_le_bytes()[0];
        let root_param = (loc >> 8) & 0xFFFF;

        let Some(content) =
            decode_record_content(kind, dword_offset, size_dwords, root_param, rec_err_off)?
        else {
            continue;
        };

        let user_end = u32::from(user_index)
            .checked_add(size_dwords)
            .ok_or_else(|| invalid(rec_err_off, ContainerErrorKind::MalformedHeader))?;
        if user_end <= hw_limit {
            let first_sgpr = user_index
                .checked_add(user_sgpr_base)
                .ok_or_else(|| invalid(rec_err_off, ContainerErrorKind::MalformedHeader))?;
            let hw_end = u32::from(first_sgpr)
                .checked_add(size_dwords)
                .ok_or_else(|| invalid(rec_err_off, ContainerErrorKind::MalformedHeader))?;
            if hw_end > MAX_SGPR_COUNT_U32 {
                return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
            }
            insert_validated_slot(&mut hw_slots, first_sgpr, content, rec_err_off)?;
        } else if stage == ShaderStage::Compute
            && total_limit > hw_limit
            && user_index >= COMPUTE_SPILL_TABLE_FIRST_SGPR
            && user_end <= total_limit
            && user_end <= MAX_SGPR_COUNT_U32
        {
            insert_validated_slot(&mut spilled_slots, user_index, content, rec_err_off)?;
        } else {
            return Err(invalid(rec_err_off, ContainerErrorKind::MalformedHeader));
        }
    }

    Ok(UserSgprLayout {
        slots: collect_non_overlapping_slots(hw_slots, err_off)?,
        spilled_slots: collect_non_overlapping_slots(spilled_slots, err_off)?,
    })
}
