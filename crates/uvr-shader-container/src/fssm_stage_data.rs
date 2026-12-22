// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, PsInterpolantDesc, PsStageContract, ShaderError, ShaderStage, VsInputAttr,
    VsOutputAttr, VsStageContract, WaveSize,
};

use crate::console_container::{
    FSSM_CODE_END_SENTINEL, FSSM_CODE_HEADER_LEN, FSSM_DEFAULT_RECORD_OFFSET, FSSM_PREFIX_LEN,
    FSSM_SLOT_TABLE_MIN_LEN, MAX_SGPR_COUNT,
};
use crate::io::{invalid, read_u32, read_u64};

const FSSM_SLOT_TABLE_TAG: u64 = 6;
const FSSM_VS_SLOT_OFFSET: usize = 0x38;
const FSSM_PS_SLOT_OFFSET: usize = 0x40;
const FSSM_MS_SLOT_OFFSET: usize = 0x58;
const FSSM_CS_SLOT_OFFSET: usize = 0x70;

const RECORD_FETCH_SGPR_REL: usize = 0x18;
const RECORD_FETCH_SGPR_END: usize = 0x1C;
const FLAG_HAS_FETCH_SUBROUTINE: u32 = 1 << 2;
const FLAG_WAVE32: u32 = 1 << 5;

const CS_WORKGROUP_X_REL: usize = 0x28;
const CS_WORKGROUP_Y_REL: usize = 0x2C;
const CS_WORKGROUP_Z_REL: usize = 0x30;
const CS_WORKGROUP_END_REL: usize = 0x34;
const MAX_COMPUTE_WORKGROUP_THREADS: u32 = 1024;

const PS_INTERPOLANTS_REL: usize = 0x24;
const PS_INTERPOLANT_STRIDE: usize = 8;
const PS_INPUT_COUNT_REL: usize = 0x124;
const PS_SPI_INPUT_ADDR_REL: usize = 0x134;
const PS_DB_SHADER_CONTROL_REL: usize = 0x138;
const PS_CB_SHADER_MASK_REL: usize = 0x13C;
const PS_HEADER_END_REL: usize = 0x140;

const PS_EXPORT_PATCH_DWORDS_REL: usize = 0x148;
const PS_EXPORT_PATCH_RECORDS_REL: usize = 0x14C;
const PS_EXPORT_PATCH_SLOT_COUNT: usize = 8;
const PS_EXPORT_PATCH_RECORD_LEN: usize = 0x194;
const PS_EXPORT_PATCH_END_REL: usize = 0xDEC;
const PS_EXPORT_PATCH_MAX_DWORDS: u32 = 10;
const PS_EXPORT_PATCH_VARIANT_32_ABGR: usize = 9;
const PS_EXPORT_PATCH_VARIANT_STRIDE: usize = 40;
const PS_EXPORT_PATCH_NO_SLOT: u32 = 0xFFFF_FFFF;

const VS_INPUTS_REL: usize = 0x24;
const VS_INPUT_STRIDE: usize = 5;
const VS_INPUT_COUNT_REL: usize = 0xC4;
const VS_INPUTS_END_REL: usize = 0xC8;

const VS_OUTPUTS_REL: usize = 0xC8;
const VS_OUTPUT_STRIDE: usize = 6;
const VS_OUTPUT_COUNT_REL: usize = 0x188;
const VS_OUTPUTS_END_REL: usize = 0x18C;

const MAX_STAGE_IO_ENTRIES: usize = 32;

const fn stage_slot_file_offset(stage: ShaderStage) -> Option<usize> {
    match stage {
        ShaderStage::Vertex => Some(FSSM_VS_SLOT_OFFSET),
        ShaderStage::Fragment => Some(FSSM_PS_SLOT_OFFSET),
        ShaderStage::Mesh => Some(FSSM_MS_SLOT_OFFSET),
        ShaderStage::Compute => Some(FSSM_CS_SLOT_OFFSET),
        _ => None,
    }
}

pub(crate) fn resolve_stage_record_offset(
    fssm: &[u8],
    stage: ShaderStage,
    base_offset: usize,
) -> Result<usize, ShaderError> {
    let Some(slot_off) = stage_slot_file_offset(stage) else {
        return Ok(FSSM_DEFAULT_RECORD_OFFSET);
    };
    let slot_end = slot_off + 8;
    let min_record_offset = slot_end.max(FSSM_SLOT_TABLE_MIN_LEN);
    if fssm.len() >= min_record_offset
        && read_u64(fssm, FSSM_PREFIX_LEN, base_offset)? == FSSM_SLOT_TABLE_TAG
    {
        let start = read_u64(fssm, slot_off, base_offset)?;
        if start != FSSM_CODE_END_SENTINEL {
            let rel = usize::try_from(start).map_err(|_| {
                invalid(
                    base_offset.saturating_add(slot_off),
                    ContainerErrorKind::MalformedHeader,
                )
            })?;
            let record_offset = FSSM_PREFIX_LEN.checked_add(rel).ok_or_else(|| {
                invalid(
                    base_offset.saturating_add(slot_off),
                    ContainerErrorKind::MalformedHeader,
                )
            })?;
            if record_offset < min_record_offset {
                return Err(invalid(
                    base_offset.saturating_add(slot_off),
                    ContainerErrorKind::MalformedHeader,
                ));
            }
            return Ok(record_offset);
        }
    }
    Ok(FSSM_DEFAULT_RECORD_OFFSET)
}

pub(crate) const fn wave_size_from_record_flags(flags: u32) -> WaveSize {
    if (flags & FLAG_WAVE32) != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    }
}

pub(crate) fn parse_compute_workgroup_size(
    fssm: &[u8],
    stage_start: usize,
    code_off: usize,
    base_offset: usize,
) -> Result<[u32; 3], ShaderError> {
    if !stage_start
        .checked_add(CS_WORKGROUP_END_REL)
        .is_some_and(|end| end <= code_off && end <= fssm.len())
    {
        return Ok([1, 1, 1]);
    }
    let x = read_u32(fssm, stage_start + CS_WORKGROUP_X_REL, base_offset)?;
    let y = read_u32(fssm, stage_start + CS_WORKGROUP_Y_REL, base_offset)?;
    let z = read_u32(fssm, stage_start + CS_WORKGROUP_Z_REL, base_offset)?;
    if x == 0 && y == 0 && z == 0 {
        return Ok([1, 1, 1]);
    }
    let valid_product = x > 0
        && y > 0
        && z > 0
        && x.checked_mul(y)
            .and_then(|xy| xy.checked_mul(z))
            .is_some_and(|total| total <= MAX_COMPUTE_WORKGROUP_THREADS);
    if !valid_product {
        return Err(invalid(
            base_offset.saturating_add(stage_start + CS_WORKGROUP_X_REL),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok([x, y, z])
}

pub(crate) fn parse_ps_stage_data(
    fssm: &[u8],
    stage_start: usize,
    code_off: usize,
    base_offset: usize,
) -> Result<Option<PsStageContract>, ShaderError> {
    if !stage_start
        .checked_add(PS_HEADER_END_REL)
        .is_some_and(|end| end <= code_off && end <= fssm.len())
    {
        return Ok(None);
    }

    let count_off = stage_start + PS_INPUT_COUNT_REL;
    let count_raw = read_u32(fssm, count_off, base_offset)?;
    let count = usize::try_from(count_raw).map_err(|_| {
        invalid(
            base_offset.saturating_add(count_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if count > MAX_STAGE_IO_ENTRIES {
        return Err(invalid(
            base_offset.saturating_add(count_off),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let mut interpolants = Vec::with_capacity(count);
    for idx in 0..count {
        let off = stage_start + PS_INTERPOLANTS_REL + idx * PS_INTERPOLANT_STRIDE;
        let entry = &fssm[off..off + PS_INTERPOLANT_STRIDE];
        interpolants.push(PsInterpolantDesc {
            usage: entry[0],
            row: entry[1],
            channel_mask: entry[2] & 0x0F,
            attr: entry[3],
            second_row: entry[5],
            flags: entry[7],
        });
    }

    let spi_ps_input_addr = read_u32(fssm, stage_start + PS_SPI_INPUT_ADDR_REL, base_offset)?;
    let db_shader_control = read_u32(fssm, stage_start + PS_DB_SHADER_CONTROL_REL, base_offset)?;
    let cb_shader_mask = read_u32(fssm, stage_start + PS_CB_SHADER_MASK_REL, base_offset)?;

    Ok(Some(PsStageContract {
        interpolants,
        spi_ps_input_addr,
        db_shader_control,
        cb_shader_mask,
    }))
}

pub(crate) fn apply_ps_export_patches(
    fssm: &[u8],
    stage_start: usize,
    code_off: usize,
    isa: &mut [u8],
    base_offset: usize,
) -> Result<(), ShaderError> {
    if !stage_start
        .checked_add(PS_EXPORT_PATCH_END_REL)
        .is_some_and(|end| end <= code_off && end <= fssm.len())
    {
        return Ok(());
    }

    let dwords_off = stage_start + PS_EXPORT_PATCH_DWORDS_REL;
    let export_patch_dwords = read_u32(fssm, dwords_off, base_offset)?;
    if export_patch_dwords > PS_EXPORT_PATCH_MAX_DWORDS {
        return Err(invalid(
            base_offset.saturating_add(dwords_off),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    if export_patch_dwords == 0 {
        return Ok(());
    }
    let patch_bytes = usize::try_from(export_patch_dwords)
        .ok()
        .and_then(|d| d.checked_mul(4))
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(dwords_off),
                ContainerErrorKind::MalformedHeader,
            )
        })?;

    for slot in 0..PS_EXPORT_PATCH_SLOT_COUNT {
        let rec_off = stage_start + PS_EXPORT_PATCH_RECORDS_REL + slot * PS_EXPORT_PATCH_RECORD_LEN;
        let dword_offset = read_u32(fssm, rec_off, base_offset)?;
        if dword_offset == PS_EXPORT_PATCH_NO_SLOT {
            continue;
        }
        let Some(byte_off) = usize::try_from(dword_offset)
            .ok()
            .and_then(|d| d.checked_mul(4))
            .and_then(|b| b.checked_sub(FSSM_CODE_HEADER_LEN))
        else {
            return Err(invalid(
                base_offset.saturating_add(rec_off),
                ContainerErrorKind::MalformedHeader,
            ));
        };
        let Some(patch_end) = byte_off.checked_add(patch_bytes) else {
            return Err(invalid(
                base_offset.saturating_add(rec_off),
                ContainerErrorKind::MalformedHeader,
            ));
        };
        if patch_end > isa.len() {
            return Err(invalid(
                base_offset.saturating_add(rec_off),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        let v9_off = rec_off + 4 + PS_EXPORT_PATCH_VARIANT_32_ABGR * PS_EXPORT_PATCH_VARIANT_STRIDE;
        isa[byte_off..patch_end].copy_from_slice(&fssm[v9_off..v9_off + patch_bytes]);
    }

    Ok(())
}

fn parse_vs_outputs_table(
    fssm: &[u8],
    stage_start: usize,
    code_off: usize,
    base_offset: usize,
) -> Result<Vec<VsOutputAttr>, ShaderError> {
    let mut outputs = Vec::new();
    if !stage_start
        .checked_add(VS_OUTPUTS_END_REL)
        .is_some_and(|end| end <= code_off && end <= fssm.len())
    {
        return Ok(outputs);
    }
    let count_off = stage_start + VS_OUTPUT_COUNT_REL;
    let count_raw = read_u32(fssm, count_off, base_offset)?;
    let count = usize::try_from(count_raw).map_err(|_| {
        invalid(
            base_offset.saturating_add(count_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if count > MAX_STAGE_IO_ENTRIES {
        return Err(invalid(
            base_offset.saturating_add(count_off),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    outputs.reserve(count);
    for idx in 0..count {
        let off = stage_start + VS_OUTPUTS_REL + idx * VS_OUTPUT_STRIDE;
        let entry = &fssm[off..off + VS_OUTPUT_STRIDE];
        let param = entry[2] & 0x7F;
        if usize::from(param) >= MAX_STAGE_IO_ENTRIES {
            return Err(invalid(
                base_offset.saturating_add(off + 2),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        outputs.push(VsOutputAttr {
            usage: entry[0],
            row: entry[1],
            param,
        });
    }
    Ok(outputs)
}

pub(crate) fn parse_vs_stage_data(
    fssm: &[u8],
    record_offset: usize,
    flags: u32,
    stage_start: usize,
    code_off: usize,
    base_offset: usize,
) -> Result<Option<VsStageContract>, ShaderError> {
    let has_fetch_subroutine = (flags & FLAG_HAS_FETCH_SUBROUTINE) != 0;
    let fetch_sgpr = if has_fetch_subroutine
        && record_offset
            .checked_add(RECORD_FETCH_SGPR_END)
            .is_some_and(|end| end <= fssm.len())
    {
        let sgpr_off = record_offset + RECORD_FETCH_SGPR_REL;
        let raw_sgpr = read_u32(fssm, sgpr_off, base_offset)?;
        let sgpr = u8::try_from(raw_sgpr).map_err(|_| {
            invalid(
                base_offset.saturating_add(sgpr_off),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        if sgpr > MAX_SGPR_COUNT {
            return Err(invalid(
                base_offset.saturating_add(sgpr_off),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        Some(sgpr)
    } else {
        None
    };

    let mut inputs = Vec::new();
    if stage_start
        .checked_add(VS_INPUTS_END_REL)
        .is_some_and(|end| end <= code_off && end <= fssm.len())
    {
        let count_off = stage_start + VS_INPUT_COUNT_REL;
        let count_raw = read_u32(fssm, count_off, base_offset)?;
        let count = usize::try_from(count_raw).map_err(|_| {
            invalid(
                base_offset.saturating_add(count_off),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        if count > MAX_STAGE_IO_ENTRIES {
            return Err(invalid(
                base_offset.saturating_add(count_off),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        inputs.reserve(count);
        for idx in 0..count {
            let off = stage_start + VS_INPUTS_REL + idx * VS_INPUT_STRIDE;
            let entry = &fssm[off..off + VS_INPUT_STRIDE];
            inputs.push(VsInputAttr {
                usage: entry[0],
                row: entry[1],
                channel_mask: entry[2] & 0x0F,
                base_vgpr: entry[3],
                max_channel: entry[4],
            });
        }
    }

    let outputs = parse_vs_outputs_table(fssm, stage_start, code_off, base_offset)?;
    if !has_fetch_subroutine && inputs.is_empty() && outputs.is_empty() {
        Ok(None)
    } else {
        Ok(Some(VsStageContract {
            has_fetch_subroutine,
            fetch_sgpr,
            inputs,
            outputs,
        }))
    }
}
