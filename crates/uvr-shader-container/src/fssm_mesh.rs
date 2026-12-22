// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, MeshContract, MeshOutputParam, MeshOutputTopology, ShaderError,
    ShaderStage, WaveSize,
};

use crate::console_container::{
    FSSM_CODE_END_SENTINEL, FSSM_DEFAULT_RECORD_OFFSET, FSSM_PREFIX_LEN, FssmRegisterMetadata,
    MAX_SGPR_COUNT, MESH_USER_SGPR_BASE,
};
use crate::fssm_user_data::parse_fssm_user_data;
use crate::io::{invalid, read_u32, read_u64};

const FSSM_SLOT_TABLE_MIN_LEN: usize = 0x60;
const FSSM_SLOT_TABLE_TAG: u64 = 6;
const FSSM_MESH_SLOT_OFFSET: usize = FSSM_PREFIX_LEN + 0x48;
const FSSM_RECORD_MIN_LEN: usize = 0x18;
const FSSM_RECORD_FLAGS_REL: usize = 0x14;
const FSSM_RECORD_LDS_REL: usize = 0x4C;
const FSSM_RECORD_LDS_END: usize = 0x50;
const FSSM_RECORD_STAGE_DATA_REL: usize = 0x54;

const STAGE_DATA_VS_OUTPUTS_OFFSET: usize = 0xC8;
const STAGE_DATA_VS_OUTPUT_STRIDE: usize = 6;
const STAGE_DATA_VS_OUTPUT_COUNT_OFFSET: usize = 0x188;
const MAX_VS_OUTPUTS: usize = 32;
const MAX_MESH_THREADS: u32 = 1024;
const MAX_MESH_OUTPUT_COUNT: u32 = 1023;
const STAGE_DATA_MS_INFO_OFFSET: usize = 0x448;
const STAGE_DATA_MS_INFO_END: usize = 0x450;

const MESH_INPUT_VGPR_COUNT: u8 = 6;

fn resolve_mesh_record_offset(fssm: &[u8], base_offset: usize) -> Result<usize, ShaderError> {
    if fssm.len() >= FSSM_SLOT_TABLE_MIN_LEN
        && read_u64(fssm, FSSM_PREFIX_LEN, base_offset)? == FSSM_SLOT_TABLE_TAG
    {
        let start = read_u64(fssm, FSSM_MESH_SLOT_OFFSET, base_offset)?;
        if start != FSSM_CODE_END_SENTINEL {
            let rel = usize::try_from(start).map_err(|_| {
                invalid(
                    base_offset.saturating_add(FSSM_MESH_SLOT_OFFSET),
                    ContainerErrorKind::MalformedHeader,
                )
            })?;
            let record_offset = FSSM_PREFIX_LEN.checked_add(rel).ok_or_else(|| {
                invalid(
                    base_offset.saturating_add(FSSM_MESH_SLOT_OFFSET),
                    ContainerErrorKind::MalformedHeader,
                )
            })?;
            if record_offset < FSSM_SLOT_TABLE_MIN_LEN {
                return Err(invalid(
                    base_offset.saturating_add(FSSM_MESH_SLOT_OFFSET),
                    ContainerErrorKind::MalformedHeader,
                ));
            }
            return Ok(record_offset);
        }
    }
    Ok(FSSM_DEFAULT_RECORD_OFFSET)
}

fn resolve_mesh_isa_range(
    fssm: &[u8],
    record_offset: usize,
    base_offset: usize,
) -> Result<(usize, usize), ShaderError> {
    let record_min_end = record_offset
        .checked_add(FSSM_RECORD_MIN_LEN)
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(record_offset),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
    if record_min_end > fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::TruncatedHeader,
        ));
    }

    let code_off = usize::try_from(read_u64(fssm, record_offset, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let code_size =
        usize::try_from(read_u64(fssm, record_offset + 8, base_offset)?).map_err(|_| {
            invalid(
                base_offset.saturating_add(record_offset + 8),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
    let isa_start = FSSM_PREFIX_LEN.checked_add(code_off).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let isa_end = isa_start.checked_add(code_size).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(record_offset + 8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if isa_end > fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(record_offset + 8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    if code_size == 0 || !code_size.is_multiple_of(4) {
        return Err(invalid(
            base_offset.saturating_add(record_offset + 8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok((isa_start, isa_end))
}

fn parse_mesh_stage_data(
    stage_data: &[u8],
    stage_base_offset: usize,
    lds_bytes: u32,
) -> Result<(MeshContract, u8), ShaderError> {
    let out_count_raw = read_u32(
        stage_data,
        STAGE_DATA_VS_OUTPUT_COUNT_OFFSET,
        stage_base_offset,
    )?;
    let out_count = usize::try_from(out_count_raw).map_err(|_| {
        invalid(
            stage_base_offset.saturating_add(STAGE_DATA_VS_OUTPUT_COUNT_OFFSET),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if out_count > MAX_VS_OUTPUTS {
        return Err(invalid(
            stage_base_offset.saturating_add(STAGE_DATA_VS_OUTPUT_COUNT_OFFSET),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let mut outputs = Vec::with_capacity(out_count);
    let mut seen_params = 0u32;
    for idx in 0..out_count {
        let off = STAGE_DATA_VS_OUTPUTS_OFFSET + idx * STAGE_DATA_VS_OUTPUT_STRIDE;
        let entry = &stage_data[off..off + STAGE_DATA_VS_OUTPUT_STRIDE];
        let param = entry[2] & 0x7F;
        if usize::from(param) >= MAX_VS_OUTPUTS {
            return Err(invalid(
                stage_base_offset.saturating_add(off + 2),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        let bit = 1u32 << u32::from(param);
        if (seen_params & bit) != 0 {
            return Err(invalid(
                stage_base_offset.saturating_add(off + 2),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        seen_params |= bit;
        outputs.push(MeshOutputParam {
            param,
            row: entry[1],
            per_primitive: (entry[2] & 0x80) != 0,
        });
    }

    let info = &stage_data[STAGE_DATA_MS_INFO_OFFSET..STAGE_DATA_MS_INFO_END];
    let threads = u32::from(u16::from_le_bytes([info[0], info[1]]));
    let max_vertices = u32::from(u16::from_le_bytes([info[2], info[3]]));
    let max_primitives = u32::from(u16::from_le_bytes([info[4], info[5]]));
    let ms_user_sgprs = info[6];
    let topology = match info[7] {
        1 => MeshOutputTopology::Lines,
        2 => MeshOutputTopology::Triangles,
        _ => {
            return Err(invalid(
                stage_base_offset.saturating_add(STAGE_DATA_MS_INFO_OFFSET + 7),
                ContainerErrorKind::MalformedHeader,
            ));
        }
    };
    if threads == 0
        || max_vertices == 0
        || max_primitives == 0
        || threads > MAX_MESH_THREADS
        || max_vertices > MAX_MESH_OUTPUT_COUNT
        || max_primitives > MAX_MESH_OUTPUT_COUNT
    {
        return Err(invalid(
            stage_base_offset.saturating_add(STAGE_DATA_MS_INFO_OFFSET),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let mesh = MeshContract {
        threads,
        max_vertices,
        max_primitives,
        topology,
        lds_bytes,
        mesh_stride: threads.max(max_vertices).max(max_primitives),
        outputs,
    };
    Ok((mesh, ms_user_sgprs))
}

pub(crate) fn extract_mesh_fssm(
    fssm: &[u8],
    base_offset: usize,
) -> Result<(Vec<u8>, FssmRegisterMetadata), ShaderError> {
    let record_offset = resolve_mesh_record_offset(fssm, base_offset)?;
    let (isa_start, isa_end) = resolve_mesh_isa_range(fssm, record_offset, base_offset)?;

    let flags = read_u32(fssm, record_offset + FSSM_RECORD_FLAGS_REL, base_offset)?;
    let wave_size = if (flags & (1 << 5)) != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    };
    let d4_limit = ((flags >> 16) & 0xFF).to_le_bytes()[0];
    let lds_bytes = if record_offset
        .checked_add(FSSM_RECORD_LDS_END)
        .is_some_and(|end| end <= isa_start && end <= fssm.len())
    {
        read_u32(fssm, record_offset + FSSM_RECORD_LDS_REL, base_offset)?
    } else {
        0
    };

    let Some(stage_start) = record_offset.checked_add(FSSM_RECORD_STAGE_DATA_REL) else {
        return Err(invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::MalformedHeader,
        ));
    };
    if !stage_start
        .checked_add(STAGE_DATA_MS_INFO_END)
        .is_some_and(|end| end <= isa_start && end <= fssm.len())
    {
        return Err(invalid(
            base_offset.saturating_add(stage_start),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    let (mesh, ms_user_sgprs) = parse_mesh_stage_data(
        &fssm[stage_start..isa_start],
        base_offset.saturating_add(stage_start),
        lds_bytes,
    )?;

    let hw_user_sgpr_limit = d4_limit.max(ms_user_sgprs);
    let user_sgpr_count = MESH_USER_SGPR_BASE
        .saturating_add(hw_user_sgpr_limit)
        .min(MAX_SGPR_COUNT);
    let workgroup_size = [
        mesh.threads.max(mesh.max_vertices).max(mesh.max_primitives),
        1,
        1,
    ];
    let user_sgpr_layout = parse_fssm_user_data(
        fssm,
        ShaderStage::Mesh,
        hw_user_sgpr_limit,
        record_offset,
        isa_start,
        base_offset,
    )?;

    Ok((
        fssm[isa_start..isa_end].to_vec(),
        FssmRegisterMetadata {
            user_sgpr_count,
            input_vgpr_count: MESH_INPUT_VGPR_COUNT,
            wave_size,
            workgroup_size,
            workgroup_id_enables: [false; 3],
            user_sgpr_layout,
            mesh: Some(mesh),
            ps_stage: None,
            vs_stage: None,
        },
    ))
}
