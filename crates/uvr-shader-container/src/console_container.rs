// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, DecodedContainer, MeshContract, PsStageContract, RegisterContract,
    ShaderError, ShaderStage, UserSgprLayout, VsStageContract, WaveSize,
};

use crate::console_xbch::{
    InnerBinary, inflate_xbch, locate_inner_binary, read_xbch_uncompressed_len,
};
use crate::fssm_mesh::extract_mesh_fssm;
use crate::fssm_stage_data::{
    apply_ps_export_patches, parse_compute_workgroup_size, parse_ps_stage_data,
    parse_vs_stage_data, resolve_stage_record_offset, wave_size_from_record_flags,
};
use crate::fssm_user_data::parse_fssm_user_data;
use crate::io::{XDAT_MAGIC, invalid, read_u32, read_u64};

const DXIL_MAGIC: &[u8; 4] = b"DXIL";
const FSSM_MAGIC: &[u8; 4] = b"FSSM";

const DXIL_HEADER_LEN: usize = 24;
const INNER_XDAT_OFFSET: usize = 24;

pub(crate) const FSSM_PREFIX_LEN: usize = 0x10;
pub(crate) const FSSM_SLOT_TABLE_MIN_LEN: usize = 0x60;
const FSSM_HEADER_LEN: usize = 0xF0;
const FSSM_SUPPORTED_VERSION: u32 = 0x0101;
pub(crate) const FSSM_CODE_END_SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;
pub(crate) const FSSM_DEFAULT_RECORD_OFFSET: usize = 0xC0;
pub(crate) const MESH_USER_SGPR_BASE: u8 = 8;
pub(crate) const MAX_SGPR_COUNT: u8 = 106;
pub(crate) const FSSM_CODE_HEADER_LEN: usize = 0x18;
const FSSM_RECORD_FLAGS_REL: usize = 0x14;
const FSSM_RECORD_MIN_END_REL: usize = 0x30;
const FSSM_RECORD_STAGE_DATA_REL: usize = 0x54;
const FSSM_COMPUTE_RSRC2_STAGE_REL: usize = 0x24;
const FSSM_COMPUTE_RSRC2_STAGE_END: usize = 0x2C;

const DEFAULT_USER_SGPR_COUNT: u8 = 16;
const MAX_COMPUTE_USER_SGPR_COUNT: u8 = 16;
const MAX_GFX_USER_SGPR_COUNT: u8 = 32;
const DEFAULT_COMPUTE_INPUT_VGPR_COUNT: u8 = 3;
const DEFAULT_INPUT_VGPR_COUNT: u8 = 4;

pub(crate) struct FssmRegisterMetadata {
    pub(crate) user_sgpr_count: u8,
    pub(crate) input_vgpr_count: u8,
    pub(crate) wave_size: WaveSize,
    pub(crate) workgroup_size: [u32; 3],
    pub(crate) workgroup_id_enables: [bool; 3],
    pub(crate) user_sgpr_layout: UserSgprLayout,
    pub(crate) mesh: Option<MeshContract>,
    pub(crate) ps_stage: Option<PsStageContract>,
    pub(crate) vs_stage: Option<VsStageContract>,
}

fn parse_dxil_stage(program_version: u32, offset: usize) -> Result<ShaderStage, ShaderError> {
    match program_version >> 16 {
        0 => Ok(ShaderStage::Fragment),
        1 => Ok(ShaderStage::Vertex),
        2 => Ok(ShaderStage::Geometry),
        3 => Ok(ShaderStage::TessellationControl),
        4 => Ok(ShaderStage::TessellationEvaluation),
        5 => Ok(ShaderStage::Compute),
        13 => Ok(ShaderStage::Mesh),
        14 => Ok(ShaderStage::Task),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn parse_fssm_compute_metadata(
    fssm: &[u8],
    record_offset: usize,
    stage_start: usize,
    code_off: usize,
    wave_size: WaveSize,
    base_offset: usize,
) -> Result<FssmRegisterMetadata, ShaderError> {
    let rsrc2_end = stage_start.checked_add(FSSM_COMPUTE_RSRC2_STAGE_END);
    if !rsrc2_end.is_some_and(|end| end <= code_off && end <= fssm.len()) {
        let user_sgpr_layout = parse_fssm_user_data(
            fssm,
            ShaderStage::Compute,
            DEFAULT_USER_SGPR_COUNT,
            record_offset,
            code_off,
            base_offset,
        )?;
        return Ok(FssmRegisterMetadata {
            user_sgpr_count: DEFAULT_USER_SGPR_COUNT,
            input_vgpr_count: DEFAULT_COMPUTE_INPUT_VGPR_COUNT,
            wave_size,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            user_sgpr_layout,
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        });
    }
    let rsrc2_off = stage_start + FSSM_COMPUTE_RSRC2_STAGE_REL;
    let rsrc2 = read_u32(fssm, rsrc2_off, base_offset)?;
    let user_sgpr_count = ((rsrc2 >> 1) & 0x1F).to_le_bytes()[0];
    if user_sgpr_count > MAX_COMPUTE_USER_SGPR_COUNT {
        return Err(invalid(
            base_offset.saturating_add(rsrc2_off),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let workgroup_id_enables = [
        ((rsrc2 >> 7) & 1) != 0,
        ((rsrc2 >> 8) & 1) != 0,
        ((rsrc2 >> 9) & 1) != 0,
    ];
    let tidig_comp_cnt = ((rsrc2 >> 11) & 3).to_le_bytes()[0];
    let input_vgpr_count = tidig_comp_cnt.saturating_add(1).min(3);
    let workgroup_size = parse_compute_workgroup_size(fssm, stage_start, code_off, base_offset)?;
    let user_sgpr_layout = parse_fssm_user_data(
        fssm,
        ShaderStage::Compute,
        user_sgpr_count,
        record_offset,
        code_off,
        base_offset,
    )?;
    Ok(FssmRegisterMetadata {
        user_sgpr_count,
        input_vgpr_count,
        wave_size,
        workgroup_size,
        workgroup_id_enables,
        user_sgpr_layout,
        mesh: None,
        ps_stage: None,
        vs_stage: None,
    })
}

fn parse_fssm_register_metadata(
    fssm: &[u8],
    stage: ShaderStage,
    record_offset: usize,
    code_off: usize,
    base_offset: usize,
) -> Result<FssmRegisterMetadata, ShaderError> {
    let flags_off = record_offset + FSSM_RECORD_FLAGS_REL;
    let flags = read_u32(fssm, flags_off, base_offset)?;
    let wave_size = wave_size_from_record_flags(flags);
    let stage_start = record_offset
        .checked_add(FSSM_RECORD_STAGE_DATA_REL)
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(record_offset),
                ContainerErrorKind::MalformedHeader,
            )
        })?;

    if stage == ShaderStage::Compute {
        return parse_fssm_compute_metadata(
            fssm,
            record_offset,
            stage_start,
            code_off,
            wave_size,
            base_offset,
        );
    }

    let user_sgpr_count = ((flags >> 16) & 0xFF).to_le_bytes()[0];
    if user_sgpr_count > MAX_GFX_USER_SGPR_COUNT {
        return Err(invalid(
            base_offset.saturating_add(flags_off),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let ps_stage = if stage == ShaderStage::Fragment {
        parse_ps_stage_data(fssm, stage_start, code_off, base_offset)?
    } else {
        None
    };
    let vs_stage = if stage == ShaderStage::Vertex {
        parse_vs_stage_data(
            fssm,
            record_offset,
            flags,
            stage_start,
            code_off,
            base_offset,
        )?
    } else {
        None
    };
    let user_sgpr_layout = parse_fssm_user_data(
        fssm,
        stage,
        user_sgpr_count,
        record_offset,
        code_off,
        base_offset,
    )?;
    Ok(FssmRegisterMetadata {
        user_sgpr_count,
        input_vgpr_count: DEFAULT_INPUT_VGPR_COUNT,
        wave_size,
        workgroup_size: [1, 1, 1],
        workgroup_id_enables: [false; 3],
        user_sgpr_layout,
        mesh: None,
        ps_stage,
        vs_stage,
    })
}

fn resolve_fssm_code_range(
    fssm: &[u8],
    record_offset: usize,
    base_offset: usize,
) -> Result<(usize, usize, usize), ShaderError> {
    let record_min_end = record_offset
        .checked_add(FSSM_RECORD_MIN_END_REL)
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
    let code_off_rel =
        usize::try_from(read_u64(fssm, record_offset, base_offset)?).map_err(|_| {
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
    let code_file_start = FSSM_PREFIX_LEN.checked_add(code_off_rel).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let code_end = code_file_start.checked_add(code_size).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(record_offset + 8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if code_end > fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(record_offset + 8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    let isa_start = code_file_start
        .checked_add(FSSM_CODE_HEADER_LEN)
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(record_offset),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
    if isa_start >= code_end || !(code_end - isa_start).is_multiple_of(4) {
        return Err(invalid(
            base_offset.saturating_add(record_offset),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok((code_file_start, isa_start, code_end))
}

fn extract_fssm_metadata(
    fssm: &[u8],
    stage: ShaderStage,
    base_offset: usize,
) -> Result<(Vec<u8>, FssmRegisterMetadata), ShaderError> {
    if fssm.len() < FSSM_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    if &fssm[0..4] != FSSM_MAGIC {
        return Err(invalid(base_offset, ContainerErrorKind::InvalidMagic));
    }
    let version = read_u32(fssm, 4, base_offset)?;
    if version != FSSM_SUPPORTED_VERSION {
        return Err(invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::UnsupportedVersion { version },
        ));
    }
    let payload_len = read_u64(fssm, 8, base_offset)?;
    let expected_len_u64 = payload_len.checked_add(16).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let expected_len = usize::try_from(expected_len_u64).map_err(|_| {
        invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if expected_len > fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    if expected_len != fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    if stage == ShaderStage::Mesh {
        return extract_mesh_fssm(fssm, base_offset);
    }

    let record_offset = resolve_stage_record_offset(fssm, stage, base_offset)?;
    let (code_off, isa_start, code_end) =
        resolve_fssm_code_range(fssm, record_offset, base_offset)?;
    let metadata = parse_fssm_register_metadata(fssm, stage, record_offset, code_off, base_offset)?;
    let mut isa = fssm[isa_start..code_end].to_vec();
    if stage == ShaderStage::Fragment
        && let Some(stage_start) = record_offset.checked_add(FSSM_RECORD_STAGE_DATA_REL)
    {
        apply_ps_export_patches(fssm, stage_start, code_off, &mut isa, base_offset)?;
    }
    Ok((isa, metadata))
}

pub fn estimate_console_dxil_bytecode_bytes(data: &[u8]) -> Option<u64> {
    if data.len() < DXIL_HEADER_LEN {
        return None;
    }
    let program_version = read_u32(data, 0, 0).ok()?;
    let stage = parse_dxil_stage(program_version, 0).ok()?;
    if &data[8..12] != DXIL_MAGIC {
        return None;
    }
    let bitcode_offset = read_u32(data, 16, 0).ok()?;
    if bitcode_offset <= 16 || data.get(24..28) != Some(XDAT_MAGIC) {
        return None;
    }
    match locate_inner_binary(data, 0).ok()? {
        InnerBinary::CompressedXbch(xbch, xbch_offset) => {
            read_xbch_uncompressed_len(xbch, xbch_offset).ok()
        }
        InnerBinary::UncompressedFssm(fssm, fssm_offset) => {
            if fssm.len() < FSSM_HEADER_LEN || &fssm[0..4] != FSSM_MAGIC {
                return None;
            }
            if stage != ShaderStage::Mesh
                && let Ok(record_offset) = resolve_stage_record_offset(fssm, stage, fssm_offset)
                && let Ok((_, isa_start, code_end)) =
                    resolve_fssm_code_range(fssm, record_offset, fssm_offset)
            {
                return u64::try_from(code_end - isa_start).ok();
            }
            u64::try_from(fssm.len()).ok()
        }
    }
}

pub fn decode_console_dxil(
    data: &[u8],
    base_offset: usize,
    content_digest: [u8; 32],
) -> Result<DecodedContainer, ShaderError> {
    if data.len() < DXIL_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    let program_version = read_u32(data, 0, base_offset)?;
    let stage = parse_dxil_stage(program_version, base_offset)?;
    if &data[8..12] != DXIL_MAGIC {
        return Err(invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::InvalidMagic,
        ));
    }
    let bitcode_offset = read_u32(data, 16, base_offset)?;
    if bitcode_offset <= 16 || data.get(24..28) != Some(XDAT_MAGIC) {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET),
            ContainerErrorKind::UnsupportedChunk,
        ));
    }

    let (bytecode, metadata) = match locate_inner_binary(data, base_offset)? {
        InnerBinary::CompressedXbch(xbch, xbch_offset) => {
            let inflated = inflate_xbch(xbch, xbch_offset)?;
            extract_fssm_metadata(&inflated, stage, xbch_offset)?
        }
        InnerBinary::UncompressedFssm(fssm, fssm_offset) => {
            extract_fssm_metadata(fssm, stage, fssm_offset)?
        }
    };

    Ok(DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode,
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: metadata.user_sgpr_count,
            input_vgpr_count: metadata.input_vgpr_count,
            wave_size: metadata.wave_size,
            workgroup_size: metadata.workgroup_size,
            workgroup_id_enables: metadata.workgroup_id_enables,
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: metadata.mesh,
            ps_stage: metadata.ps_stage,
            vs_stage: metadata.vs_stage,
        },
        user_sgpr_layout: metadata.user_sgpr_layout,
        content_digest,
    })
}
