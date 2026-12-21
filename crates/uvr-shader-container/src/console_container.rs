// SPDX-License-Identifier: MIT

use std::io::Read;

use flate2::read::ZlibDecoder;
use uvr_shader_core::{
    ContainerErrorKind, DecodedContainer, MeshContract, RegisterContract, ShaderError, ShaderStage,
    UserSgprLayout, WaveSize,
};

use crate::fssm_mesh::extract_mesh_fssm;
use crate::fssm_user_data::parse_fssm_user_data;
use crate::io::{XDAT_MAGIC, invalid, read_u32, read_u64, read_usize_u32};

const DXIL_MAGIC: &[u8; 4] = b"DXIL";
const XBCH_MAGIC: &[u8; 4] = b"XBCH";
const FSSM_MAGIC: &[u8; 4] = b"FSSM";

const DXIL_HEADER_LEN: usize = 24;
const INNER_XDAT_OFFSET: usize = 24;
const INNER_XDAT_HEADER_LEN: usize = 12;
const INNER_XDAT_ENTRIES_OFFSET: usize = INNER_XDAT_OFFSET + INNER_XDAT_HEADER_LEN;
const INNER_XDAT_ENTRY_LEN: usize = 12;

const XDAT_TAG_FSSM: u32 = 0x0C;
const XDAT_TAG_XBCH: u32 = 0x0D;

const XBCH_HEADER_LEN: usize = 24;
const XBCH_SUPPORTED_VERSION: u32 = 3;

pub(crate) const FSSM_PREFIX_LEN: usize = 0x10;
const FSSM_HEADER_LEN: usize = 0xF0;
const FSSM_SUPPORTED_VERSION: u32 = 0x0101;
pub(crate) const FSSM_CODE_END_SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;
pub(crate) const FSSM_DEFAULT_RECORD_OFFSET: usize = 0xC0;
pub(crate) const MESH_USER_SGPR_BASE: u8 = 8;
pub(crate) const MAX_SGPR_COUNT: u8 = 106;
const FSSM_PROLOGUE_LEN: usize = 0x28;
const FSSM_GFX_USER_SGPR_OFFSET: usize = 0xD4;
const FSSM_COMPUTE_RSRC2_OFFSET: usize = 0x138;
const FSSM_COMPUTE_RSRC2_END: usize = 0x140;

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
}

enum InnerBinary<'a> {
    CompressedXbch(&'a [u8], usize),
    UncompressedFssm(&'a [u8], usize),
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

fn locate_inner_binary(data: &[u8], base_offset: usize) -> Result<InnerBinary<'_>, ShaderError> {
    if data.len() < INNER_XDAT_ENTRIES_OFFSET {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    let entry_count = read_usize_u32(data, INNER_XDAT_OFFSET + 4, base_offset)?;
    let table_offset = read_usize_u32(data, INNER_XDAT_OFFSET + 8, base_offset)?;
    let table_bytes = entry_count
        .checked_mul(INNER_XDAT_ENTRY_LEN)
        .ok_or_else(|| {
            invalid(
                base_offset.saturating_add(INNER_XDAT_OFFSET + 4),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
    if table_offset < INNER_XDAT_ENTRIES_OFFSET {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let table_end = table_offset.checked_add(table_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if table_end > data.len() {
        return Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET + 8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }

    let mut xbch: Option<(&[u8], usize)> = None;
    let mut fssm: Option<(&[u8], usize)> = None;
    for idx in 0..entry_count {
        let entry_pos = table_offset + idx * INNER_XDAT_ENTRY_LEN;
        let tag = read_u32(data, entry_pos, base_offset)?;
        let entry_offset = read_usize_u32(data, entry_pos + 4, base_offset)?;
        let entry_size = read_usize_u32(data, entry_pos + 8, base_offset)?;
        let entry_end = entry_offset.checked_add(entry_size).ok_or_else(|| {
            invalid(
                base_offset.saturating_add(entry_pos + 4),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        if entry_end > data.len() {
            return Err(invalid(
                base_offset.saturating_add(entry_pos + 4),
                ContainerErrorKind::TruncatedHeader,
            ));
        }
        let slice = &data[entry_offset..entry_end];
        let abs_offset = base_offset.saturating_add(entry_offset);
        match tag {
            XDAT_TAG_XBCH => {
                if xbch.is_some() {
                    return Err(invalid(
                        base_offset.saturating_add(entry_pos),
                        ContainerErrorKind::MalformedHeader,
                    ));
                }
                xbch = Some((slice, abs_offset));
            }
            XDAT_TAG_FSSM => {
                if fssm.is_some() {
                    return Err(invalid(
                        base_offset.saturating_add(entry_pos),
                        ContainerErrorKind::MalformedHeader,
                    ));
                }
                fssm = Some((slice, abs_offset));
            }
            _ => {}
        }
    }

    if let Some((slice, off)) = xbch {
        Ok(InnerBinary::CompressedXbch(slice, off))
    } else if let Some((slice, off)) = fssm {
        Ok(InnerBinary::UncompressedFssm(slice, off))
    } else {
        Err(invalid(
            base_offset.saturating_add(INNER_XDAT_OFFSET),
            ContainerErrorKind::UnsupportedChunk,
        ))
    }
}

fn inflate_xbch(xbch: &[u8], base_offset: usize) -> Result<Vec<u8>, ShaderError> {
    if xbch.len() < XBCH_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    if &xbch[0..4] != XBCH_MAGIC {
        return Err(invalid(base_offset, ContainerErrorKind::InvalidMagic));
    }
    let version = read_u32(xbch, 4, base_offset)?;
    if version != XBCH_SUPPORTED_VERSION {
        return Err(invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::UnsupportedVersion { version },
        ));
    }
    let compressed_size = usize::try_from(read_u64(xbch, 8, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if compressed_size != xbch.len() - XBCH_HEADER_LEN {
        return Err(invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let uncompressed_u64 = read_u64(xbch, 16, base_offset)?;
    let expected_len = usize::try_from(uncompressed_u64).map_err(|_| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let limit = uncompressed_u64.checked_add(1).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;

    let mut limited = ZlibDecoder::new(&xbch[XBCH_HEADER_LEN..]).take(limit);
    let mut inflated = Vec::new();
    let read_len = limited.read_to_end(&mut inflated).map_err(|_| {
        invalid(
            base_offset.saturating_add(XBCH_HEADER_LEN),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if read_len != expected_len {
        return Err(invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok(inflated)
}

fn parse_fssm_register_metadata(
    fssm: &[u8],
    stage: ShaderStage,
    code_off: usize,
    base_offset: usize,
) -> Result<FssmRegisterMetadata, ShaderError> {
    if stage == ShaderStage::Compute {
        if code_off < FSSM_COMPUTE_RSRC2_END || fssm.len() < FSSM_COMPUTE_RSRC2_END {
            let user_sgpr_layout = parse_fssm_user_data(
                fssm,
                stage,
                DEFAULT_USER_SGPR_COUNT,
                FSSM_DEFAULT_RECORD_OFFSET,
                code_off,
                base_offset,
            )?;
            return Ok(FssmRegisterMetadata {
                user_sgpr_count: DEFAULT_USER_SGPR_COUNT,
                input_vgpr_count: DEFAULT_COMPUTE_INPUT_VGPR_COUNT,
                wave_size: WaveSize::Wave32,
                workgroup_size: [1, 1, 1],
                workgroup_id_enables: [false; 3],
                user_sgpr_layout,
                mesh: None,
            });
        }
        let rsrc2 = read_u32(fssm, FSSM_COMPUTE_RSRC2_OFFSET, base_offset)?;
        let user_sgpr_count = ((rsrc2 >> 1) & 0x1F).to_le_bytes()[0];
        if user_sgpr_count > MAX_COMPUTE_USER_SGPR_COUNT {
            return Err(invalid(
                base_offset.saturating_add(FSSM_COMPUTE_RSRC2_OFFSET),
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
        let user_sgpr_layout = parse_fssm_user_data(
            fssm,
            stage,
            user_sgpr_count,
            FSSM_DEFAULT_RECORD_OFFSET,
            code_off,
            base_offset,
        )?;
        return Ok(FssmRegisterMetadata {
            user_sgpr_count,
            input_vgpr_count,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables,
            user_sgpr_layout,
            mesh: None,
        });
    }

    let word = read_u32(fssm, FSSM_GFX_USER_SGPR_OFFSET, base_offset)?;
    let user_sgpr_count = ((word >> 16) & 0xFF).to_le_bytes()[0];
    if user_sgpr_count > MAX_GFX_USER_SGPR_COUNT {
        return Err(invalid(
            base_offset.saturating_add(FSSM_GFX_USER_SGPR_OFFSET),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let user_sgpr_layout = parse_fssm_user_data(
        fssm,
        stage,
        user_sgpr_count,
        FSSM_DEFAULT_RECORD_OFFSET,
        code_off,
        base_offset,
    )?;
    Ok(FssmRegisterMetadata {
        user_sgpr_count,
        input_vgpr_count: DEFAULT_INPUT_VGPR_COUNT,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        workgroup_id_enables: [false; 3],
        user_sgpr_layout,
        mesh: None,
    })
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

    let code_off = usize::try_from(read_u64(fssm, 0xC0, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(0xC0),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let code_size = usize::try_from(read_u64(fssm, 0xC8, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(0xC8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let code_end_raw = read_u64(fssm, 0xE8, base_offset)?;
    let code_end = if code_end_raw == FSSM_CODE_END_SENTINEL {
        code_off.checked_add(code_size).ok_or_else(|| {
            invalid(
                base_offset.saturating_add(0xC8),
                ContainerErrorKind::MalformedHeader,
            )
        })?
    } else {
        usize::try_from(code_end_raw).map_err(|_| {
            invalid(
                base_offset.saturating_add(0xE8),
                ContainerErrorKind::MalformedHeader,
            )
        })?
    };

    if code_end < code_off {
        return Err(invalid(
            base_offset.saturating_add(0xE8),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    if code_end > fssm.len() {
        return Err(invalid(
            base_offset.saturating_add(0xE8),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    let isa_start = code_off.checked_add(FSSM_PROLOGUE_LEN).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(0xC0),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if isa_start >= code_end || !(code_end - isa_start).is_multiple_of(4) {
        return Err(invalid(
            base_offset.saturating_add(0xC0),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    let metadata = parse_fssm_register_metadata(fssm, stage, code_off, base_offset)?;
    Ok((fssm[isa_start..code_end].to_vec(), metadata))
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
        },
        user_sgpr_layout: metadata.user_sgpr_layout,
        content_digest,
    })
}
