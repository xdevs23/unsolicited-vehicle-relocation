// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, DecodedContainer, InterpolationMode, RegisterContract, ResourceBinding,
    ResourceKind, ShaderError, ShaderStage, UserSgprLayout, WaveSize,
};

use crate::io::{XDAT_MAGIC, invalid, parse_binding_count, read_u16, read_u32};

const XDAT_HEADER_LEN: usize = 32;
const XDAT_SUPPORTED_VERSION: u16 = 1;

fn parse_stage(raw: u8, offset: usize) -> Result<ShaderStage, ShaderError> {
    match raw {
        0 => Ok(ShaderStage::Vertex),
        1 => Ok(ShaderStage::TessellationControl),
        2 => Ok(ShaderStage::TessellationEvaluation),
        3 => Ok(ShaderStage::Geometry),
        4 => Ok(ShaderStage::Task),
        5 => Ok(ShaderStage::Mesh),
        6 => Ok(ShaderStage::Fragment),
        7 => Ok(ShaderStage::Compute),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn parse_hw_stage(raw: u8, offset: usize) -> Result<ShaderStage, ShaderError> {
    match raw {
        0 => Ok(ShaderStage::Vertex),
        1 => Ok(ShaderStage::TessellationControl),
        2 => Ok(ShaderStage::TessellationEvaluation),
        3 => Ok(ShaderStage::Geometry),
        4 => Ok(ShaderStage::Fragment),
        5 => Ok(ShaderStage::Compute),
        6 => Ok(ShaderStage::Task),
        7 => Ok(ShaderStage::Mesh),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

const fn is_valid_stage_hw_pair(stage: ShaderStage, hw_stage: ShaderStage) -> bool {
    matches!(
        (stage, hw_stage),
        (
            ShaderStage::Vertex,
            ShaderStage::Vertex | ShaderStage::TessellationControl | ShaderStage::Geometry
        ) | (
            ShaderStage::TessellationControl,
            ShaderStage::TessellationControl
        ) | (
            ShaderStage::TessellationEvaluation,
            ShaderStage::TessellationEvaluation | ShaderStage::Vertex | ShaderStage::Geometry
        ) | (ShaderStage::Geometry, ShaderStage::Geometry)
            | (ShaderStage::Task, ShaderStage::Task | ShaderStage::Compute)
            | (ShaderStage::Mesh, ShaderStage::Mesh | ShaderStage::Geometry)
            | (ShaderStage::Fragment, ShaderStage::Fragment)
            | (ShaderStage::Compute, ShaderStage::Compute)
    )
}

fn parse_wave_size(raw: u8, offset: usize) -> Result<WaveSize, ShaderError> {
    match raw {
        32 => Ok(WaveSize::Wave32),
        64 => Ok(WaveSize::Wave64),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn parse_interp_mode(raw: u8, offset: usize) -> Result<InterpolationMode, ShaderError> {
    match raw {
        0 => Ok(InterpolationMode::Smooth),
        1 => Ok(InterpolationMode::Flat),
        2 => Ok(InterpolationMode::NoPerspective),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn parse_resource_kind(raw: u8, offset: usize) -> Result<ResourceKind, ShaderError> {
    match raw {
        0 => Ok(ResourceKind::UniformBuffer),
        1 => Ok(ResourceKind::SampledTexture),
        2 => Ok(ResourceKind::StorageTexture),
        3 => Ok(ResourceKind::StorageBuffer),
        4 => Ok(ResourceKind::Sampler),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn read_interpolants(
    data: &[u8],
    base_offset: usize,
    count: usize,
) -> Result<Vec<(u32, InterpolationMode)>, ShaderError> {
    let mut interpolants = Vec::with_capacity(count);
    for idx in 0..count {
        let entry_off = XDAT_HEADER_LEN + idx * 8;
        let location = read_u32(data, entry_off, base_offset)?;
        let mode = parse_interp_mode(
            data[entry_off + 4],
            base_offset.saturating_add(entry_off + 4),
        )?;
        if data[entry_off + 5..entry_off + 8] != [0, 0, 0] {
            return Err(invalid(
                base_offset.saturating_add(entry_off + 5),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        interpolants.push((location, mode));
    }
    Ok(interpolants)
}

fn read_bindings(
    data: &[u8],
    base_offset: usize,
    start: usize,
    count: usize,
) -> Result<Vec<ResourceBinding>, ShaderError> {
    let mut bindings = Vec::with_capacity(count);
    for idx in 0..count {
        let entry_off = start + idx * 16;
        let set = read_u32(data, entry_off, base_offset)?;
        let binding = read_u32(data, entry_off + 4, base_offset)?;
        let kind = parse_resource_kind(
            data[entry_off + 8],
            base_offset.saturating_add(entry_off + 8),
        )?;
        if data[entry_off + 9..entry_off + 12] != [0, 0, 0] {
            return Err(invalid(
                base_offset.saturating_add(entry_off + 9),
                ContainerErrorKind::MalformedHeader,
            ));
        }
        let raw_count = read_u32(data, entry_off + 12, base_offset)?;
        let binding_count =
            parse_binding_count(raw_count, base_offset.saturating_add(entry_off + 12))?;
        bindings.push(ResourceBinding::new(set, binding, kind, binding_count));
    }
    Ok(bindings)
}

fn compute_xdat_sections(
    data: &[u8],
    base_offset: usize,
) -> Result<(usize, usize, usize, usize, usize), ShaderError> {
    let interpolant_count = usize::from(read_u16(data, 24, base_offset)?);
    let binding_count = usize::from(read_u16(data, 26, base_offset)?);
    let bytecode_len = usize::try_from(read_u32(data, 28, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(28),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if !bytecode_len.is_multiple_of(4) {
        return Err(invalid(
            base_offset.saturating_add(28),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let interp_bytes = interpolant_count.checked_mul(8).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(24),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let binding_bytes = binding_count.checked_mul(16).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(26),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let interp_end = XDAT_HEADER_LEN
        .checked_add(interp_bytes)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    let binding_end = interp_end
        .checked_add(binding_bytes)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    let total_end = binding_end
        .checked_add(bytecode_len)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    if total_end > data.len() {
        return Err(invalid(
            base_offset.saturating_add(data.len()),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    if total_end != data.len() {
        return Err(invalid(
            base_offset.saturating_add(total_end),
            ContainerErrorKind::MalformedHeader,
        ));
    }
    Ok((
        interpolant_count,
        binding_count,
        interp_end,
        binding_end,
        total_end,
    ))
}

pub fn estimate_xdat_bytecode_bytes(data: &[u8]) -> Option<u64> {
    if data.len() < XDAT_HEADER_LEN || &data[0..4] != XDAT_MAGIC {
        return None;
    }
    read_u32(data, 28, 0).ok().map(u64::from)
}

pub fn decode_xdat(
    data: &[u8],
    base_offset: usize,
    content_digest: [u8; 32],
) -> Result<DecodedContainer, ShaderError> {
    if data.len() < XDAT_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    if &data[0..4] != XDAT_MAGIC {
        return Err(invalid(base_offset, ContainerErrorKind::InvalidMagic));
    }

    let version = read_u16(data, 4, base_offset)?;
    if version != XDAT_SUPPORTED_VERSION {
        return Err(invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::UnsupportedVersion {
                version: u32::from(version),
            },
        ));
    }

    let stage = parse_stage(data[6], base_offset.saturating_add(6))?;
    let hw_stage = parse_hw_stage(data[7], base_offset.saturating_add(7))?;
    if !is_valid_stage_hw_pair(stage, hw_stage) {
        return Err(invalid(
            base_offset.saturating_add(7),
            ContainerErrorKind::InvalidMetadata,
        ));
    }
    let wave_size = parse_wave_size(data[8], base_offset.saturating_add(8))?;
    let user_sgpr_count = data[9];
    let input_vgpr_count = data[10];
    if data[11] != 0 {
        return Err(invalid(
            base_offset.saturating_add(11),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let workgroup_size = [
        read_u32(data, 12, base_offset)?,
        read_u32(data, 16, base_offset)?,
        read_u32(data, 20, base_offset)?,
    ];
    if workgroup_size.contains(&0) {
        return Err(invalid(
            base_offset.saturating_add(12),
            ContainerErrorKind::InvalidMetadata,
        ));
    }

    let (interpolant_count, binding_count, interp_end, binding_end, total_end) =
        compute_xdat_sections(data, base_offset)?;
    let interpolants = read_interpolants(data, base_offset, interpolant_count)?;
    let bindings = read_bindings(data, base_offset, interp_end, binding_count)?;
    let bytecode = data[binding_end..total_end].to_vec();

    Ok(DecodedContainer {
        stage,
        hw_stage,
        bytecode,
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count,
            input_vgpr_count,
            wave_size,
            workgroup_size,
            workgroup_id_enables: [false; 3],
            interpolants,
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest,
    })
}
