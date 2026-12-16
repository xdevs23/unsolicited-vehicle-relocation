// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, ContainerErrorKind, ResourceBinding, ResourceKind, ShaderError, ShaderStage,
};

use crate::io::{invalid, parse_binding_count, read_u32};

const RTS0_VERSION_1_0: u32 = 1;
const RTS0_VERSION_1_1: u32 = 2;

fn visibility_matches_stage(
    visibility: u32,
    stage: ShaderStage,
    offset: usize,
) -> Result<bool, ShaderError> {
    match visibility {
        0 => Ok(true),
        1 => Ok(stage == ShaderStage::Vertex),
        2 => Ok(stage == ShaderStage::TessellationControl),
        3 => Ok(stage == ShaderStage::TessellationEvaluation),
        4 => Ok(stage == ShaderStage::Geometry),
        5 => Ok(stage == ShaderStage::Fragment),
        6 => Ok(stage == ShaderStage::Task),
        7 => Ok(stage == ShaderStage::Mesh),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn range_type_to_kind(range_type: u32, offset: usize) -> Result<ResourceKind, ShaderError> {
    match range_type {
        0 => Ok(ResourceKind::SampledTexture),
        1 => Ok(ResourceKind::StorageBuffer),
        2 => Ok(ResourceKind::UniformBuffer),
        3 => Ok(ResourceKind::Sampler),
        _ => Err(invalid(offset, ContainerErrorKind::InvalidMetadata)),
    }
}

fn decode_descriptor_table(
    data: &[u8],
    base_offset: usize,
    is_v11: bool,
    payload_off: usize,
    include: bool,
    bindings: &mut Vec<ResourceBinding>,
) -> Result<(), ShaderError> {
    let num_ranges = usize::try_from(read_u32(data, payload_off, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(payload_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let ranges_off = usize::try_from(read_u32(data, payload_off.saturating_add(4), base_offset)?)
        .map_err(|_| {
        invalid(
            base_offset.saturating_add(payload_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let range_stride = if is_v11 { 24usize } else { 20usize };
    let total_bytes = num_ranges.checked_mul(range_stride).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(payload_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let end = ranges_off.checked_add(total_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(payload_off),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if end > data.len() {
        return Err(invalid(
            base_offset.saturating_add(ranges_off),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    for idx in 0..num_ranges {
        let entry = ranges_off + idx * range_stride;
        let range_type = read_u32(data, entry, base_offset)?;
        let kind = range_type_to_kind(range_type, base_offset.saturating_add(entry))?;
        let raw_count = read_u32(data, entry + 4, base_offset)?;
        let count = parse_binding_count(raw_count, base_offset.saturating_add(entry + 4))?;
        let base_register = read_u32(data, entry + 8, base_offset)?;
        let register_space = read_u32(data, entry + 12, base_offset)?;
        if include {
            bindings.push(ResourceBinding {
                set: register_space,
                binding: base_register,
                kind,
                count,
            });
        }
    }
    Ok(())
}

fn decode_parameter(
    data: &[u8],
    base_offset: usize,
    is_v11: bool,
    param_type: u32,
    payload_off: usize,
    include: bool,
    bindings: &mut Vec<ResourceBinding>,
) -> Result<(), ShaderError> {
    match param_type {
        0 => decode_descriptor_table(data, base_offset, is_v11, payload_off, include, bindings),
        1 => {
            let shader_register = read_u32(data, payload_off, base_offset)?;
            let register_space = read_u32(data, payload_off.saturating_add(4), base_offset)?;
            let num_32bit_values = read_u32(data, payload_off.saturating_add(8), base_offset)?;
            if num_32bit_values == 0 || num_32bit_values == u32::MAX {
                return Err(invalid(
                    base_offset.saturating_add(payload_off + 8),
                    ContainerErrorKind::InvalidMetadata,
                ));
            }
            if include {
                bindings.push(ResourceBinding {
                    set: register_space,
                    binding: shader_register,
                    kind: ResourceKind::RootConstants { num_32bit_values },
                    count: BindingCount::Fixed(1),
                });
            }
            Ok(())
        }
        2..=4 => {
            let shader_register = read_u32(data, payload_off, base_offset)?;
            let register_space = read_u32(data, payload_off.saturating_add(4), base_offset)?;
            if is_v11 {
                let flags = read_u32(data, payload_off.saturating_add(8), base_offset)?;
                if (flags & !0x0000_000E) != 0 {
                    return Err(invalid(
                        base_offset.saturating_add(payload_off + 8),
                        ContainerErrorKind::InvalidMetadata,
                    ));
                }
            }
            let kind = match param_type {
                2 => ResourceKind::UniformBuffer,
                _ => ResourceKind::StorageBuffer,
            };
            if include {
                bindings.push(ResourceBinding {
                    set: register_space,
                    binding: shader_register,
                    kind,
                    count: BindingCount::Fixed(1),
                });
            }
            Ok(())
        }
        _ => Err(invalid(
            base_offset.saturating_add(payload_off),
            ContainerErrorKind::InvalidMetadata,
        )),
    }
}

fn decode_static_samplers(
    data: &[u8],
    base_offset: usize,
    num_samplers: usize,
    samplers_offset: usize,
    stage: ShaderStage,
    bindings: &mut Vec<ResourceBinding>,
) -> Result<(), ShaderError> {
    if num_samplers == 0 {
        return Ok(());
    }
    let samp_bytes = num_samplers.checked_mul(52).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(12),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let samp_end = samplers_offset.checked_add(samp_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if samp_end > data.len() {
        return Err(invalid(
            base_offset.saturating_add(samplers_offset),
            ContainerErrorKind::TruncatedHeader,
        ));
    }
    for idx in 0..num_samplers {
        let entry = samplers_offset + idx * 52;
        let shader_register = read_u32(data, entry + 40, base_offset)?;
        let register_space = read_u32(data, entry + 44, base_offset)?;
        let visibility = read_u32(data, entry + 48, base_offset)?;
        let include =
            visibility_matches_stage(visibility, stage, base_offset.saturating_add(entry + 48))?;
        if include {
            bindings.push(ResourceBinding {
                set: register_space,
                binding: shader_register,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            });
        }
    }
    Ok(())
}

pub fn decode_rts0_bindings(
    data: &[u8],
    base_offset: usize,
    stage: ShaderStage,
) -> Result<Vec<ResourceBinding>, ShaderError> {
    if data.len() < 24 {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    let version = read_u32(data, 0, base_offset)?;
    let is_v11 = match version {
        RTS0_VERSION_1_0 => false,
        RTS0_VERSION_1_1 => true,
        other => {
            return Err(invalid(
                base_offset,
                ContainerErrorKind::UnsupportedVersion { version: other },
            ));
        }
    };

    let num_params = usize::try_from(read_u32(data, 4, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let params_offset = usize::try_from(read_u32(data, 8, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(8),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let num_samplers = usize::try_from(read_u32(data, 12, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(12),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let samplers_offset = usize::try_from(read_u32(data, 16, base_offset)?).map_err(|_| {
        invalid(
            base_offset.saturating_add(16),
            ContainerErrorKind::MalformedHeader,
        )
    })?;

    let mut bindings = Vec::new();
    if num_params > 0 {
        let param_bytes = num_params.checked_mul(12).ok_or_else(|| {
            invalid(
                base_offset.saturating_add(4),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        let param_end = params_offset.checked_add(param_bytes).ok_or_else(|| {
            invalid(
                base_offset.saturating_add(8),
                ContainerErrorKind::MalformedHeader,
            )
        })?;
        if param_end > data.len() {
            return Err(invalid(
                base_offset.saturating_add(params_offset),
                ContainerErrorKind::TruncatedHeader,
            ));
        }
        for idx in 0..num_params {
            let hdr = params_offset + idx * 12;
            let param_type = read_u32(data, hdr, base_offset)?;
            let visibility = read_u32(data, hdr + 4, base_offset)?;
            let include =
                visibility_matches_stage(visibility, stage, base_offset.saturating_add(hdr + 4))?;
            let payload_off =
                usize::try_from(read_u32(data, hdr + 8, base_offset)?).map_err(|_| {
                    invalid(
                        base_offset.saturating_add(hdr + 8),
                        ContainerErrorKind::MalformedHeader,
                    )
                })?;
            decode_parameter(
                data,
                base_offset,
                is_v11,
                param_type,
                payload_off,
                include,
                &mut bindings,
            )?;
        }
    }

    decode_static_samplers(
        data,
        base_offset,
        num_samplers,
        samplers_offset,
        stage,
        &mut bindings,
    )?;
    Ok(bindings)
}
