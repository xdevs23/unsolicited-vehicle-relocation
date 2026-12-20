// SPDX-License-Identifier: MIT

use crate::abi::D3D12StaticSamplerDescRaw;
use crate::error::RootSigErrorKind;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn patch_u32(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32, RootSigErrorKind> {
    let end = offset
        .checked_add(4)
        .ok_or(RootSigErrorKind::SizeOverflow)?;
    let slice = data
        .get(offset..end)
        .ok_or(RootSigErrorKind::OutOfBoundsOffset {
            offset: end,
            size: data.len(),
        })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_usize_u32(data: &[u8], offset: usize) -> Result<usize, RootSigErrorKind> {
    usize::try_from(read_u32(data, offset)?).map_err(|_| RootSigErrorKind::SizeOverflow)
}

fn usize_to_u32(value: usize) -> Result<u32, RootSigErrorKind> {
    u32::try_from(value).map_err(|_| RootSigErrorKind::SizeOverflow)
}

pub(crate) fn encode_rts0_payload(model: &RootSignatureModel) -> Result<Vec<u8>, RootSigErrorKind> {
    let mut out = Vec::new();
    let num_params = usize_to_u32(model.parameters.len())?;
    let num_samplers = usize_to_u32(model.static_samplers.len())?;

    push_u32(&mut out, model.version.as_raw());
    push_u32(&mut out, num_params);
    push_u32(&mut out, 24);
    push_u32(&mut out, num_samplers);
    let samplers_off_pos = out.len();
    push_u32(&mut out, 0);
    push_u32(&mut out, model.flags);

    let param_headers_start = out.len();
    for param in &model.parameters {
        let param_type = match &param.kind {
            RootParameterKind::DescriptorTable(_) => 0u32,
            RootParameterKind::Constants { .. } => 1u32,
            RootParameterKind::Cbv { .. } => 2u32,
            RootParameterKind::Srv { .. } => 3u32,
            RootParameterKind::Uav { .. } => 4u32,
        };
        push_u32(&mut out, param_type);
        push_u32(&mut out, param.shader_visibility);
        push_u32(&mut out, 0);
    }

    for (idx, param) in model.parameters.iter().enumerate() {
        let payload_offset = usize_to_u32(out.len())?;
        patch_u32(&mut out, param_headers_start + idx * 12 + 8, payload_offset);
        match &param.kind {
            RootParameterKind::DescriptorTable(ranges) => {
                let count = usize_to_u32(ranges.len())?;
                push_u32(&mut out, count);
                let ranges_offset = usize_to_u32(out.len() + 4)?;
                push_u32(&mut out, ranges_offset);
                for range in ranges {
                    push_u32(&mut out, range.range_type);
                    push_u32(&mut out, range.num_descriptors);
                    push_u32(&mut out, range.base_shader_register);
                    push_u32(&mut out, range.register_space);
                    if model.version == RootSignatureVersion::V1_1 {
                        push_u32(&mut out, range.flags);
                    }
                    push_u32(&mut out, range.offset_in_descriptors_from_table_start);
                }
            }
            RootParameterKind::Constants {
                shader_register,
                register_space,
                num_32bit_values,
            } => {
                push_u32(&mut out, *shader_register);
                push_u32(&mut out, *register_space);
                push_u32(&mut out, *num_32bit_values);
            }
            RootParameterKind::Cbv {
                shader_register,
                register_space,
                flags,
            }
            | RootParameterKind::Srv {
                shader_register,
                register_space,
                flags,
            }
            | RootParameterKind::Uav {
                shader_register,
                register_space,
                flags,
            } => {
                push_u32(&mut out, *shader_register);
                push_u32(&mut out, *register_space);
                if model.version == RootSignatureVersion::V1_1 {
                    push_u32(&mut out, *flags);
                }
            }
        }
    }

    let samplers_offset = usize_to_u32(out.len())?;
    patch_u32(&mut out, samplers_off_pos, samplers_offset);
    for s in &model.static_samplers {
        for word in [
            s.filter,
            s.address_u,
            s.address_v,
            s.address_w,
            s.mip_lod_bias_bits,
            s.max_anisotropy,
            s.comparison_func,
            s.border_color,
            s.min_lod_bits,
            s.max_lod_bits,
            s.shader_register,
            s.register_space,
            s.shader_visibility,
        ] {
            push_u32(&mut out, word);
        }
    }

    Ok(out)
}

pub(crate) fn decode_rts0_payload(data: &[u8]) -> Result<RootSignatureModel, RootSigErrorKind> {
    if data.len() < 24 {
        return Err(RootSigErrorKind::TruncatedPayload);
    }
    let version = RootSignatureVersion::from_raw(read_u32(data, 0)?)?;
    let num_params = read_usize_u32(data, 4)?;
    let params_offset = read_usize_u32(data, 8)?;
    let num_samplers = read_usize_u32(data, 12)?;
    let samplers_offset = read_usize_u32(data, 16)?;
    let flags = read_u32(data, 20)?;

    let mut parameters = Vec::new();
    if num_params > 0 {
        let param_bytes = num_params
            .checked_mul(12)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        let param_end = params_offset
            .checked_add(param_bytes)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        if param_end > data.len() {
            return Err(RootSigErrorKind::OutOfBoundsOffset {
                offset: param_end,
                size: data.len(),
            });
        }
        for idx in 0..num_params {
            let hdr = params_offset + idx * 12;
            let param_type = read_u32(data, hdr)?;
            let shader_visibility = read_u32(data, hdr + 4)?;
            let payload_off = read_usize_u32(data, hdr + 8)?;
            let kind = decode_parameter(data, version, param_type, payload_off)?;
            parameters
                .try_reserve(1)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?;
            parameters.push(RootParameterModel {
                shader_visibility,
                kind,
            });
        }
    }

    let mut static_samplers = Vec::new();
    if num_samplers > 0 {
        let samp_bytes = num_samplers
            .checked_mul(52)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        let samp_end = samplers_offset
            .checked_add(samp_bytes)
            .ok_or(RootSigErrorKind::SizeOverflow)?;
        if samp_end > data.len() {
            return Err(RootSigErrorKind::OutOfBoundsOffset {
                offset: samp_end,
                size: data.len(),
            });
        }
        for idx in 0..num_samplers {
            let base = samplers_offset + idx * 52;
            static_samplers
                .try_reserve(1)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?;
            static_samplers.push(D3D12StaticSamplerDescRaw {
                filter: read_u32(data, base)?,
                address_u: read_u32(data, base + 4)?,
                address_v: read_u32(data, base + 8)?,
                address_w: read_u32(data, base + 12)?,
                mip_lod_bias_bits: read_u32(data, base + 16)?,
                max_anisotropy: read_u32(data, base + 20)?,
                comparison_func: read_u32(data, base + 24)?,
                border_color: read_u32(data, base + 28)?,
                min_lod_bits: read_u32(data, base + 32)?,
                max_lod_bits: read_u32(data, base + 36)?,
                shader_register: read_u32(data, base + 40)?,
                register_space: read_u32(data, base + 44)?,
                shader_visibility: read_u32(data, base + 48)?,
            });
        }
    }

    Ok(RootSignatureModel {
        version,
        parameters,
        static_samplers,
        flags,
    })
}

fn decode_parameter(
    data: &[u8],
    version: RootSignatureVersion,
    param_type: u32,
    payload_off: usize,
) -> Result<RootParameterKind, RootSigErrorKind> {
    match param_type {
        0 => {
            let num_ranges = read_usize_u32(data, payload_off)?;
            let ranges_off = read_usize_u32(data, payload_off + 4)?;
            let range_stride = if version == RootSignatureVersion::V1_1 {
                24usize
            } else {
                20usize
            };
            let total_bytes = num_ranges
                .checked_mul(range_stride)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            let end = ranges_off
                .checked_add(total_bytes)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            if end > data.len() {
                return Err(RootSigErrorKind::OutOfBoundsOffset {
                    offset: end,
                    size: data.len(),
                });
            }
            let mut ranges = Vec::new();
            for idx in 0..num_ranges {
                let base = ranges_off + idx * range_stride;
                let range_type = read_u32(data, base)?;
                if range_type > 3 {
                    return Err(RootSigErrorKind::InvalidRangeType { range_type });
                }
                let num_descriptors = read_u32(data, base + 4)?;
                let base_shader_register = read_u32(data, base + 8)?;
                let register_space = read_u32(data, base + 12)?;
                let (flags, offset_in_descriptors_from_table_start) =
                    if version == RootSignatureVersion::V1_1 {
                        (read_u32(data, base + 16)?, read_u32(data, base + 20)?)
                    } else {
                        (0, read_u32(data, base + 16)?)
                    };
                ranges
                    .try_reserve(1)
                    .map_err(|_| RootSigErrorKind::SizeOverflow)?;
                ranges.push(DescriptorRangeModel {
                    range_type,
                    num_descriptors,
                    base_shader_register,
                    register_space,
                    flags,
                    offset_in_descriptors_from_table_start,
                });
            }
            Ok(RootParameterKind::DescriptorTable(ranges))
        }
        1 => Ok(RootParameterKind::Constants {
            shader_register: read_u32(data, payload_off)?,
            register_space: read_u32(data, payload_off + 4)?,
            num_32bit_values: read_u32(data, payload_off + 8)?,
        }),
        2..=4 => {
            let shader_register = read_u32(data, payload_off)?;
            let register_space = read_u32(data, payload_off + 4)?;
            let flags = if version == RootSignatureVersion::V1_1 {
                read_u32(data, payload_off + 8)?
            } else {
                0
            };
            match param_type {
                2 => Ok(RootParameterKind::Cbv {
                    shader_register,
                    register_space,
                    flags,
                }),
                3 => Ok(RootParameterKind::Srv {
                    shader_register,
                    register_space,
                    flags,
                }),
                _ => Ok(RootParameterKind::Uav {
                    shader_register,
                    register_space,
                    flags,
                }),
            }
        }
        _ => Err(RootSigErrorKind::InvalidParameterType { param_type }),
    }
}
