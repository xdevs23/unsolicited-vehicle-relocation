// SPDX-License-Identifier: MIT

use crate::error::RootSigErrorKind;
use crate::rootsig::{RootParameterKind, RootSignatureModel, RootSignatureVersion};

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn usize_to_u32(value: usize) -> Result<u32, RootSigErrorKind> {
    u32::try_from(value).map_err(|_| RootSigErrorKind::SizeOverflow)
}

fn align_vec(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn append_arena_samplers(out: &mut Vec<u8>, model: &RootSignatureModel) -> usize {
    if model.static_samplers.is_empty() {
        return 0;
    }
    align_vec(out, 4);
    let start = out.len();
    for sampler in &model.static_samplers {
        push_u32(out, sampler.filter);
        push_u32(out, sampler.address_u);
        push_u32(out, sampler.address_v);
        push_u32(out, sampler.address_w);
        push_u32(out, sampler.mip_lod_bias_bits);
        push_u32(out, sampler.max_anisotropy);
        push_u32(out, sampler.comparison_func);
        push_u32(out, sampler.border_color);
        push_u32(out, sampler.min_lod_bits);
        push_u32(out, sampler.max_lod_bits);
        push_u32(out, sampler.shader_register);
        push_u32(out, sampler.register_space);
        push_u32(out, sampler.shader_visibility);
    }
    start
}

fn write_arena_parameters(
    out: &mut [u8],
    model: &RootSignatureModel,
    params_offset: usize,
    range_offsets: &[Option<usize>],
    base_va: u64,
) -> Result<(), RootSigErrorKind> {
    for (idx, param) in model.parameters.iter().enumerate() {
        let base = params_offset + idx * 32;
        let (param_type, data0, data1) = match &param.kind {
            RootParameterKind::DescriptorTable(ranges) => {
                let count = usize_to_u32(ranges.len())?;
                let ptr = match range_offsets[idx] {
                    Some(off) => base_va
                        .checked_add(
                            u64::try_from(off).map_err(|_| RootSigErrorKind::SizeOverflow)?,
                        )
                        .ok_or(RootSigErrorKind::SizeOverflow)?,
                    None => 0,
                };
                (0u32, u64::from(count), ptr)
            }
            RootParameterKind::Constants {
                shader_register,
                register_space,
                num_32bit_values,
            } => (
                1u32,
                u64::from(*shader_register) | (u64::from(*register_space) << 32),
                u64::from(*num_32bit_values),
            ),
            RootParameterKind::Cbv {
                shader_register,
                register_space,
                flags,
            } => (
                2u32,
                u64::from(*shader_register) | (u64::from(*register_space) << 32),
                if model.version == RootSignatureVersion::V1_1 {
                    u64::from(*flags)
                } else {
                    0
                },
            ),
            RootParameterKind::Srv {
                shader_register,
                register_space,
                flags,
            } => (
                3u32,
                u64::from(*shader_register) | (u64::from(*register_space) << 32),
                if model.version == RootSignatureVersion::V1_1 {
                    u64::from(*flags)
                } else {
                    0
                },
            ),
            RootParameterKind::Uav {
                shader_register,
                register_space,
                flags,
            } => (
                4u32,
                u64::from(*shader_register) | (u64::from(*register_space) << 32),
                if model.version == RootSignatureVersion::V1_1 {
                    u64::from(*flags)
                } else {
                    0
                },
            ),
        };
        let mut param_buf = Vec::with_capacity(32);
        push_u32(&mut param_buf, param_type);
        push_u32(&mut param_buf, 0);
        push_u64(&mut param_buf, data0);
        push_u64(&mut param_buf, data1);
        push_u32(&mut param_buf, param.shader_visibility);
        push_u32(&mut param_buf, 0);
        out[base..base + 32].copy_from_slice(&param_buf);
    }
    Ok(())
}

pub fn build_guest_desc_arena(
    model: &RootSignatureModel,
    versioned: bool,
    base_va: u64,
) -> Result<Vec<u8>, RootSigErrorKind> {
    let mut out = Vec::new();
    let header_size = if versioned { 48usize } else { 40usize };
    out.resize(header_size, 0);

    let params_offset = if model.parameters.is_empty() {
        0usize
    } else {
        align_vec(&mut out, 8);
        let start = out.len();
        out.resize(start + model.parameters.len() * 32, 0);
        start
    };

    let mut range_offsets: Vec<Option<usize>> = Vec::with_capacity(model.parameters.len());
    for param in &model.parameters {
        if let RootParameterKind::DescriptorTable(ranges) = &param.kind
            && !ranges.is_empty()
        {
            align_vec(&mut out, 4);
            let start = out.len();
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
            range_offsets.push(Some(start));
        } else {
            range_offsets.push(None);
        }
    }

    let samplers_offset = append_arena_samplers(&mut out, model);
    write_arena_parameters(&mut out, model, params_offset, &range_offsets, base_va)?;

    let params_ptr = if params_offset == 0 {
        0
    } else {
        base_va
            .checked_add(u64::try_from(params_offset).map_err(|_| RootSigErrorKind::SizeOverflow)?)
            .ok_or(RootSigErrorKind::SizeOverflow)?
    };
    let samplers_ptr = if samplers_offset == 0 {
        0
    } else {
        base_va
            .checked_add(
                u64::try_from(samplers_offset).map_err(|_| RootSigErrorKind::SizeOverflow)?,
            )
            .ok_or(RootSigErrorKind::SizeOverflow)?
    };

    let mut hdr = Vec::with_capacity(header_size);
    if versioned {
        push_u32(&mut hdr, model.version.as_raw());
        push_u32(&mut hdr, 0);
    }
    push_u32(&mut hdr, usize_to_u32(model.parameters.len())?);
    push_u32(&mut hdr, 0);
    push_u64(&mut hdr, params_ptr);
    push_u32(&mut hdr, usize_to_u32(model.static_samplers.len())?);
    push_u32(&mut hdr, 0);
    push_u64(&mut hdr, samplers_ptr);
    push_u32(&mut hdr, model.flags);
    push_u32(&mut hdr, 0);
    out[..header_size].copy_from_slice(&hdr);

    Ok(out)
}
