// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_guest_mem::read_unaligned;

use crate::abi::{
    D3D12DescriptorRange1Raw, D3D12DescriptorRangeRaw, D3D12RootParameterRaw,
    D3D12StaticSamplerDescRaw, D3D12VersionedRootSignatureDescRaw,
};
use crate::error::{D3D12XError, RootSigErrorKind};
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};

fn read_descriptor_ranges(
    version: RootSignatureVersion,
    num_ranges: usize,
    ranges_ptr: u64,
) -> Result<Vec<DescriptorRangeModel>, D3D12XError> {
    if num_ranges > 0 && ranges_ptr == 0 {
        return Err(D3D12XError::NullPointer);
    }
    let mut ranges = Vec::new();
    for r_idx in 0..num_ranges {
        let range = if version == RootSignatureVersion::V1_1 {
            let stride = u64::try_from(size_of::<D3D12DescriptorRange1Raw>())
                .map_err(|_| RootSigErrorKind::SizeOverflow)?;
            let r_off = u64::try_from(r_idx)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?
                .checked_mul(stride)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            let r_addr = ranges_ptr
                .checked_add(r_off)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            // SAFETY: Caller guarantees `ranges_ptr` points to `num_ranges` readable v1.1 ranges.
            let raw_r = unsafe { read_unaligned::<D3D12DescriptorRange1Raw>(r_addr) }
                .map_err(|_| D3D12XError::InvalidArgument)?;
            DescriptorRangeModel {
                range_type: raw_r.range_type,
                num_descriptors: raw_r.num_descriptors,
                base_shader_register: raw_r.base_shader_register,
                register_space: raw_r.register_space,
                flags: raw_r.flags,
                offset_in_descriptors_from_table_start: raw_r
                    .offset_in_descriptors_from_table_start,
            }
        } else {
            let stride = u64::try_from(size_of::<D3D12DescriptorRangeRaw>())
                .map_err(|_| RootSigErrorKind::SizeOverflow)?;
            let r_off = u64::try_from(r_idx)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?
                .checked_mul(stride)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            let r_addr = ranges_ptr
                .checked_add(r_off)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            // SAFETY: Caller guarantees `ranges_ptr` points to `num_ranges` readable v1.0 ranges.
            let raw_r = unsafe { read_unaligned::<D3D12DescriptorRangeRaw>(r_addr) }
                .map_err(|_| D3D12XError::InvalidArgument)?;
            DescriptorRangeModel {
                range_type: raw_r.range_type,
                num_descriptors: raw_r.num_descriptors,
                base_shader_register: raw_r.base_shader_register,
                register_space: raw_r.register_space,
                flags: 0,
                offset_in_descriptors_from_table_start: raw_r
                    .offset_in_descriptors_from_table_start,
            }
        };
        if range.range_type > 3 {
            return Err(D3D12XError::RootSignature(
                RootSigErrorKind::InvalidRangeType {
                    range_type: range.range_type,
                },
            ));
        }
        ranges
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        ranges.push(range);
    }
    Ok(ranges)
}

fn decode_guest_param(
    version: RootSignatureVersion,
    rp: D3D12RootParameterRaw,
) -> Result<RootParameterModel, D3D12XError> {
    let kind = match rp.parameter_type {
        0 => {
            let num_ranges = usize::try_from(rp.data0 & u64::from(u32::MAX))
                .map_err(|_| RootSigErrorKind::SizeOverflow)?;
            RootParameterKind::DescriptorTable(read_descriptor_ranges(
                version, num_ranges, rp.data1,
            )?)
        }
        1 => RootParameterKind::Constants {
            shader_register: u32::try_from(rp.data0 & u64::from(u32::MAX))
                .map_err(|_| D3D12XError::InvalidArgument)?,
            register_space: u32::try_from(rp.data0 >> 32)
                .map_err(|_| D3D12XError::InvalidArgument)?,
            num_32bit_values: u32::try_from(rp.data1 & u64::from(u32::MAX))
                .map_err(|_| D3D12XError::InvalidArgument)?,
        },
        2..=4 => {
            let shader_register = u32::try_from(rp.data0 & u64::from(u32::MAX))
                .map_err(|_| D3D12XError::InvalidArgument)?;
            let register_space =
                u32::try_from(rp.data0 >> 32).map_err(|_| D3D12XError::InvalidArgument)?;
            let flags = if version == RootSignatureVersion::V1_1 {
                u32::try_from(rp.data1 & u64::from(u32::MAX))
                    .map_err(|_| D3D12XError::InvalidArgument)?
            } else {
                0
            };
            match rp.parameter_type {
                2 => RootParameterKind::Cbv {
                    shader_register,
                    register_space,
                    flags,
                },
                3 => RootParameterKind::Srv {
                    shader_register,
                    register_space,
                    flags,
                },
                _ => RootParameterKind::Uav {
                    shader_register,
                    register_space,
                    flags,
                },
            }
        }
        param_type => {
            return Err(D3D12XError::RootSignature(
                RootSigErrorKind::InvalidParameterType { param_type },
            ));
        }
    };
    Ok(RootParameterModel {
        shader_visibility: rp.shader_visibility,
        kind,
    })
}

/// # Safety
///
/// `desc_ptr` and any non-null child arrays referenced by `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` must be readable for this call.
pub unsafe fn read_versioned_root_sig_from_guest(
    desc_ptr: u64,
) -> Result<RootSignatureModel, D3D12XError> {
    // SAFETY: Caller guarantees `desc_ptr` points to a readable `D3D12VersionedRootSignatureDescRaw`.
    let raw = unsafe { read_unaligned::<D3D12VersionedRootSignatureDescRaw>(desc_ptr) }
        .map_err(|_| D3D12XError::NullPointer)?;
    let version = RootSignatureVersion::from_raw(raw.version)?;
    let num_params =
        usize::try_from(raw.desc.num_parameters).map_err(|_| RootSigErrorKind::SizeOverflow)?;
    let num_samplers = usize::try_from(raw.desc.num_static_samplers)
        .map_err(|_| RootSigErrorKind::SizeOverflow)?;

    let mut parameters = Vec::new();
    if num_params > 0 {
        if raw.desc.parameters_ptr == 0 {
            return Err(D3D12XError::NullPointer);
        }
        let param_stride = u64::try_from(size_of::<D3D12RootParameterRaw>())
            .map_err(|_| RootSigErrorKind::SizeOverflow)?;
        for idx in 0..num_params {
            let offset = u64::try_from(idx)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?
                .checked_mul(param_stride)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            let addr = raw
                .desc
                .parameters_ptr
                .checked_add(offset)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            // SAFETY: Caller guarantees `parameters_ptr` points to `num_params` readable `D3D12RootParameterRaw` elements.
            let rp = unsafe { read_unaligned::<D3D12RootParameterRaw>(addr) }
                .map_err(|_| D3D12XError::InvalidArgument)?;
            let decoded = decode_guest_param(version, rp)?;
            parameters
                .try_reserve(1)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            parameters.push(decoded);
        }
    }

    let mut static_samplers = Vec::new();
    if num_samplers > 0 {
        if raw.desc.static_samplers_ptr == 0 {
            return Err(D3D12XError::NullPointer);
        }
        let stride = u64::try_from(size_of::<D3D12StaticSamplerDescRaw>())
            .map_err(|_| RootSigErrorKind::SizeOverflow)?;
        for idx in 0..num_samplers {
            let offset = u64::try_from(idx)
                .map_err(|_| RootSigErrorKind::SizeOverflow)?
                .checked_mul(stride)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            let addr = raw
                .desc
                .static_samplers_ptr
                .checked_add(offset)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            // SAFETY: Caller guarantees `static_samplers_ptr` points to `num_samplers` readable static sampler descriptors.
            let sampler = unsafe { read_unaligned::<D3D12StaticSamplerDescRaw>(addr) }
                .map_err(|_| D3D12XError::InvalidArgument)?;
            static_samplers
                .try_reserve(1)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            static_samplers.push(sampler);
        }
    }

    Ok(RootSignatureModel {
        version,
        parameters,
        static_samplers,
        flags: raw.desc.flags,
    })
}
