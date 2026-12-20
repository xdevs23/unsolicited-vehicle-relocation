// SPDX-License-Identifier: MIT

use uvr_gfx_core::{RootArgumentKind, RootArgumentLayout};

use crate::abi::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    D3D12StaticSamplerDescRaw,
};
use crate::error::RootSigErrorKind;
use crate::rootsig_dxbc::{extract_rts0_payload, wrap_dxbc_rts0};
use crate::rootsig_rts0::{decode_rts0_payload, encode_rts0_payload};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootSignatureVersion {
    V1_0,
    V1_1,
}

impl RootSignatureVersion {
    pub const fn from_raw(raw: u32) -> Result<Self, RootSigErrorKind> {
        match raw {
            D3D_ROOT_SIGNATURE_VERSION_1_0 => Ok(Self::V1_0),
            D3D_ROOT_SIGNATURE_VERSION_1_1 => Ok(Self::V1_1),
            version => Err(RootSigErrorKind::UnsupportedVersion { version }),
        }
    }

    #[must_use]
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::V1_0 => D3D_ROOT_SIGNATURE_VERSION_1_0,
            Self::V1_1 => D3D_ROOT_SIGNATURE_VERSION_1_1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorRangeModel {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootParameterKind {
    DescriptorTable(Vec<DescriptorRangeModel>),
    Constants {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Cbv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Srv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Uav {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootParameterModel {
    pub shader_visibility: u32,
    pub kind: RootParameterKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootSignatureModel {
    pub version: RootSignatureVersion,
    pub parameters: Vec<RootParameterModel>,
    pub static_samplers: Vec<D3D12StaticSamplerDescRaw>,
    pub flags: u32,
}

impl RootSignatureModel {
    #[must_use]
    pub fn convert_version(&self, target: RootSignatureVersion) -> Self {
        if self.version == target {
            return self.clone();
        }
        let upgrading =
            self.version == RootSignatureVersion::V1_0 && target == RootSignatureVersion::V1_1;
        let strip = target == RootSignatureVersion::V1_0;
        let parameters = self
            .parameters
            .iter()
            .map(|param| {
                let kind = convert_param_kind(&param.kind, strip, upgrading);
                RootParameterModel {
                    shader_visibility: param.shader_visibility,
                    kind,
                }
            })
            .collect();
        Self {
            version: target,
            parameters,
            static_samplers: self.static_samplers.clone(),
            flags: self.flags,
        }
    }

    pub fn serialize_dxbc(&self) -> Result<Vec<u8>, RootSigErrorKind> {
        let payload = encode_rts0_payload(self)?;
        wrap_dxbc_rts0(&payload)
    }

    pub fn deserialize_dxbc(blob: &[u8]) -> Result<Self, RootSigErrorKind> {
        let rts0 = extract_rts0_payload(blob)?;
        decode_rts0_payload(rts0)
    }

    pub fn to_root_argument_layout(&self) -> Result<RootArgumentLayout, RootSigErrorKind> {
        let mut params = Vec::with_capacity(self.parameters.len());
        let mut has_unbounded_resource = false;
        let mut has_unbounded_sampler = false;
        for param in &self.parameters {
            let kind = match &param.kind {
                RootParameterKind::DescriptorTable(ranges) => {
                    let table = descriptor_table_kind(ranges)?;
                    if let RootArgumentKind::DescriptorTable {
                        num_descriptors: None,
                        is_sampler,
                    } = table
                    {
                        let slot = if is_sampler {
                            &mut has_unbounded_sampler
                        } else {
                            &mut has_unbounded_resource
                        };
                        if *slot {
                            return Err(RootSigErrorKind::DuplicateUnboundedDescriptorTable);
                        }
                        *slot = true;
                    }
                    table
                }
                RootParameterKind::Constants {
                    num_32bit_values, ..
                } => RootArgumentKind::RootConstants {
                    num_32bit_values: *num_32bit_values,
                },
                RootParameterKind::Cbv { .. } => RootArgumentKind::RootCbv,
                RootParameterKind::Srv { .. } => RootArgumentKind::RootSrv,
                RootParameterKind::Uav { .. } => RootArgumentKind::RootUav,
            };
            params.push(kind);
        }
        let mut static_sampler_slot_end = 0u32;
        for sampler in &self.static_samplers {
            let end = sampler
                .shader_register
                .checked_add(1)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            static_sampler_slot_end = static_sampler_slot_end.max(end);
        }
        Ok(RootArgumentLayout::new(params).with_static_sampler_slot_end(static_sampler_slot_end))
    }
}

fn descriptor_table_kind(
    ranges: &[DescriptorRangeModel],
) -> Result<RootArgumentKind, RootSigErrorKind> {
    let Some(first) = ranges.first() else {
        return Ok(RootArgumentKind::DescriptorTable {
            num_descriptors: Some(0),
            is_sampler: false,
        });
    };
    if first.range_type > D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
        return Err(RootSigErrorKind::InvalidRangeType {
            range_type: first.range_type,
        });
    }
    let is_sampler = first.range_type == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    let mut cursor: Option<u32> = Some(0);
    let mut max_end = 0u32;
    let mut unbounded = false;
    for range in ranges {
        if range.range_type > D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
            return Err(RootSigErrorKind::InvalidRangeType {
                range_type: range.range_type,
            });
        }
        if (range.range_type == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER) != is_sampler {
            return Err(RootSigErrorKind::MixedDescriptorTableRangeTypes);
        }
        let start = if range.offset_in_descriptors_from_table_start == u32::MAX {
            cursor.ok_or(RootSigErrorKind::SizeOverflow)?
        } else {
            range.offset_in_descriptors_from_table_start
        };
        if range.num_descriptors == u32::MAX {
            unbounded = true;
            cursor = None;
        } else {
            let end = start
                .checked_add(range.num_descriptors)
                .ok_or(RootSigErrorKind::SizeOverflow)?;
            max_end = max_end.max(end);
            cursor = Some(end);
        }
    }
    Ok(RootArgumentKind::DescriptorTable {
        num_descriptors: (!unbounded).then_some(max_end),
        is_sampler,
    })
}

fn convert_param_kind(kind: &RootParameterKind, strip: bool, upgrading: bool) -> RootParameterKind {
    let desc_flags = |flags| {
        if strip {
            0
        } else if upgrading {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        } else {
            flags
        }
    };
    match kind {
        RootParameterKind::DescriptorTable(ranges) => RootParameterKind::DescriptorTable(
            ranges
                .iter()
                .map(|r| {
                    let flags = if strip {
                        0
                    } else if upgrading {
                        if r.range_type == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                        } else {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        }
                    } else {
                        r.flags
                    };
                    DescriptorRangeModel { flags, ..*r }
                })
                .collect(),
        ),
        RootParameterKind::Constants { .. } => kind.clone(),
        RootParameterKind::Cbv {
            shader_register: reg,
            register_space: space,
            flags,
        } => RootParameterKind::Cbv {
            shader_register: *reg,
            register_space: *space,
            flags: desc_flags(*flags),
        },
        RootParameterKind::Srv {
            shader_register: reg,
            register_space: space,
            flags,
        } => RootParameterKind::Srv {
            shader_register: *reg,
            register_space: *space,
            flags: desc_flags(*flags),
        },
        RootParameterKind::Uav {
            shader_register: reg,
            register_space: space,
            flags,
        } => RootParameterKind::Uav {
            shader_register: *reg,
            register_space: *space,
            flags: desc_flags(*flags),
        },
    }
}
