// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BindingCount, ContainerErrorKind,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, InterpolationMode, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, SAMPLER_HEAP_DESCRIPTOR_SET, ShaderError, ShaderStage, VertexInputSemantic,
    WaveSize,
};

use crate::io::{invalid, parse_binding_count, read_u32, read_usize_u32};

const PSV_RUNTIME_INFO0_LEN: usize = 24;
const PSV_RUNTIME_INFO2_LEN: usize = 48;
const PSV_BIND_INFO_MIN_LEN: usize = 16;
const PSV_BIND_INFO_KIND_LEN: usize = 24;
const PSV_RESOURCE_KIND_TYPED_BUFFER: u32 = 10;

const ISG1_HEADER_LEN: usize = 8;
const ISG1_ELEMENT_LEN: usize = 32;

pub struct Psv0Metadata {
    pub workgroup_size: Option<[u32; 3]>,
    pub wave_size: Option<WaveSize>,
    pub bindings: Vec<ResourceBinding>,
}

const fn map_psv_resource_kind(res_type: u32, res_kind: Option<u32>) -> Option<ResourceKind> {
    match res_type {
        1 => Some(ResourceKind::UniformBuffer),
        2 => match res_kind {
            Some(PSV_RESOURCE_KIND_TYPED_BUFFER) => Some(ResourceKind::StorageBuffer),
            _ => Some(ResourceKind::SampledTexture),
        },
        3 | 4 | 6 | 7 | 8 | 13 => Some(ResourceKind::StorageBuffer),
        5 => match res_kind {
            Some(PSV_RESOURCE_KIND_TYPED_BUFFER) => Some(ResourceKind::StorageBuffer),
            _ => Some(ResourceKind::StorageTexture),
        },
        9 => Some(ResourceKind::Sampler),
        _ => None,
    }
}

const fn descriptor_set_for_kind(kind: ResourceKind) -> u32 {
    match kind {
        ResourceKind::UniformBuffer
        | ResourceKind::StorageBuffer
        | ResourceKind::RootConstants { .. } => 0,
        ResourceKind::SampledTexture => 1,
        ResourceKind::Sampler | ResourceKind::InlineSampler(_) => 2,
        ResourceKind::StorageTexture => 3,
        ResourceKind::SamplerHeap => SAMPLER_HEAP_DESCRIPTOR_SET,
        ResourceKind::GlobalVaTable | ResourceKind::ResourceHeapStrideTable => {
            GLOBAL_VA_TABLE_DESCRIPTOR_SET
        }
        ResourceKind::BufferStrideTable => BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
        ResourceKind::ResourceHeapBuffers => RESOURCE_HEAP_STORAGE_BUFFER_SET,
        ResourceKind::ResourceHeapSampledImages => RESOURCE_HEAP_SAMPLED_IMAGE_SET,
        ResourceKind::ResourceHeapStorageImages => RESOURCE_HEAP_STORAGE_IMAGE_SET,
    }
}

fn decode_psv_bindings(
    payload: &[u8],
    base_offset: usize,
    count_offset: usize,
) -> Result<Vec<ResourceBinding>, ShaderError> {
    let resource_count = read_usize_u32(payload, count_offset, base_offset)?;
    let mut bindings = Vec::new();
    if resource_count == 0 {
        return Ok(bindings);
    }

    let size_pos = count_offset
        .checked_add(4)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    let bind_info_size = read_usize_u32(payload, size_pos, base_offset)?;
    if bind_info_size < PSV_BIND_INFO_MIN_LEN {
        return Err(invalid(
            base_offset.saturating_add(size_pos),
            ContainerErrorKind::MalformedHeader,
        ));
    }

    let table_start = size_pos
        .checked_add(4)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    let table_bytes = resource_count.checked_mul(bind_info_size).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(count_offset),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    let table_end = table_start.checked_add(table_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(table_start),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if table_end > payload.len() {
        return Err(invalid(
            base_offset.saturating_add(table_start),
            ContainerErrorKind::TruncatedHeader,
        ));
    }

    for idx in 0..resource_count {
        let entry = table_start + idx * bind_info_size;
        let res_type = read_u32(payload, entry, base_offset)?;
        let lower_bound = read_u32(payload, entry + 8, base_offset)?;
        let upper_bound = read_u32(payload, entry + 12, base_offset)?;
        let res_kind = if bind_info_size >= PSV_BIND_INFO_KIND_LEN {
            Some(read_u32(payload, entry + 16, base_offset)?)
        } else {
            None
        };
        if let Some(kind) = map_psv_resource_kind(res_type, res_kind) {
            let count = if upper_bound == u32::MAX {
                BindingCount::Unbounded
            } else {
                let span = upper_bound.checked_sub(lower_bound).ok_or_else(|| {
                    invalid(
                        base_offset.saturating_add(entry + 12),
                        ContainerErrorKind::InvalidMetadata,
                    )
                })?;
                let raw_count = span.checked_add(1).ok_or_else(|| {
                    invalid(
                        base_offset.saturating_add(entry + 12),
                        ContainerErrorKind::InvalidMetadata,
                    )
                })?;
                parse_binding_count(raw_count, base_offset.saturating_add(entry + 12))?
            };
            bindings.push(ResourceBinding::new(
                descriptor_set_for_kind(kind),
                lower_bound,
                kind,
                count,
            ));
        }
    }
    Ok(bindings)
}

pub fn decode_psv0(
    payload: &[u8],
    base_offset: usize,
    stage: ShaderStage,
) -> Result<Psv0Metadata, ShaderError> {
    let runtime_info_size = read_usize_u32(payload, 0, base_offset)?;
    let runtime_info_end = 4usize
        .checked_add(runtime_info_size)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    if runtime_info_end > payload.len() {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }

    let runtime_info = &payload[4..runtime_info_end];
    let workgroup_size = if matches!(stage, ShaderStage::Compute | ShaderStage::Mesh)
        && runtime_info.len() >= PSV_RUNTIME_INFO2_LEN
    {
        let info_base = base_offset.saturating_add(4);
        let dims = [
            read_u32(runtime_info, 36, info_base)?,
            read_u32(runtime_info, 40, info_base)?,
            read_u32(runtime_info, 44, info_base)?,
        ];
        if dims.contains(&0) { None } else { Some(dims) }
    } else {
        None
    };

    let wave_size = if runtime_info.len() >= PSV_RUNTIME_INFO0_LEN && runtime_info[16] == 64 {
        Some(WaveSize::Wave64)
    } else {
        None
    };

    let bindings = decode_psv_bindings(payload, base_offset, runtime_info_end)?;
    Ok(Psv0Metadata {
        workgroup_size,
        wave_size,
        bindings,
    })
}

pub struct Isg1Signature {
    pub interpolants: Vec<(u32, InterpolationMode)>,
    pub vertex_inputs: Vec<VertexInputSemantic>,
    pub fragment_attr_locations: Vec<u32>,
}

fn read_isg1_semantic_name(payload: &[u8], name_offset: usize, table_end: usize) -> Option<String> {
    if name_offset < table_end || name_offset >= payload.len() {
        return None;
    }
    let tail = &payload[name_offset..];
    let nul_pos = tail.iter().position(|&b| b == 0)?;
    let raw = &tail[..nul_pos];
    if raw.is_empty() || !raw.iter().all(u8::is_ascii_graphic) {
        return None;
    }
    std::str::from_utf8(raw).ok().map(str::to_owned)
}

fn decode_vertex_isg1(
    payload: &[u8],
    base_offset: usize,
    param_offset: usize,
    element_count: usize,
    table_end: usize,
) -> Result<Isg1Signature, ShaderError> {
    let mut interpolants = Vec::new();
    let mut vertex_inputs = Vec::new();
    for idx in 0..element_count {
        let entry = param_offset + idx * ISG1_ELEMENT_LEN;
        let system_value_type = read_u32(payload, entry + 12, base_offset)?;
        if system_value_type != 0 {
            continue;
        }
        let register = read_u32(payload, entry + 20, base_offset)?;
        if !interpolants.iter().any(|&(loc, _)| loc == register) {
            interpolants.push((register, InterpolationMode::Smooth));
        }
        let name_offset = read_usize_u32(payload, entry + 4, base_offset)?;
        let semantic_index = read_u32(payload, entry + 8, base_offset)?;
        if let Some(semantic_name) = read_isg1_semantic_name(payload, name_offset, table_end)
            && !vertex_inputs.iter().any(|existing: &VertexInputSemantic| {
                existing.register == register
                    && existing.semantic_index == semantic_index
                    && existing.semantic_name.eq_ignore_ascii_case(&semantic_name)
            })
        {
            vertex_inputs.push(VertexInputSemantic {
                semantic_name,
                semantic_index,
                register,
            });
        }
    }
    interpolants.sort_unstable_by_key(|&(loc, _)| loc);
    vertex_inputs.sort_unstable_by_key(|v| v.register);
    Ok(Isg1Signature {
        interpolants,
        vertex_inputs,
        fragment_attr_locations: Vec::new(),
    })
}

fn decode_fragment_isg1(
    payload: &[u8],
    base_offset: usize,
    param_offset: usize,
    element_count: usize,
) -> Result<Isg1Signature, ShaderError> {
    let mut non_sv_registers: Vec<(u32, bool)> = Vec::new();
    for idx in 0..element_count {
        let entry = param_offset + idx * ISG1_ELEMENT_LEN;
        let system_value_type = read_u32(payload, entry + 12, base_offset)?;
        if system_value_type != 0 {
            continue;
        }
        let register = read_u32(payload, entry + 20, base_offset)?;
        let is_read = payload[entry + 25] != 0;
        if let Some(existing) = non_sv_registers
            .iter_mut()
            .find(|(reg, _)| *reg == register)
        {
            existing.1 |= is_read;
        } else {
            non_sv_registers.push((register, is_read));
        }
    }

    let mut interpolants = Vec::new();
    let mut fragment_attr_locations = Vec::new();
    if non_sv_registers.iter().any(|&(_, is_read)| is_read) {
        for (idx, &(_, is_read)) in non_sv_registers.iter().enumerate() {
            if is_read {
                let param_idx = u32::try_from(idx)
                    .map_err(|_| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
                fragment_attr_locations.push(param_idx);
                interpolants.push((param_idx, InterpolationMode::Smooth));
            }
        }
    } else {
        for &(register, _) in &non_sv_registers {
            interpolants.push((register, InterpolationMode::Smooth));
        }
        interpolants.sort_unstable_by_key(|&(loc, _)| loc);
    }

    Ok(Isg1Signature {
        interpolants,
        vertex_inputs: Vec::new(),
        fragment_attr_locations,
    })
}

pub fn decode_isg1(
    payload: &[u8],
    base_offset: usize,
    stage: ShaderStage,
) -> Result<Isg1Signature, ShaderError> {
    if payload.len() < ISG1_HEADER_LEN {
        return Err(invalid(base_offset, ContainerErrorKind::TruncatedHeader));
    }
    let element_count = read_usize_u32(payload, 0, base_offset)?;
    let param_offset = read_usize_u32(payload, 4, base_offset)?;
    if element_count == 0 {
        return Ok(Isg1Signature {
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        });
    }

    let table_bytes = element_count
        .checked_mul(ISG1_ELEMENT_LEN)
        .ok_or_else(|| invalid(base_offset, ContainerErrorKind::MalformedHeader))?;
    let table_end = param_offset.checked_add(table_bytes).ok_or_else(|| {
        invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::MalformedHeader,
        )
    })?;
    if table_end > payload.len() {
        return Err(invalid(
            base_offset.saturating_add(4),
            ContainerErrorKind::TruncatedHeader,
        ));
    }

    match stage {
        ShaderStage::Vertex => {
            decode_vertex_isg1(payload, base_offset, param_offset, element_count, table_end)
        }
        ShaderStage::Fragment => {
            decode_fragment_isg1(payload, base_offset, param_offset, element_count)
        }
        _ => Ok(Isg1Signature {
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        }),
    }
}
