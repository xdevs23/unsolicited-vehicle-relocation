// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::{PipelineKind, ShaderStage};
use uvr_guest_mem::{read_u32, read_u64, read_unaligned};

use crate::abi::{DxgiSampleDesc, align_up_u64};
use crate::error::D3D12XError;
use crate::pso_abi::{
    D3D12BlendDescRaw, D3D12CachedPipelineStateRaw, D3D12DepthStencilDesc1Raw,
    D3D12DepthStencilDescRaw, D3D12InputLayoutDescRaw, D3D12PipelineStateStreamDescRaw,
    D3D12RasterizerDescRaw, D3D12RtFormatArrayRaw, D3D12ShaderBytecodeRaw,
    D3D12StreamOutputDescRaw, D3D12ViewInstancingDescRaw, ParsedPipelineDesc, convert_blend,
    convert_depth_stencil, convert_rasterizer, parse_rtv_formats, parse_strip_cut,
    parse_topology_class, read_input_layout, read_shader_bytecode, read_stream_output,
    read_view_instancing, resolve_optional_root_signature,
};
use crate::pso_enums::decode_dxgi_format;

const SUBOBJ_ROOT_SIGNATURE: u32 = 0;
const SUBOBJ_VS: u32 = 1;
const SUBOBJ_PS: u32 = 2;
const SUBOBJ_DS: u32 = 3;
const SUBOBJ_HS: u32 = 4;
const SUBOBJ_GS: u32 = 5;
const SUBOBJ_CS: u32 = 6;
const SUBOBJ_STREAM_OUTPUT: u32 = 7;
const SUBOBJ_BLEND: u32 = 8;
const SUBOBJ_SAMPLE_MASK: u32 = 9;
const SUBOBJ_RASTERIZER: u32 = 10;
const SUBOBJ_DEPTH_STENCIL: u32 = 11;
const SUBOBJ_INPUT_LAYOUT: u32 = 12;
const SUBOBJ_IB_STRIP_CUT: u32 = 13;
const SUBOBJ_PRIMITIVE_TOPOLOGY: u32 = 14;
const SUBOBJ_RENDER_TARGET_FORMATS: u32 = 15;
const SUBOBJ_DEPTH_STENCIL_FORMAT: u32 = 16;
const SUBOBJ_SAMPLE_DESC: u32 = 17;
const SUBOBJ_NODE_MASK: u32 = 18;
const SUBOBJ_CACHED_PSO: u32 = 19;
const SUBOBJ_FLAGS: u32 = 20;
const SUBOBJ_DEPTH_STENCIL1: u32 = 21;
const SUBOBJ_VIEW_INSTANCING: u32 = 22;
const SUBOBJ_CONSOLE_AS: u32 = 23;
const SUBOBJ_AS: u32 = 24;
const SUBOBJ_MS: u32 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamSubobjectAbi {
    Pc,
    ConsoleX,
}

fn skip_subobj_payload<T>(
    size_in_bytes: u64,
    offset: u64,
    inner_offset: u64,
) -> Result<u64, D3D12XError> {
    let payload_size = u64::try_from(size_of::<T>()).map_err(|_| D3D12XError::InvalidArgument)?;
    let inner_end = offset
        .checked_add(inner_offset)
        .and_then(|start| start.checked_add(payload_size))
        .ok_or(D3D12XError::InvalidArgument)?;
    if inner_end > size_in_bytes {
        return Err(D3D12XError::InvalidArgument);
    }
    align_up_u64(inner_end, 8).ok_or(D3D12XError::InvalidArgument)
}

/// # Safety
///
/// `stream_ptr` must point to `size_in_bytes` readable bytes valid for this call.
unsafe fn read_subobj_payload<T: Copy>(
    stream_ptr: u64,
    size_in_bytes: u64,
    offset: u64,
    inner_offset: u64,
) -> Result<(T, u64), D3D12XError> {
    let payload_size = u64::try_from(size_of::<T>()).map_err(|_| D3D12XError::InvalidArgument)?;
    let inner_start = offset
        .checked_add(inner_offset)
        .ok_or(D3D12XError::InvalidArgument)?;
    let inner_end = inner_start
        .checked_add(payload_size)
        .ok_or(D3D12XError::InvalidArgument)?;
    if inner_end > size_in_bytes {
        return Err(D3D12XError::InvalidArgument);
    }
    let addr = stream_ptr
        .checked_add(inner_start)
        .ok_or(D3D12XError::InvalidArgument)?;
    // SAFETY: `[inner_start, inner_end)` lies within `[0, size_in_bytes)` of the caller's readable stream buffer.
    let value = unsafe { read_unaligned::<T>(addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
    let next_offset = align_up_u64(inner_end, 8).ok_or(D3D12XError::InvalidArgument)?;
    Ok((value, next_offset))
}

fn classify_stream_kind(stages: &[(ShaderStage, Vec<u8>)]) -> Result<PipelineKind, D3D12XError> {
    let mut has_compute = false;
    let mut has_task = false;
    let mut has_mesh = false;
    let mut has_vertex = false;
    let mut has_other_gfx = false;
    let mut has_fragment = false;
    for (stage, _) in stages {
        match stage {
            ShaderStage::Compute => has_compute = true,
            ShaderStage::Task => has_task = true,
            ShaderStage::Mesh => has_mesh = true,
            ShaderStage::Vertex => has_vertex = true,
            ShaderStage::TessellationControl
            | ShaderStage::TessellationEvaluation
            | ShaderStage::Geometry => {
                has_other_gfx = true;
            }
            ShaderStage::Fragment => has_fragment = true,
        }
    }
    let has_mesh_pipe = has_task || has_mesh;
    let has_vertex_pipe = has_vertex || has_other_gfx;
    if has_compute && (has_mesh_pipe || has_vertex_pipe || has_fragment) {
        return Err(D3D12XError::InvalidArgument);
    }
    if has_mesh_pipe && has_vertex_pipe {
        return Err(D3D12XError::InvalidArgument);
    }
    if has_task && !has_mesh {
        return Err(D3D12XError::InvalidArgument);
    }
    if has_compute {
        Ok(PipelineKind::Compute)
    } else if has_mesh {
        Ok(PipelineKind::Mesh)
    } else if has_vertex {
        Ok(PipelineKind::Graphics)
    } else {
        Err(D3D12XError::InvalidArgument)
    }
}

fn mark_subobject_seen(seen_mask: &mut u128, subobj_type: u32) -> Result<(), D3D12XError> {
    let Some(bit) = 1u128.checked_shl(subobj_type) else {
        eprintln!("uvr-hle-d3d12x: pipeline stream subobject type {subobj_type} exceeds 127");
        return Err(D3D12XError::InvalidArgument);
    };
    if (*seen_mask & bit) != 0 {
        eprintln!("uvr-hle-d3d12x: duplicate pipeline stream subobject type {subobj_type}");
        return Err(D3D12XError::InvalidArgument);
    }
    let ds_conflict = (subobj_type == SUBOBJ_DEPTH_STENCIL
        && (*seen_mask & (1u128 << SUBOBJ_DEPTH_STENCIL1)) != 0)
        || (subobj_type == SUBOBJ_DEPTH_STENCIL1
            && (*seen_mask & (1u128 << SUBOBJ_DEPTH_STENCIL)) != 0);
    if ds_conflict {
        return Err(D3D12XError::InvalidArgument);
    }
    *seen_mask |= bit;
    Ok(())
}

fn stage_for_subobject(subobj_type: u32, abi: StreamSubobjectAbi) -> Option<ShaderStage> {
    match (abi, subobj_type) {
        (_, SUBOBJ_VS) => Some(ShaderStage::Vertex),
        (_, SUBOBJ_PS) => Some(ShaderStage::Fragment),
        (_, SUBOBJ_DS) => Some(ShaderStage::TessellationEvaluation),
        (_, SUBOBJ_HS) => Some(ShaderStage::TessellationControl),
        (_, SUBOBJ_GS) => Some(ShaderStage::Geometry),
        (_, SUBOBJ_CS) => Some(ShaderStage::Compute),
        (StreamSubobjectAbi::Pc, SUBOBJ_AS) | (StreamSubobjectAbi::ConsoleX, SUBOBJ_CONSOLE_AS) => {
            Some(ShaderStage::Task)
        }
        (StreamSubobjectAbi::Pc, SUBOBJ_MS) | (StreamSubobjectAbi::ConsoleX, SUBOBJ_AS) => {
            Some(ShaderStage::Mesh)
        }
        _ => None,
    }
}

/// # Safety
///
/// `desc.stream_ptr` must point to `desc.size_in_bytes` readable bytes and all nested guest pointers must remain valid for this call.
unsafe fn parse_state_block_subobject(
    desc: D3D12PipelineStateStreamDescRaw,
    subobj_type: u32,
    offset: u64,
    out: &mut ParsedPipelineDesc,
) -> Result<Option<u64>, D3D12XError> {
    match subobj_type {
        SUBOBJ_BLEND => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12BlendDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.blend = convert_blend(&raw)?;
            Ok(Some(next))
        }
        SUBOBJ_RASTERIZER => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12RasterizerDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.rasterizer = convert_rasterizer(&raw)?;
            Ok(Some(next))
        }
        SUBOBJ_DEPTH_STENCIL => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12DepthStencilDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.depth_stencil = convert_depth_stencil(&raw, false)?;
            Ok(Some(next))
        }
        SUBOBJ_DEPTH_STENCIL1 => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12DepthStencilDesc1Raw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.depth_stencil =
                convert_depth_stencil(&raw.base, raw.depth_bounds_test_enable != 0)?;
            Ok(Some(next))
        }
        SUBOBJ_INPUT_LAYOUT => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12InputLayoutDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    8,
                )
            }?;
            // SAFETY: Caller guarantees any non-empty input layout array in the stream is readable.
            out.input_elements = unsafe { read_input_layout(raw) }?;
            Ok(Some(next))
        }
        SUBOBJ_RENDER_TARGET_FORMATS => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12RtFormatArrayRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.color_formats = parse_rtv_formats(raw.num_render_targets, &raw.rt_formats)?;
            Ok(Some(next))
        }
        SUBOBJ_SAMPLE_DESC => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (sample, next) = unsafe {
                read_subobj_payload::<DxgiSampleDesc>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    4,
                )
            }?;
            out.sample_count = sample.count;
            out.sample_quality = sample.quality;
            Ok(Some(next))
        }
        _ => Ok(None),
    }
}

/// # Safety
///
/// `desc.stream_ptr` must point to `desc.size_in_bytes` readable bytes and all nested guest pointers must remain valid for this call.
unsafe fn parse_non_stage_subobject(
    desc: D3D12PipelineStateStreamDescRaw,
    subobj_type: u32,
    offset: u64,
    out: &mut ParsedPipelineDesc,
) -> Result<u64, D3D12XError> {
    // SAFETY: Caller guarantees stream and nested buffers remain readable for this call.
    if let Some(next) = unsafe { parse_state_block_subobject(desc, subobj_type, offset, out) }? {
        return Ok(next);
    }
    match subobj_type {
        SUBOBJ_ROOT_SIGNATURE => {
            let inner_end = offset.checked_add(16).ok_or(D3D12XError::InvalidArgument)?;
            if inner_end > desc.size_in_bytes {
                return Err(D3D12XError::InvalidArgument);
            }
            let ptr_addr = desc
                .stream_ptr
                .checked_add(offset + 8)
                .ok_or(D3D12XError::InvalidArgument)?;
            // SAFETY: `[offset + 8, offset + 16)` lies within the caller's readable stream buffer.
            let rs_ptr = unsafe { read_u64(ptr_addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
            // SAFETY: Non-null `rs_ptr` is a guest `ID3D12RootSignature *` proxy.
            out.root_signature_handle = unsafe { resolve_optional_root_signature(rs_ptr) }?;
            Ok(inner_end)
        }
        SUBOBJ_STREAM_OUTPUT => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12StreamOutputDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    8,
                )
            }?;
            // SAFETY: Caller guarantees any non-empty stream-output arrays in the stream are readable.
            out.stream_output = unsafe { read_stream_output(raw) }?;
            Ok(next)
        }
        SUBOBJ_SAMPLE_MASK => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (mask, next) = unsafe {
                read_subobj_payload::<u32>(desc.stream_ptr, desc.size_in_bytes, offset, 4)
            }?;
            out.sample_mask = mask;
            Ok(next)
        }
        SUBOBJ_IB_STRIP_CUT => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<u32>(desc.stream_ptr, desc.size_in_bytes, offset, 4)
            }?;
            out.strip_cut = parse_strip_cut(raw)?;
            Ok(next)
        }
        SUBOBJ_PRIMITIVE_TOPOLOGY => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<u32>(desc.stream_ptr, desc.size_in_bytes, offset, 4)
            }?;
            out.topology_class = parse_topology_class(raw)?;
            Ok(next)
        }
        SUBOBJ_DEPTH_STENCIL_FORMAT => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (fmt, next) = unsafe {
                read_subobj_payload::<u32>(desc.stream_ptr, desc.size_in_bytes, offset, 4)
            }?;
            out.depth_format = decode_dxgi_format(fmt);
            Ok(next)
        }
        SUBOBJ_NODE_MASK => skip_subobj_payload::<u32>(desc.size_in_bytes, offset, 4),
        SUBOBJ_CACHED_PSO => {
            skip_subobj_payload::<D3D12CachedPipelineStateRaw>(desc.size_in_bytes, offset, 8)
        }
        SUBOBJ_FLAGS => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (flags, next) = unsafe {
                read_subobj_payload::<u32>(desc.stream_ptr, desc.size_in_bytes, offset, 4)
            }?;
            out.flags = flags;
            Ok(next)
        }
        SUBOBJ_VIEW_INSTANCING => {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw, next) = unsafe {
                read_subobj_payload::<D3D12ViewInstancingDescRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    8,
                )
            }?;
            // SAFETY: Caller guarantees any non-empty view-instancing array in the stream is readable.
            out.view_instancing = unsafe { read_view_instancing(raw) }?;
            Ok(next)
        }
        _ => {
            eprintln!(
                "uvr-hle-d3d12x: unknown pipeline stream subobject type {subobj_type} at byte offset {offset}"
            );
            Err(D3D12XError::InvalidArgument)
        }
    }
}

/// # Safety
///
/// `desc_ptr` must point to a readable `D3D12_PIPELINE_STATE_STREAM_DESC` and the referenced subobject stream and nested shader/input-layout buffers must remain valid for this call.
pub unsafe fn parse_stream_pipeline_desc(
    desc_ptr: u64,
    abi: StreamSubobjectAbi,
) -> Result<ParsedPipelineDesc, D3D12XError> {
    // SAFETY: Caller guarantees `desc_ptr` points to a readable 16-byte `D3D12_PIPELINE_STATE_STREAM_DESC`.
    let desc = unsafe { read_unaligned::<D3D12PipelineStateStreamDescRaw>(desc_ptr) }
        .map_err(|_| D3D12XError::InvalidArgument)?;
    if desc.size_in_bytes == 0 || desc.stream_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }

    let mut out = ParsedPipelineDesc::default_d3d12(PipelineKind::Graphics);

    let mut seen_mask = 0u128;
    let mut offset = 0u64;
    while offset < desc.size_in_bytes {
        let tag_end = offset.checked_add(4).ok_or(D3D12XError::InvalidArgument)?;
        if tag_end > desc.size_in_bytes {
            return Err(D3D12XError::InvalidArgument);
        }
        let tag_addr = desc
            .stream_ptr
            .checked_add(offset)
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: `[offset, offset + 4)` lies within the caller's readable stream buffer.
        let subobj_type =
            unsafe { read_u32(tag_addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
        mark_subobject_seen(&mut seen_mask, subobj_type)?;

        if let Some(stage) = stage_for_subobject(subobj_type, abi) {
            // SAFETY: Stream buffer bounds are checked inside `read_subobj_payload`.
            let (raw_bc, next) = unsafe {
                read_subobj_payload::<D3D12ShaderBytecodeRaw>(
                    desc.stream_ptr,
                    desc.size_in_bytes,
                    offset,
                    8,
                )
            }?;
            // SAFETY: Caller guarantees any non-empty shader bytecode in the stream is readable.
            if let Some(bytes) = unsafe { read_shader_bytecode(raw_bc) }? {
                out.stage_bytecodes.push((stage, bytes));
            }
            offset = next;
        } else {
            // SAFETY: Caller guarantees the stream and referenced descriptors remain readable for this call.
            offset = unsafe { parse_non_stage_subobject(desc, subobj_type, offset, &mut out) }?;
        }
    }

    out.kind = classify_stream_kind(&out.stage_bytecodes)?;
    Ok(out)
}
