// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    InputElementSummary, PipelineKind, PipelineStreamOutputSummary, PipelineViewInstancingSummary,
    ShaderStage, StreamOutputEntrySummary, ViewInstanceLocationSummary,
};
use uvr_guest_mem::{read_com_proxy_handle, read_cstr_ascii, read_slice, read_u32, read_unaligned};

use crate::error::D3D12XError;
pub(crate) use crate::pso_abi_types::{
    D3D12_MAX_RENDER_TARGETS, D3D12BlendDescRaw, D3D12CachedPipelineStateRaw,
    D3D12ComputePipelineStateDescRaw, D3D12DepthStencilDesc1Raw, D3D12DepthStencilDescRaw,
    D3D12GraphicsPipelineStateDescRaw, D3D12InputElementDescRaw, D3D12InputLayoutDescRaw,
    D3D12PipelineStateStreamDescRaw, D3D12RasterizerDescRaw, D3D12RtFormatArrayRaw,
    D3D12ShaderBytecodeRaw, D3D12SoDeclarationEntryRaw, D3D12StreamOutputDescRaw,
    D3D12ViewInstanceLocationRaw, D3D12ViewInstancingDescRaw, ParsedPipelineDesc, convert_blend,
    convert_depth_stencil, convert_rasterizer, parse_rtv_formats, parse_strip_cut,
    parse_topology_class,
};
use crate::pso_enums::decode_dxgi_format;

/// # Safety
///
/// When `ptr != 0`, it must be a valid guest `ID3D12RootSignature *` COM proxy pointer.
pub(crate) unsafe fn resolve_optional_root_signature(ptr: u64) -> Result<Option<u64>, D3D12XError> {
    if ptr == 0 {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `ptr` is a live `ID3D12RootSignature` COM proxy.
    let handle = unsafe { read_com_proxy_handle(ptr, ComInterfaceId::D3D12RootSignature) }
        .map_err(|_| D3D12XError::InvalidArgument)?;
    Ok(Some(handle))
}

/// # Safety
///
/// When `bc.bytecode_len > 0`, `bc.bytecode_ptr` must point to `bc.bytecode_len` readable bytes.
pub(crate) unsafe fn read_shader_bytecode(
    bc: D3D12ShaderBytecodeRaw,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    if bc.bytecode_len == 0 {
        return Ok(None);
    }
    if bc.bytecode_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let len = usize::try_from(bc.bytecode_len).map_err(|_| D3D12XError::InvalidArgument)?;
    // SAFETY: Non-null `bc.bytecode_ptr` and `len > 0` were verified; caller guarantees readable shader bytes.
    let bytes = unsafe { read_slice(bc.bytecode_ptr, len) }?;
    Ok(Some(bytes))
}

/// # Safety
///
/// `addr` must point to a non-empty NUL-terminated ASCII C string readable through its NUL byte.
unsafe fn read_nonempty_cstr_ascii(addr: u64) -> Result<String, D3D12XError> {
    // SAFETY: Caller guarantees readable NUL-terminated ASCII bytes starting at `addr`.
    let text = unsafe { read_cstr_ascii(addr) }?;
    if text.is_empty() {
        return Err(D3D12XError::InvalidArgument);
    }
    Ok(text)
}

/// # Safety
///
/// When `layout.num_elements > 0`, `layout.input_element_descs_ptr` must point to `num_elements` readable `D3D12_INPUT_ELEMENT_DESC` entries with valid NUL-terminated `SemanticName` pointers.
pub(crate) unsafe fn read_input_layout(
    layout: D3D12InputLayoutDescRaw,
) -> Result<Vec<InputElementSummary>, D3D12XError> {
    if layout.num_elements == 0 {
        return Ok(Vec::new());
    }
    if layout.input_element_descs_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let stride = u64::try_from(size_of::<D3D12InputElementDescRaw>())
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut elements = Vec::new();
    for idx in 0..layout.num_elements {
        let elem_addr = u64::from(idx)
            .checked_mul(stride)
            .and_then(|off| layout.input_element_descs_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees `layout.input_element_descs_ptr` holds `num_elements` readable entries.
        let raw = unsafe { read_unaligned::<D3D12InputElementDescRaw>(elem_addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees each `D3D12_INPUT_ELEMENT_DESC::SemanticName` is a valid NUL-terminated ASCII string.
        let semantic_name = unsafe { read_nonempty_cstr_ascii(raw.semantic_name_ptr) }?;
        let per_instance = match raw.input_slot_class {
            0 => false,
            1 => true,
            _ => return Err(D3D12XError::InvalidArgument),
        };
        elements
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        elements.push(InputElementSummary {
            semantic_name,
            semantic_index: raw.semantic_index,
            format: decode_dxgi_format(raw.format),
            input_slot: raw.input_slot,
            aligned_byte_offset: (raw.aligned_byte_offset != u32::MAX)
                .then_some(raw.aligned_byte_offset),
            per_instance,
            instance_step_rate: raw.instance_data_step_rate,
            shader_location: None,
        });
    }
    Ok(elements)
}

/// # Safety
///
/// When `raw.num_entries > 0`, `raw.so_declaration_ptr` must point to `num_entries` readable `D3D12_SO_DECLARATION_ENTRY` items; when `raw.num_strides > 0`, `raw.buffer_strides_ptr` must point to `num_strides` readable `u32` values.
pub(crate) unsafe fn read_stream_output(
    raw: D3D12StreamOutputDescRaw,
) -> Result<PipelineStreamOutputSummary, D3D12XError> {
    if raw.num_entries > 0 && raw.so_declaration_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    if raw.num_strides > 0 && raw.buffer_strides_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let entry_stride = u64::try_from(size_of::<D3D12SoDeclarationEntryRaw>())
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut entries = Vec::new();
    for idx in 0..raw.num_entries {
        let addr = u64::from(idx)
            .checked_mul(entry_stride)
            .and_then(|off| raw.so_declaration_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees `raw.so_declaration_ptr` holds `num_entries` readable entries.
        let entry = unsafe { read_unaligned::<D3D12SoDeclarationEntryRaw>(addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        let semantic_name = if entry.semantic_name_ptr == 0 {
            String::new()
        } else {
            // SAFETY: Caller guarantees non-null `SemanticName` points to a readable NUL-terminated ASCII string.
            unsafe { read_nonempty_cstr_ascii(entry.semantic_name_ptr) }?
        };
        entries
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        entries.push(StreamOutputEntrySummary {
            stream: entry.stream,
            semantic_name,
            semantic_index: entry.semantic_index,
            start_component: entry.start_component,
            component_count: entry.component_count,
            output_slot: entry.output_slot,
        });
    }
    let mut buffer_strides = Vec::new();
    for idx in 0..raw.num_strides {
        let addr = u64::from(idx)
            .checked_mul(4)
            .and_then(|off| raw.buffer_strides_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees `raw.buffer_strides_ptr` holds `num_strides` readable `u32` values.
        let stride = unsafe { read_u32(addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
        buffer_strides
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        buffer_strides.push(stride);
    }
    Ok(PipelineStreamOutputSummary {
        entries,
        buffer_strides,
        rasterized_stream: raw.rasterized_stream,
    })
}

/// # Safety
///
/// When `raw.view_instance_count > 0`, `raw.view_instance_locations_ptr` must point to `view_instance_count` readable `D3D12_VIEW_INSTANCE_LOCATION` items.
pub(crate) unsafe fn read_view_instancing(
    raw: D3D12ViewInstancingDescRaw,
) -> Result<PipelineViewInstancingSummary, D3D12XError> {
    if raw.view_instance_count > 0 && raw.view_instance_locations_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let loc_stride = u64::try_from(size_of::<D3D12ViewInstanceLocationRaw>())
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut locations = Vec::new();
    for idx in 0..raw.view_instance_count {
        let addr = u64::from(idx)
            .checked_mul(loc_stride)
            .and_then(|off| raw.view_instance_locations_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees `raw.view_instance_locations_ptr` holds `view_instance_count` readable locations.
        let loc = unsafe { read_unaligned::<D3D12ViewInstanceLocationRaw>(addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        locations
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        locations.push(ViewInstanceLocationSummary {
            viewport_array_index: loc.viewport_array_index,
            render_target_array_index: loc.render_target_array_index,
        });
    }
    Ok(PipelineViewInstancingSummary {
        locations,
        flags: raw.flags,
    })
}

/// # Safety
///
/// `desc_ptr` must point to a readable `D3D12_GRAPHICS_PIPELINE_STATE_DESC` and all referenced shader bytecode and input layout buffers must remain valid for this call.
pub unsafe fn parse_graphics_pipeline_desc(
    desc_ptr: u64,
) -> Result<ParsedPipelineDesc, D3D12XError> {
    // SAFETY: Caller guarantees `desc_ptr` points to a readable 656-byte `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
    let raw = unsafe { read_unaligned::<D3D12GraphicsPipelineStateDescRaw>(desc_ptr) }
        .map_err(|_| D3D12XError::InvalidArgument)?;
    // SAFETY: `raw.root_signature_ptr` is either null or a guest `ID3D12RootSignature *` proxy.
    let root_signature_handle = unsafe { resolve_optional_root_signature(raw.root_signature_ptr) }?;

    let mut stage_bytecodes = Vec::new();
    let stage_pairs = [
        (ShaderStage::Vertex, raw.vs),
        (ShaderStage::TessellationControl, raw.hs),
        (ShaderStage::TessellationEvaluation, raw.ds),
        (ShaderStage::Geometry, raw.gs),
        (ShaderStage::Fragment, raw.ps),
    ];
    for (stage, bytecode) in stage_pairs {
        // SAFETY: Caller guarantees any non-empty shader bytecode buffer in `raw` is readable.
        if let Some(bytes) = unsafe { read_shader_bytecode(bytecode) }? {
            stage_bytecodes.push((stage, bytes));
        }
    }

    let color_formats = parse_rtv_formats(raw.num_render_targets, &raw.rtv_formats)?;
    let topology_class = parse_topology_class(raw.primitive_topology_type)?;
    let strip_cut = parse_strip_cut(raw.ib_strip_cut_value)?;
    let depth_stencil = convert_depth_stencil(&raw.depth_stencil_state, false)?;
    // SAFETY: Caller guarantees `raw.input_layout` points to readable input element descriptors.
    let input_elements = unsafe { read_input_layout(raw.input_layout) }?;
    // SAFETY: Caller guarantees `raw.stream_output` points to readable stream-output arrays.
    let stream_output = unsafe { read_stream_output(raw.stream_output) }?;

    Ok(ParsedPipelineDesc {
        kind: PipelineKind::Graphics,
        root_signature_handle,
        stage_bytecodes,
        color_formats,
        depth_format: decode_dxgi_format(raw.dsv_format),
        sample_count: raw.sample_desc.count,
        sample_quality: raw.sample_desc.quality,
        topology_class,
        strip_cut,
        blend: convert_blend(&raw.blend_state)?,
        rasterizer: convert_rasterizer(&raw.rasterizer_state)?,
        depth_stencil,
        input_elements,
        stream_output,
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: raw.sample_mask,
        flags: raw.flags,
    })
}

/// # Safety
///
/// `desc_ptr` must point to a readable `D3D12_COMPUTE_PIPELINE_STATE_DESC` and any referenced shader bytecode buffer must remain valid for this call.
pub unsafe fn parse_compute_pipeline_desc(
    desc_ptr: u64,
) -> Result<ParsedPipelineDesc, D3D12XError> {
    // SAFETY: Caller guarantees `desc_ptr` points to a readable 56-byte `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
    let raw = unsafe { read_unaligned::<D3D12ComputePipelineStateDescRaw>(desc_ptr) }
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut out = ParsedPipelineDesc::default_d3d12(PipelineKind::Compute);
    // SAFETY: `raw.root_signature_ptr` is either null or a guest `ID3D12RootSignature *` proxy.
    out.root_signature_handle = unsafe { resolve_optional_root_signature(raw.root_signature_ptr) }?;
    // SAFETY: Caller guarantees any non-empty compute shader bytecode buffer in `raw.cs` is readable.
    if let Some(bytes) = unsafe { read_shader_bytecode(raw.cs) }? {
        out.stage_bytecodes.push((ShaderStage::Compute, bytes));
    }
    out.flags = raw.flags;
    Ok(out)
}
