// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_unaligned};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12Box, D3D12ResourceDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, effective_mip_levels, format_block_dim,
    format_bytes_per_element, format_has_stencil_plane,
};
use crate::cmdlist_com::require_open_cmd;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::decode_dxgi_format;
use crate::resource_subresource::mip_dimensions;
use crate::state::{ObjectTables, RecordedBufferImageCopy, RecordedCmdOp};
use crate::state_services::D3D12XServices;

const fn format_plane_count(dxgi_format: u32) -> u32 {
    if format_has_stencil_plane(dxgi_format) || matches!(dxgi_format, 103 | 104) {
        2
    } else {
        1
    }
}

fn resource_array_layers(desc: &D3D12ResourceDesc) -> u32 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    }
}

fn decode_subresource(
    desc: Option<&D3D12ResourceDesc>,
    subresource_index: u32,
) -> Result<(u32, u32), D3D12XError> {
    let Some(desc) = desc else {
        return Ok((0, 0));
    };
    let mips = effective_mip_levels(desc).max(1);
    let array_layers = resource_array_layers(desc);
    let plane_count = format_plane_count(desc.format);
    let mip_level = subresource_index % mips;
    let rem = subresource_index / mips;
    let array_layer = rem % array_layers;
    let plane_slice = rem / array_layers;
    if plane_slice >= plane_count {
        return Err(D3D12XError::InvalidArgument);
    }
    Ok((mip_level, array_layer))
}

fn footprint_row_length_texels(fp: &D3D12SubresourceFootprint) -> Result<u32, D3D12XError> {
    if fp.row_pitch == 0 {
        return Ok(fp.width);
    }
    let bpe = format_bytes_per_element(fp.format).max(1);
    if !u64::from(fp.row_pitch).is_multiple_of(bpe) {
        return Err(D3D12XError::InvalidArgument);
    }
    let block = format_block_dim(fp.format).max(1);
    let texels = (u64::from(fp.row_pitch) / bpe)
        .checked_mul(block)
        .ok_or(D3D12XError::InvalidArgument)?;
    let computed = u32::try_from(texels).map_err(|_| D3D12XError::InvalidArgument)?;
    Ok(if computed == 0 { fp.width } else { computed })
}

fn footprint_origin_byte_offset(
    fp: &D3D12SubresourceFootprint,
    origin: [u32; 3],
) -> Result<u64, D3D12XError> {
    if origin == [0, 0, 0] {
        return Ok(0);
    }
    let bpe = format_bytes_per_element(fp.format).max(1);
    let block = format_block_dim(fp.format).max(1);
    let row_pitch = if fp.row_pitch > 0 {
        u64::from(fp.row_pitch)
    } else {
        u64::from(fp.width)
            .div_ceil(block)
            .checked_mul(bpe)
            .ok_or(D3D12XError::InvalidArgument)?
    };
    let slice_pitch = row_pitch
        .checked_mul(u64::from(fp.height).div_ceil(block))
        .ok_or(D3D12XError::InvalidArgument)?;
    let x_bytes = (u64::from(origin[0]) / block)
        .checked_mul(bpe)
        .ok_or(D3D12XError::InvalidArgument)?;
    let y_bytes = (u64::from(origin[1]) / block)
        .checked_mul(row_pitch)
        .ok_or(D3D12XError::InvalidArgument)?;
    let z_bytes = u64::from(origin[2])
        .checked_mul(slice_pitch)
        .ok_or(D3D12XError::InvalidArgument)?;
    x_bytes
        .checked_add(y_bytes)
        .and_then(|v| v.checked_add(z_bytes))
        .ok_or(D3D12XError::InvalidArgument)
}

enum BoxExtent {
    Empty,
    NonEmpty([u32; 3]),
}

fn box_extent(src_box: Option<D3D12Box>, fallback: [u32; 3]) -> Result<BoxExtent, D3D12XError> {
    match src_box {
        Some(b) => {
            let w = b
                .right
                .checked_sub(b.left)
                .ok_or(D3D12XError::InvalidArgument)?;
            let h = b
                .bottom
                .checked_sub(b.top)
                .ok_or(D3D12XError::InvalidArgument)?;
            let d = b
                .back
                .checked_sub(b.front)
                .ok_or(D3D12XError::InvalidArgument)?;
            if w == 0 || h == 0 || d == 0 {
                return Ok(BoxExtent::Empty);
            }
            Ok(BoxExtent::NonEmpty([w, h, d]))
        }
        None => Ok(BoxExtent::NonEmpty([
            fallback[0].max(1),
            fallback[1].max(1),
            fallback[2].max(1),
        ])),
    }
}

fn mip_extent(desc: Option<&D3D12ResourceDesc>, mip: u32) -> [u32; 3] {
    desc.and_then(|d| mip_dimensions(d, mip))
        .map_or([1, 1, 1], |(w, h, d)| [w, h, d])
}

fn clamped_footprint_fallback(
    fp: &D3D12SubresourceFootprint,
    image_desc: Option<&D3D12ResourceDesc>,
    mip: u32,
) -> [u32; 3] {
    match image_desc.and_then(|d| mip_dimensions(d, mip)) {
        Some((mw, mh, md)) => [fp.width.min(mw), fp.height.min(mh), fp.depth.min(md)],
        None => [fp.width, fp.height, fp.depth],
    }
}

pub(crate) struct CopyTextureInputs {
    pub(crate) dst_loc: D3D12TextureCopyLocationRaw,
    pub(crate) src_loc: D3D12TextureCopyLocationRaw,
    pub(crate) dst_res: u64,
    pub(crate) src_res: u64,
    pub(crate) dst_offset: [u32; 3],
    pub(crate) src_box: Option<D3D12Box>,
}

pub(crate) fn build_copy_texture_op(
    input: &CopyTextureInputs,
    src_desc: Option<&D3D12ResourceDesc>,
    dst_desc: Option<&D3D12ResourceDesc>,
) -> Result<Option<RecordedCmdOp>, D3D12XError> {
    match (input.src_loc.copy_type, input.dst_loc.copy_type) {
        (D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) => {
            let fp = &input.src_loc.placed_footprint.footprint;
            let (mip_level, array_layer) =
                decode_subresource(dst_desc, input.dst_loc.subresource_index())?;
            let src_origin = input
                .src_box
                .map_or([0, 0, 0], |b| [b.left, b.top, b.front]);
            let box_byte_offset = footprint_origin_byte_offset(fp, src_origin)?;
            let buffer_offset = input
                .src_loc
                .placed_footprint
                .offset
                .checked_add(box_byte_offset)
                .ok_or(D3D12XError::InvalidArgument)?;
            let row_length_texels = footprint_row_length_texels(fp)?;
            let fallback = clamped_footprint_fallback(fp, dst_desc, mip_level);
            let BoxExtent::NonEmpty(image_extent) = box_extent(input.src_box, fallback)? else {
                return Ok(None);
            };
            Ok(Some(RecordedCmdOp::CopyBufferToImage(
                RecordedBufferImageCopy {
                    buffer_resource: input.src_res,
                    buffer_offset,
                    row_length_texels,
                    image_height_texels: fp.height,
                    image_resource: input.dst_res,
                    mip_level,
                    array_layer,
                    image_offset: input.dst_offset,
                    image_extent,
                },
            )))
        }
        (D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) => {
            let fp = &input.dst_loc.placed_footprint.footprint;
            let (mip_level, array_layer) =
                decode_subresource(src_desc, input.src_loc.subresource_index())?;
            let image_offset = input
                .src_box
                .map_or([0, 0, 0], |b| [b.left, b.top, b.front]);
            let dst_byte_offset = footprint_origin_byte_offset(fp, input.dst_offset)?;
            let buffer_offset = input
                .dst_loc
                .placed_footprint
                .offset
                .checked_add(dst_byte_offset)
                .ok_or(D3D12XError::InvalidArgument)?;
            let row_length_texels = footprint_row_length_texels(fp)?;
            let fallback = clamped_footprint_fallback(fp, src_desc, mip_level);
            let BoxExtent::NonEmpty(image_extent) = box_extent(input.src_box, fallback)? else {
                return Ok(None);
            };
            Ok(Some(RecordedCmdOp::CopyImageToBuffer(
                RecordedBufferImageCopy {
                    buffer_resource: input.dst_res,
                    buffer_offset,
                    row_length_texels,
                    image_height_texels: fp.height,
                    image_resource: input.src_res,
                    mip_level,
                    array_layer,
                    image_offset,
                    image_extent,
                },
            )))
        }
        (D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) => {
            let (src_mip, src_layer) =
                decode_subresource(src_desc, input.src_loc.subresource_index())?;
            let (dst_mip, dst_layer) =
                decode_subresource(dst_desc, input.dst_loc.subresource_index())?;
            let fallback = mip_extent(src_desc, src_mip);
            let src_offset = input
                .src_box
                .map_or([0, 0, 0], |b| [b.left, b.top, b.front]);
            let BoxExtent::NonEmpty(extent) = box_extent(input.src_box, fallback)? else {
                return Ok(None);
            };
            Ok(Some(RecordedCmdOp::CopyImage {
                src_image: input.src_res,
                src_mip,
                src_layer,
                src_offset,
                dst_image: input.dst_res,
                dst_mip,
                dst_layer,
                dst_offset: input.dst_offset,
                extent,
            }))
        }
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub(crate) fn decode_copy_texture_inputs(
    args: &[u64],
) -> Result<CopyTextureInputs, ComCallOutcome> {
    let dst_ptr = args.first().copied().unwrap_or(0);
    let dst_offset = [
        arg_u32_at(args, 1).unwrap_or(0),
        arg_u32_at(args, 2).unwrap_or(0),
        arg_u32_at(args, 3).unwrap_or(0),
    ];
    let src_ptr = args.get(4).copied().unwrap_or(0);
    let src_box_ptr = args.get(5).copied().unwrap_or(0);
    if dst_ptr == 0 || src_ptr == 0 {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    // SAFETY: Caller passed `pDst` as `const D3D12_TEXTURE_COPY_LOCATION *`.
    let Ok(dst_loc) = (unsafe { read_unaligned::<D3D12TextureCopyLocationRaw>(dst_ptr) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrc` as `const D3D12_TEXTURE_COPY_LOCATION *`.
    let Ok(src_loc) = (unsafe { read_unaligned::<D3D12TextureCopyLocationRaw>(src_ptr) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let src_box = if src_box_ptr != 0 {
        // SAFETY: Caller passed non-null `pSrcBox` as `const D3D12_BOX *`.
        let Ok(b) = (unsafe { read_unaligned::<D3D12Box>(src_box_ptr) }) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        Some(b)
    } else {
        None
    };
    // SAFETY: `dst_loc.resource_ptr` is an `ID3D12Resource *` COM proxy.
    let Ok(dst_res) =
        (unsafe { read_com_proxy_handle(dst_loc.resource_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: `src_loc.resource_ptr` is an `ID3D12Resource *` COM proxy.
    let Ok(src_res) =
        (unsafe { read_com_proxy_handle(src_loc.resource_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(CopyTextureInputs {
        dst_loc,
        src_loc,
        dst_res,
        src_res,
        dst_offset,
        src_box,
    })
}

pub(crate) fn apply_copy_texture_op(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    dst_res: u64,
    src_res: u64,
    op: Option<RecordedCmdOp>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if let Some(recorded) = op {
        cmd.recorded_ops.push(recorded);
    }
    services.record_dx_metric(DxMetricKind::CopyTexture, 1);
    services.record_dx_trace("CopyTextureRegion", handle, dst_res, src_res, 0);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_copy_texture_region(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let input = match decode_copy_texture_inputs(args) {
        Ok(input) => input,
        Err(outcome) => return outcome,
    };
    let dst_desc = tables.resources.get(&input.dst_res).map(|r| r.desc);
    let src_desc = tables.resources.get(&input.src_res).map(|r| r.desc);
    let op = match build_copy_texture_op(&input, src_desc.as_ref(), dst_desc.as_ref()) {
        Ok(op) => op,
        Err(err) => return com_err(&err),
    };
    apply_copy_texture_op(services, tables, handle, input.dst_res, input.src_res, op)
}

pub(crate) fn cmd_resolve_subresource(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(dst_ptr) = args.first().copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(dst_subresource) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(src_ptr) = args.get(2).copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(src_subresource) = arg_u32_at(args, 3) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(raw_format) = arg_u32_at(args, 4) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let resolve_format = decode_dxgi_format(raw_format);
    if resolve_format == uvr_gfx_core::PixelFormat::Unknown || resolve_format.is_depth_stencil() {
        return com_ok(HRESULT_E_INVALIDARG);
    }

    // SAFETY: Caller passed `pDstResource` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pSrcResource` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };

    let Some(dst_desc) = tables.resources.get(&dst_resource).map(|r| r.desc) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(src_desc) = tables.resources.get(&src_resource).map(|r| r.desc) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if dst_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || src_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || dst_desc.sample_desc.count > 1
        || decode_dxgi_format(dst_desc.format).is_depth_stencil()
        || decode_dxgi_format(src_desc.format).is_depth_stencil()
    {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let (dst_mip_level, dst_array_layer) =
        match decode_subresource(Some(&dst_desc), dst_subresource) {
            Ok(decoded) => decoded,
            Err(err) => return com_err(&err),
        };
    let (src_mip_level, src_array_layer) =
        match decode_subresource(Some(&src_desc), src_subresource) {
            Ok(decoded) => decoded,
            Err(err) => return com_err(&err),
        };
    let Some((dst_w, dst_h, _)) = mip_dimensions(&dst_desc, dst_mip_level) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some((src_w, src_h, _)) = mip_dimensions(&src_desc, src_mip_level) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if (dst_w, dst_h) != (src_w, src_h) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if cmd.list_type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    cmd.recorded_ops.push(RecordedCmdOp::ResolveSubresource {
        dst_resource,
        dst_mip_level,
        dst_array_layer,
        src_resource,
        src_mip_level,
        src_array_layer,
    });
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_copy_memory(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let [dst_va, src_va, size_bytes, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if size_bytes == 0 {
        return com_ok(HRESULT_S_OK);
    }
    if dst_va == 0
        || src_va == 0
        || dst_va.checked_add(size_bytes).is_none()
        || src_va.checked_add(size_bytes).is_none()
    {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    cmd.recorded_ops.push(RecordedCmdOp::CopyMemoryVa {
        dst_va,
        src_va,
        size_bytes,
    });
    services.record_dx_metric(DxMetricKind::CopyBuffer, 1);
    services.record_dx_trace("CopyMemory", handle, dst_va, src_va, size_bytes);
    com_ok(HRESULT_S_OK)
}
