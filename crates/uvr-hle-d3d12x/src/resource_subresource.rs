// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::{GuestBuffer, read_slice, write_slice};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12Box, D3D12Range, D3D12ResourceDesc, align_up_u64,
    effective_mip_levels, format_block_extent, format_bytes_per_element,
};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG};
use crate::object_com::{com_err, com_ok};
use crate::resource_alloc::is_linear_texture_layout;
use crate::state::ResourceState;
use crate::uma_read::read_live_uma_bytes;

pub(crate) struct LinearSubresourceLayout {
    pub offset_bytes: u64,
    pub row_pitch: u64,
    pub slice_pitch: u64,
    pub size_bytes: u64,
    pub mip_w: u32,
    pub mip_h: u32,
    pub mip_d: u32,
    pub elem_cols: u64,
    pub elem_rows: u64,
    pub bpe: u64,
    pub block_w: u64,
    pub block_h: u64,
}

pub(crate) fn mip_dimensions(desc: &D3D12ResourceDesc, mip: u32) -> Option<(u32, u32, u32)> {
    let w = u32::try_from((desc.width.max(1) >> mip.min(63)).max(1)).ok()?;
    let h = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (desc.height.max(1) >> mip.min(31)).max(1)
    };
    let d = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(desc.depth_or_array_size.max(1)) >> mip.min(15)).max(1)
    } else {
        1
    };
    Some((w, h, d))
}

pub(crate) fn compute_linear_subresource_layout(
    desc: &D3D12ResourceDesc,
    target_mip: u32,
    target_layer: u32,
) -> Option<LinearSubresourceLayout> {
    let mips = effective_mip_levels(desc).max(1);
    let array_layers = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    };
    if target_mip >= mips || target_layer >= array_layers {
        return None;
    }
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let mut slice_cursor = 0u64;
    let mut target: Option<LinearSubresourceLayout> = None;
    for mip in 0..mips {
        let (mip_w, mip_h, mip_d) = mip_dimensions(desc, mip)?;
        let elem_cols = u64::from(mip_w).div_ceil(block_w);
        let elem_rows = u64::from(mip_h).div_ceil(block_h);
        let row_pitch = align_up_u64(
            elem_cols.checked_mul(bpe)?,
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        )?;
        let slice_pitch = row_pitch.checked_mul(elem_rows)?;
        let size_bytes = slice_pitch.checked_mul(u64::from(mip_d))?;
        if mip == target_mip {
            target = Some(LinearSubresourceLayout {
                offset_bytes: slice_cursor,
                row_pitch,
                slice_pitch,
                size_bytes,
                mip_w,
                mip_h,
                mip_d,
                elem_cols,
                elem_rows,
                bpe,
                block_w,
                block_h,
            });
        }
        slice_cursor = slice_cursor.checked_add(size_bytes)?;
    }
    let mut layout = target?;
    let layer_base = u64::from(target_layer).checked_mul(slice_cursor)?;
    layout.offset_bytes = layer_base.checked_add(layout.offset_bytes)?;
    Some(layout)
}

pub(crate) fn append_tight_linear_rows(
    sub: &LinearSubresourceLayout,
    slice: &[u8],
    bytes: &mut Vec<u8>,
) -> bool {
    let Some(raw_row) = sub
        .elem_cols
        .checked_mul(sub.bpe)
        .and_then(|v| usize::try_from(v).ok())
    else {
        return false;
    };
    let (Ok(pitch), Ok(slice_pitch), Ok(depth), Ok(rows)) = (
        usize::try_from(sub.row_pitch),
        usize::try_from(sub.slice_pitch),
        usize::try_from(sub.mip_d),
        usize::try_from(sub.elem_rows),
    ) else {
        return false;
    };
    for z in 0..depth {
        for y in 0..rows {
            let Some(row_start) = z
                .checked_mul(slice_pitch)
                .and_then(|zb| y.checked_mul(pitch).and_then(|yb| zb.checked_add(yb)))
            else {
                return false;
            };
            let Some(row) = row_start
                .checked_add(raw_row)
                .and_then(|end| slice.get(row_start..end))
            else {
                return false;
            };
            bytes.extend_from_slice(row);
        }
    }
    true
}

struct RowCopySpec {
    dst_base: u64,
    dst_row_pitch: u64,
    dst_slice_pitch: u64,
    src_row_pitch: u64,
    src_slice_pitch: u64,
    row_copy_bytes: u64,
    copy_rows: u64,
    copy_depth: u64,
}

fn copy_rows_into_resource(
    res: &mut ResourceState,
    src_data: &[u8],
    spec: &RowCopySpec,
) -> Result<(), D3D12XError> {
    let use_uma = res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0;
    if !use_uma && res.cpu_backing.is_none() {
        let len = usize::try_from(res.byte_size).map_err(|_| D3D12XError::OutOfMemory)?;
        res.cpu_backing = Some(GuestBuffer::new_zeroed(len)?);
    }
    let row_len = usize::try_from(spec.row_copy_bytes).map_err(|_| D3D12XError::InvalidArgument)?;
    for z in 0..spec.copy_depth {
        let src_z = z
            .checked_mul(spec.src_slice_pitch)
            .ok_or(D3D12XError::InvalidArgument)?;
        let dst_z = spec
            .dst_base
            .checked_add(
                z.checked_mul(spec.dst_slice_pitch)
                    .ok_or(D3D12XError::InvalidArgument)?,
            )
            .ok_or(D3D12XError::InvalidArgument)?;
        for y in 0..spec.copy_rows {
            let src_off_u64 = src_z
                .checked_add(
                    y.checked_mul(spec.src_row_pitch)
                        .ok_or(D3D12XError::InvalidArgument)?,
                )
                .ok_or(D3D12XError::InvalidArgument)?;
            let dst_off_u64 = dst_z
                .checked_add(
                    y.checked_mul(spec.dst_row_pitch)
                        .ok_or(D3D12XError::InvalidArgument)?,
                )
                .ok_or(D3D12XError::InvalidArgument)?;
            let src_off = usize::try_from(src_off_u64).map_err(|_| D3D12XError::InvalidArgument)?;
            let src_end = src_off
                .checked_add(row_len)
                .ok_or(D3D12XError::InvalidArgument)?;
            let row_bytes = src_data
                .get(src_off..src_end)
                .ok_or(D3D12XError::InvalidArgument)?;
            let dst_end = dst_off_u64
                .checked_add(spec.row_copy_bytes)
                .ok_or(D3D12XError::InvalidArgument)?;
            if dst_end > res.byte_size {
                return Err(D3D12XError::InvalidArgument);
            }
            if use_uma {
                let dst_addr = res
                    .gpu_va
                    .checked_add(dst_off_u64)
                    .ok_or(D3D12XError::InvalidArgument)?;
                // SAFETY: `is_uma_backed` image resource addresses live guest-mapped UMA memory spanning `res.byte_size` bytes at `res.gpu_va`, and `dst_off_u64 + row_copy_bytes <= res.byte_size`.
                unsafe { write_slice(dst_addr, row_bytes) }?;
            } else if let Some(backing) = res.cpu_backing.as_ref() {
                let dst_off =
                    usize::try_from(dst_off_u64).map_err(|_| D3D12XError::InvalidArgument)?;
                if !backing.write_at(dst_off, row_bytes) {
                    return Err(D3D12XError::InvalidArgument);
                }
            }
        }
    }
    Ok(())
}

fn resolve_write_box(
    dst_box: Option<D3D12Box>,
    layout: &LinearSubresourceLayout,
) -> Result<(u64, u64, u64, u64, u64, u64), D3D12XError> {
    match dst_box {
        Some(b) => {
            if b.right > layout.mip_w
                || b.bottom > layout.mip_h
                || b.back > layout.mip_d
                || !u64::from(b.left).is_multiple_of(layout.block_w)
                || !u64::from(b.top).is_multiple_of(layout.block_h)
            {
                return Err(D3D12XError::InvalidArgument);
            }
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
            Ok((
                u64::from(b.left) / layout.block_w,
                u64::from(b.top) / layout.block_h,
                u64::from(b.front),
                u64::from(w).div_ceil(layout.block_w),
                u64::from(h).div_ceil(layout.block_h),
                u64::from(d),
            ))
        }
        None => Ok((
            0,
            0,
            0,
            layout.elem_cols,
            layout.elem_rows,
            u64::from(layout.mip_d),
        )),
    }
}

pub(crate) fn write_image_subresource(
    res: &mut ResourceState,
    subresource: u32,
    dst_box: Option<D3D12Box>,
    src_ptr: u64,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> Result<bool, D3D12XError> {
    if !is_linear_texture_layout(&res.desc) {
        return Err(D3D12XError::InvalidArgument);
    }
    let mips = effective_mip_levels(&res.desc).max(1);
    let mip = subresource % mips;
    let array_layer = subresource / mips;
    let layout = compute_linear_subresource_layout(&res.desc, mip, array_layer)
        .ok_or(D3D12XError::InvalidArgument)?;

    let (box_x, box_y, box_z, copy_cols, copy_rows, copy_depth) =
        resolve_write_box(dst_box, &layout)?;

    if copy_cols == 0 || copy_rows == 0 || copy_depth == 0 {
        return Ok(false);
    }

    let raw_row_bytes = copy_cols
        .checked_mul(layout.bpe)
        .ok_or(D3D12XError::InvalidArgument)?;
    let eff_src_row_pitch = if src_row_pitch > 0 {
        u64::from(src_row_pitch)
    } else {
        raw_row_bytes
    };
    if eff_src_row_pitch < raw_row_bytes {
        return Err(D3D12XError::InvalidArgument);
    }
    let row_copy_bytes = raw_row_bytes;
    let eff_src_depth_pitch = if src_depth_pitch > 0 {
        u64::from(src_depth_pitch)
    } else {
        eff_src_row_pitch
            .checked_mul(copy_rows)
            .ok_or(D3D12XError::InvalidArgument)?
    };
    let last_slice = copy_depth
        .checked_sub(1)
        .and_then(|z| z.checked_mul(eff_src_depth_pitch))
        .ok_or(D3D12XError::InvalidArgument)?;
    let last_row = copy_rows
        .checked_sub(1)
        .and_then(|y| y.checked_mul(eff_src_row_pitch))
        .ok_or(D3D12XError::InvalidArgument)?;
    let src_total_u64 = last_slice
        .checked_add(last_row)
        .and_then(|v| v.checked_add(row_copy_bytes))
        .ok_or(D3D12XError::InvalidArgument)?;
    let src_total = usize::try_from(src_total_u64).map_err(|_| D3D12XError::OutOfMemory)?;

    // SAFETY: Caller passed `pSrcData` with at least `src_total` readable bytes for `WriteToSubresource`.
    let src_data = unsafe { read_slice(src_ptr, src_total) }?;

    let z_off = box_z
        .checked_mul(layout.slice_pitch)
        .ok_or(D3D12XError::InvalidArgument)?;
    let y_off = box_y
        .checked_mul(layout.row_pitch)
        .ok_or(D3D12XError::InvalidArgument)?;
    let x_off = box_x
        .checked_mul(layout.bpe)
        .ok_or(D3D12XError::InvalidArgument)?;
    let dst_base = layout
        .offset_bytes
        .checked_add(z_off)
        .and_then(|v| v.checked_add(y_off))
        .and_then(|v| v.checked_add(x_off))
        .ok_or(D3D12XError::InvalidArgument)?;

    let spec = RowCopySpec {
        dst_base,
        dst_row_pitch: layout.row_pitch,
        dst_slice_pitch: layout.slice_pitch,
        src_row_pitch: eff_src_row_pitch,
        src_slice_pitch: eff_src_depth_pitch,
        row_copy_bytes,
        copy_rows,
        copy_depth,
    };
    copy_rows_into_resource(res, &src_data, &spec)?;
    Ok(true)
}

pub(crate) fn write_buffer_subresource(
    res: &mut ResourceState,
    src_ptr: u64,
    src_row_pitch: u32,
) -> Result<Vec<u8>, D3D12XError> {
    let len = usize::try_from(res.byte_size).map_err(|_| D3D12XError::OutOfMemory)?;
    if res.cpu_backing.is_none() {
        res.cpu_backing = Some(GuestBuffer::new_zeroed(len)?);
    }
    let copy_len = usize::try_from(src_row_pitch).unwrap_or(len).min(len);
    // SAFETY: Caller passed `pSrcData` with at least `copy_len` readable bytes.
    let data = unsafe { read_slice(src_ptr, copy_len) }?;
    if let Some(backing) = res.cpu_backing.as_ref()
        && !backing.write_at(0, &data)
    {
        return Err(D3D12XError::InvalidArgument);
    }
    Ok(data)
}

pub(crate) type BufferUploadSlice = (BufferHandle, u64, Vec<u8>);

pub(crate) fn build_unmap_buffer_upload(
    res: &ResourceState,
    written_range: Option<D3D12Range>,
) -> Result<Option<BufferUploadSlice>, ComCallOutcome> {
    let Some(buf) = res.gpu_buffer else {
        return Ok(None);
    };
    if let Some(backing) = res.cpu_backing.as_ref() {
        let (begin, end) = match written_range {
            Some(r) if r.end > r.begin => {
                let Ok(b) = usize::try_from(r.begin) else {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                };
                let Ok(e) = usize::try_from(r.end) else {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                };
                if e > backing.len() {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                }
                (b, e)
            }
            Some(_) => (0, 0),
            None => (0, backing.len()),
        };
        if end <= begin {
            return Ok(None);
        }
        let Ok(offset_u64) = u64::try_from(begin) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        return Ok(backing
            .read_at(begin, end - begin)
            .map(|bytes| (buf, offset_u64, bytes)));
    }
    if res.is_uma_backed && res.gpu_va != 0 {
        let (begin_u64, end_u64) = match written_range {
            Some(r) if r.end > r.begin => (r.begin, r.end),
            Some(_) => (0, 0),
            None => (0, res.byte_size),
        };
        if end_u64 <= begin_u64 {
            return Ok(None);
        }
        let Some(src_addr) = res.gpu_va.checked_add(begin_u64) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        let Ok(len) = usize::try_from(end_u64 - begin_u64) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        return match read_live_uma_bytes(src_addr, len, None) {
            Ok(Some(bytes)) => Ok(Some((buf, begin_u64, bytes))),
            Ok(None) => Ok(None),
            Err(err) => Err(com_err(&err)),
        };
    }
    Ok(None)
}
