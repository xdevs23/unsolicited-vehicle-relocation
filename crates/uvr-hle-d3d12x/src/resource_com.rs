// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::{
    GuestBuffer, arg_u32_at, read_unaligned, write_slice, write_u32, write_u64, write_unaligned,
};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12Box, D3D12Range, D3D12ResourceDesc, D3D12ResourceDesc1,
};
use crate::error::{
    D3D12XError, HRESULT_DXGI_ERROR_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_E_POINTER,
    HRESULT_S_OK,
};
use crate::guids::RESOURCE_IIDS;
use crate::object_com::{
    ObjectSlotTarget, com_err, com_not_impl, com_ok, handle_object_slot, write_sret,
};
use crate::queue_flush::bump_buffer_dirty_generation;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::resource_subresource::{write_buffer_subresource, write_image_subresource};
use crate::state::{D3D12XInner, ResourceState};
use crate::uma_image_sync::mark_cpu_dirty_image;
use crate::uma_read::read_live_uma_bytes;

pub fn invoke_resource(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(slot, 0 | 3..=7) {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(res) = tables.resources.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        if let Some(outcome) = handle_object_slot(
            inner,
            &mut res.meta,
            &ObjectSlotTarget {
                iface: ComInterfaceId::D3D12Resource,
                handle,
                supported_iids: RESOURCE_IIDS,
                parent_device_handle: Some(res.device_handle),
            },
            slot,
            args,
        ) {
            return outcome;
        }
    }

    match slot {
        8 => resource_map(inner, handle, args),
        9 => resource_unmap(inner, handle, args),
        10 => resource_get_desc(inner, handle, args),
        11 => resource_get_gpu_va(inner, handle),
        12 => resource_write_subresource(inner, handle, args),
        13 => resource_read_subresource(inner, handle, args),
        14 => resource_get_heap_properties(inner, handle, args),
        15 => resource_get_protected_session(args),
        16 => resource_get_desc1(inner, handle, args),
        _ => com_not_impl(),
    }
}

fn resource_map(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let pp_data = args.get(2).copied().unwrap_or(0);
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(res) = tables.resources.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let is_uma_placed = res.is_uma_backed && res.gpu_va != 0;
    if !is_uma_placed
        && (res.heap_props.heap_type == D3D12_HEAP_TYPE_DEFAULT
            || (res.heap_props.heap_type == D3D12_HEAP_TYPE_CUSTOM
                && res.heap_props.cpu_page_property == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE))
    {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let Some(next_map_count) = res.map_count.checked_add(1) else {
        return com_err(&D3D12XError::OutOfMemory);
    };
    let mapped_addr = if is_uma_placed {
        res.gpu_va
    } else {
        let Ok(len) = usize::try_from(res.byte_size) else {
            return com_err(&D3D12XError::OutOfMemory);
        };
        if res.cpu_backing.is_none() {
            match GuestBuffer::new_zeroed(len) {
                Ok(buf) => res.cpu_backing = Some(buf),
                Err(err) => return com_err(&D3D12XError::from(err)),
            }
        }
        res.cpu_backing.as_ref().map_or(0, GuestBuffer::addr)
    };
    if pp_data != 0 {
        // SAFETY: Caller passed `ppData` (`void **`) to receive mapped CPU pointer.
        if unsafe { write_u64(pp_data, mapped_addr) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
    }
    res.map_count = next_map_count;
    com_ok(HRESULT_S_OK)
}

type BufferUploadSlice = (BufferHandle, u64, Vec<u8>);

fn build_unmap_buffer_upload(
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

fn resource_unmap(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let written_range_ptr = args.get(1).copied().unwrap_or(0);
    let written_range = if written_range_ptr != 0 {
        // SAFETY: Caller passed optional `const D3D12_RANGE *` for `Unmap`.
        let Ok(range) = (unsafe { read_unaligned::<D3D12Range>(written_range_ptr) }) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        Some(range)
    } else {
        None
    };

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let needs_buffer_materialize = match tables.resources.get(&handle) {
        None => return com_err(&D3D12XError::UnknownHandle { handle }),
        Some(res) if res.map_count == 0 => return com_ok(HRESULT_E_INVALIDARG),
        Some(res) if written_range.is_some_and(|r| r.end < r.begin || r.end > res.byte_size) => {
            return com_ok(HRESULT_E_INVALIDARG);
        }
        Some(res) => {
            res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                && res.gpu_buffer.is_none()
                && res.gpu_device.is_some()
                && !res.backing_flags.backing_failed()
                && written_range.is_none_or(|r| r.end > r.begin)
        }
    };
    if needs_buffer_materialize {
        drop(tables);
        if let Err(err) = ensure_resource_backing_gpu(inner, handle) {
            return com_err(&err);
        }
        tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
    }

    let upload_job = {
        let Some(res) = tables.resources.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let Some(next_map_count) = res.map_count.checked_sub(1) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        let is_image = res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
        let dirty_image = res.gpu_image.map(|img| (res.device_handle, img));
        let dirty_buffer = (!is_image)
            .then(|| res.gpu_buffer.map(|buf| (res.device_handle, buf)))
            .flatten();
        let gpu_device = res.gpu_device.clone();
        let slice_job = match build_unmap_buffer_upload(res, written_range) {
            Ok(job) => job,
            Err(outcome) => return outcome,
        };
        res.map_count = next_map_count;
        if is_image && dirty_image.is_none() && written_range.is_none_or(|r| r.end > r.begin) {
            res.backing_flags.set_pending_cpu_image_dirty();
        }
        if let Some((dev_handle, buf)) = dirty_buffer
            && written_range.is_none_or(|r| r.end > r.begin)
        {
            bump_buffer_dirty_generation(&mut tables, dev_handle, buf);
        }
        if let Some((dev_handle, img)) = dirty_image {
            let is_gpu_written = tables
                .devices
                .get(&dev_handle)
                .and_then(|dev| dev.image_sync.get(&img))
                .is_some_and(|sync| sync.gpu_written);
            let should_mark_dirty = if is_gpu_written {
                written_range.is_some_and(|r| r.end > r.begin)
            } else {
                written_range.is_none_or(|r| r.end > r.begin)
            };
            if should_mark_dirty {
                mark_cpu_dirty_image(&mut tables, dev_handle, img);
            }
        }
        drop(tables);
        gpu_device.zip(slice_job)
    };

    if let Some((gpu_device, (buf_handle, offset, bytes))) = upload_job
        && let Err(outcome) =
            upload_buffer_bytes(inner, gpu_device.as_ref(), buf_handle, offset, &bytes)
    {
        return outcome;
    }
    com_ok(HRESULT_S_OK)
}

fn upload_buffer_bytes(
    inner: &D3D12XInner,
    gdev: &dyn uvr_gfx_core::GraphicsDevice,
    gbuf: BufferHandle,
    offset: u64,
    bytes: &[u8],
) -> Result<(), ComCallOutcome> {
    if bytes.is_empty() {
        return Ok(());
    }
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if let Err(err) = gdev.upload_buffer(gbuf, offset, bytes) {
        return Err(com_err(&D3D12XError::from(err)));
    }
    inner.record_dx_metric(DxMetricKind::UmaUpload, 1);
    inner.record_dx_metric(DxMetricKind::UmaUploadBytes, byte_len);
    Ok(())
}

fn read_resource_desc(inner: &D3D12XInner, handle: u64, label: &str) -> D3D12ResourceDesc {
    match inner.lock_tables() {
        Ok(tables) => tables
            .resources
            .get(&handle)
            .map_or_else(D3D12ResourceDesc::default, |res| res.desc),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: {label} error: {err}");
            D3D12ResourceDesc::default()
        }
    }
}

fn resource_get_desc(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let desc = read_resource_desc(inner, handle, "ID3D12Resource::GetDesc");
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_DESC` via MSVC x64 `sret` ABI.
    unsafe { write_sret(args.first().copied().unwrap_or(0), desc) }
}

fn resource_get_desc1(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let desc1 = D3D12ResourceDesc1::from_desc(read_resource_desc(
        inner,
        handle,
        "ID3D12Resource2::GetDesc1",
    ));
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_DESC1` via MSVC x64 `sret` ABI.
    unsafe { write_sret(args.first().copied().unwrap_or(0), desc1) }
}

fn resource_get_protected_session(args: &[u64]) -> ComCallOutcome {
    let out_ptr = args.get(1).copied().unwrap_or(0);
    if out_ptr != 0 {
        // SAFETY: Caller passed non-null `ppProtectedSession` (`void **`).
        if unsafe { write_u64(out_ptr, 0) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
    }
    com_ok(HRESULT_DXGI_ERROR_NOT_FOUND)
}

fn resource_get_gpu_va(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let va = tables.resources.get(&handle).map_or(0, |r| r.gpu_va);
    com_ok(va)
}

fn resource_write_subresource(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let subresource = arg_u32_at(args, 0).unwrap_or(0);
    let dst_box_ptr = args.get(1).copied().unwrap_or(0);
    let src_ptr = args.get(2).copied().unwrap_or(0);
    let src_row_pitch = arg_u32_at(args, 3).unwrap_or(0);
    let src_depth_pitch = arg_u32_at(args, 4).unwrap_or(0);
    if src_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let dst_box = if dst_box_ptr != 0 {
        // SAFETY: Caller passed optional `const D3D12_BOX *` for `WriteToSubresource`.
        let Ok(b) = (unsafe { read_unaligned::<D3D12Box>(dst_box_ptr) }) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        Some(b)
    } else {
        None
    };
    let (byte_size, gpu_device, gpu_buffer, needs_materialize) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(res) = tables.resources.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        if res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            let dev_handle = res.device_handle;
            let existing_img = res.gpu_image;
            let wrote = match write_image_subresource(
                res,
                subresource,
                dst_box,
                src_ptr,
                src_row_pitch,
                src_depth_pitch,
            ) {
                Ok(wrote) => wrote,
                Err(D3D12XError::InvalidArgument) => return com_ok(HRESULT_E_INVALIDARG),
                Err(err) => return com_err(&err),
            };
            if wrote {
                if let Some(img) = existing_img {
                    mark_cpu_dirty_image(&mut tables, dev_handle, img);
                } else {
                    res.backing_flags.set_pending_cpu_image_dirty();
                }
            }
            return com_ok(HRESULT_S_OK);
        }
        let data = match write_buffer_subresource(res, src_ptr, src_row_pitch) {
            Ok(data) => data,
            Err(D3D12XError::InvalidArgument) => return com_ok(HRESULT_E_INVALIDARG),
            Err(err) => return com_err(&err),
        };
        let dev_handle = res.device_handle;
        let existing_buf = res.gpu_buffer;
        let gpu_dev = res.gpu_device.clone();
        let needs_materialize = !data.is_empty()
            && existing_buf.is_none()
            && gpu_dev.is_some()
            && !res.backing_flags.backing_failed();
        if !data.is_empty()
            && let Some(buf) = existing_buf
        {
            bump_buffer_dirty_generation(&mut tables, dev_handle, buf);
        }
        (data, gpu_dev, existing_buf, needs_materialize)
    };
    let (gpu_device, gpu_buffer) = if needs_materialize {
        if let Err(err) = ensure_resource_backing_gpu(inner, handle) {
            return com_err(&err);
        }
        let tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        tables
            .resources
            .get(&handle)
            .map_or((None, None), |res| (res.gpu_device.clone(), res.gpu_buffer))
    } else {
        (gpu_device, gpu_buffer)
    };
    if let (Some(gdev), Some(gbuf)) = (gpu_device, gpu_buffer)
        && let Err(outcome) = upload_buffer_bytes(inner, gdev.as_ref(), gbuf, 0, &byte_size)
    {
        return outcome;
    }
    com_ok(HRESULT_S_OK)
}

fn resource_read_subresource(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let dst_ptr = args.first().copied().unwrap_or(0);
    let dst_row_pitch = arg_u32_at(args, 1).unwrap_or(0);
    if dst_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let data = {
        let tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(res) = tables.resources.get(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let Ok(len) = usize::try_from(res.byte_size) else {
            return com_err(&D3D12XError::OutOfMemory);
        };
        let copy_len = usize::try_from(dst_row_pitch).unwrap_or(len).min(len);
        if let Some(backing) = res.cpu_backing.as_ref() {
            backing.read_at(0, copy_len).unwrap_or_default()
        } else {
            vec![0u8; copy_len]
        }
    };
    // SAFETY: Caller passed `pDstData` with at least `data.len()` writable bytes.
    if unsafe { write_slice(dst_ptr, &data) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_S_OK)
}

fn resource_get_heap_properties(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let props_ptr = args.first().copied().unwrap_or(0);
    let flags_ptr = args.get(1).copied().unwrap_or(0);
    let (props, flags) = {
        let tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(res) = tables.resources.get(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        (res.heap_props, res.heap_flags)
    };
    if props_ptr != 0 {
        // SAFETY: Caller passed non-null `pHeapProperties` (`D3D12_HEAP_PROPERTIES *`).
        if unsafe { write_unaligned(props_ptr, props) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
    }
    if flags_ptr != 0 {
        // SAFETY: Caller passed non-null `pHeapFlags` (`D3D12_HEAP_FLAGS *`).
        if unsafe { write_u32(flags_ptr, flags) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
    }
    com_ok(HRESULT_S_OK)
}
