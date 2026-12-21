// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::GpuFeatureFlags;
use uvr_guest_mem::{
    arg_u32_at, read_u32, read_u64, read_unaligned, write_u32, write_u64, write_unaligned,
};
use uvr_runtime_core::{ComCallOutcome, SurfaceLayoutCalculator};

use crate::abi::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12Luid, D3D12PlacedSubresourceFootprint,
    D3D12ResourceAllocationInfo, D3D12ResourceDesc, D3D12ResourceDesc1, D3D12SubresourceFootprint,
    align_up_u64, custom_heap_properties, descriptor_increment_size, effective_mip_levels,
    format_block_dim, format_bytes_per_element,
};
use crate::error::{
    D3D12XError, HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH, HRESULT_E_INVALIDARG, HRESULT_S_OK,
};
use crate::object_com::{com_err, com_ok, write_sret};
use crate::resource_alloc::compute_resource_allocation_info_with_layout;
use crate::state::ObjectTables;
use crate::state_services::D3D12XServices;

pub(crate) fn try_invoke_stateless_device_slot(
    services: &D3D12XServices,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    match slot {
        7 => Some(com_ok(1)),
        15 => Some(handle_get_descriptor_increment_size(args)),
        25 | 56 | 68 | 108 => {
            let calc = services.surface_layout_calculator();
            Some(handle_get_resource_allocation_info(
                args,
                slot != 25,
                matches!(slot, 68 | 108),
                calc.as_deref(),
            ))
        }
        26 => Some(handle_get_custom_heap_properties(args)),
        34 | 35 | 37 | 40 | 46 | 50 | 65 | 71 | 74 | 78 | 79 | 111 | 130 => {
            Some(com_ok(HRESULT_S_OK))
        }
        38 | 72 | 112 => Some(handle_get_copyable_footprints(args)),
        57 | 67 => Some(com_ok(HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH)),
        81 => Some(handle_get_frame_statistics_x(args)),
        _ => None,
    }
}

pub fn handle_get_descriptor_increment_size(args: &[u64]) -> ComCallOutcome {
    let heap_type = arg_u32_at(args, 0).unwrap_or(0);
    com_ok(u64::from(descriptor_increment_size(heap_type)))
}

pub(crate) fn write_adapter_luid_sret(args: &[u64], luid: Option<D3D12Luid>) -> ComCallOutcome {
    let ret_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `LUID` via MSVC x64 `sret` ABI.
    unsafe { write_sret(ret_ptr, luid.unwrap_or_default()) }
}

pub fn handle_get_adapter_luid(tables: &ObjectTables, handle: u64, args: &[u64]) -> ComCallOutcome {
    write_adapter_luid_sret(args, tables.devices.get(&handle).map(|dev| dev.luid))
}

pub fn handle_get_custom_heap_properties(args: &[u64]) -> ComCallOutcome {
    let ret_ptr = args.first().copied().unwrap_or(0);
    let node_mask = arg_u32_at(args, 1).unwrap_or(1);
    let heap_type = arg_u32_at(args, 2).unwrap_or(1);
    let props = custom_heap_properties(heap_type, node_mask);
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_HEAP_PROPERTIES` via MSVC x64 `sret` ABI.
    unsafe { write_sret(ret_ptr, props) }
}

pub fn handle_get_resource_allocation_info(
    args: &[u64],
    with_info1: bool,
    use_desc1: bool,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> ComCallOutcome {
    let ret_ptr = args.first().copied().unwrap_or(0);
    let num_descs = arg_u32_at(args, 2).unwrap_or(0);
    let descs_ptr = args.get(3).copied().unwrap_or(0);
    let info1_ptr = if with_info1 {
        args.get(4).copied().unwrap_or(0)
    } else {
        0
    };

    let mut total_size = 0u64;
    let mut max_align = 0u64;
    let desc_stride_usize = if use_desc1 {
        size_of::<D3D12ResourceDesc1>()
    } else {
        size_of::<D3D12ResourceDesc>()
    };
    let Ok(desc_stride) = u64::try_from(desc_stride_usize) else {
        // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_ALLOCATION_INFO` via MSVC x64 `sret` ABI.
        return unsafe { write_sret(ret_ptr, D3D12ResourceAllocationInfo::default()) };
    };

    if num_descs > 0 && descs_ptr != 0 {
        for idx in 0..num_descs {
            let Some(addr) = u64::from(idx)
                .checked_mul(desc_stride)
                .and_then(|off| descs_ptr.checked_add(off))
            else {
                break;
            };
            let desc = if use_desc1 {
                // SAFETY: Caller guarantees `descs_ptr` points to `num_descs` readable `D3D12_RESOURCE_DESC1` items.
                let Ok(d1) = (unsafe { read_unaligned::<D3D12ResourceDesc1>(addr) }) else {
                    break;
                };
                d1.to_desc()
            } else {
                // SAFETY: Caller guarantees `descs_ptr` points to `num_descs` readable `D3D12_RESOURCE_DESC` items.
                let Ok(d0) = (unsafe { read_unaligned::<D3D12ResourceDesc>(addr) }) else {
                    break;
                };
                d0
            };
            let Some(alloc) = compute_resource_allocation_info_with_layout(&desc, layout_calc)
            else {
                let err_info = D3D12ResourceAllocationInfo {
                    size_in_bytes: u64::MAX,
                    alignment: 0,
                };
                // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_ALLOCATION_INFO` via MSVC x64 `sret` ABI.
                return unsafe { write_sret(ret_ptr, err_info) };
            };
            let Some(aligned_offset) = align_up_u64(total_size, alloc.alignment) else {
                let err_info = D3D12ResourceAllocationInfo {
                    size_in_bytes: u64::MAX,
                    alignment: 0,
                };
                // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_ALLOCATION_INFO` via MSVC x64 `sret` ABI.
                return unsafe { write_sret(ret_ptr, err_info) };
            };
            let Some(next_total) = aligned_offset.checked_add(alloc.size_in_bytes) else {
                let err_info = D3D12ResourceAllocationInfo {
                    size_in_bytes: u64::MAX,
                    alignment: 0,
                };
                // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_ALLOCATION_INFO` via MSVC x64 `sret` ABI.
                return unsafe { write_sret(ret_ptr, err_info) };
            };
            if info1_ptr != 0
                && let Some(i_addr) = u64::from(idx)
                    .checked_mul(24)
                    .and_then(|off| info1_ptr.checked_add(off))
            {
                let entry: [u64; 3] = [aligned_offset, alloc.alignment, alloc.size_in_bytes];
                // SAFETY: Caller guarantees `info1_ptr` has space for `num_descs` 24-byte `D3D12_RESOURCE_ALLOCATION_INFO1` entries.
                if unsafe { write_unaligned(i_addr, entry) }.is_err() {
                    break;
                }
            }
            total_size = next_total;
            max_align = max_align.max(alloc.alignment);
        }
    }

    let info = D3D12ResourceAllocationInfo {
        size_in_bytes: total_size,
        alignment: if max_align == 0 { 65_536 } else { max_align },
    };
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_ALLOCATION_INFO` via MSVC x64 `sret` ABI.
    unsafe { write_sret(ret_ptr, info) }
}

pub fn handle_check_feature_support(
    tables: &ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let feature = arg_u32_at(args, 0).unwrap_or(0);
    let data_ptr = args.get(1).copied().unwrap_or(0);
    let data_size = arg_u32_at(args, 2).unwrap_or(0);
    if data_ptr == 0 || data_size == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }

    let gpu_device = tables.gpu_device_for(handle);

    match feature {
        2 if data_size >= 24 => {
            // SAFETY: Caller passed `D3D12_FEATURE_DATA_FEATURE_LEVELS` (24 bytes).
            let count = unsafe { read_u32(data_ptr) }.unwrap_or(0);
            // SAFETY: `pFeatureLevelsRequested` is at offset 8 within `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
            let list_ptr = unsafe { read_u64(data_ptr + 8) }.unwrap_or(0);
            let mut best = 0xC000u32;
            if count > 0 && list_ptr != 0 {
                let mut found = 0u32;
                for idx in 0..count {
                    let Some(elem_addr) = u64::from(idx)
                        .checked_mul(4)
                        .and_then(|off| list_ptr.checked_add(off))
                    else {
                        break;
                    };
                    // SAFETY: Caller guarantees `list_ptr` points to `count` `D3D_FEATURE_LEVEL` (`u32`) values.
                    if let Ok(level) = unsafe { read_u32(elem_addr) }
                        && level <= 0xC100
                    {
                        found = found.max(level);
                    }
                }
                if found != 0 {
                    best = found;
                }
            }
            // SAFETY: `MaxSupportedFeatureLevel` is at offset 16 within `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
            if unsafe { write_u32(data_ptr + 16, best) }.is_err() {
                return com_ok(HRESULT_E_INVALIDARG);
            }
        }
        7 if data_size >= 4 => {
            // SAFETY: Caller passed `D3D12_FEATURE_DATA_ROOT_SIGNATURE` (4 bytes).
            let requested = unsafe { read_u32(data_ptr) }.unwrap_or(D3D_ROOT_SIGNATURE_VERSION_1_1);
            let supported = requested.min(D3D_ROOT_SIGNATURE_VERSION_1_1);
            // SAFETY: `HighestVersion` is a writable `u32` at offset 0.
            if unsafe { write_u32(data_ptr, supported) }.is_err() {
                return com_ok(HRESULT_E_INVALIDARG);
            }
        }
        12 if data_size >= 4 => {
            // SAFETY: Caller passed `D3D12_FEATURE_DATA_SHADER_MODEL` (4 bytes).
            let requested = unsafe { read_u32(data_ptr) }.unwrap_or(0x66);
            let supported = requested.min(0x66);
            // SAFETY: `HighestShaderModel` is a writable `u32` at offset 0.
            if unsafe { write_u32(data_ptr, supported) }.is_err() {
                return com_ok(HRESULT_E_INVALIDARG);
            }
        }
        18 if data_size >= 24 => {
            let (wave_ops, lane_min, lane_max) =
                gpu_device.as_ref().map_or((1u32, 32u32, 64u32), |d| {
                    let sg = d.capabilities().subgroup;
                    let min_s = sg.min_size.unwrap_or(sg.size).max(1);
                    let max_s = sg.max_size.unwrap_or(sg.size).max(min_s);
                    (1u32, min_s, max_s)
                });
            let data: [u32; 6] = [wave_ops, lane_min, lane_max, lane_max, 0, 1];
            // SAFETY: Caller passed at least 24 writable bytes for `D3D12_FEATURE_DATA_D3D12_OPTIONS1`.
            if unsafe { write_unaligned(data_ptr, data) }.is_err() {
                return com_ok(HRESULT_E_INVALIDARG);
            }
        }
        27 if data_size >= 16 => {
            let mesh_tier = gpu_device.as_ref().map_or(0u32, |d| {
                u32::from(
                    d.capabilities()
                        .features
                        .contains(GpuFeatureFlags::MESH_SHADERS | GpuFeatureFlags::TASK_SHADERS),
                ) * 10
            });
            let data: [u32; 4] = [mesh_tier, 0, 0, 0];
            // SAFETY: Caller passed at least 16 writable bytes for `D3D12_FEATURE_DATA_D3D12_OPTIONS7`.
            if unsafe { write_unaligned(data_ptr, data) }.is_err() {
                return com_ok(HRESULT_E_INVALIDARG);
            }
        }
        _ => {}
    }
    com_ok(HRESULT_S_OK)
}

#[derive(Clone, Copy)]
struct FootprintOutputPtrs {
    layouts: u64,
    num_rows: u64,
    row_size: u64,
}

/// # Safety
///
/// Any non-null output pointer in `out` must have writable capacity for entry `idx`.
unsafe fn write_subresource_footprint_outputs(
    idx: u32,
    layout_stride: u64,
    out: FootprintOutputPtrs,
    fp: D3D12PlacedSubresourceFootprint,
    height_u32: u32,
    unaligned_row: u64,
) -> bool {
    if out.layouts != 0 {
        let Some(dst_addr) = u64::from(idx)
            .checked_mul(layout_stride)
            .and_then(|off| out.layouts.checked_add(off))
        else {
            return false;
        };
        // SAFETY: Caller guarantees `layouts` has space for entry `idx`.
        if unsafe { write_unaligned(dst_addr, fp) }.is_err() {
            return false;
        }
    }
    if out.num_rows != 0 {
        let Some(dst_addr) = u64::from(idx)
            .checked_mul(4)
            .and_then(|off| out.num_rows.checked_add(off))
        else {
            return false;
        };
        // SAFETY: Caller guarantees `num_rows` has space for entry `idx`.
        if unsafe { write_u32(dst_addr, height_u32) }.is_err() {
            return false;
        }
    }
    if out.row_size != 0 {
        let Some(dst_addr) = u64::from(idx)
            .checked_mul(8)
            .and_then(|off| out.row_size.checked_add(off))
        else {
            return false;
        };
        // SAFETY: Caller guarantees `row_size` has space for entry `idx`.
        if unsafe { write_u64(dst_addr, unaligned_row) }.is_err() {
            return false;
        }
    }
    true
}

pub fn handle_get_copyable_footprints(args: &[u64]) -> ComCallOutcome {
    let desc_ptr = args.first().copied().unwrap_or(0);
    let first_sub = arg_u32_at(args, 1).unwrap_or(0);
    let num_sub = arg_u32_at(args, 2).unwrap_or(0);
    let base_offset = args.get(3).copied().unwrap_or(0);
    let out_ptrs = FootprintOutputPtrs {
        layouts: args.get(4).copied().unwrap_or(0),
        num_rows: args.get(5).copied().unwrap_or(0),
        row_size: args.get(6).copied().unwrap_or(0),
    };
    let total_bytes_ptr = args.get(7).copied().unwrap_or(0);

    if desc_ptr == 0 {
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_RESOURCE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_S_OK);
    };

    let (bpe, block) = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        (1u64, 1u64)
    } else {
        (
            format_bytes_per_element(desc.format),
            format_block_dim(desc.format),
        )
    };
    let mip_levels = effective_mip_levels(&desc);
    let mut offset = base_offset;
    let layout_stride = u64::try_from(size_of::<D3D12PlacedSubresourceFootprint>()).unwrap_or(32);

    for idx in 0..num_sub {
        let sub = first_sub.saturating_add(idx);
        let mip = sub % mip_levels;
        let width_u64 = (desc.width.max(1) >> mip.min(63)).max(1);
        let height_u32 = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            1
        } else {
            (desc.height.max(1) >> mip.min(31)).max(1)
        };
        let depth_u32 = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            (u32::from(desc.depth_or_array_size.max(1)) >> mip.min(31)).max(1)
        } else {
            1
        };
        let blocks_w = width_u64.div_ceil(block);
        let num_rows = u32::try_from(u64::from(height_u32).div_ceil(block)).unwrap_or(u32::MAX);
        let unaligned_row = blocks_w.saturating_mul(bpe);
        let aligned_row = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            unaligned_row
        } else {
            align_up_u64(unaligned_row, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT).unwrap_or(unaligned_row)
        };
        let aligned_off =
            align_up_u64(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT).unwrap_or(offset);
        let fp = D3D12PlacedSubresourceFootprint {
            offset: aligned_off,
            footprint: D3D12SubresourceFootprint {
                format: desc.format,
                width: u32::try_from(width_u64).unwrap_or(u32::MAX),
                height: height_u32,
                depth: depth_u32,
                row_pitch: u32::try_from(aligned_row).unwrap_or(u32::MAX),
            },
            pad0: 0,
        };
        // SAFETY: Caller guarantees non-null output arrays hold at least `num_sub` entries.
        if !unsafe {
            write_subresource_footprint_outputs(
                idx,
                layout_stride,
                out_ptrs,
                fp,
                num_rows,
                unaligned_row,
            )
        } {
            break;
        }
        let sub_bytes = aligned_row
            .saturating_mul(u64::from(num_rows))
            .saturating_mul(u64::from(depth_u32));
        offset = aligned_off.saturating_add(sub_bytes);
    }

    if total_bytes_ptr != 0 {
        let total = offset.saturating_sub(base_offset);
        // SAFETY: Caller passed non-null `pTotalBytes` (`UINT64 *`).
        if unsafe { write_u64(total_bytes_ptr, total) }.is_err() {
            return com_ok(HRESULT_E_INVALIDARG);
        }
    }
    com_ok(HRESULT_S_OK)
}

pub fn handle_wait_frame_event_x(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        });
    };
    let token = dev.next_frame_token;
    dev.next_frame_token = token.wrapping_add(1).max(1);
    let out_ptr = args.get(4).copied().unwrap_or(0);
    if out_ptr != 0 {
        // SAFETY: Caller passed non-null `pFrameToken` pointing to a 64-bit frame pipeline token out-slot.
        if unsafe { write_u64(out_ptr, token) }.is_err() {
            return com_ok(HRESULT_E_INVALIDARG);
        }
    }
    com_ok(HRESULT_S_OK)
}

pub fn handle_get_frame_statistics_x(args: &[u64]) -> ComCallOutcome {
    let count_ptr = args.get(2).copied().unwrap_or(0);
    if count_ptr != 0 {
        // SAFETY: Caller passed non-null `pCount` (`UINT *`).
        if unsafe { write_u32(count_ptr, 0) }.is_err() {
            return com_ok(HRESULT_E_INVALIDARG);
        }
    }
    com_ok(HRESULT_S_OK)
}
