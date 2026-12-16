// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_aligned, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, CreatedComObject,
    RuntimeError, SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator, SymbolKey,
};

use crate::abi::{XG_DLL_NAME, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XgSubresourceTiling, XgTextureDesc};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, XgError};
use crate::layout::{ComputedTextureLayout, compute_texture_layout};
use crate::layout_abi::{
    compute_subresource_tiling, compute_surface_layout, compute_tiling_summary,
    detile_surface_subresource, map_xg_runtime_error, params_from_xg_desc, suggest_swizzle_mode,
    to_abi_layout,
};
use crate::subresource_copy::copy_subresource_raw;
use crate::swizzle::{prepare_subresource_copy, texel_element_offset_bytes};
use crate::tile_mode::TileMode;

const HANDLE_TAG_PREFIX: u64 = 0x5847_0000_0000_0000;

struct XgInner {
    next_handle: AtomicU64,
    computers: Mutex<HashMap<u64, Arc<ComputedTextureLayout>>>,
}

impl XgInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            computers: Mutex::new(HashMap::new()),
        }
    }

    fn alloc_handle(&self) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        HANDLE_TAG_PREFIX | (seq & 0x0000_FFFF_FFFF_FFFF)
    }

    fn lock_computers(
        &self,
    ) -> Result<MutexGuard<'_, HashMap<u64, Arc<ComputedTextureLayout>>>, XgError> {
        self.computers.lock().map_err(|_| XgError::StatePoisoned)
    }

    fn insert_computer(&self, layout: ComputedTextureLayout) -> Result<u64, XgError> {
        let mut computers = self.lock_computers()?;
        let layout = Arc::new(layout);
        let max_attempts = computers.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle();
            if let Entry::Vacant(vacant) = computers.entry(handle) {
                return Ok(*vacant.insert_entry(layout).key());
            }
            attempts += 1;
        }
        Err(XgError::Overflow)
    }

    fn get_computer(&self, handle: u64) -> Result<Arc<ComputedTextureLayout>, XgError> {
        let guard = self.lock_computers()?;
        guard
            .get(&handle)
            .map(Arc::clone)
            .ok_or(XgError::InvalidHandle)
    }
}

#[derive(Clone)]
pub struct XgModule {
    inner: Arc<XgInner>,
}

impl XgModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(XgInner::new()),
        }
    }

    fn create_texture_computer(&self, args: &[u64]) -> CallOutcome {
        let (Some(&desc_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
            return call_error(err.into());
        }

        // SAFETY: Unavoidable across the C FFI boundary because the guest `XgTextureDesc` pointer
        // arrives as a raw integer address. `read_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees `desc_ptr` points to an initialized
        // `XgTextureDesc` valid for this call.
        let desc = match unsafe { read_aligned::<XgTextureDesc>(desc_ptr) } {
            Ok(desc) => desc,
            Err(err) => return call_error(err.into()),
        };
        let params = match params_from_xg_desc(&desc) {
            Ok(params) => params,
            Err(err) => return call_error(err),
        };
        let mut computed = match compute_texture_layout(&params) {
            Ok(layout) => layout,
            Err(err) => return call_error(err),
        };
        computed.dimension = desc.dimension;
        let handle = match self.inner.insert_computer(computed) {
            Ok(handle) => handle,
            Err(err) => return call_error(err),
        };

        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::XgTextureComputer.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        }
    }

    fn suggest_swizzle(args: &[u64]) -> CallOutcome {
        let (Some(&desc_ptr), Some(&out_ptr)) = (args.first(), args.get(2)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u32>(out_ptr) {
            return call_error(err.into());
        }
        // SAFETY: Unavoidable across the C FFI boundary because the guest `XgTextureDesc` pointer
        // arrives as a raw integer address. `read_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees `desc_ptr` points to an initialized
        // `XgTextureDesc` valid for this call.
        let desc = match unsafe { read_aligned::<XgTextureDesc>(desc_ptr) } {
            Ok(desc) => desc,
            Err(err) => return call_error(err.into()),
        };
        let mode = match suggest_swizzle_mode(&desc) {
            Ok(mode) => mode,
            Err(err) => return call_error(err),
        };
        let layout_mode = XG_TEXTURE_LAYOUT_SWIZZLE_BASE | TileMode::from(mode).to_wire();
        // SAFETY: Unavoidable across the C FFI boundary because the guest output pointer arrives as
        // a raw integer address. `write_aligned` verifies non-null, alignment, and non-overflowing
        // bounds; the caller guarantees `out_ptr` points to writable `u32` storage for this call.
        if let Err(err) = unsafe { write_aligned::<u32>(out_ptr, layout_mode) } {
            return call_error(err.into());
        }
        call_hresult(HRESULT_S_OK)
    }

    fn get_resource_layout(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let layout = match self.inner.get_computer(handle) {
            Ok(layout) => layout,
            Err(err) => return com_error(err),
        };
        let abi_layout = match to_abi_layout(&layout) {
            Ok(abi_layout) => abi_layout,
            Err(err) => return com_error(err),
        };
        // SAFETY: Unavoidable across the COM FFI boundary because the guest output pointer arrives
        // as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees `out_ptr` points to writable
        // `XgResourceLayout` storage for this call.
        match unsafe { write_aligned(out_ptr, abi_layout) } {
            Ok(()) => com_hresult(HRESULT_S_OK),
            Err(err) => com_error(err.into()),
        }
    }

    fn get_mip_level_offset(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(plane), Some(mip)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
            return com_hresult(u64::MAX);
        };
        let layout = match self.inner.get_computer(handle) {
            Ok(layout) => layout,
            Err(err) => return com_offset_error(err),
        };
        match layout.mip_level_offset_bytes(plane, mip) {
            Ok(offset) => com_hresult(offset),
            Err(err) => com_offset_error(err),
        }
    }

    fn get_texel_element_offset(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(plane), Some(mip), Some(&x_raw), Some(y), Some(z), Some(sample)) = (
            arg_u32_at(args, 0),
            arg_u32_at(args, 1),
            args.get(2),
            arg_u32_at(args, 3),
            arg_u32_at(args, 4),
            arg_u32_at(args, 5),
        ) else {
            return com_hresult(u64::MAX);
        };
        let Ok(x) = u32::try_from(x_raw) else {
            return com_offset_error(XgError::OutOfBounds);
        };
        let layout = match self.inner.get_computer(handle) {
            Ok(layout) => layout,
            Err(err) => return com_offset_error(err),
        };
        match texel_element_offset_bytes(&layout, plane, mip, x, y, z, sample) {
            Ok(offset) => com_hresult(offset),
            Err(err) => com_offset_error(err),
        }
    }

    fn write_resource_tiling(&self, handle: u64, args: &[u64]) -> Result<(), XgError> {
        let layout = self.inner.get_computer(handle)?;
        let (total_tiles, packed_mip, tile_shape) = compute_tiling_summary(&layout)?;
        let num_tiles_ptr = args.first().copied().unwrap_or(0);
        let packed_mip_ptr = args.get(1).copied().unwrap_or(0);
        let tile_shape_ptr = args.get(2).copied().unwrap_or(0);
        let num_subres_ptr = args.get(3).copied().unwrap_or(0);
        let first_subres = arg_u32_at(args, 4).unwrap_or(0);
        let subres_tilings_ptr = args.get(5).copied().unwrap_or(0);

        if num_tiles_ptr != 0 {
            // SAFETY: Guest pointer arrives as raw integer; `write_aligned` validates non-null, alignment, and bounds for caller-owned `u32` output storage.
            unsafe { write_aligned::<u32>(num_tiles_ptr, total_tiles) }?;
        }
        if packed_mip_ptr != 0 {
            // SAFETY: Guest pointer arrives as raw integer; `write_aligned` validates non-null, alignment, and bounds for caller-owned `XgPackedMipInfo` storage.
            unsafe { write_aligned(packed_mip_ptr, packed_mip) }?;
        }
        if tile_shape_ptr != 0 {
            // SAFETY: Guest pointer arrives as raw integer; `write_aligned` validates non-null, alignment, and bounds for caller-owned `XgTileShape` storage.
            unsafe { write_aligned(tile_shape_ptr, tile_shape) }?;
        }
        if num_subres_ptr != 0 {
            // SAFETY: Guest in/out count pointer arrives as raw integer; `read_aligned` validates non-null, alignment, and bounds for caller-owned `u32` storage.
            let capacity = unsafe { read_aligned::<u32>(num_subres_ptr) }?;
            let plane_count = u32::try_from(layout.planes.len()).map_err(|_| XgError::Overflow)?;
            let total_subresources = layout
                .mip_levels
                .checked_mul(layout.array_layers)
                .and_then(|v| v.checked_mul(plane_count))
                .ok_or(XgError::Overflow)?;
            let available = total_subresources.saturating_sub(first_subres);
            let written = if subres_tilings_ptr != 0 {
                let count = capacity.min(available);
                let stride = u64::try_from(size_of::<XgSubresourceTiling>())
                    .map_err(|_| XgError::Overflow)?;
                let total_bytes = u64::from(count)
                    .checked_mul(stride)
                    .ok_or(XgError::Overflow)?;
                if subres_tilings_ptr.checked_add(total_bytes).is_none() {
                    return Err(XgError::Overflow);
                }
                for idx in 0..count {
                    let subresource = first_subres.checked_add(idx).ok_or(XgError::Overflow)?;
                    let tiling = compute_subresource_tiling(&layout, subresource)?;
                    let offset = u64::from(idx)
                        .checked_mul(stride)
                        .ok_or(XgError::Overflow)?;
                    let dst = subres_tilings_ptr
                        .checked_add(offset)
                        .ok_or(XgError::Overflow)?;
                    // SAFETY: Guest array pointer arrives as raw integer; `write_aligned` validates non-null, alignment, and bounds for caller-owned `XgSubresourceTiling` entries.
                    unsafe { write_aligned(dst, tiling) }?;
                }
                count
            } else {
                available
            };
            // SAFETY: Guest in/out count pointer arrives as raw integer; `write_aligned` validates non-null, alignment, and bounds for caller-owned `u32` storage.
            unsafe { write_aligned::<u32>(num_subres_ptr, written) }?;
        }
        Ok(())
    }

    fn get_layout_u64(
        &self,
        handle: u64,
        select: impl FnOnce(&ComputedTextureLayout) -> u64,
    ) -> ComCallOutcome {
        match self.inner.get_computer(handle) {
            Ok(layout) => com_hresult(select(&layout)),
            Err(err) => {
                report_error(&err);
                com_status(err.api_status(), 0)
            }
        }
    }

    fn get_resource_tiling(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        match self.write_resource_tiling(handle, args) {
            Ok(()) => com_hresult(0),
            Err(err) => {
                report_error(&err);
                com_status(err.api_status(), 0)
            }
        }
    }

    fn copy_subresource(&self, handle: u64, args: &[u64], into_tiled: bool) -> ComCallOutcome {
        let (
            Some(&dst_addr),
            Some(plane),
            Some(subresource),
            Some(&src_addr),
            Some(row_pitch_u32),
            Some(slice_pitch_u32),
        ) = (
            args.first(),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
            args.get(3),
            arg_u32_at(args, 4),
            arg_u32_at(args, 5),
        )
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let row_pitch = u64::from(row_pitch_u32);
        let slice_pitch = u64::from(slice_pitch_u32);
        let layout = match self.inner.get_computer(handle) {
            Ok(layout) => layout,
            Err(err) => return com_error(err),
        };
        let plan =
            match prepare_subresource_copy(&layout, plane, subresource, row_pitch, slice_pitch) {
                Ok(plan) => plan,
                Err(err) => return com_error(err),
            };

        // SAFETY: Unavoidable across the COM FFI boundary because guest source and destination
        // buffers arrive as raw integer addresses. `copy_subresource_raw` verifies non-null,
        // `isize::MAX` limits, non-overflowing ranges, source/destination disjointness, and
        // per-span bounds without creating whole-resource aliasing slices; the caller guarantees
        // readable source spans and exclusively writable destination spans for the target
        // subresource.
        let result =
            unsafe { copy_subresource_raw(&layout, plane, &plan, src_addr, dst_addr, into_tiled) };
        match result {
            Ok(()) => com_hresult(HRESULT_S_OK),
            Err(err) => com_error(err),
        }
    }
}

impl Default for XgModule {
    fn default() -> Self {
        Self::new()
    }
}

impl ApiModule for XgModule {
    fn dll_name(&self) -> &'static str {
        XG_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "XGCreateTextureComputer" => self.create_texture_computer(args),
            "XGSuggestSwizzleMode" => Self::suggest_swizzle(args),
            _ => call_not_impl(),
        }
    }
}

impl ComDispatcher for XgModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        ComInterfaceId::from_u32(iface_id) == Some(ComInterfaceId::XgTextureComputer)
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        if ComInterfaceId::from_u32(iface_id) != Some(ComInterfaceId::XgTextureComputer) {
            return com_not_impl();
        }
        match slot {
            2 => self.get_resource_layout(handle, args),
            3 => self.get_layout_u64(handle, |layout| layout.total_bytes),
            4 => self.get_layout_u64(handle, |layout| layout.base_alignment_bytes),
            5 => self.get_mip_level_offset(handle, args),
            6 => self.get_texel_element_offset(handle, args),
            7 | 11 => com_hresult(HRESULT_E_NOTIMPL),
            8 => self.copy_subresource(handle, args, true),
            9 => self.copy_subresource(handle, args, false),
            10 => self.get_resource_tiling(handle, args),
            _ => com_not_impl(),
        }
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        if ComInterfaceId::from_u32(iface_id) != Some(ComInterfaceId::XgTextureComputer) {
            return;
        }
        match self.inner.lock_computers() {
            Ok(mut computers) => {
                if let Some(removed) = computers.remove(&handle) {
                    drop(removed);
                }
            }
            Err(err) => report_error(&err),
        }
    }
}

impl SurfaceLayoutCalculator for XgModule {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError> {
        compute_surface_layout(desc).map_err(map_xg_runtime_error)
    }

    fn detile_subresource(
        &self,
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        linear_row_pitch: u64,
        linear_slice_pitch: u64,
    ) -> Result<(), RuntimeError> {
        detile_surface_subresource(
            desc,
            subresource,
            tiled_src,
            linear_dst,
            linear_row_pitch,
            linear_slice_pitch,
        )
        .map_err(map_xg_runtime_error)
    }
}

fn report_error(err: &XgError) {
    eprintln!("uvr-hle-xg: {err}");
}

const fn error_status(err: XgError) -> ApiStatus {
    match err {
        XgError::StatePoisoned => ApiStatus::Fault,
        _ => ApiStatus::Ok,
    }
}

fn call_error(err: XgError) -> CallOutcome {
    report_error(&err);
    call_status(error_status(err), err.to_hresult())
}

fn com_error(err: XgError) -> ComCallOutcome {
    report_error(&err);
    com_status(error_status(err), err.to_hresult())
}

fn com_offset_error(err: XgError) -> ComCallOutcome {
    report_error(&err);
    com_status(error_status(err), u64::MAX)
}

const fn call_hresult(return_value: u64) -> CallOutcome {
    call_status(ApiStatus::Ok, return_value)
}

const fn call_status(status: ApiStatus, return_value: u64) -> CallOutcome {
    CallOutcome {
        status,
        return_value,
        created_object: None,
    }
}

const fn call_not_impl() -> CallOutcome {
    call_status(ApiStatus::NotImplemented, HRESULT_E_NOTIMPL)
}

const fn com_hresult(return_value: u64) -> ComCallOutcome {
    com_status(ApiStatus::Ok, return_value)
}

const fn com_status(status: ApiStatus, return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status,
        return_value,
        created_object: None,
    }
}

const fn com_not_impl() -> ComCallOutcome {
    com_status(ApiStatus::NotImplemented, HRESULT_E_NOTIMPL)
}
