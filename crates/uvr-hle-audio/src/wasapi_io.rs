// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    Guid, read_bytes, validate_ptr_alignment, write_aligned, write_bytes, write_slice,
};
use uvr_runtime_core::{
    ApiStatus, AudioBackend, CallOutcome, ComCallOutcome, ComCallbackRequest, ComInvokeContext,
    ComInvokeOutcome, CreatedComObject, OUTPUT_CHANNELS,
};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL, HRESULT_S_OK,
    report_error,
};
use crate::wasapi_abi::{
    WAVE_FORMAT_EXTENSIBLE, WAVEFORMATEX_WIRE_SIZE, WAVEFORMATEXTENSIBLE_CB_SIZE,
    WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET, WaveFormatWire,
};
use crate::wasapi_guids::IID_IUNKNOWN;

/// # Safety
///
/// `ptr` must be 0 or point to at least 16 initialized readable bytes for this call.
pub(crate) unsafe fn read_guid(ptr: u64) -> Result<Guid, AudioError> {
    // SAFETY: Unavoidable across the COM FFI boundary because `REFIID`/`REFCLSID` arrives as a raw
    // integer address. `read_bytes::<16>` validates non-null and non-overflowing address range,
    // and the caller guarantees 16 initialized readable bytes at `ptr`.
    let bytes = unsafe { read_bytes::<16>(ptr) }.map_err(AudioError::from)?;
    Ok(Guid::from_le_bytes(&bytes))
}

/// # Safety
///
/// `fmt_ptr` must be 0 or point to a valid initialized `WAVEFORMATEX` (18 readable bytes), and
/// when `wFormatTag == WAVE_FORMAT_EXTENSIBLE && cbSize >= 22`, to a full 40-byte
/// `WAVEFORMATEXTENSIBLE` readable for this call.
pub(crate) unsafe fn read_wave_format(
    fmt_ptr: u64,
) -> Result<(WaveFormatWire, Option<Guid>), AudioError> {
    // SAFETY: Unavoidable across the COM FFI boundary because `WAVEFORMATEX*` arrives as a raw
    // integer address. `read_bytes::<18>` validates non-null and non-overflowing address range,
    // and the caller guarantees 18 readable bytes at `fmt_ptr`.
    let raw = unsafe { read_bytes::<WAVEFORMATEX_WIRE_SIZE>(fmt_ptr) }.map_err(AudioError::from)?;
    let wfx = WaveFormatWire::from_le_bytes(raw);
    let subformat = if wfx.format_tag == WAVE_FORMAT_EXTENSIBLE
        && wfx.cb_size >= WAVEFORMATEXTENSIBLE_CB_SIZE
    {
        let sub_ptr = fmt_ptr
            .checked_add(WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET)
            .ok_or(AudioError::Overflow)?;
        // SAFETY: Caller guarantees a full 40-byte `WAVEFORMATEXTENSIBLE` when `cbSize >= 22`, so `sub_ptr` has 16 readable bytes.
        Some(unsafe { read_guid(sub_ptr) }?)
    } else {
        None
    };
    Ok((wfx, subformat))
}

/// # Safety
///
/// `ptr` must be 0 or an 8-byte aligned pointer to writable `u64` storage owned by the caller.
pub(crate) unsafe fn write_zero_u64(ptr: u64) {
    // SAFETY: `write_aligned::<u64>` validates non-null, alignment, and non-overflowing range, and caller guarantees writable `u64` storage when non-null.
    if let Err(err) = unsafe { write_aligned::<u64>(ptr, 0) } {
        report_error(&AudioError::from(err));
    }
}

/// # Safety
///
/// `ptr` must be 0 or a 4-byte aligned pointer to writable `u32` storage owned by the caller.
pub(crate) unsafe fn write_u32_outcome(ptr: u64, val: u32) -> ComCallOutcome {
    // SAFETY: Unavoidable across the COM FFI boundary; `write_aligned` validates non-null, alignment, and non-overflowing range, and caller guarantees writable `u32` storage.
    match unsafe { write_aligned::<u32>(ptr, val) } {
        Ok(()) => com_hresult(HRESULT_S_OK),
        Err(err) => com_error(&AudioError::from(err)),
    }
}

/// # Safety
///
/// `ptr` must be 0 or an 8-byte aligned pointer to writable `u64` storage owned by the caller.
pub(crate) unsafe fn write_u64_outcome(ptr: u64, val: u64) -> ComCallOutcome {
    // SAFETY: Unavoidable across the COM FFI boundary; `write_aligned` validates non-null, alignment, and non-overflowing range, and caller guarantees writable `u64` storage.
    match unsafe { write_aligned::<u64>(ptr, val) } {
        Ok(()) => com_hresult(HRESULT_S_OK),
        Err(err) => com_error(&AudioError::from(err)),
    }
}

/// # Safety
///
/// `ptr` must be 0 or point to at least `N` writable bytes owned by the caller for this call.
pub(crate) unsafe fn write_bytes_outcome<const N: usize>(
    ptr: u64,
    bytes: &[u8; N],
) -> ComCallOutcome {
    // SAFETY: Unavoidable across the COM FFI boundary; `write_bytes` validates non-null and non-overflowing address range, and caller guarantees `N` writable bytes.
    match unsafe { write_bytes(ptr, bytes) } {
        Ok(()) => com_hresult(HRESULT_S_OK),
        Err(err) => com_error(&AudioError::from(err)),
    }
}

pub(crate) enum ComTaskAllocStep {
    Request(ComInvokeOutcome),
    Allocated(u64),
    OutOfMemory,
}

/// # Safety
///
/// When `ctx.com_alloc_result` is `Some(ptr)` with `ptr != 0`, `ptr` must point to at least
/// `payload.len()` writable bytes allocated by `CoTaskMemAlloc`.
pub(crate) unsafe fn step_com_task_alloc(
    payload: &[u8],
    ctx: ComInvokeContext,
) -> Result<ComTaskAllocStep, AudioError> {
    let Some(alloc_ptr) = ctx.com_alloc_result else {
        let size = u64::try_from(payload.len()).map_err(|_| AudioError::Overflow)?;
        return Ok(ComTaskAllocStep::Request(ComInvokeOutcome::Callback(
            ComCallbackRequest::AllocateComTaskMemory { size },
        )));
    };
    if alloc_ptr == 0 {
        return Ok(ComTaskAllocStep::OutOfMemory);
    }
    // SAFETY: `write_slice` validates non-null and non-overflowing address range, and caller guarantees `alloc_ptr` points to `payload.len()` writable `CoTaskMemAlloc` bytes.
    unsafe { write_slice(alloc_ptr, payload) }.map_err(AudioError::from)?;
    Ok(ComTaskAllocStep::Allocated(alloc_ptr))
}

/// # Safety
///
/// `args[0]` (`riid_ptr`) must be 0 or point to 16 readable bytes, and `args[1]` (`ppv_ptr`) must
/// be 0 or an 8-byte aligned pointer to writable `u64` storage owned by the caller.
pub(crate) unsafe fn query_simple_interface(
    exists: bool,
    iface: ComInterfaceId,
    handle: u64,
    accepted: &[Guid],
    args: &[u64],
) -> ComCallOutcome {
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
        return com_error(&AudioError::from(err));
    }
    if !exists {
        // SAFETY: `ppv_ptr` was validated above and caller guarantees writable `u64` storage.
        unsafe { write_zero_u64(ppv_ptr) };
        return com_error(&AudioError::InvalidHandle);
    }
    // SAFETY: Caller guarantees `riid_ptr` is 0 or points to 16 readable bytes.
    let riid = match unsafe { read_guid(riid_ptr) } {
        Ok(guid) => guid,
        Err(err) => {
            // SAFETY: `ppv_ptr` was validated above and caller guarantees writable `u64` storage.
            unsafe { write_zero_u64(ppv_ptr) };
            return com_error(&err);
        }
    };
    if riid == IID_IUNKNOWN || accepted.contains(&riid) {
        return com_created(iface, handle, 1);
    }
    // SAFETY: `ppv_ptr` was validated above and caller guarantees writable `u64` storage.
    unsafe { write_zero_u64(ppv_ptr) };
    com_hresult(HRESULT_E_NOINTERFACE)
}

static LOGGED_FIRST_NON_SILENT_PACKET: AtomicBool = AtomicBool::new(false);

pub(crate) fn submit_voice_stereo_48k_f32(
    backend: &dyn AudioBackend,
    voice_id: u64,
    stereo_f32: &[f32],
) {
    let channels = usize::from(OUTPUT_CHANNELS);
    let usable = stereo_f32.len() - (stereo_f32.len() % channels);
    let frames = usable / channels;
    if frames == 0 {
        return;
    }
    let mut has_signal = false;
    let mut clamped = Vec::with_capacity(usable);
    for &sample in &stereo_f32[..usable] {
        let value = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if value != 0.0 {
            has_signal = true;
        }
        clamped.push(value);
    }
    if has_signal
        && LOGGED_FIRST_NON_SILENT_PACKET
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        eprintln!(
            "uvr-hle-audio: first non-silent WASAPI/SpatialAudio packet submitted (voice=0x{voice_id:x}, frames={frames})"
        );
    }
    if let Err(err) = backend.submit_voice_frames(voice_id, &clamped) {
        eprintln!("uvr-hle-audio: WASAPI audio backend submit failed: {err}");
    }
}

pub(crate) const fn completed(outcome: ComCallOutcome) -> ComInvokeOutcome {
    ComInvokeOutcome::Completed(outcome)
}

pub(crate) const fn com_created(
    iface: ComInterfaceId,
    handle: u64,
    out_arg_index: u16,
) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: Some(CreatedComObject {
            iface_id: iface.as_u32(),
            handle,
            out_arg_index,
            flags: 0,
        }),
    }
}

pub(crate) const fn com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) const fn com_not_impl() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}

pub(crate) fn com_error(err: &AudioError) -> ComCallOutcome {
    report_error(err);
    ComCallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub(crate) const fn call_hresult(return_value: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) fn call_error(err: &AudioError) -> CallOutcome {
    report_error(err);
    CallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}
