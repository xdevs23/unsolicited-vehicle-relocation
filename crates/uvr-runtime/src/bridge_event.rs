// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::ptr;

use uvr_bridge_abi::{BridgeStatus, EventSignalArgs};
use uvr_runtime_core::EventLane;

use crate::bridge::{catch_bridge_panic, is_aligned_for};
use crate::dispatch::handle_wait_event_signal;

// SAFETY: Callers pass a non-null, properly aligned pointer to an initialized, writable
// `EventSignalArgs` that they own exclusively for the duration of the call.
unsafe fn wait_event_signal_on_lane(lane: EventLane, args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<EventSignalArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<EventSignalArgs>();
        // SAFETY: Reading the caller-owned `EventSignalArgs` by value avoids aliasing across FFI; `is_aligned_for` verified non-null and alignment, and the caller guarantees initialization.
        let mut packet = unsafe { ptr::read(raw) };
        let status = handle_wait_event_signal(lane, &mut packet);
        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `EventSignalArgs` requires `ptr::write`; `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

// SAFETY: Callers pass a non-null, properly aligned pointer to an initialized, writable
// `EventSignalArgs` that they own exclusively for the duration of the call.
pub(crate) unsafe extern "C" fn wine_op_wait_event_signal(args: *mut c_void) -> i32 {
    // SAFETY: The caller upholds the identical `EventSignalArgs` contract of `wait_event_signal_on_lane`.
    unsafe { wait_event_signal_on_lane(EventLane::General, args) }
}

// SAFETY: Callers pass a non-null, properly aligned pointer to an initialized, writable
// `EventSignalArgs` that they own exclusively for the duration of the call.
pub(crate) unsafe extern "C" fn wine_op_wait_audio_event_signal(args: *mut c_void) -> i32 {
    // SAFETY: The caller upholds the identical `EventSignalArgs` contract of `wait_event_signal_on_lane`.
    unsafe { wait_event_signal_on_lane(EventLane::Audio, args) }
}
