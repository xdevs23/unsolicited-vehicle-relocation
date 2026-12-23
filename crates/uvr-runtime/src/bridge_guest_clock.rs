// SPDX-License-Identifier: MIT

use std::env;
use std::ffi::c_void;
use std::ptr;

use uvr_bridge_abi::{BridgeStatus, GuestClockBlock, GuestClockRegisterArgs};
use uvr_runtime_core::feature_enabled_for_disable_env;

use crate::bridge::{catch_bridge_panic, is_aligned_for};
use crate::guest_clock::CARRIER_GUEST_CLOCK;

#[must_use]
pub(crate) fn stall_clock_enabled_from_env() -> bool {
    let raw = env::var("UVR_DISABLE_STALL_CLOCK").ok();
    feature_enabled_for_disable_env(raw.as_deref())
}

// SAFETY: Callers pass a non-zero address of a `GuestClockBlock` that stays mapped and is accessed only through atomic operations for the rest of the process.
unsafe fn guest_clock_block(block_ptr: u64) -> Option<&'static GuestClockBlock> {
    let addr = usize::try_from(block_ptr).ok()?;
    let raw = ptr::with_exposed_provenance_mut::<GuestClockBlock>(addr);
    if !is_aligned_for::<GuestClockBlock>(raw.cast::<c_void>()) {
        return None;
    }
    // SAFETY: Sharing carrier-owned memory requires a raw dereference; `is_aligned_for` verified non-null and alignment, every field is atomic, and the caller guarantees the block stays mapped for the rest of the process.
    Some(unsafe { &*raw })
}

// SAFETY: Callers pass a non-null, properly aligned pointer to an initialized, writable `GuestClockRegisterArgs` owned exclusively for this call, with `block_ptr` either zero (query) or satisfying `guest_clock_block`.
pub(crate) unsafe extern "C" fn wine_op_register_guest_clock(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<GuestClockRegisterArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<GuestClockRegisterArgs>();
        // SAFETY: Reading the caller-owned `GuestClockRegisterArgs` by value avoids aliasing across FFI; `is_aligned_for` verified non-null and alignment, and the caller guarantees initialization.
        let mut packet = unsafe { ptr::read(raw) };
        let env_enabled = stall_clock_enabled_from_env();
        let (status, enabled) = if packet.block_ptr == 0 {
            (
                BridgeStatus::Success,
                CARRIER_GUEST_CLOCK.is_dilation_available(env_enabled),
            )
        } else {
            // SAFETY: The caller guarantees non-zero `block_ptr` satisfies the contract of `guest_clock_block`.
            match unsafe { guest_clock_block(packet.block_ptr) } {
                Some(block) => (
                    BridgeStatus::Success,
                    CARRIER_GUEST_CLOCK.register(block, env_enabled),
                ),
                None => (BridgeStatus::InvalidParameter, false),
            }
        };
        packet.dilation_enabled = u32::from(enabled);
        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `GuestClockRegisterArgs` requires `ptr::write`; `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}
