// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod abi;
pub mod com;
mod com_d3d12;
mod com_gdk;
mod com_gdk_ext;
mod com_methods;
mod com_specs;
mod com_vtbl;
mod com_wasapi;
mod guest_clock;
pub mod manifest;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_d3d12;
#[cfg(test)]
mod tests_ext;
#[cfg(test)]
mod tests_guest_clock;

pub use abi::{
    BRIDGE_ABI_VERSION, BRIDGE_OP_COUNT, BridgeOp, BridgeStatus, COM_INVOKE_FLAG_COM_ALLOC_DONE,
    COM_INVOKE_FLAG_GUEST_CALL_DONE, COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR,
    COM_INVOKE_FLAG_HOST_ALLOC_DONE, COM_INVOKE_KNOWN_FLAGS, COM_OUT_FLAG_CALLBACK_COM_ALLOC,
    COM_OUT_FLAG_CALLBACK_CONTINUE, COM_OUT_FLAG_CALLBACK_GUEST_CALL,
    COM_OUT_FLAG_CALLBACK_HOST_ALLOC, COM_OUT_FLAG_ENSURE_ASYNC_WORKER,
    COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER, COM_OUT_FLAG_ENSURE_EVENT_WORKER, ComInvokeArgs,
    ComReleaseArgs, ComVtblTableArgs, EVENT_SIGNAL_ACTION_CLOSE, EVENT_SIGNAL_ACTION_EXIT,
    EVENT_SIGNAL_ACTION_SET, EventSignalArgs, HealthArgs, INVOKE_FLAG_HAS_ORDINAL,
    INVOKE_FLAG_USE_DLL_NAME, INVOKE_KNOWN_FLAGS, InitArgs, InvokeArgs, MAX_CALLBACK_ARGS,
    MAX_INVOKE_ARGS, XASYNC_WORKER_WAIT_SLOT,
};
pub use com::{
    COM_INTERFACE_SPECS, ComInterfaceId, ComInterfaceSpec, ComLifetimeModel, ComMethodSpec,
    ComReturnConvention,
};
pub use com_d3d12::D3D12_COMMAND_LIST_PROXY_BYTES;
pub use com_vtbl::{
    ComProxyHeader, ComVtblEntry, clear_com_vtables, register_com_vtables, registered_com_vtbl,
};
pub use guest_clock::{
    GUEST_CLOCK_EPOCH_SLOTS, GUEST_CLOCK_STALL_GRACE_TICKS, GUEST_CLOCK_STALL_SLOWDOWN,
    GUEST_CLOCK_TICKS_PER_MILLISECOND, GUEST_CLOCK_TICKS_PER_SECOND, GuestClockBlock,
    GuestClockEpochSlot, GuestClockRegisterArgs, GuestClockSegment, GuestClockStall,
};
pub use manifest::{
    CARRIER_DLL_NAME, CONSOLE_SHIM_MANIFEST, ConsoleDllSpec, ConsoleExportSpec, HRESULT_E_NOTIMPL,
    strip_dll_suffix, wine_dll_overrides,
};
