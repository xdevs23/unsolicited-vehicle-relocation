// SPDX-License-Identifier: MIT

use std::fmt;

use uvr_registry_core::Capability;

use crate::carrier::EventLane;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SymbolKey {
    Name(String),
    Ordinal(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ApiStatus {
    Ok = 0,
    NotImplemented = -1,
    InvalidArgument = -2,
    OutOfMemory = -3,
    IoFailure = -4,
    Fault = -5,
}

impl ApiStatus {
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }
}

impl fmt::Display for ApiStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Ok => "ok",
            Self::NotImplemented => "not implemented",
            Self::InvalidArgument => "invalid argument",
            Self::OutOfMemory => "out of memory",
            Self::IoFailure => "io failure",
            Self::Fault => "fault",
        };
        write!(f, "{label} ({})", self.code())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CreatedComObject {
    pub iface_id: u32,
    pub handle: u64,
    pub out_arg_index: u16,
    pub flags: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallOutcome {
    pub status: ApiStatus,
    pub return_value: u64,
    pub created_object: Option<CreatedComObject>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComCallOutcome {
    pub status: ApiStatus,
    pub return_value: u64,
    pub created_object: Option<CreatedComObject>,
}

pub const MAX_GUEST_CALLBACK_ARGS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComCallbackRequest {
    AllocateGuestMemory {
        size: u64,
        attributes: u64,
    },
    InvokeGuestCallback {
        fn_ptr: u64,
        args: [u64; MAX_GUEST_CALLBACK_ARGS],
        com_arg: Option<CreatedComObject>,
        return_value: u64,
    },
    InvokeGuestCallbackContinuation {
        fn_ptr: u64,
        args: [u64; MAX_GUEST_CALLBACK_ARGS],
        continuation_token: u64,
        ensure_async_worker: bool,
    },
    InvokeGuestCallbackAndEnsureWorker {
        fn_ptr: u64,
        args: [u64; MAX_GUEST_CALLBACK_ARGS],
        return_value: u64,
    },
    EnsureAsyncWorker {
        return_value: u64,
    },
    AllocateComTaskMemory {
        size: u64,
    },
    EnsureEventWorker {
        lane: EventLane,
        return_value: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestCallbackResult {
    pub continuation_token: u64,
    pub return_value: u64,
}

impl ComCallbackRequest {
    #[must_use]
    pub const fn invoke_guest_callback2(
        fn_ptr: u64,
        arg0: u64,
        arg1: u64,
        return_value: u64,
    ) -> Self {
        Self::InvokeGuestCallback {
            fn_ptr,
            args: [arg0, arg1, 0, 0, 0, 0],
            com_arg: None,
            return_value,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComInvokeContext {
    pub has_host_allocator: bool,
    pub host_alloc_result: Option<u64>,
    pub com_alloc_result: Option<u64>,
    pub guest_callback_result: Option<GuestCallbackResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostFreeRequest {
    pub ptr: u64,
    pub attributes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComInvokeOutcome {
    Completed(ComCallOutcome),
    Callback(ComCallbackRequest),
}

pub trait ApiModule: Send + Sync {
    fn dll_name(&self) -> &'static str;
    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome;
}

pub struct ApiModuleSlot;

impl Capability for ApiModuleSlot {
    type Object = Box<dyn ApiModule>;
}

pub trait ComDispatcher: Send + Sync {
    fn handles_interface(&self, iface_id: u32) -> bool;
    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome;
    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.host_alloc_result.is_some()
            || ctx.com_alloc_result.is_some()
            || ctx.guest_callback_result.is_some()
        {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        ComInvokeOutcome::Completed(self.invoke_com(iface_id, handle, slot, args))
    }
    fn release_com(&self, iface_id: u32, handle: u64);
    fn release_com_with_free(&self, iface_id: u32, handle: u64) -> Option<HostFreeRequest> {
        self.release_com(iface_id, handle);
        None
    }
    fn shutdown(&self) {}
}

pub struct ComDispatcherSlot;

impl Capability for ComDispatcherSlot {
    type Object = Box<dyn ComDispatcher>;
}
