// SPDX-License-Identifier: MIT

use std::fmt;

pub const BRIDGE_ABI_VERSION: u32 = 3;
pub const BRIDGE_OP_COUNT: usize = 10;
pub const MAX_INVOKE_ARGS: usize = 12;
pub const MAX_CALLBACK_ARGS: usize = 6;

pub const INVOKE_FLAG_HAS_ORDINAL: u32 = 1 << 0;
pub const INVOKE_FLAG_USE_DLL_NAME: u32 = 1 << 1;
pub const INVOKE_KNOWN_FLAGS: u32 = INVOKE_FLAG_HAS_ORDINAL | INVOKE_FLAG_USE_DLL_NAME;

pub const COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR: u32 = 1 << 0;
pub const COM_INVOKE_FLAG_HOST_ALLOC_DONE: u32 = 1 << 1;
pub const COM_INVOKE_FLAG_GUEST_CALL_DONE: u32 = 1 << 2;
pub const COM_INVOKE_FLAG_COM_ALLOC_DONE: u32 = 1 << 3;
pub const COM_INVOKE_KNOWN_FLAGS: u32 = COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR
    | COM_INVOKE_FLAG_HOST_ALLOC_DONE
    | COM_INVOKE_FLAG_GUEST_CALL_DONE
    | COM_INVOKE_FLAG_COM_ALLOC_DONE;
pub const COM_OUT_FLAG_CALLBACK_HOST_ALLOC: u16 = 1 << 0;
pub const COM_OUT_FLAG_CALLBACK_GUEST_CALL: u16 = 1 << 1;
pub const COM_OUT_FLAG_ENSURE_ASYNC_WORKER: u16 = 1 << 2;
pub const COM_OUT_FLAG_CALLBACK_CONTINUE: u16 = 1 << 3;
pub const COM_OUT_FLAG_ENSURE_EVENT_WORKER: u16 = 1 << 4;
pub const COM_OUT_FLAG_CALLBACK_COM_ALLOC: u16 = 1 << 5;
pub const COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER: u16 = 1 << 6;
pub const XASYNC_WORKER_WAIT_SLOT: u16 = 0xFFFF;
pub const EVENT_SIGNAL_ACTION_EXIT: u32 = 0;
pub const EVENT_SIGNAL_ACTION_SET: u32 = 1;
pub const EVENT_SIGNAL_ACTION_CLOSE: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BridgeOp {
    Init = 0,
    Shutdown = 1,
    InvokeSymbol = 2,
    QueryHealth = 3,
    ComInvoke = 4,
    ComRelease = 5,
    RegisterComVtables = 6,
    WaitEventSignal = 7,
    WaitAudioEventSignal = 8,
    RegisterGuestClock = 9,
}

impl BridgeOp {
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Init),
            1 => Some(Self::Shutdown),
            2 => Some(Self::InvokeSymbol),
            3 => Some(Self::QueryHealth),
            4 => Some(Self::ComInvoke),
            5 => Some(Self::ComRelease),
            6 => Some(Self::RegisterComVtables),
            7 => Some(Self::WaitEventSignal),
            8 => Some(Self::WaitAudioEventSignal),
            9 => Some(Self::RegisterGuestClock),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BridgeStatus {
    Success = 0,
    Unsuccessful = 0xC000_0001_u32.cast_signed(),
    NotImplemented = 0xC000_0002_u32.cast_signed(),
    InvalidParameter = 0xC000_000D_u32.cast_signed(),
    NoMemory = 0xC000_0017_u32.cast_signed(),
    UnhandledException = 0xC000_0144_u32.cast_signed(),
}

impl BridgeStatus {
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }
}

impl fmt::Display for BridgeStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Success => "STATUS_SUCCESS",
            Self::Unsuccessful => "STATUS_UNSUCCESSFUL",
            Self::NotImplemented => "STATUS_NOT_IMPLEMENTED",
            Self::InvalidParameter => "STATUS_INVALID_PARAMETER",
            Self::NoMemory => "STATUS_NO_MEMORY",
            Self::UnhandledException => "STATUS_UNHANDLED_EXCEPTION",
        };
        write!(f, "{label} (0x{:08x})", self.code().cast_unsigned())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct InitArgs {
    pub abi_version: u32,
    pub flags: u32,
    pub loaded_modules: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct InvokeArgs {
    pub dll_name_ptr: u64,
    pub symbol_name_ptr: u64,
    pub args: [u64; MAX_INVOKE_ARGS],
    pub return_value: u64,
    pub dll_name_len: u32,
    pub symbol_name_len: u32,
    pub arg_count: u32,
    pub status: i32,
    pub dll_index: u16,
    pub ordinal: u16,
    pub flags: u32,
    pub out_com_iface_id: u32,
    pub out_com_arg_index: u16,
    pub out_com_flags: u16,
    pub out_com_handle: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ComInvokeArgs {
    pub iface_id: u32,
    pub slot: u16,
    pub arg_count: u16,
    pub handle: u64,
    pub args: [u64; MAX_INVOKE_ARGS],
    pub return_value: u64,
    pub out_com_iface_id: u32,
    pub out_com_arg_index: u16,
    pub out_com_flags: u16,
    pub out_com_handle: u64,
    pub status: i32,
    pub flags: u32,
    pub callback_size: u64,
    pub callback_attributes: u64,
    pub callback_result: u64,
    pub callback_fn: u64,
    pub callback_args: [u64; MAX_CALLBACK_ARGS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ComReleaseArgs {
    pub iface_id: u32,
    pub status: i32,
    pub handle: u64,
    pub free_ptr: u64,
    pub free_attributes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ComVtblTableArgs {
    pub entries_ptr: u64,
    pub entry_count: u32,
    pub status: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct HealthArgs {
    pub abi_version: u32,
    pub loaded_modules: u32,
    pub initialized: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct EventSignalArgs {
    pub event_handle: u64,
    pub action: u32,
    pub status: i32,
}
