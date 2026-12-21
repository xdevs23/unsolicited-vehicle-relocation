// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use uvr_actor::{AskError, SendError, SpawnError};
use uvr_gfx_core::GfxError;
use uvr_guest_mem::GuestMemError;
use uvr_runtime_core::ApiStatus;

pub const HRESULT_S_OK: u64 = 0x0000_0000;
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub const HRESULT_E_NOINTERFACE: u64 = 0x8000_4002;
pub const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub const HRESULT_E_OUTOFMEMORY: u64 = 0x8007_000E;
pub const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;
pub const HRESULT_DXGI_ERROR_INVALID_CALL: u64 = 0x887A_0001;
pub const HRESULT_DXGI_ERROR_DEVICE_REMOVED: u64 = 0x887A_0005;
pub const HRESULT_DXGI_ERROR_MORE_DATA: u64 = 0x887A_0003;
pub const HRESULT_DXGI_ERROR_NOT_FOUND: u64 = 0x887A_0002;
pub const HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH: u64 = 0x887E_0002;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootSigErrorKind {
    UnsupportedVersion { version: u32 },
    InvalidContainer,
    InvalidChecksum,
    MissingRts0Chunk,
    TruncatedPayload,
    OutOfBoundsOffset { offset: usize, size: usize },
    InvalidParameterType { param_type: u32 },
    InvalidRangeType { range_type: u32 },
    MixedDescriptorTableRangeTypes,
    TooManyParameters { count: usize, max: u32 },
    SizeOverflow,
}

impl fmt::Display for RootSigErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported root signature version {version}")
            }
            Self::InvalidContainer => f.write_str("invalid DXBC container header"),
            Self::InvalidChecksum => f.write_str("invalid DXBC container checksum"),
            Self::MissingRts0Chunk => f.write_str("DXBC container does not contain an RTS0 chunk"),
            Self::TruncatedPayload => f.write_str("truncated root signature payload"),
            Self::OutOfBoundsOffset { offset, size } => {
                write!(
                    f,
                    "root signature offset {offset} exceeds payload size {size}"
                )
            }
            Self::InvalidParameterType { param_type } => {
                write!(f, "invalid root parameter type {param_type}")
            }
            Self::InvalidRangeType { range_type } => {
                write!(f, "invalid descriptor range type {range_type}")
            }
            Self::MixedDescriptorTableRangeTypes => {
                f.write_str("descriptor table mixes sampler and CBV/SRV/UAV descriptor range types")
            }
            Self::TooManyParameters { count, max } => {
                write!(
                    f,
                    "root signature has {count} parameters, exceeding limit {max}"
                )
            }
            Self::SizeOverflow => f.write_str("root signature byte size overflow"),
        }
    }
}

#[derive(Debug)]
pub enum D3D12XError {
    InvalidArgument,
    NullPointer,
    NoInterface,
    NotImplemented,
    OutOfMemory,
    HandleSpaceExhausted,
    VaRangeOverlap { base_va: u64, size: u64 },
    VaSpaceExhausted,
    UnknownHandle { handle: u64 },
    ActorSpawn(SpawnError),
    ActorStopped(AskError),
    ActorSend(SendError<()>),
    RuntimeFault,
    GuestMemSyscall { errno: i32 },
    DeviceRemoved,
    RootSignature(RootSigErrorKind),
    Graphics(GfxError),
}

impl D3D12XError {
    #[must_use]
    pub const fn to_hresult(&self) -> u64 {
        match self {
            Self::InvalidArgument
            | Self::RootSignature(_)
            | Self::VaRangeOverlap { .. }
            | Self::Graphics(
                GfxError::OverlappingBufferCopy { .. } | GfxError::OverlappingImageCopy { .. },
            ) => HRESULT_E_INVALIDARG,
            Self::NullPointer => HRESULT_E_POINTER,
            Self::NoInterface => HRESULT_E_NOINTERFACE,
            Self::NotImplemented => HRESULT_E_NOTIMPL,
            Self::OutOfMemory
            | Self::HandleSpaceExhausted
            | Self::VaSpaceExhausted
            | Self::Graphics(GfxError::OutOfDeviceMemory { .. }) => HRESULT_E_OUTOFMEMORY,
            Self::DeviceRemoved | Self::Graphics(GfxError::DeviceUnavailable) => {
                HRESULT_DXGI_ERROR_DEVICE_REMOVED
            }
            Self::UnknownHandle { .. }
            | Self::ActorSpawn(_)
            | Self::ActorStopped(_)
            | Self::ActorSend(_)
            | Self::RuntimeFault
            | Self::GuestMemSyscall { .. }
            | Self::Graphics(_) => HRESULT_E_FAIL,
        }
    }

    #[must_use]
    pub const fn to_api_status(&self) -> ApiStatus {
        match self {
            Self::NotImplemented => ApiStatus::NotImplemented,
            Self::OutOfMemory | Self::HandleSpaceExhausted | Self::VaSpaceExhausted => {
                ApiStatus::OutOfMemory
            }
            Self::ActorSpawn(_)
            | Self::ActorStopped(_)
            | Self::ActorSend(_)
            | Self::RuntimeFault
            | Self::GuestMemSyscall { .. } => ApiStatus::Fault,
            Self::InvalidArgument
            | Self::NullPointer
            | Self::NoInterface
            | Self::RootSignature(_)
            | Self::VaRangeOverlap { .. }
            | Self::UnknownHandle { .. }
            | Self::DeviceRemoved
            | Self::Graphics(_) => ApiStatus::Ok,
        }
    }
}

impl fmt::Display for D3D12XError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument => f.write_str("invalid D3D12 argument"),
            Self::NullPointer => f.write_str("unexpected null pointer"),
            Self::NoInterface => f.write_str("requested COM interface is not supported"),
            Self::NotImplemented => f.write_str("D3D12 operation is not implemented"),
            Self::OutOfMemory => f.write_str("out of memory"),
            Self::HandleSpaceExhausted => f.write_str("D3D12 object handle space exhausted"),
            Self::VaRangeOverlap { base_va, size } => {
                write!(f, "GPU VA range [0x{base_va:x}, +{size}) overlaps existing")
            }
            Self::VaSpaceExhausted => f.write_str("GPU virtual address space exhausted"),
            Self::UnknownHandle { handle } => write!(f, "unknown D3D12 handle 0x{handle:x}"),
            Self::ActorSpawn(err) => write!(f, "D3D12 runtime actor spawn failed: {err}"),
            Self::ActorStopped(err) => write!(f, "D3D12 runtime actor stopped: {err}"),
            Self::ActorSend(err) => write!(f, "D3D12 runtime actor send failed: {err}"),
            Self::RuntimeFault => f.write_str("D3D12 runtime fault"),
            Self::GuestMemSyscall { errno } => {
                write!(f, "guest memory read syscall failed with errno {errno}")
            }
            Self::DeviceRemoved => f.write_str("D3D12 device has been removed"),
            Self::RootSignature(kind) => fmt::Display::fmt(kind, f),
            Self::Graphics(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl Error for D3D12XError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ActorSpawn(err) => Some(err),
            Self::ActorStopped(err) => Some(err),
            Self::ActorSend(err) => Some(err),
            Self::Graphics(err) => Some(err),
            _ => None,
        }
    }
}

impl From<SpawnError> for D3D12XError {
    fn from(err: SpawnError) -> Self {
        Self::ActorSpawn(err)
    }
}

impl From<AskError> for D3D12XError {
    fn from(err: AskError) -> Self {
        Self::ActorStopped(err)
    }
}

impl From<GfxError> for D3D12XError {
    fn from(err: GfxError) -> Self {
        Self::Graphics(err)
    }
}

impl From<RootSigErrorKind> for D3D12XError {
    fn from(kind: RootSigErrorKind) -> Self {
        Self::RootSignature(kind)
    }
}

impl From<GuestMemError> for D3D12XError {
    fn from(err: GuestMemError) -> Self {
        match err {
            GuestMemError::NullPointer => Self::NullPointer,
            GuestMemError::AllocationFailed => Self::OutOfMemory,
            GuestMemError::SyscallFailed { errno } => Self::GuestMemSyscall { errno },
            _ => Self::InvalidArgument,
        }
    }
}
