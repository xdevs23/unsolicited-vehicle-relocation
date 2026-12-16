// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;

use ash::vk;
use uvr_gfx_core::{DriverStatus, GfxError, GfxOperation, ProbeFailureKind};

use crate::tlsf::TlsfError;

#[derive(Debug)]
pub enum VulkanError {
    LoadFailed(ash::LoadingError),
    Driver {
        operation: GfxOperation,
        result: vk::Result,
    },
    Io {
        operation: GfxOperation,
        source: io::Error,
    },
    ShaderAssembly(rspirv::dr::Error),
    Tlsf(TlsfError),
    MissingSlab {
        slab_id: u64,
    },
    Domain(GfxError),
    SyncLockPoisoned,
}

impl VulkanError {
    #[must_use]
    pub const fn driver(operation: GfxOperation, result: vk::Result) -> Self {
        Self::Driver { operation, result }
    }
}

impl From<ash::LoadingError> for VulkanError {
    fn from(err: ash::LoadingError) -> Self {
        Self::LoadFailed(err)
    }
}

impl From<rspirv::dr::Error> for VulkanError {
    fn from(err: rspirv::dr::Error) -> Self {
        Self::ShaderAssembly(err)
    }
}

impl From<GfxError> for VulkanError {
    fn from(err: GfxError) -> Self {
        Self::Domain(err)
    }
}

impl From<TlsfError> for VulkanError {
    fn from(err: TlsfError) -> Self {
        Self::Tlsf(err)
    }
}

#[must_use]
pub fn map_vk_result(result: vk::Result) -> DriverStatus {
    match result {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY => DriverStatus::OutOfHostMemory,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => DriverStatus::OutOfDeviceMemory,
        vk::Result::ERROR_DEVICE_LOST => DriverStatus::DeviceLost,
        vk::Result::ERROR_SURFACE_LOST_KHR => DriverStatus::SurfaceLost,
        vk::Result::ERROR_OUT_OF_DATE_KHR => DriverStatus::OutOfDate,
        vk::Result::ERROR_INITIALIZATION_FAILED => DriverStatus::InitializationFailed,
        vk::Result::ERROR_EXTENSION_NOT_PRESENT => DriverStatus::ExtensionNotPresent,
        vk::Result::ERROR_FEATURE_NOT_PRESENT => DriverStatus::FeatureNotPresent,
        vk::Result::ERROR_INCOMPATIBLE_DRIVER => DriverStatus::IncompatibleDriver,
        vk::Result::ERROR_TOO_MANY_OBJECTS => DriverStatus::TooManyObjects,
        vk::Result::ERROR_FORMAT_NOT_SUPPORTED => DriverStatus::FormatNotSupported,
        vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => DriverStatus::NativeWindowInUse,
        other => DriverStatus::Unrecognized(other.as_raw()),
    }
}

impl From<VulkanError> for GfxError {
    fn from(err: VulkanError) -> Self {
        match err {
            VulkanError::LoadFailed(_) => Self::LoaderUnavailable,
            VulkanError::Driver { operation, result } => Self::DriverCallFailed {
                operation,
                status: map_vk_result(result),
            },
            VulkanError::Io { .. } => Self::CompletionActorStopped,
            VulkanError::ShaderAssembly(_) => Self::CapabilityProbeFailed {
                detail: ProbeFailureKind::DriverQueryFailed,
            },
            VulkanError::Tlsf(_) | VulkanError::MissingSlab { .. } => Self::AllocatorStateCorrupted,
            VulkanError::Domain(gfx_err) => gfx_err,
            VulkanError::SyncLockPoisoned => Self::SynchronizationPoisoned,
        }
    }
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoadFailed(err) => write!(f, "loader unavailable: {err}"),
            Self::Driver { operation, result } => {
                write!(f, "{operation} failed with driver status {result}")
            }
            Self::Io { operation, source } => {
                write!(f, "{operation} failed: {source}")
            }
            Self::ShaderAssembly(err) => write!(f, "probe shader assembly failed: {err}"),
            Self::Tlsf(err) => write!(f, "slab sub-allocator error: {err}"),
            Self::MissingSlab { slab_id } => {
                write!(f, "slab backing #{slab_id} is missing during free")
            }
            Self::Domain(err) => fmt::Display::fmt(err, f),
            Self::SyncLockPoisoned => {
                f.write_str("vulkan device synchronization lock was poisoned")
            }
        }
    }
}

impl Error for VulkanError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::LoadFailed(err) => Some(err),
            Self::Driver { result, .. } => Some(result),
            Self::Io { source, .. } => Some(source),
            Self::ShaderAssembly(err) => Some(err),
            Self::Tlsf(err) => Some(err),
            Self::MissingSlab { .. } | Self::SyncLockPoisoned => None,
            Self::Domain(err) => Some(err),
        }
    }
}
