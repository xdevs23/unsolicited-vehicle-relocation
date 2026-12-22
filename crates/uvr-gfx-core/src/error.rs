// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use crate::capabilities::GpuFeatureFlags;
pub use crate::error_kinds::{
    DriverStatus, GfxActorRole, GfxOperation, PipelineErrorKind, PresentationFailureKind,
    ProbeFailureKind,
};
use crate::gpl::{ResourceHeapSetHandle, SamplerHeapSetHandle};
use crate::image::ImageHandle;
use crate::memory::{BufferHandle, MemoryRole, ObserverId};
use crate::pipeline_enums::PixelFormat;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GfxError {
    LoaderUnavailable,
    DeviceUnavailable,
    AmbiguousPhysicalDevice,
    CapabilityProbeFailed {
        detail: ProbeFailureKind,
    },
    DriverCallFailed {
        operation: GfxOperation,
        status: DriverStatus,
    },
    OutOfDeviceMemory {
        requested_bytes: u64,
        available_bytes: Option<u64>,
    },
    UnsupportedFeature {
        missing: GpuFeatureFlags,
    },
    InvalidPipelineState {
        reason: PipelineErrorKind,
    },
    PipelineFailed {
        reason: PipelineErrorKind,
    },
    PresentationUnavailable {
        reason: PresentationFailureKind,
    },
    InvalidAlignment {
        value: u64,
    },
    InvalidBufferHandle {
        handle: BufferHandle,
    },
    InvalidImageHandle {
        handle: ImageHandle,
    },
    InvalidSamplerHeapSetHandle {
        handle: SamplerHeapSetHandle,
    },
    InvalidSamplerHeapSize {
        descriptor_count: u32,
        max_count: u32,
    },
    SamplerHeapIndexOutOfBounds {
        index: u32,
        descriptor_count: u32,
    },
    InvalidResourceHeapSetHandle {
        handle: ResourceHeapSetHandle,
    },
    InvalidResourceHeapSize {
        descriptor_count: u32,
        max_count: u32,
    },
    ResourceHeapIndexOutOfBounds {
        index: u32,
        descriptor_count: u32,
    },
    InvalidImageUsage {
        handle: ImageHandle,
    },
    ImageCopyOutOfBounds {
        handle: ImageHandle,
    },
    InvalidImageSubresource {
        handle: ImageHandle,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
    },
    OverlappingImageCopy {
        handle: ImageHandle,
        mip_level: u32,
        array_layer: u32,
    },
    UnsupportedImageFormat {
        format: PixelFormat,
    },
    InvalidBufferUsage,
    InvalidBufferSize,
    BufferNotHostMapped,
    HandleSpaceExhausted,
    InvalidObserverId {
        id: ObserverId,
    },
    MissingMemoryHeap {
        heap_index: u32,
    },
    AllocatorStateCorrupted,
    BufferSizeLimitExceeded {
        requested_bytes: u64,
        max_bytes: u64,
    },
    UploadOutOfBounds {
        offset: u64,
        len: u64,
        buffer_size: u64,
    },
    OverlappingBufferCopy {
        buffer: BufferHandle,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    },
    NoCompatibleMemoryType {
        role: MemoryRole,
    },
    AllocationCountLimitReached {
        live_allocations: u32,
        max_allocations: u32,
    },
    CompletionActorStopped,
    ActorStopped {
        actor: GfxActorRole,
    },
    ActorSpawnFailed {
        actor: GfxActorRole,
    },
    SystemIoFailed {
        operation: GfxOperation,
    },
    SynchronizationPoisoned,
}

fn fmt_out_of_device_memory(
    f: &mut fmt::Formatter<'_>,
    requested_bytes: u64,
    available_bytes: Option<u64>,
) -> fmt::Result {
    match available_bytes {
        Some(available) => write!(
            f,
            "device memory exhausted: requested {requested_bytes} bytes with {available} bytes available"
        ),
        None => write!(
            f,
            "device memory exhausted: requested {requested_bytes} bytes"
        ),
    }
}

impl GfxError {
    const fn static_message(&self) -> Option<&'static str> {
        match self {
            Self::LoaderUnavailable => Some("graphics loader library is unavailable"),
            Self::DeviceUnavailable => Some("graphics device is unavailable"),
            Self::AmbiguousPhysicalDevice => {
                Some("multiple equally ranked physical graphics devices without explicit selection")
            }
            Self::InvalidBufferUsage => {
                Some("buffer usage flags are empty or incompatible with operation")
            }
            Self::InvalidBufferSize => Some("buffer size must be non-zero"),
            Self::BufferNotHostMapped => Some("buffer memory is not host-mapped"),
            Self::HandleSpaceExhausted => Some("graphics handle space exhausted"),
            Self::AllocatorStateCorrupted => {
                Some("device memory allocator internal state is inconsistent")
            }
            Self::CompletionActorStopped => Some("graphics completion actor is no longer running"),
            Self::SynchronizationPoisoned => {
                Some("graphics device synchronization lock was poisoned")
            }
            _ => None,
        }
    }
    fn fmt_bounds_error(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        match self {
            Self::InvalidImageSubresource {
                handle,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
            } => Some(write!(
                f,
                "invalid image subresource on {handle}: mips={base_mip}..+{mip_count}, layers={base_layer}..+{layer_count}"
            )),
            Self::OverlappingImageCopy {
                handle,
                mip_level,
                array_layer,
            } => Some(write!(
                f,
                "overlapping image copy on {handle}: mip={mip_level}, layer={array_layer}"
            )),
            Self::BufferSizeLimitExceeded {
                requested_bytes,
                max_bytes,
            } => Some(write!(
                f,
                "buffer size {requested_bytes} bytes exceeds device limit of {max_bytes} bytes"
            )),
            Self::UploadOutOfBounds {
                offset,
                len,
                buffer_size,
            } => Some(write!(
                f,
                "buffer upload range [{offset}, +{len}) exceeds buffer size {buffer_size}"
            )),
            Self::OverlappingBufferCopy {
                buffer,
                src_offset,
                dst_offset,
                size,
            } => Some(write!(
                f,
                "overlapping buffer copy on {buffer}: src={src_offset}, dst={dst_offset}, size={size}"
            )),
            Self::AllocationCountLimitReached {
                live_allocations,
                max_allocations,
            } => Some(write!(
                f,
                "device memory allocation count limit reached ({live_allocations}/{max_allocations})"
            )),
            Self::InvalidSamplerHeapSize {
                descriptor_count,
                max_count,
            } => Some(write!(
                f,
                "invalid sampler heap size {descriptor_count} (supported range: 1..={max_count})"
            )),
            Self::SamplerHeapIndexOutOfBounds {
                index,
                descriptor_count,
            } => Some(write!(
                f,
                "sampler heap index {index} out of bounds for heap size {descriptor_count}"
            )),
            Self::InvalidResourceHeapSize {
                descriptor_count,
                max_count,
            } => Some(write!(
                f,
                "invalid resource heap size {descriptor_count} (supported range: 1..={max_count})"
            )),
            Self::ResourceHeapIndexOutOfBounds {
                index,
                descriptor_count,
            } => Some(write!(
                f,
                "resource heap index {index} out of bounds for heap size {descriptor_count}"
            )),
            _ => None,
        }
    }
}

impl fmt::Display for GfxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(msg) = self.static_message() {
            return f.write_str(msg);
        }
        if let Some(res) = self.fmt_bounds_error(f) {
            return res;
        }
        match self {
            Self::LoaderUnavailable
            | Self::DeviceUnavailable
            | Self::AmbiguousPhysicalDevice
            | Self::InvalidBufferUsage
            | Self::InvalidBufferSize
            | Self::BufferNotHostMapped
            | Self::HandleSpaceExhausted
            | Self::AllocatorStateCorrupted
            | Self::CompletionActorStopped
            | Self::SynchronizationPoisoned
            | Self::InvalidImageSubresource { .. }
            | Self::OverlappingImageCopy { .. }
            | Self::BufferSizeLimitExceeded { .. }
            | Self::UploadOutOfBounds { .. }
            | Self::OverlappingBufferCopy { .. }
            | Self::AllocationCountLimitReached { .. }
            | Self::InvalidSamplerHeapSize { .. }
            | Self::SamplerHeapIndexOutOfBounds { .. }
            | Self::InvalidResourceHeapSize { .. }
            | Self::ResourceHeapIndexOutOfBounds { .. } => Ok(()),
            Self::CapabilityProbeFailed { detail } => fmt::Display::fmt(detail, f),
            Self::DriverCallFailed { operation, status } => {
                write!(f, "driver call failed during {operation}: {status}")
            }
            Self::OutOfDeviceMemory {
                requested_bytes,
                available_bytes,
            } => fmt_out_of_device_memory(f, *requested_bytes, *available_bytes),
            Self::UnsupportedFeature { missing } => {
                write!(f, "unsupported graphics features: {missing}")
            }
            Self::InvalidPipelineState { reason } => fmt::Display::fmt(reason, f),
            Self::PipelineFailed { reason } => write!(f, "pipeline creation failed: {reason}"),
            Self::PresentationUnavailable { reason } => {
                write!(f, "presentation unavailable: {reason}")
            }
            Self::InvalidAlignment { value } => {
                write!(f, "alignment must be a non-zero power of two, got {value}")
            }
            Self::InvalidBufferHandle { handle } => write!(f, "invalid buffer handle: {handle}"),
            Self::InvalidImageHandle { handle } => write!(f, "invalid image handle {handle}"),
            Self::InvalidSamplerHeapSetHandle { handle } => {
                write!(f, "invalid sampler heap set handle {handle}")
            }
            Self::InvalidResourceHeapSetHandle { handle } => {
                write!(f, "invalid resource heap set handle {handle}")
            }
            Self::InvalidImageUsage { handle } => {
                write!(f, "image {handle} lacks required usage flags for operation")
            }
            Self::ImageCopyOutOfBounds { handle } => {
                write!(
                    f,
                    "image copy region exceeds subresource bounds on {handle}"
                )
            }
            Self::UnsupportedImageFormat { format } => {
                write!(f, "unsupported image format {format}")
            }
            Self::InvalidObserverId { id } => write!(f, "invalid pressure observer id: {id}"),
            Self::MissingMemoryHeap { heap_index } => {
                write!(f, "device memory heap index {heap_index} is unavailable")
            }
            Self::NoCompatibleMemoryType { role } => {
                write!(f, "no compatible device memory type for role {role}")
            }
            Self::ActorStopped { actor } => {
                write!(f, "graphics {actor} actor is no longer running")
            }
            Self::ActorSpawnFailed { actor } => {
                write!(f, "failed to spawn graphics {actor} actor")
            }
            Self::SystemIoFailed { operation } => {
                write!(f, "system I/O failed during {operation}")
            }
        }
    }
}

impl Error for GfxError {}
