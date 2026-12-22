// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;

use bitflags::bitflags;
use uvr_registry_core::Capability;

use crate::capabilities::MemoryPressure;
use crate::sync::SubmissionTicket;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRole {
    GpuOnly,
    Upload,
    Readback,
    Dynamic,
}

impl fmt::Display for MemoryRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::GpuOnly => "gpu_only",
            Self::Upload => "upload",
            Self::Readback => "readback",
            Self::Dynamic => "dynamic",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UploadRoute {
    StagedCopy,
    DirectWrite,
}

impl fmt::Display for UploadRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::StagedCopy => "staged_copy",
            Self::DirectWrite => "direct_write",
        };
        f.write_str(label)
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct BufferUsageFlags: u32 {
        const TRANSFER_SRC = 1 << 0;
        const TRANSFER_DST = 1 << 1;
        const UNIFORM = 1 << 2;
        const STORAGE = 1 << 3;
        const VERTEX = 1 << 4;
        const INDEX = 1 << 5;
        const INDIRECT = 1 << 6;
        const DEVICE_ADDRESS = 1 << 7;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    pub size: NonZeroU64,
    pub usage: BufferUsageFlags,
    pub role: MemoryRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferHandle(NonZeroU64);

impl BufferHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for BufferHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "buffer#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObserverId(NonZeroU64);

impl ObserverId {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ObserverId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "observer#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BufferUploadSlice<'a> {
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct OwnedBufferUploadSlice {
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingUploadResult {
    pub ticket: Option<SubmissionTicket>,
    pub bytes_copied: u64,
    pub route: UploadRoute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryPoolStats {
    pub slab_count: u32,
    pub dedicated_count: u32,
    pub allocated_bytes: u64,
    pub slab_capacity_bytes: u64,
    pub staging_capacity_bytes: u64,
    pub staging_in_flight_bytes: u64,
    pub live_device_allocations: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PressureCause {
    Initial,
    AllocationEvent,
    AllocationFailure,
    ExternalReclaim,
    HostPressureEvent,
}

impl fmt::Display for PressureCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Initial => "initial",
            Self::AllocationEvent => "allocation_event",
            Self::AllocationFailure => "allocation_failure",
            Self::ExternalReclaim => "external_reclaim",
            Self::HostPressureEvent => "host_pressure_event",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapPressure {
    pub heap_index: u32,
    pub budget_bytes: u64,
    pub usage_bytes: u64,
    pub own_allocated_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPressureSample {
    pub mem_available_bytes: u64,
    pub psi_some_total_us: Option<u64>,
    pub psi_full_total_us: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PressureReport {
    pub level: MemoryPressure,
    pub cause: PressureCause,
    pub heaps: Vec<HeapPressure>,
    pub host: Option<HostPressureSample>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReclaimOutcome {
    pub released_bytes: u64,
    pub slabs_freed: u32,
    pub staging_shrunk_bytes: u64,
}

pub trait GpuPressureObserver: Send + Sync {
    fn report_pressure(&self, report: &PressureReport);
}

pub struct GpuPressureObserverSlot;

impl Capability for GpuPressureObserverSlot {
    type Object = Arc<dyn GpuPressureObserver>;
}
