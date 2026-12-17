// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, PipelineStateDescriptor, SamplerDesc, SubmissionTicket,
};
use uvr_guest_mem::GuestBuffer;

use crate::abi::D3D12QueryHeapDesc;
use crate::error::D3D12XError;
use crate::rootsig::{DescriptorRangeModel, RootParameterKind, RootSignatureModel};
use crate::rootsig_arena::build_guest_desc_arena;
use crate::state::{ObjectMeta, ObjectTables};

pub struct FenceState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub flags: u32,
    pub completed_value_cell: Box<AtomicU64>,
    pub pending_signals: Vec<(u64, SubmissionTicket)>,
    pub pending_events: Vec<(u64, NonZeroU64)>,
}

impl FenceState {
    #[must_use]
    pub fn completed_value(&self) -> u64 {
        self.completed_value_cell.load(Ordering::Acquire)
    }

    pub fn set_completed_value(&self, value: u64) {
        self.completed_value_cell.store(value, Ordering::Release);
    }

    pub fn advance_completed_value(&mut self, value: u64) {
        let next = self.completed_value().max(value);
        self.set_completed_value(next);
        self.pending_signals.retain(|&(val, _)| val > next);
    }

    #[must_use]
    pub fn completed_value_ptr(&self) -> u64 {
        let ptr: *const AtomicU64 = &raw const *self.completed_value_cell;
        u64::try_from(ptr.expose_provenance()).unwrap_or(0)
    }
}

pub struct RootSignatureState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub parameter_count: usize,
    pub digest: ContentDigest,
    pub static_samplers: Vec<(u32, SamplerDesc)>,
    pub table_slot_limits: Vec<Option<u32>>,
}

fn descriptor_range_table_limit(ranges: &[DescriptorRangeModel]) -> Option<u32> {
    let mut cursor = 0u32;
    let mut max_end = 0u32;
    for range in ranges {
        if range.num_descriptors == u32::MAX {
            return None;
        }
        let start = if range.offset_in_descriptors_from_table_start == u32::MAX {
            cursor
        } else {
            range.offset_in_descriptors_from_table_start
        };
        let end = start.checked_add(range.num_descriptors)?;
        cursor = end;
        max_end = max_end.max(end);
    }
    Some(max_end)
}

#[must_use]
pub fn root_signature_table_slot_limits(model: &RootSignatureModel) -> Vec<Option<u32>> {
    model
        .parameters
        .iter()
        .map(|param| match &param.kind {
            RootParameterKind::DescriptorTable(ranges) => descriptor_range_table_limit(ranges),
            RootParameterKind::Constants { .. }
            | RootParameterKind::Cbv { .. }
            | RootParameterKind::Srv { .. }
            | RootParameterKind::Uav { .. } => None,
        })
        .collect()
}

pub struct PipelineState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub descriptor: Arc<PipelineStateDescriptor>,
    pub cached_blob: Vec<u8>,
}

pub struct QueryHeapState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12QueryHeapDesc,
}

pub struct CommandSignatureState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub byte_stride: u32,
    pub num_argument_descs: u32,
}

pub struct BlobState {
    pub buffer: GuestBuffer,
}

pub struct DeserializerState {
    pub arena_v10: GuestBuffer,
}

pub struct VersionedDeserializerState {
    pub model: RootSignatureModel,
    pub unconverted_arena: GuestBuffer,
    pub v10_arena: Option<GuestBuffer>,
    pub v11_arena: Option<GuestBuffer>,
}

pub fn alloc_guest_arena(
    model: &RootSignatureModel,
    versioned: bool,
) -> Result<GuestBuffer, D3D12XError> {
    let measure = build_guest_desc_arena(model, versioned, 0)?;
    let buf = GuestBuffer::new_zeroed(measure.len())?;
    let bytes = build_guest_desc_arena(model, versioned, buf.addr())?;
    if !buf.write_at(0, &bytes) {
        return Err(D3D12XError::OutOfMemory);
    }
    Ok(buf)
}

#[derive(Default, Clone, Copy)]
pub struct ResourceBackingFlags(u8);

impl ResourceBackingFlags {
    const BACKING_FAILED: u8 = 1 << 0;
    const USED_AS_RTV: u8 = 1 << 1;
    const USED_AS_DSV: u8 = 1 << 2;
    const PENDING_CPU_IMAGE_DIRTY: u8 = 1 << 3;

    #[must_use]
    pub const fn backing_failed(self) -> bool {
        (self.0 & Self::BACKING_FAILED) != 0
    }

    pub const fn set_backing_failed(&mut self) {
        self.0 |= Self::BACKING_FAILED;
    }

    #[must_use]
    pub const fn used_as_rtv(self) -> bool {
        (self.0 & Self::USED_AS_RTV) != 0
    }

    pub const fn set_used_as_rtv(&mut self) {
        self.0 |= Self::USED_AS_RTV;
    }

    #[must_use]
    pub const fn used_as_dsv(self) -> bool {
        (self.0 & Self::USED_AS_DSV) != 0
    }

    pub const fn set_used_as_dsv(&mut self) {
        self.0 |= Self::USED_AS_DSV;
    }

    pub const fn set_pending_cpu_image_dirty(&mut self) {
        self.0 |= Self::PENDING_CPU_IMAGE_DIRTY;
    }

    pub const fn take_pending_cpu_image_dirty(&mut self) -> bool {
        let dirty = (self.0 & Self::PENDING_CPU_IMAGE_DIRTY) != 0;
        self.0 &= !Self::PENDING_CPU_IMAGE_DIRTY;
        dirty
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableScanLimit {
    Skip,
    Bounded(u32),
    Unbounded,
}

impl ObjectTables {
    #[must_use]
    pub fn is_pipeline_resolved(
        &self,
        device_handle: u64,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
    ) -> bool {
        self.devices.get(&device_handle).is_some_and(|dev| {
            dev.resolved_pipelines
                .contains_key(&(pipeline_digest, variant.clone()))
        })
    }

    #[must_use]
    pub fn root_table_slot_limit(
        &self,
        root_signature: Option<u64>,
        param_index: u32,
    ) -> Option<u32> {
        let rs_handle = root_signature?;
        let idx = usize::try_from(param_index).ok()?;
        self.root_signatures
            .get(&rs_handle)?
            .table_slot_limits
            .get(idx)
            .copied()
            .flatten()
    }

    #[must_use]
    pub fn effective_table_slot_limit(
        &self,
        device_handle: u64,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
        root_signature: Option<u64>,
        param_index: u32,
    ) -> TableScanLimit {
        let rs_limit = self.root_table_slot_limit(root_signature, param_index);
        if !self.is_pipeline_resolved(device_handle, pipeline_digest, variant) {
            return rs_limit.map_or(TableScanLimit::Skip, TableScanLimit::Bounded);
        }
        let pipe_limit = self.resolved_pipeline_slot_limit(device_handle, pipeline_digest, variant);
        match (pipe_limit, rs_limit) {
            (Some(p), Some(r)) => TableScanLimit::Bounded(p.min(r)),
            (Some(p), None) => TableScanLimit::Bounded(p),
            (None, Some(r)) => TableScanLimit::Bounded(r),
            (None, None) => TableScanLimit::Unbounded,
        }
    }

    #[must_use]
    pub fn resolved_pipeline_slot_limit(
        &self,
        device_handle: u64,
        pipeline_digest: ContentDigest,
        variant: &DrawVariantKey,
    ) -> Option<u32> {
        let dev = self.devices.get(&device_handle)?;
        let pipeline = dev
            .resolved_pipelines
            .get(&(pipeline_digest, variant.clone()))
            .copied()?;
        dev.pipeline_descriptor_slots
            .get(&pipeline)
            .copied()
            .filter(|&n| n > 0)
    }
}
