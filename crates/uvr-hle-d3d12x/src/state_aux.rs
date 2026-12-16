// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{ContentDigest, PipelineStateDescriptor, SamplerDesc, SubmissionTicket};
use uvr_guest_mem::GuestBuffer;

use crate::abi::D3D12QueryHeapDesc;
use crate::error::D3D12XError;
use crate::rootsig::RootSignatureModel;
use crate::rootsig_arena::build_guest_desc_arena;
use crate::state::ObjectMeta;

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
