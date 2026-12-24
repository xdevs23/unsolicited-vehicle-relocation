// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, GlobalVaTableEntry, GraphicsDevice, ImageHandle,
    PipelineStateDescriptor, PixelFormat, ResourceHeapSetHandle, ResourceHeapSlot,
    RootArgumentLayout, SamplerDesc, SamplerHeapSetHandle, SubmissionTicket,
};
use uvr_guest_mem::GuestBuffer;

use crate::abi::{D3D12DescriptorHeapDesc, D3D12HeapDesc, D3D12QueryHeapDesc};
pub use crate::buffer_sync_state::BufferSyncState;
use crate::error::D3D12XError;
use crate::fast_views::FenceAtomicState;
use crate::rootsig::RootSignatureModel;
use crate::rootsig_arena::build_guest_desc_arena;
use crate::state::{CbvSrvUavDescriptor, ObjectMeta};

pub struct PendingFenceSignal {
    pub value: u64,
    pub tickets: Vec<SubmissionTicket>,
    pub required_write_seq: u64,
}

pub struct DeferredFenceSignal {
    pub target_fence: u64,
    pub target_value: u64,
    pub remaining_waits: Vec<(u64, u64)>,
    pub gpu_tickets: Vec<SubmissionTicket>,
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub required_write_seq: u64,
}

pub struct FenceState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub atomic: Arc<FenceAtomicState>,
    pending_signals: Vec<PendingFenceSignal>,
    pub pending_events: Vec<(u64, NonZeroU64)>,
    pub pending_triggers: Vec<(u64, DeferredFenceSignal)>,
}

impl FenceState {
    #[must_use]
    pub fn new(device_handle: u64, atomic: Arc<FenceAtomicState>) -> Self {
        Self {
            meta: ObjectMeta::default(),
            device_handle,
            atomic,
            pending_signals: Vec::new(),
            pending_events: Vec::new(),
            pending_triggers: Vec::new(),
        }
    }

    #[must_use]
    pub fn completed_value(&self) -> u64 {
        self.atomic.completed_value()
    }

    pub fn set_completed_value(&self, value: u64) {
        self.atomic.set_completed_value(value);
    }

    #[must_use]
    pub fn pending_signals(&self) -> &[PendingFenceSignal] {
        &self.pending_signals
    }

    #[must_use]
    pub fn has_pending_signals(&self) -> bool {
        !self.pending_signals.is_empty()
    }

    pub fn push_pending_signal(&mut self, signal: PendingFenceSignal) {
        self.atomic.register_signal(signal.value);
        self.pending_signals.push(signal);
    }

    pub fn poll_pending_signals<F>(&mut self, mut is_done: F) -> Result<(u64, u64), D3D12XError>
    where
        F: FnMut(&PendingFenceSignal) -> Result<bool, D3D12XError>,
    {
        let prev = self.completed_value();
        let mut completed = prev;
        let mut done_flags = Vec::with_capacity(self.pending_signals.len());
        for sig in &self.pending_signals {
            let done = is_done(sig)?;
            if done {
                completed = completed.max(sig.value);
            }
            done_flags.push(done);
        }
        let mut flags = done_flags.into_iter();
        self.pending_signals
            .retain(|_| !flags.next().unwrap_or(false));
        if completed == prev {
            self.atomic
                .set_has_pending_signals(!self.pending_signals.is_empty());
        }
        Ok((prev, completed))
    }

    pub fn advance_completed_value(&mut self, value: u64) {
        let next = self.completed_value().max(value);
        self.set_completed_value(next);
        self.pending_signals.retain(|sig| sig.value > next);
        self.atomic
            .set_has_pending_signals(!self.pending_signals.is_empty());
    }

    #[must_use]
    pub fn completed_value_ptr(&self) -> u64 {
        self.atomic.completed_value_ptr()
    }
}

pub struct RootSignatureState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub parameter_count: usize,
    pub digest: ContentDigest,
    pub root_argument_layout: RootArgumentLayout,
    pub static_samplers: Vec<(u32, SamplerDesc)>,
}

#[derive(Clone)]
pub struct HeapGuestAddressCache {
    pub generation: u64,
    pub entries: Arc<[GlobalVaTableEntry]>,
    pub rebuilds: u64,
}

pub struct DescriptorHeapState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12DescriptorHeapDesc,
    pub cpu_start: u64,
    pub cpu_end: u64,
    pub gpu_start: u64,
    pub host_alloc: Option<(u64, u64)>,
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub gpu_sampler_heap_set: Option<SamplerHeapSetHandle>,
    pub synced_samplers: Vec<Option<SamplerDesc>>,
    pub gpu_resource_heap_set: Option<ResourceHeapSetHandle>,
    pub synced_resources: HashMap<u32, ResourceHeapSlot>,
    pub buffer_to_synced_slots: HashMap<BufferHandle, HashSet<u32>>,
    pub image_to_synced_slots: HashMap<ImageHandle, HashSet<u32>>,
    pub raw_heap_shadow: Vec<u8>,
    pub decoded_guest_slots: HashMap<u32, CbvSrvUavDescriptor>,
    pub decoded_guest_slots_generation: u64,
    pub guest_address_cache: Option<HeapGuestAddressCache>,
    pub explicit_null_slots: HashSet<u32>,
    pub uav_image_slots: HashMap<u32, u64>,
    pub uav_image_stencil_slots: HashSet<u32>,
    pub uav_image_target_counts: BTreeMap<(u64, bool), usize>,
    pub pending_storage_companion_slots: HashSet<u32>,
    pub uav_buffer_slots: HashSet<u32>,
    pub buffer_slots: HashMap<u32, (u64, u64, u64)>,
    pub uncovered_raw_uma_slots: HashSet<u32>,
    pub pending_uma_image_resources: HashSet<u64>,
    pub dirty_resource_slots: HashSet<u32>,
    pub pending_unmaterialized_slots: HashSet<u32>,
    pub unresolved_guest_slots: HashSet<u32>,
    pub imperfect_tsharp_slots: HashMap<u32, u64>,
    pub synced_views_generation: Option<u64>,
    pub raw_heap_shadow_initialized: bool,
    pub raw_heap_wp_epoch: Option<u64>,
    pub last_unresolved_retry_va_gen: u64,
}

impl DescriptorHeapState {
    #[must_use]
    pub(crate) fn new(
        device_handle: u64,
        desc: D3D12DescriptorHeapDesc,
        cpu_start: u64,
        cpu_end: u64,
        gpu_start: u64,
        host_alloc: Option<(u64, u64)>,
    ) -> Self {
        Self {
            meta: ObjectMeta::default(),
            device_handle,
            desc,
            cpu_start,
            cpu_end,
            gpu_start,
            host_alloc,
            gpu_device: None,
            gpu_sampler_heap_set: None,
            synced_samplers: Vec::new(),
            gpu_resource_heap_set: None,
            synced_resources: HashMap::new(),
            buffer_to_synced_slots: HashMap::new(),
            image_to_synced_slots: HashMap::new(),
            raw_heap_shadow: Vec::new(),
            decoded_guest_slots: HashMap::new(),
            decoded_guest_slots_generation: 0,
            guest_address_cache: None,
            explicit_null_slots: HashSet::new(),
            uav_image_slots: HashMap::new(),
            uav_image_stencil_slots: HashSet::new(),
            uav_image_target_counts: BTreeMap::new(),
            pending_storage_companion_slots: HashSet::new(),
            uav_buffer_slots: HashSet::new(),
            buffer_slots: HashMap::new(),
            uncovered_raw_uma_slots: HashSet::new(),
            pending_uma_image_resources: HashSet::new(),
            dirty_resource_slots: HashSet::new(),
            pending_unmaterialized_slots: HashSet::new(),
            unresolved_guest_slots: HashSet::new(),
            imperfect_tsharp_slots: HashMap::new(),
            synced_views_generation: None,
            raw_heap_shadow_initialized: false,
            raw_heap_wp_epoch: None,
            last_unresolved_retry_va_gen: 0,
        }
    }

    pub(crate) const fn note_decoded_guest_slots_changed(&mut self) {
        self.decoded_guest_slots_generation = self.decoded_guest_slots_generation.wrapping_add(1);
    }

    pub(crate) fn uav_image_target(&self, slot_idx: u32) -> Option<(u64, Option<PixelFormat>)> {
        let &resource_handle = self.uav_image_slots.get(&slot_idx)?;
        let view = match self.decoded_guest_slots.get(&slot_idx) {
            Some(CbvSrvUavDescriptor::Image { view, .. }) => *view,
            _ => None,
        };
        Some((resource_handle, view.map(|spec| spec.format)))
    }

    pub(crate) fn uav_image_targets(
        &self,
    ) -> impl Iterator<Item = (u64, Option<PixelFormat>)> + '_ {
        self.uav_image_target_counts
            .keys()
            .map(|&(resource_handle, is_stencil)| {
                (resource_handle, is_stencil.then_some(PixelFormat::R8Uint))
            })
    }
}

impl Drop for DescriptorHeapState {
    fn drop(&mut self) {
        let sampler_set = self.gpu_sampler_heap_set.take();
        let resource_set = self.gpu_resource_heap_set.take();
        if let Some(gpu_dev) = self.gpu_device.take() {
            if let Some(handle) = sampler_set
                && let Err(err) = gpu_dev.destroy_sampler_heap_set(handle)
            {
                eprintln!("uvr-hle-d3d12x: failed destroying GPU sampler heap set on drop: {err}");
            }
            if let Some(handle) = resource_set
                && let Err(err) = gpu_dev.destroy_resource_heap_set(handle)
            {
                eprintln!("uvr-hle-d3d12x: failed destroying GPU resource heap set on drop: {err}");
            }
        }
    }
}

pub struct HeapState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12HeapDesc,
    pub base_va: u64,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndirectActionKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    DispatchRays,
    ConsoleExtended { arg_type: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndirectArgumentDesc {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    DispatchRays,
    ConsoleExtended {
        arg_type: u32,
        data: [u32; 3],
    },
    VertexBufferView {
        slot: u32,
    },
    IndexBufferView,
    Constant {
        root_parameter_index: u32,
        dest_offset_in_32bit_values: u32,
        num_32bit_values_to_set: u32,
    },
    ConstantBufferView {
        root_parameter_index: u32,
    },
    ShaderResourceView {
        root_parameter_index: u32,
    },
    UnorderedAccessView {
        root_parameter_index: u32,
    },
    IncrementingConstant {
        root_parameter_index: u32,
        dest_offset_in_32bit_values: u32,
    },
}

impl IndirectArgumentDesc {
    #[must_use]
    pub const fn action_kind(self) -> Option<IndirectActionKind> {
        match self {
            Self::Draw => Some(IndirectActionKind::Draw),
            Self::DrawIndexed => Some(IndirectActionKind::DrawIndexed),
            Self::Dispatch => Some(IndirectActionKind::Dispatch),
            Self::DispatchMesh => Some(IndirectActionKind::DispatchMesh),
            Self::DispatchRays => Some(IndirectActionKind::DispatchRays),
            Self::ConsoleExtended { arg_type, .. } => {
                Some(IndirectActionKind::ConsoleExtended { arg_type })
            }
            Self::VertexBufferView { .. }
            | Self::IndexBufferView
            | Self::Constant { .. }
            | Self::ConstantBufferView { .. }
            | Self::ShaderResourceView { .. }
            | Self::UnorderedAccessView { .. }
            | Self::IncrementingConstant { .. } => None,
        }
    }

    #[must_use]
    pub const fn byte_size(self) -> Option<u32> {
        match self {
            Self::Draw | Self::VertexBufferView { .. } | Self::IndexBufferView => Some(16),
            Self::DrawIndexed => Some(20),
            Self::Dispatch | Self::DispatchMesh => Some(12),
            Self::DispatchRays => Some(104),
            Self::Constant {
                num_32bit_values_to_set,
                ..
            } => num_32bit_values_to_set.checked_mul(4),
            Self::ConstantBufferView { .. }
            | Self::ShaderResourceView { .. }
            | Self::UnorderedAccessView { .. } => Some(8),
            Self::IncrementingConstant { .. } | Self::ConsoleExtended { .. } => Some(0),
        }
    }
}

#[derive(Default)]
pub struct IndirectDiagnosticState {
    pub prefix_signatures: HashSet<u64>,
    pub console_action_types: HashSet<u32>,
    pub dispatch_count_buffer: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UmaStagingSlotState {
    Idle,
    Reserved,
    InFlight(SubmissionTicket),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmaStagingSlot {
    pub buffer: BufferHandle,
    pub capacity: u64,
    pub(crate) state: UmaStagingSlotState,
}

pub struct CommandSignatureState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub byte_stride: u32,
    pub num_argument_descs: u32,
    pub arguments: Vec<IndirectArgumentDesc>,
    pub action_kind: IndirectActionKind,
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

    #[must_use]
    pub const fn pending_cpu_image_dirty(self) -> bool {
        (self.0 & Self::PENDING_CPU_IMAGE_DIRTY) != 0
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
