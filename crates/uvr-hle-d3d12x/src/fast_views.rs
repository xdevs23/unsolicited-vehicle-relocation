// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use uvr_actor::{DrainPushError, DrainQueue, DrainReceiver, DrainSender, PublishedMap};
use uvr_gfx_core::{PipelineStateDescriptor, RootArgumentLayout};

use crate::abi::{
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12HeapDesc, D3D12HeapProperties, D3D12Luid,
    D3D12ResourceDesc,
};
use crate::error::D3D12XError;
use crate::fast_cmd_ops::PipelinedCmdOp;
use crate::state::{DsvDescriptor, RtvDescriptor};

const LOCAL_CMD_QUEUE_CAPACITY: NonZeroUsize = NonZeroUsize::MIN.saturating_add(1023);

pub(crate) fn create_local_cmd_channel()
-> (DrainSender<PipelinedCmdOp>, DrainReceiver<PipelinedCmdOp>) {
    DrainQueue::channel(LOCAL_CMD_QUEUE_CAPACITY)
}

#[derive(Clone, Copy)]
pub(crate) struct DeviceFastInfo {
    pub(crate) luid: D3D12Luid,
    pub(crate) max_push_constant_dwords: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct ResourceFastInfo {
    pub(crate) gpu_va: u64,
    pub(crate) byte_size: u64,
    pub(crate) desc: D3D12ResourceDesc,
    pub(crate) heap_props: D3D12HeapProperties,
    pub(crate) heap_flags: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct DescriptorHeapFastInfo {
    pub(crate) desc: D3D12DescriptorHeapDesc,
    pub(crate) cpu_start: u64,
    pub(crate) gpu_start: u64,
}

pub(crate) struct CommandListFastState {
    pub(crate) device_handle: u64,
    pub(crate) list_type: u32,
    closed: AtomicBool,
    bound_graphics_root_sig: AtomicU64,
    bound_compute_root_sig: AtomicU64,
    local_tx: DrainSender<PipelinedCmdOp>,
}

impl CommandListFastState {
    pub(crate) fn new(
        device_handle: u64,
        list_type: u32,
        closed: bool,
        local_tx: DrainSender<PipelinedCmdOp>,
    ) -> Self {
        Self {
            device_handle,
            list_type,
            closed: AtomicBool::new(closed),
            bound_graphics_root_sig: AtomicU64::new(0),
            bound_compute_root_sig: AtomicU64::new(0),
            local_tx,
        }
    }

    pub(crate) fn push_local(
        &self,
        op: PipelinedCmdOp,
    ) -> Result<(), DrainPushError<PipelinedCmdOp>> {
        self.local_tx.push(op)
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub(crate) fn set_closed(&self, closed: bool) {
        self.closed.store(closed, Ordering::Release);
    }

    pub(crate) fn bound_root_sig(&self, graphics: bool) -> Option<u64> {
        let raw = if graphics {
            self.bound_graphics_root_sig.load(Ordering::Acquire)
        } else {
            self.bound_compute_root_sig.load(Ordering::Acquire)
        };
        (raw != 0).then_some(raw)
    }

    pub(crate) fn set_bound_root_sig(&self, graphics: bool, rs_handle: Option<u64>) {
        let raw = rs_handle.unwrap_or(0);
        if graphics {
            self.bound_graphics_root_sig.store(raw, Ordering::Release);
        } else {
            self.bound_compute_root_sig.store(raw, Ordering::Release);
        }
    }

    pub(crate) fn sync_root_sigs(&self, graphics: Option<u64>, compute: Option<u64>) {
        self.bound_graphics_root_sig
            .store(graphics.unwrap_or(0), Ordering::Release);
        self.bound_compute_root_sig
            .store(compute.unwrap_or(0), Ordering::Release);
    }
}

pub struct FenceAtomicState {
    completed_value: AtomicU64,
    registered_value: AtomicU64,
    has_pending_signals: AtomicBool,
    flags: u32,
}

impl FenceAtomicState {
    #[must_use]
    pub fn new(initial_value: u64, flags: u32) -> Self {
        Self {
            completed_value: AtomicU64::new(initial_value),
            registered_value: AtomicU64::new(initial_value),
            has_pending_signals: AtomicBool::new(false),
            flags,
        }
    }

    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    #[must_use]
    pub fn completed_value(&self) -> u64 {
        self.completed_value.load(Ordering::Acquire)
    }

    pub fn set_completed_value(&self, value: u64) {
        self.completed_value.store(value, Ordering::Release);
    }

    pub fn register_signal(&self, value: u64) {
        let registered = self.registered_value.load(Ordering::Acquire);
        self.registered_value
            .store(registered.max(value), Ordering::Release);
        self.set_has_pending_signals(true);
    }

    #[must_use]
    pub fn has_registered(&self, value: u64) -> bool {
        self.registered_value.load(Ordering::Acquire) >= value || self.completed_value() >= value
    }

    #[must_use]
    pub fn has_pending_signals(&self) -> bool {
        self.has_pending_signals.load(Ordering::Acquire)
    }

    pub fn set_has_pending_signals(&self, has_pending: bool) {
        self.has_pending_signals
            .store(has_pending, Ordering::Release);
    }

    #[must_use]
    pub fn completed_value_ptr(&self) -> u64 {
        let ptr: *const AtomicU64 = &raw const self.completed_value;
        u64::try_from(ptr.expose_provenance()).unwrap_or(0)
    }
}

fn copy_published_views<V>(
    map: &PublishedMap<(u64, u64), V>,
    device_handle: u64,
    src_handles: &[u64],
    dst_handles: &[u64],
) -> Result<(), D3D12XError> {
    map.modify(|next| {
        let mut snapshot = Vec::new();
        for (&src_h, &dst_h) in src_handles.iter().zip(dst_handles.iter()) {
            snapshot
                .try_reserve(1)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            snapshot.push((dst_h, next.get(&(device_handle, src_h)).cloned()));
        }
        for (dst_h, maybe_view) in snapshot {
            match maybe_view {
                Some(v) => drop(next.insert((device_handle, dst_h), v)),
                None => drop(next.remove(&(device_handle, dst_h))),
            }
        }
        Ok(())
    })
}

#[derive(Clone)]
pub(crate) struct FastTableViews {
    devices: PublishedMap<u64, DeviceFastInfo>,
    resources: PublishedMap<u64, ResourceFastInfo>,
    heaps: PublishedMap<u64, D3D12HeapDesc>,
    descriptor_heaps: PublishedMap<u64, DescriptorHeapFastInfo>,
    command_queues: PublishedMap<u64, D3D12CommandQueueDesc>,
    command_allocators: PublishedMap<u64, ()>,
    command_lists: PublishedMap<u64, CommandListFastState>,
    fences: PublishedMap<u64, FenceAtomicState>,
    root_signatures: PublishedMap<u64, RootArgumentLayout>,
    pipeline_states: PublishedMap<u64, PipelineStateDescriptor>,
    command_signatures: PublishedMap<u64, ()>,
    rtv_views: PublishedMap<(u64, u64), RtvDescriptor>,
    dsv_views: PublishedMap<(u64, u64), DsvDescriptor>,
}

impl FastTableViews {
    pub(crate) fn new() -> Self {
        Self {
            devices: PublishedMap::new(),
            resources: PublishedMap::new(),
            heaps: PublishedMap::new(),
            descriptor_heaps: PublishedMap::new(),
            command_queues: PublishedMap::new(),
            command_allocators: PublishedMap::new(),
            command_lists: PublishedMap::new(),
            fences: PublishedMap::new(),
            root_signatures: PublishedMap::new(),
            pipeline_states: PublishedMap::new(),
            command_signatures: PublishedMap::new(),
            rtv_views: PublishedMap::new(),
            dsv_views: PublishedMap::new(),
        }
    }

    pub(crate) fn insert_device(&self, handle: u64, info: DeviceFastInfo) {
        drop(self.devices.insert(handle, info));
    }

    pub(crate) fn remove_device(&self, handle: u64) {
        drop(self.devices.remove(&handle));
        self.rtv_views
            .modify(|next| next.retain(|&(dev, _), _| dev != handle));
        self.dsv_views
            .modify(|next| next.retain(|&(dev, _), _| dev != handle));
    }

    pub(crate) fn device(&self, handle: u64) -> Option<DeviceFastInfo> {
        self.devices.get(&handle).map(|info| *info)
    }

    pub(crate) fn insert_resource(&self, handle: u64, info: ResourceFastInfo) {
        drop(self.resources.insert(handle, info));
    }

    pub(crate) fn remove_resource(&self, handle: u64) {
        drop(self.resources.remove(&handle));
    }

    pub(crate) fn resource(&self, handle: u64) -> Option<ResourceFastInfo> {
        self.resources.get(&handle).map(|info| *info)
    }

    pub(crate) fn insert_heap(&self, handle: u64, desc: D3D12HeapDesc) {
        drop(self.heaps.insert(handle, desc));
    }

    pub(crate) fn remove_heap(&self, handle: u64) {
        drop(self.heaps.remove(&handle));
    }

    pub(crate) fn heap_desc(&self, handle: u64) -> Option<D3D12HeapDesc> {
        self.heaps.get(&handle).map(|desc| *desc)
    }

    pub(crate) fn insert_descriptor_heap(&self, handle: u64, info: DescriptorHeapFastInfo) {
        drop(self.descriptor_heaps.insert(handle, info));
    }

    pub(crate) fn remove_descriptor_heap(&self, handle: u64) {
        drop(self.descriptor_heaps.remove(&handle));
    }

    pub(crate) fn descriptor_heap(&self, handle: u64) -> Option<DescriptorHeapFastInfo> {
        self.descriptor_heaps.get(&handle).map(|info| *info)
    }

    pub(crate) fn insert_command_queue(&self, handle: u64, desc: D3D12CommandQueueDesc) {
        drop(self.command_queues.insert(handle, desc));
    }

    pub(crate) fn remove_command_queue(&self, handle: u64) {
        drop(self.command_queues.remove(&handle));
    }

    pub(crate) fn command_queue_desc(&self, handle: u64) -> Option<D3D12CommandQueueDesc> {
        self.command_queues.get(&handle).map(|desc| *desc)
    }

    pub(crate) fn insert_command_allocator(&self, handle: u64) {
        drop(self.command_allocators.insert(handle, ()));
    }

    pub(crate) fn remove_command_allocator(&self, handle: u64) {
        drop(self.command_allocators.remove(&handle));
    }

    pub(crate) fn has_command_allocator(&self, handle: u64) -> bool {
        self.command_allocators.get(&handle).is_some()
    }

    pub(crate) fn insert_command_list(
        &self,
        handle: u64,
        device_handle: u64,
        list_type: u32,
        closed: bool,
        local_tx: DrainSender<PipelinedCmdOp>,
    ) {
        drop(self.command_lists.insert(
            handle,
            CommandListFastState::new(device_handle, list_type, closed, local_tx),
        ));
    }

    pub(crate) fn remove_command_list(&self, handle: u64) {
        drop(self.command_lists.remove(&handle));
    }

    pub(crate) fn command_list(&self, handle: u64) -> Option<Arc<CommandListFastState>> {
        self.command_lists.get(&handle)
    }

    pub(crate) fn insert_fence(&self, handle: u64, state: Arc<FenceAtomicState>) {
        drop(self.fences.insert_arc(handle, state));
    }

    pub(crate) fn remove_fence(&self, handle: u64) {
        drop(self.fences.remove(&handle));
    }

    pub(crate) fn fence(&self, handle: u64) -> Option<Arc<FenceAtomicState>> {
        self.fences.get(&handle)
    }

    pub(crate) fn insert_root_signature(&self, handle: u64, layout: RootArgumentLayout) {
        drop(self.root_signatures.insert(handle, layout));
    }

    pub(crate) fn remove_root_signature(&self, handle: u64) {
        drop(self.root_signatures.remove(&handle));
    }

    pub(crate) fn root_signature(&self, handle: u64) -> Option<Arc<RootArgumentLayout>> {
        self.root_signatures.get(&handle)
    }

    pub(crate) fn insert_pipeline_state(
        &self,
        handle: u64,
        descriptor: Arc<PipelineStateDescriptor>,
    ) {
        drop(self.pipeline_states.insert_arc(handle, descriptor));
    }

    pub(crate) fn remove_pipeline_state(&self, handle: u64) {
        drop(self.pipeline_states.remove(&handle));
    }

    pub(crate) fn pipeline_state(&self, handle: u64) -> Option<Arc<PipelineStateDescriptor>> {
        self.pipeline_states.get(&handle)
    }

    pub(crate) fn insert_command_signature(&self, handle: u64) {
        drop(self.command_signatures.insert(handle, ()));
    }

    pub(crate) fn remove_command_signature(&self, handle: u64) {
        drop(self.command_signatures.remove(&handle));
    }

    pub(crate) fn has_command_signature(&self, handle: u64) -> bool {
        self.command_signatures.get(&handle).is_some()
    }

    pub(crate) fn set_rtv_view(&self, device_handle: u64, cpu_handle: u64, view: RtvDescriptor) {
        drop(self.rtv_views.insert((device_handle, cpu_handle), view));
    }

    pub(crate) fn rtv_view(&self, device_handle: u64, cpu_handle: u64) -> Option<RtvDescriptor> {
        self.rtv_views
            .get(&(device_handle, cpu_handle))
            .map(|view| *view)
    }

    pub(crate) fn retain_rtv_views_outside(
        &self,
        device_handle: u64,
        cpu_start: u64,
        cpu_end: u64,
    ) {
        self.rtv_views.modify(|next| {
            next.retain(|&(dev, h), _| dev != device_handle || h < cpu_start || h >= cpu_end);
        });
    }

    pub(crate) fn copy_rtv_views(
        &self,
        device_handle: u64,
        src_handles: &[u64],
        dst_handles: &[u64],
    ) -> Result<(), D3D12XError> {
        copy_published_views(&self.rtv_views, device_handle, src_handles, dst_handles)
    }

    pub(crate) fn set_dsv_view(&self, device_handle: u64, cpu_handle: u64, view: DsvDescriptor) {
        drop(self.dsv_views.insert((device_handle, cpu_handle), view));
    }

    pub(crate) fn dsv_view(&self, device_handle: u64, cpu_handle: u64) -> Option<DsvDescriptor> {
        self.dsv_views
            .get(&(device_handle, cpu_handle))
            .map(|view| *view)
    }

    pub(crate) fn retain_dsv_views_outside(
        &self,
        device_handle: u64,
        cpu_start: u64,
        cpu_end: u64,
    ) {
        self.dsv_views.modify(|next| {
            next.retain(|&(dev, h), _| dev != device_handle || h < cpu_start || h >= cpu_end);
        });
    }

    pub(crate) fn copy_dsv_views(
        &self,
        device_handle: u64,
        src_handles: &[u64],
        dst_handles: &[u64],
    ) -> Result<(), D3D12XError> {
        copy_published_views(&self.dsv_views, device_handle, src_handles, dst_handles)
    }
}
