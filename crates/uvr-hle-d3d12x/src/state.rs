// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
use std::sync::{Arc, Weak};
use std::time::Instant;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DrawVariantKey, GraphicsDevice, ImageHandle, ImageUsageFlags,
    InlineSamplerBinding, PipelineHandle, PipelineResolver, PipelineStateDescriptor, PixelFormat,
    PrimitiveTopology, SamplerDesc, ScissorOp, SubmissionTicket, SurfaceHandleOwner, Swapchain,
    ViewportOp,
};
use uvr_guest_mem::GuestBuffer;

use crate::abi::{
    D3D12CommandQueueDesc, D3D12HeapDesc, D3D12HeapProperties, D3D12Luid, D3D12ResourceDesc,
    effective_mip_levels,
};
use crate::error::D3D12XError;
use crate::global_va_table::GlobalVaTableState;
use crate::guids::Guid;
use crate::pso_record::ShaderBytecodeStore;
pub use crate::state_aux::{
    BlobState, BufferSyncState, CommandSignatureState, DeferredFenceSignal, DescriptorHeapState,
    DeserializerState, FenceState, PendingFenceSignal, PipelineState, QueryHeapState,
    ResourceBackingFlags, RootSignatureState, TableScanLimit, VersionedDeserializerState,
    alloc_guest_arena, resource_table_scan_limit, table_scan_limit,
};
pub use crate::state_inner::D3D12XInner;
pub use crate::state_ops::{
    BoundIndexBuffer, BoundRootView, BoundVertexBuffer, BufferSource, BundleRootConstantOverlay,
    CbvSrvUavDescriptor, DsvDescriptor, RecordedBufferImageCopy, RecordedCmdOp,
    RecordedDispatchState, RecordedDrawState, RecordedTouch, RootBindingView, RootViewSource,
    RtvDescriptor, apply_root_constant_overlay,
};
use crate::va_map::GpuVaMap;

const INITIAL_CPU_DESCRIPTOR_PTR: u64 = 0x0000_0200_0000_0000;
const INITIAL_GPU_DESCRIPTOR_PTR: u64 = 0x0000_0300_0000_0000;

#[derive(Default)]
pub struct ObjectMeta {
    pub private_data: HashMap<Guid, Vec<u8>>,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacedSrvImageKey {
    pub gpu_va: u64,
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub effective_mip_levels: u32,
    pub format: u32,
    pub layout: u32,
    pub sample_count: u32,
}

impl PlacedSrvImageKey {
    #[must_use]
    pub fn from_desc(gpu_va: u64, desc: &D3D12ResourceDesc) -> Self {
        Self {
            gpu_va,
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.depth_or_array_size.max(1),
            effective_mip_levels: effective_mip_levels(desc),
            format: desc.format,
            layout: desc.layout,
            sample_count: desc.sample_desc.count.max(1),
        }
    }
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

pub struct DeviceState {
    pub meta: ObjectMeta,
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub swapchain: Option<Box<dyn Swapchain>>,
    pub swapchain_owner: Option<Weak<dyn SurfaceHandleOwner>>,
    pub swapchain_init_failed: bool,
    pub eager_fallback_extent: bool,
    pub pipeline_resolver: Option<Arc<dyn PipelineResolver>>,
    pub luid: D3D12Luid,
    pub va_map: GpuVaMap,
    pub next_cpu_desc_ptr: u64,
    pub next_gpu_desc_ptr: u64,
    pub rtv_views: HashMap<u64, RtvDescriptor>,
    pub dsv_views: HashMap<u64, DsvDescriptor>,
    pub cbv_srv_uav_views: HashMap<u64, CbvSrvUavDescriptor>,
    pub sampler_views: HashMap<u64, SamplerDesc>,
    pub placed_srv_images: HashMap<PlacedSrvImageKey, u64>,
    pub placed_srv_image_keys: HashMap<u64, PlacedSrvImageKey>,
    pub resolved_pipelines: BTreeMap<(ContentDigest, DrawVariantKey), PipelineHandle>,
    pub pipeline_descriptor_slots: HashMap<PipelineHandle, u32>,
    pub pipeline_sampler_slots: HashMap<PipelineHandle, u32>,
    pub pipeline_table_slot_limits: HashMap<PipelineHandle, Vec<(u32, u32)>>,
    pub pipeline_sampler_table_slot_limits: HashMap<PipelineHandle, Vec<(u32, u32)>>,
    pub pipeline_inline_samplers: HashMap<PipelineHandle, Vec<InlineSamplerBinding>>,
    pub pipeline_uses_sampler_heap: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_global_va_table: HashMap<PipelineHandle, bool>,
    pub pipeline_workgroup_sizes: HashMap<PipelineHandle, [u32; 3]>,
    pub last_frame_instant: Option<Instant>,
    pub next_frame_token: u64,
    pub present_count: u64,
    pub uma_staging_slots: Vec<UmaStagingSlot>,
    pub(crate) global_va_table: GlobalVaTableState,
    pub buffer_refcounts: HashMap<BufferHandle, usize>,
    pub buffer_sync: HashMap<BufferHandle, BufferSyncState>,
    pub image_refcounts: HashMap<ImageHandle, usize>,
    pub image_sync: HashMap<ImageHandle, ImageSyncState>,
}

impl DeviceState {
    #[must_use]
    pub fn new(
        gpu_device: Option<Arc<dyn GraphicsDevice>>,
        pipeline_resolver: Option<Arc<dyn PipelineResolver>>,
    ) -> Self {
        let luid = gpu_device.as_ref().map_or(
            D3D12Luid {
                low_part: 0x5556_5201,
                high_part: 0,
            },
            |dev| {
                let uuid = dev.capabilities().device_uuid;
                let low = u32::from_le_bytes([uuid[0], uuid[1], uuid[2], uuid[3]]);
                let high = i32::from_le_bytes([uuid[4], uuid[5], uuid[6], uuid[7]]);
                let low_part = if low == 0 && high == 0 {
                    0x5556_5202
                } else {
                    low
                };
                D3D12Luid {
                    low_part,
                    high_part: high,
                }
            },
        );
        Self {
            meta: ObjectMeta::default(),
            gpu_device,
            swapchain: None,
            swapchain_owner: None,
            swapchain_init_failed: false,
            eager_fallback_extent: false,
            pipeline_resolver,
            luid,
            va_map: GpuVaMap::new(),
            next_cpu_desc_ptr: INITIAL_CPU_DESCRIPTOR_PTR,
            next_gpu_desc_ptr: INITIAL_GPU_DESCRIPTOR_PTR,
            rtv_views: HashMap::new(),
            dsv_views: HashMap::new(),
            cbv_srv_uav_views: HashMap::new(),
            sampler_views: HashMap::new(),
            placed_srv_images: HashMap::new(),
            placed_srv_image_keys: HashMap::new(),
            resolved_pipelines: BTreeMap::new(),
            pipeline_descriptor_slots: HashMap::new(),
            pipeline_sampler_slots: HashMap::new(),
            pipeline_table_slot_limits: HashMap::new(),
            pipeline_sampler_table_slot_limits: HashMap::new(),
            pipeline_inline_samplers: HashMap::new(),
            pipeline_uses_sampler_heap: HashMap::new(),
            pipeline_uses_global_va_table: HashMap::new(),
            pipeline_workgroup_sizes: HashMap::new(),
            last_frame_instant: None,
            next_frame_token: 1,
            present_count: 0,
            uma_staging_slots: Vec::new(),
            global_va_table: GlobalVaTableState::default(),
            buffer_refcounts: HashMap::new(),
            buffer_sync: HashMap::new(),
            image_refcounts: HashMap::new(),
            image_sync: HashMap::new(),
        }
    }

    pub fn destroy_uma_staging(&mut self) {
        let slots = std::mem::take(&mut self.uma_staging_slots);
        let va_table_bufs = self.global_va_table.take_all_buffers();
        if let Some(gpu_dev) = self.gpu_device.as_ref() {
            for slot in slots {
                if let Err(err) = gpu_dev.destroy_buffer(slot.buffer) {
                    eprintln!("uvr-hle-d3d12x: failed destroying UMA staging buffer: {err}");
                }
            }
            for buf in va_table_bufs {
                if let Err(err) = gpu_dev.destroy_buffer(buf) {
                    eprintln!("uvr-hle-d3d12x: failed destroying global VA table buffer: {err}");
                }
            }
        }
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        self.destroy_uma_staging();
        if let Some(resolver) = &self.pipeline_resolver
            && let Err(err) = resolver.persist_cache_on_shutdown()
        {
            eprintln!("uvr-hle-d3d12x: failed persisting pipeline cache on device drop: {err}");
        }
    }
}

pub struct HeapState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12HeapDesc,
    pub base_va: u64,
}

#[derive(Default)]
pub struct ImageSyncState {
    pub gpu_written: bool,
    pub cpu_image_dirty: bool,
    pub dirty_generation: u64,
    pub last_uma_image_digest: Option<[u8; 32]>,
}

pub struct ResourceState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12ResourceDesc,
    pub heap_props: D3D12HeapProperties,
    pub heap_flags: u32,
    pub byte_size: u64,
    pub gpu_va: u64,
    pub is_placed: bool,
    pub is_uma_backed: bool,
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub gpu_buffer: Option<BufferHandle>,
    pub gpu_image: Option<ImageHandle>,
    pub gpu_image_usage: ImageUsageFlags,
    pub backing_flags: ResourceBackingFlags,
    pub cpu_backing: Option<GuestBuffer>,
    pub map_count: u32,
    pub host_alloc: Option<(u64, u64)>,
}

pub struct CommandQueueState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub desc: D3D12CommandQueueDesc,
    pub last_ticket: Option<SubmissionTicket>,
    pub pending_waits: Vec<SubmissionTicket>,
    pub pending_fence_waits: Vec<(u64, u64)>,
    pub last_write_seq: u64,
}

pub struct CommandAllocatorState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub list_type: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandListUploadArena {
    pub base: NonZeroU64,
    pub size: u64,
    pub cursor: u64,
    pub attributes: u64,
}

pub struct CommandListState {
    pub meta: ObjectMeta,
    pub device_handle: u64,
    pub list_type: u32,
    pub allocator_handle: u64,
    pub closed: bool,
    pub recorded_ops: Vec<RecordedCmdOp>,
    pub recorded_touches: Vec<RecordedTouch>,
    pub last_clear_depth: Option<f32>,
    pub last_depth_bounds: Option<(f32, f32)>,
    pub bound_pso: Option<Arc<PipelineStateDescriptor>>,
    pub pso_set: bool,
    pub primitive_topology: Option<PrimitiveTopology>,
    pub vertex_strides: Vec<u32>,
    pub vertex_slot_ranges_set: Vec<(usize, usize)>,
    pub index_format: Option<PixelFormat>,
    pub bound_rtv_formats: Vec<PixelFormat>,
    pub bound_rtv_resources: Vec<Option<u64>>,
    pub bound_dsv_format: PixelFormat,
    pub bound_dsv_resource: Option<u64>,
    pub viewport: Option<ViewportOp>,
    pub scissor: Option<ScissorOp>,
    pub stencil_ref: Option<u32>,
    pub blend_factor: Option<[f32; 4]>,
    pub bound_vertex_buffers: Vec<Option<BoundVertexBuffer>>,
    pub bound_index_buffer: Option<BoundIndexBuffer>,
    pub graphics_root_constants: Vec<u32>,
    pub compute_root_constants: Vec<u32>,
    pub graphics_root_constant_overlay: BundleRootConstantOverlay,
    pub compute_root_constant_overlay: BundleRootConstantOverlay,
    pub graphics_root_views: Vec<BoundRootView>,
    pub compute_root_views: Vec<BoundRootView>,
    pub graphics_root_tables: Vec<(u32, u64)>,
    pub compute_root_tables: Vec<(u32, u64)>,
    pub bound_graphics_root_sig: Option<u64>,
    pub bound_compute_root_sig: Option<u64>,
    pub bound_descriptor_heaps: Vec<u64>,
    pub upload_arena: Option<CommandListUploadArena>,
}

impl CommandListState {
    #[must_use]
    pub(crate) fn new(
        device_handle: u64,
        list_type: u32,
        allocator_handle: u64,
        bound_pso: Option<Arc<PipelineStateDescriptor>>,
        closed: bool,
    ) -> Self {
        let pso_set = bound_pso.is_some();
        Self {
            meta: ObjectMeta::default(),
            device_handle,
            list_type,
            allocator_handle,
            closed,
            recorded_ops: Vec::new(),
            recorded_touches: Vec::new(),
            last_clear_depth: None,
            last_depth_bounds: None,
            bound_pso,
            pso_set,
            primitive_topology: None,
            vertex_strides: Vec::new(),
            vertex_slot_ranges_set: Vec::new(),
            index_format: None,
            bound_rtv_formats: Vec::new(),
            bound_rtv_resources: Vec::new(),
            bound_dsv_format: PixelFormat::Unknown,
            bound_dsv_resource: None,
            viewport: None,
            scissor: None,
            stencil_ref: None,
            blend_factor: None,
            bound_vertex_buffers: Vec::new(),
            bound_index_buffer: None,
            graphics_root_constants: Vec::new(),
            compute_root_constants: Vec::new(),
            graphics_root_constant_overlay: BundleRootConstantOverlay::default(),
            compute_root_constant_overlay: BundleRootConstantOverlay::default(),
            graphics_root_views: Vec::new(),
            compute_root_views: Vec::new(),
            graphics_root_tables: Vec::new(),
            compute_root_tables: Vec::new(),
            bound_graphics_root_sig: None,
            bound_compute_root_sig: None,
            bound_descriptor_heaps: Vec::new(),
            upload_arena: None,
        }
    }

    pub(crate) fn clear_dynamic_state(
        &mut self,
        bound_pso: Option<Arc<PipelineStateDescriptor>>,
        pso_set: bool,
    ) {
        self.bound_pso = bound_pso;
        self.pso_set = pso_set;
        self.primitive_topology = None;
        self.vertex_strides.clear();
        self.vertex_slot_ranges_set.clear();
        self.index_format = None;
        self.bound_rtv_formats.clear();
        self.bound_rtv_resources.clear();
        self.bound_dsv_format = PixelFormat::Unknown;
        self.bound_dsv_resource = None;
        self.viewport = None;
        self.scissor = None;
        self.stencil_ref = None;
        self.blend_factor = None;
        self.bound_vertex_buffers.clear();
        self.bound_index_buffer = None;
        self.graphics_root_constants.clear();
        self.compute_root_constants.clear();
        self.graphics_root_constant_overlay.clear();
        self.compute_root_constant_overlay.clear();
        self.graphics_root_views.clear();
        self.compute_root_views.clear();
        self.graphics_root_tables.clear();
        self.compute_root_tables.clear();
        self.bound_graphics_root_sig = None;
        self.bound_compute_root_sig = None;
        self.bound_descriptor_heaps.clear();
    }
}

pub fn insert_unique<V>(map: &mut HashMap<u64, V>, key: u64, value: V) -> Result<(), D3D12XError> {
    match map.entry(key) {
        Entry::Vacant(slot) => {
            if *slot.insert_entry(value).key() == key {
                Ok(())
            } else {
                Err(D3D12XError::HandleSpaceExhausted)
            }
        }
        Entry::Occupied(_) => Err(D3D12XError::HandleSpaceExhausted),
    }
}

pub struct ObjectTables {
    next_id: Option<NonZeroU64>,
    pub virtual_memory_configured: bool,
    pub devices: HashMap<u64, DeviceState>,
    pub heaps: HashMap<u64, HeapState>,
    pub resources: HashMap<u64, ResourceState>,
    pub descriptor_heaps: HashMap<u64, DescriptorHeapState>,
    pub command_queues: HashMap<u64, CommandQueueState>,
    pub command_allocators: HashMap<u64, CommandAllocatorState>,
    pub command_lists: HashMap<u64, CommandListState>,
    pub fences: HashMap<u64, FenceState>,
    pub root_signatures: HashMap<u64, RootSignatureState>,
    pub pipeline_states: HashMap<u64, PipelineState>,
    pub query_heaps: HashMap<u64, QueryHeapState>,
    pub command_signatures: HashMap<u64, CommandSignatureState>,
    pub blobs: HashMap<u64, BlobState>,
    pub deserializers: HashMap<u64, DeserializerState>,
    pub versioned_deserializers: HashMap<u64, VersionedDeserializerState>,
    pub(crate) shader_store: ShaderBytecodeStore,
}

impl ObjectTables {
    pub(crate) fn new() -> Self {
        Self {
            next_id: Some(NonZeroU64::MIN),
            virtual_memory_configured: false,
            devices: HashMap::new(),
            heaps: HashMap::new(),
            resources: HashMap::new(),
            descriptor_heaps: HashMap::new(),
            command_queues: HashMap::new(),
            command_allocators: HashMap::new(),
            command_lists: HashMap::new(),
            fences: HashMap::new(),
            root_signatures: HashMap::new(),
            pipeline_states: HashMap::new(),
            query_heaps: HashMap::new(),
            command_signatures: HashMap::new(),
            blobs: HashMap::new(),
            deserializers: HashMap::new(),
            versioned_deserializers: HashMap::new(),
            shader_store: ShaderBytecodeStore::new(),
        }
    }

    #[must_use]
    pub fn pso_descriptor(&self, handle: u64) -> Option<Arc<PipelineStateDescriptor>> {
        self.pipeline_states
            .get(&handle)
            .map(|pso| Arc::clone(&pso.descriptor))
    }

    pub fn alloc_handle(&mut self) -> Result<u64, D3D12XError> {
        let current = self.next_id.ok_or(D3D12XError::HandleSpaceExhausted)?;
        self.next_id = current.checked_add(1);
        Ok(current.get())
    }

    #[must_use]
    pub fn gpu_device_for(&self, device_handle: u64) -> Option<Arc<dyn GraphicsDevice>> {
        self.devices
            .get(&device_handle)
            .and_then(|dev| dev.gpu_device.as_ref().map(Arc::clone))
    }

    #[must_use]
    pub fn pipeline_resolver_for(&self, device_handle: u64) -> Option<Arc<dyn PipelineResolver>> {
        self.devices
            .get(&device_handle)
            .and_then(|dev| dev.pipeline_resolver.as_ref().map(Arc::clone))
    }
}
