// SPDX-License-Identifier: MIT

#[path = "state_image_tracking.rs"]
mod image_tracking;

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::{Arc, Weak};
use std::time::Instant;

use uvr_actor::DrainReceiver;
use uvr_gfx_core::{
    BufferHandle, ContentDigest, DrawVariantKey, GraphicsDevice, ImageHandle,
    ImageSubresourceRange, ImageUsageFlags, InlineSamplerBinding, PipelineHandle, PipelineResolver,
    PipelineStateDescriptor, PixelFormat, PrimitiveTopology, SamplerDesc, ScissorOp,
    SubmissionTicket, SurfaceHandleOwner, Swapchain, ViewportOp,
};
use uvr_guest_mem::GuestBuffer;

use self::image_tracking::device_luid_for;
pub(crate) use self::image_tracking::{DeviceImageTracking, StencilAliasTracker, StencilAliasUndo};
use crate::abi::{D3D12CommandQueueDesc, D3D12HeapProperties, D3D12Luid, D3D12ResourceDesc};
use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::buffer_stride_table::BufferStrideTableState;
use crate::depth_color_alias::DepthColorAliasTracker;
pub use crate::device_placed_srv::PlacedSrvImageKey;
use crate::dxgi_abi::{
    DEFAULT_MAX_FRAME_LATENCY, DxgiAdapterState, DxgiDeviceState, DxgiOutputState,
};
use crate::error::D3D12XError;
use crate::fast_cmd_ops::PipelinedCmdOp;
use crate::fast_views::FastTableViews;
use crate::global_va_table::GlobalVaTableState;
use crate::guids::Guid;
pub(crate) use crate::image_descriptor_access::FixedImageBindings;
pub use crate::image_descriptor_access::ImageDescriptorAccess;
use crate::pso_record::ShaderBytecodeStore;
use crate::queue_submit::device_submit_gate::DeviceSubmitGate;
use crate::raw_uma_heap_buffers::RawUmaHeapBufferPool;
pub use crate::resource_table_scan::{TableScanLimit, resource_table_scan_limit, table_scan_limit};
pub(crate) use crate::state_aux::UmaStagingSlotState;
pub use crate::state_aux::{
    BlobState, BufferSyncState, CommandSignatureState, DeferredFenceSignal, DescriptorHeapState,
    DeserializerState, FenceState, HeapGuestAddressCache, HeapState, IndirectActionKind,
    IndirectArgumentDesc, IndirectDiagnosticState, PendingFenceSignal, PipelineState,
    QueryHeapState, ResourceBackingFlags, RootSignatureState, UmaStagingSlot,
    VersionedDeserializerState, alloc_guest_arena,
};
pub use crate::state_inner::D3D12XInner;
pub use crate::state_ops::{
    BoundIndexBuffer, BoundRootView, BoundVertexBuffer, BufferSource, BundleRootConstantOverlay,
    CbvSrvUavDescriptor, DsvDescriptor, RecordedBufferImageCopy, RecordedCmdOp,
    RecordedDispatchState, RecordedDrawState, RecordedIndirectState, RecordedIndirectTarget,
    RecordedTouch, RootBindingView, RootViewKind, RootViewSource, RtvDescriptor,
    apply_root_constant_overlay,
};
pub use crate::storage_companion::StorageCompanionMap;
use crate::uma_image_stream::BackgroundImagePacer;
pub use crate::uma_image_sync::ImageSyncState;
use crate::uma_staging_pool::{UmaChunkStagingSlot, destroy_device_uma_staging};
use crate::va_map::GpuVaMap;

const INITIAL_CPU_DESCRIPTOR_PTR: u64 = 0x0000_0200_0000_0000;
const INITIAL_GPU_DESCRIPTOR_PTR: u64 = 0x0000_0300_0000_0000;

#[derive(Default)]
pub struct ObjectMeta {
    pub private_data: HashMap<Guid, Vec<u8>>,
    pub name: String,
}

pub struct DeviceState {
    pub ref_count: usize,
    pub meta: ObjectMeta,
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub swapchain: Option<Box<dyn Swapchain>>,
    pub swapchain_owner: Option<Weak<dyn SurfaceHandleOwner>>,
    pub swapchain_init_failed: bool,
    pub eager_fallback_extent: bool,
    pub pipeline_resolver: Option<Arc<dyn PipelineResolver>>,
    pub luid: D3D12Luid,
    pub dxgi_device_handle: Option<u64>,
    pub dxgi_adapter_handle: Option<u64>,
    pub dxgi_output_handle: Option<u64>,
    pub dxgi_max_frame_latency: u32,
    pub dxgi_gpu_thread_priority: i32,
    pub va_map: GpuVaMap,
    pub next_cpu_desc_ptr: u64,
    pub next_gpu_desc_ptr: u64,
    pub cbv_srv_uav_views: HashMap<u64, CbvSrvUavDescriptor>,
    pub explicit_null_cbv_srv_uav_views: HashSet<u64>,
    pub cbv_srv_uav_views_generation: u64,
    pub sampler_views: HashMap<u64, SamplerDesc>,
    pub placed_srv_images: HashMap<PlacedSrvImageKey, u64>,
    pub placed_srv_image_keys: HashMap<u64, PlacedSrvImageKey>,
    pub resources_by_gpu_va: HashMap<u64, Vec<u64>>,
    pub resource_to_heap_slots: HashMap<u64, HashSet<(u64, u32)>>,
    pub resolved_pipelines: BTreeMap<(ContentDigest, DrawVariantKey), PipelineHandle>,
    pub pipeline_descriptor_slots: HashMap<PipelineHandle, u32>,
    pub pipeline_sampler_slots: HashMap<PipelineHandle, u32>,
    pub pipeline_table_slot_limits: HashMap<PipelineHandle, Vec<(u32, u32)>>,
    pub pipeline_sampler_table_slot_limits: HashMap<PipelineHandle, Vec<(u32, u32)>>,
    pub pipeline_inline_samplers: HashMap<PipelineHandle, Vec<InlineSamplerBinding>>,
    pub pipeline_sampled_image_bindings: HashMap<PipelineHandle, Arc<[u32]>>,
    pub pipeline_storage_image_bindings: HashMap<PipelineHandle, Arc<[u32]>>,
    pub pipeline_uses_sampler_heap: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_resource_heap: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_resource_heap_sampled_images: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_resource_heap_storage_images: HashMap<PipelineHandle, bool>,
    pub resource_heap_variants: HashMap<ContentDigest, Vec<DrawVariantKey>>,
    pub pipeline_uses_global_va_table: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_heap_guest_address: HashMap<PipelineHandle, bool>,
    pub pipeline_uses_buffer_stride_table: HashMap<PipelineHandle, bool>,
    pub pipeline_workgroup_sizes: HashMap<PipelineHandle, [u32; 3]>,
    pub pipeline_writes_depth: HashMap<PipelineHandle, bool>,
    pub pipeline_reads_stencil: HashMap<PipelineHandle, bool>,
    pub pipeline_writes_stencil: HashMap<PipelineHandle, bool>,
    pub(crate) heap_topology_epoch: u64,
    pub last_frame_instant: Option<Instant>,
    pub next_frame_token: u64,
    pub present_count: u64,
    pub uma_staging_slots: Vec<UmaStagingSlot>,
    pub(crate) uma_chunk_staging_slots: [Option<UmaChunkStagingSlot>; 2],
    pub(crate) chunk_staging_used_since_present: bool,
    pub(crate) quiet_presents_without_chunk_staging: usize,
    pub(crate) raw_uma_heap_buffers: RawUmaHeapBufferPool,
    pub(crate) global_va_table: GlobalVaTableState,
    pub global_va_write_epoch: u64,
    pub global_va_write_seq: u64,
    pub gpu_write_seq: u64,
    pub(crate) buffer_stride_table: BufferStrideTableState,
    pub buffer_refcounts: HashMap<BufferHandle, usize>,
    pub buffer_sync: HashMap<BufferHandle, BufferSyncState>,
    pub(crate) uma_dirty_tracker: Arc<UmaDirtyTracker>,
    pub buffer_bda_cache: HashMap<BufferHandle, u64>,
    pub image_refcounts: HashMap<ImageHandle, usize>,
    pub image_sync: HashMap<ImageHandle, ImageSyncState>,
    pub(crate) depth_aliases: DepthColorAliasTracker,
    pub(crate) image_tracking: DeviceImageTracking,
    pub storage_companions: StorageCompanionMap,
    pub(crate) background_images: BackgroundImagePacer,
    pub(crate) submit_gate: DeviceSubmitGate,
    pub indirect_diagnostics: IndirectDiagnosticState,
}

impl DeviceState {
    #[must_use]
    pub fn new(
        gpu_device: Option<Arc<dyn GraphicsDevice>>,
        pipeline_resolver: Option<Arc<dyn PipelineResolver>>,
    ) -> Self {
        let luid = device_luid_for(gpu_device.as_ref());
        Self {
            ref_count: 1,
            meta: ObjectMeta::default(),
            gpu_device,
            swapchain: None,
            swapchain_owner: None,
            swapchain_init_failed: false,
            eager_fallback_extent: false,
            pipeline_resolver,
            luid,
            dxgi_device_handle: None,
            dxgi_adapter_handle: None,
            dxgi_output_handle: None,
            dxgi_max_frame_latency: DEFAULT_MAX_FRAME_LATENCY,
            dxgi_gpu_thread_priority: 0,
            va_map: GpuVaMap::new(),
            next_cpu_desc_ptr: INITIAL_CPU_DESCRIPTOR_PTR,
            next_gpu_desc_ptr: INITIAL_GPU_DESCRIPTOR_PTR,
            cbv_srv_uav_views: HashMap::new(),
            explicit_null_cbv_srv_uav_views: HashSet::new(),
            cbv_srv_uav_views_generation: 0,
            sampler_views: HashMap::new(),
            placed_srv_images: HashMap::new(),
            placed_srv_image_keys: HashMap::new(),
            resources_by_gpu_va: HashMap::new(),
            resource_to_heap_slots: HashMap::new(),
            resolved_pipelines: BTreeMap::new(),
            pipeline_descriptor_slots: HashMap::new(),
            pipeline_sampler_slots: HashMap::new(),
            pipeline_table_slot_limits: HashMap::new(),
            pipeline_sampler_table_slot_limits: HashMap::new(),
            pipeline_inline_samplers: HashMap::new(),
            pipeline_sampled_image_bindings: HashMap::new(),
            pipeline_storage_image_bindings: HashMap::new(),
            pipeline_uses_sampler_heap: HashMap::new(),
            pipeline_uses_resource_heap: HashMap::new(),
            pipeline_uses_resource_heap_sampled_images: HashMap::new(),
            pipeline_uses_resource_heap_storage_images: HashMap::new(),
            resource_heap_variants: HashMap::new(),
            pipeline_uses_global_va_table: HashMap::new(),
            pipeline_uses_heap_guest_address: HashMap::new(),
            pipeline_uses_buffer_stride_table: HashMap::new(),
            pipeline_workgroup_sizes: HashMap::new(),
            pipeline_writes_depth: HashMap::new(),
            pipeline_reads_stencil: HashMap::new(),
            pipeline_writes_stencil: HashMap::new(),
            heap_topology_epoch: 0,
            last_frame_instant: None,
            next_frame_token: 1,
            present_count: 0,
            uma_staging_slots: Vec::new(),
            uma_chunk_staging_slots: [None, None],
            chunk_staging_used_since_present: false,
            quiet_presents_without_chunk_staging: 0,
            raw_uma_heap_buffers: RawUmaHeapBufferPool::default(),
            global_va_table: GlobalVaTableState::default(),
            global_va_write_epoch: 0,
            global_va_write_seq: 0,
            gpu_write_seq: 0,
            buffer_stride_table: BufferStrideTableState::default(),
            buffer_refcounts: HashMap::new(),
            buffer_sync: HashMap::new(),
            uma_dirty_tracker: Arc::new(UmaDirtyTracker::new()),
            buffer_bda_cache: HashMap::new(),
            image_refcounts: HashMap::new(),
            image_sync: HashMap::new(),
            depth_aliases: DepthColorAliasTracker::default(),
            image_tracking: DeviceImageTracking::default(),
            storage_companions: StorageCompanionMap::default(),
            background_images: BackgroundImagePacer::default(),
            submit_gate: DeviceSubmitGate::new(),
            indirect_diagnostics: IndirectDiagnosticState::default(),
        }
    }

    pub(crate) fn evict_buffer_bda(&mut self, buf: BufferHandle) {
        self.buffer_bda_cache.retain(|&key, _| key != buf);
    }

    pub(crate) const fn bump_heap_topology_epoch(&mut self) {
        self.heap_topology_epoch = self.heap_topology_epoch.wrapping_add(1);
    }

    pub(crate) fn set_cbv_srv_uav_view(
        &mut self,
        handle: u64,
        value: Option<CbvSrvUavDescriptor>,
        explicit_null: bool,
    ) {
        if let Some(v) = value {
            self.cbv_srv_uav_views.extend([(handle, v)]);
            evict_set_key(&mut self.explicit_null_cbv_srv_uav_views, &handle);
        } else {
            evict_map_key(&mut self.cbv_srv_uav_views, &handle);
            if explicit_null {
                self.explicit_null_cbv_srv_uav_views.extend([handle]);
            } else {
                evict_set_key(&mut self.explicit_null_cbv_srv_uav_views, &handle);
            }
        }
        self.cbv_srv_uav_views_generation = self.cbv_srv_uav_views_generation.wrapping_add(1);
    }

    #[must_use]
    pub(crate) fn fixed_image_bindings(&self, pipeline: PipelineHandle) -> FixedImageBindings<'_> {
        FixedImageBindings {
            sampled: self
                .pipeline_sampled_image_bindings
                .get(&pipeline)
                .map_or(&[], AsRef::as_ref),
            storage: self
                .pipeline_storage_image_bindings
                .get(&pipeline)
                .map_or(&[], AsRef::as_ref),
        }
    }

    #[must_use]
    pub(crate) fn uses_resource_heap_pipeline(
        &self,
        digest: ContentDigest,
        variant: &DrawVariantKey,
    ) -> bool {
        self.resource_heap_variants
            .get(&digest)
            .is_some_and(|variants| variants.iter().any(|v| v == variant))
    }

    pub fn destroy_uma_staging(&mut self) {
        destroy_device_uma_staging(self);
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        self.submit_gate.close();
        self.destroy_uma_staging();
        if let Some(resolver) = &self.pipeline_resolver
            && let Err(err) = resolver.persist_cache_on_shutdown()
        {
            eprintln!("uvr-hle-d3d12x: failed persisting pipeline cache on device drop: {err}");
        }
    }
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
    pub last_tickets: Vec<SubmissionTicket>,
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
    pub bound_rtv_subresources: Vec<Option<ImageSubresourceRange>>,
    pub bound_dsv_format: PixelFormat,
    pub bound_dsv_resource: Option<u64>,
    pub bound_dsv_subresource: Option<ImageSubresourceRange>,
    pub viewports: Vec<ViewportOp>,
    pub scissors: Vec<ScissorOp>,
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
    pub(crate) local_rx: Option<DrainReceiver<PipelinedCmdOp>>,
}

pub fn try_insert_unique<V>(
    map: &mut HashMap<u64, V>,
    key: u64,
    value: V,
) -> Result<(), (D3D12XError, V)> {
    match map.entry(key) {
        Entry::Vacant(slot) => {
            let inserted = slot.insert_entry(value);
            if *inserted.key() == key {
                Ok(())
            } else {
                Err((D3D12XError::HandleSpaceExhausted, inserted.remove()))
            }
        }
        Entry::Occupied(_) => Err((D3D12XError::HandleSpaceExhausted, value)),
    }
}

pub fn insert_unique<V>(map: &mut HashMap<u64, V>, key: u64, value: V) -> Result<(), D3D12XError> {
    try_insert_unique(map, key, value).map_err(|(err, _)| err)
}

pub(crate) fn evict_map_key<K: Eq + std::hash::Hash, V>(map: &mut HashMap<K, V>, key: &K) {
    let removed = map.remove(key).is_some();
    debug_assert!(removed || !map.contains_key(key));
}

pub(crate) fn evict_set_key<K: Eq + std::hash::Hash>(set: &mut HashSet<K>, key: &K) {
    let removed = set.remove(key);
    debug_assert!(removed || !set.contains(key));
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
    pub dxgi_devices: HashMap<u64, DxgiDeviceState>,
    pub dxgi_adapters: HashMap<u64, DxgiAdapterState>,
    pub dxgi_outputs: HashMap<u64, DxgiOutputState>,
    pub(crate) shader_store: ShaderBytecodeStore,
    pub(crate) fast_views: FastTableViews,
}

impl ObjectTables {
    pub(crate) fn with_fast_views(fast_views: FastTableViews) -> Self {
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
            dxgi_devices: HashMap::new(),
            dxgi_adapters: HashMap::new(),
            dxgi_outputs: HashMap::new(),
            shader_store: ShaderBytecodeStore::new(),
            fast_views,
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
