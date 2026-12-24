// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;

use uvr_gfx_core::{
    BarrierStage, BufferElement, ContentDigest, DrawVariantKey, ImageSubresourceRange,
    ImageViewSpec, PipelineStateDescriptor, PixelFormat, RootArgumentLayout, ScissorOp, ViewportOp,
};

use crate::error::D3D12XError;
use crate::image_descriptor_access::ImageDescriptorAccess;
use crate::memory_value::{MemoryWaitCompare, RecordedWriteValue};
use crate::queue_ops_query::QueryType;
use crate::state::{CommandListState, ObjectMeta};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BundleRootConstantOverlay {
    pub written_dwords: BTreeMap<usize, u32>,
    pub deferred_writes: BTreeMap<(u32, u32), u32>,
}

impl BundleRootConstantOverlay {
    pub fn clear(&mut self) {
        self.written_dwords.clear();
        self.deferred_writes.clear();
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.written_dwords.is_empty() && self.deferred_writes.is_empty()
    }

    pub fn record_written(&mut self, flat_offset: usize, values: &[u32]) {
        for (idx, &val) in values.iter().enumerate() {
            if let Some(slot) = flat_offset.checked_add(idx) {
                self.written_dwords.extend([(slot, val)]);
            }
        }
    }

    pub fn record_deferred(&mut self, root_param_index: u32, dest_offset: u32, values: &[u32]) {
        for (idx, &val) in values.iter().enumerate() {
            let Ok(idx_u32) = u32::try_from(idx) else {
                break;
            };
            if let Some(slot) = dest_offset.checked_add(idx_u32) {
                self.deferred_writes
                    .extend([((root_param_index, slot), val)]);
            }
        }
    }
}

pub fn apply_root_constant_overlay(
    target: &mut Vec<u32>,
    overlay: &BundleRootConstantOverlay,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<(), D3D12XError> {
    for (&slot, &val) in &overlay.written_dwords {
        let end = slot.checked_add(1).ok_or(D3D12XError::InvalidArgument)?;
        if target.len() < end {
            target
                .try_reserve(end - target.len())
                .map_err(|_| D3D12XError::OutOfMemory)?;
            target.resize(end, 0);
        }
        target[slot] = val;
    }
    if let Some(layout) = root_layout {
        for (&(root_param_index, dest_offset), &val) in &overlay.deferred_writes {
            let Some(push_offset) = layout.push_offset_dwords(root_param_index) else {
                continue;
            };
            let Some(param_count) = layout.constant_count(root_param_index) else {
                continue;
            };
            if dest_offset >= param_count {
                continue;
            }
            let Some(flat_offset) = push_offset
                .checked_add(dest_offset)
                .and_then(|off| usize::try_from(off).ok())
            else {
                continue;
            };
            let end = flat_offset
                .checked_add(1)
                .ok_or(D3D12XError::InvalidArgument)?;
            if target.len() < end {
                target
                    .try_reserve(end - target.len())
                    .map_err(|_| D3D12XError::OutOfMemory)?;
                target.resize(end, 0);
            }
            target[flat_offset] = val;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtvDescriptor {
    pub resource_handle: Option<u64>,
    pub format: PixelFormat,
    pub subresource: Option<ImageSubresourceRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsvDescriptor {
    pub resource_handle: Option<u64>,
    pub format: PixelFormat,
    pub subresource: Option<ImageSubresourceRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferSource {
    Resource { handle: u64, offset: u64 },
    RawUma { gpu_va: u64, size: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootViewSource {
    Resource { handle: u64, offset: u64 },
    RawUma { gpu_va: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootViewKind {
    Cbv,
    Srv,
    Uav,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundRootView {
    pub param_index: u32,
    pub kind: RootViewKind,
    pub source: RootViewSource,
}

#[derive(Clone, Copy)]
pub struct RootBindingView<'a> {
    pub pipeline_digest: ContentDigest,
    pub variant: &'a DrawVariantKey,
    pub root_views: &'a [BoundRootView],
    pub root_tables: &'a [(u32, u64)],
    pub root_signature: Option<u64>,
    pub pso_root_layout: Option<&'a RootArgumentLayout>,
    pub bound_resource_heap: Option<u64>,
}

impl RecordedDrawState {
    #[must_use]
    pub fn root_bindings(&self) -> RootBindingView<'_> {
        RootBindingView {
            pipeline_digest: self.pipeline_digest,
            variant: &self.variant,
            root_views: &self.root_views,
            root_tables: &self.root_tables,
            root_signature: self.root_signature,
            pso_root_layout: self.pso_descriptor.root_argument_layout.as_ref(),
            bound_resource_heap: self.bound_resource_heap,
        }
    }
}

impl RecordedDispatchState {
    #[must_use]
    pub fn root_bindings(&self) -> RootBindingView<'_> {
        RootBindingView {
            pipeline_digest: self.pipeline_digest,
            variant: &self.variant,
            root_views: &self.root_views,
            root_tables: &self.root_tables,
            root_signature: self.root_signature,
            pso_root_layout: self.pso_root_layout.as_ref(),
            bound_resource_heap: self.bound_resource_heap,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundVertexBuffer {
    pub source: BufferSource,
    pub size: u64,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundIndexBuffer {
    pub source: BufferSource,
    pub size: u64,
    pub index_32bit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbvSrvUavDescriptor {
    Buffer {
        resource_handle: u64,
        offset: u64,
        size: u64,
        is_uav: bool,
        element: BufferElement,
    },
    RawUmaBuffer {
        gpu_va: u64,
        size: u64,
        is_uav: bool,
        element: BufferElement,
    },
    Image {
        resource_handle: u64,
        access: ImageDescriptorAccess,
        view: Option<ImageViewSpec>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordedDrawState {
    pub pipeline_digest: ContentDigest,
    pub variant: DrawVariantKey,
    pub topology_set: bool,
    pub pso_descriptor: Arc<PipelineStateDescriptor>,
    pub rtv_resources: Vec<Option<u64>>,
    pub rtv_subresources: Vec<Option<ImageSubresourceRange>>,
    pub dsv_resource: Option<u64>,
    pub dsv_subresource: Option<ImageSubresourceRange>,
    pub viewports: Vec<ViewportOp>,
    pub scissors: Vec<ScissorOp>,
    pub stencil_ref: Option<u32>,
    pub blend_factor: Option<[f32; 4]>,
    pub depth_bounds: Option<(f32, f32)>,
    pub vertex_buffers: Vec<Option<BoundVertexBuffer>>,
    pub index_buffer: Option<BoundIndexBuffer>,
    pub root_constants: Vec<u32>,
    pub root_constant_overlay: BundleRootConstantOverlay,
    pub root_views: Vec<BoundRootView>,
    pub root_tables: Vec<(u32, u64)>,
    pub root_signature: Option<u64>,
    pub bound_sampler_heap: Option<u64>,
    pub bound_resource_heap: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedDispatchState {
    pub pipeline_digest: ContentDigest,
    pub variant: DrawVariantKey,
    pub pso_root_layout: Option<RootArgumentLayout>,
    pub root_constants: Vec<u32>,
    pub root_constant_overlay: BundleRootConstantOverlay,
    pub root_views: Vec<BoundRootView>,
    pub root_tables: Vec<(u32, u64)>,
    pub root_signature: Option<u64>,
    pub bound_sampler_heap: Option<u64>,
    pub bound_resource_heap: Option<u64>,
    pub group_x: u32,
    pub group_y: u32,
    pub group_z: u32,
    pub use_thread_dimensions: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordedBufferImageCopy {
    pub buffer_resource: u64,
    pub buffer_offset: u64,
    pub row_length_texels: u32,
    pub image_height_texels: u32,
    pub image_resource: u64,
    pub mip_level: u32,
    pub array_layer: u32,
    pub image_offset: [u32; 3],
    pub image_extent: [u32; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub enum RecordedIndirectTarget {
    Graphics(Box<RecordedDrawState>),
    Compute(Box<RecordedDispatchState>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordedIndirectState {
    pub command_signature: u64,
    pub max_command_count: u32,
    pub arg_buffer_resource: u64,
    pub arg_buffer_offset: u64,
    pub count_buffer_resource: Option<u64>,
    pub count_buffer_offset: u64,
    pub target: RecordedIndirectTarget,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RecordedCmdOp {
    CopyBufferRegion {
        dst_resource: u64,
        dst_offset: u64,
        src_resource: u64,
        src_offset: u64,
        num_bytes: u64,
    },
    CopyResource {
        dst_resource: u64,
        src_resource: u64,
    },
    CopyBufferToImage(RecordedBufferImageCopy),
    CopyImageToBuffer(RecordedBufferImageCopy),
    CopyImage {
        src_image: u64,
        src_mip: u32,
        src_layer: u32,
        src_offset: [u32; 3],
        dst_image: u64,
        dst_mip: u32,
        dst_layer: u32,
        dst_offset: [u32; 3],
        extent: [u32; 3],
    },
    ResolveSubresource {
        dst_resource: u64,
        dst_mip_level: u32,
        dst_array_layer: u32,
        src_resource: u64,
        src_mip_level: u32,
        src_array_layer: u32,
    },
    ClearColor {
        resource: u64,
        view_format: PixelFormat,
        color: [f32; 4],
        rects: Vec<ScissorOp>,
        subresource: Option<ImageSubresourceRange>,
    },
    FillBuffer {
        resource: u64,
        offset: u64,
        size: u64,
        value: u32,
    },
    ClearDepthStencil {
        resource: u64,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: Vec<ScissorOp>,
        subresource: Option<ImageSubresourceRange>,
    },
    Draw {
        state: Box<RecordedDrawState>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        state: Box<RecordedDrawState>,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Dispatch(Box<RecordedDispatchState>),
    ExecuteIndirect(Box<RecordedIndirectState>),
    DispatchMesh {
        state: Box<RecordedDrawState>,
        group_x: u32,
        group_y: u32,
        group_z: u32,
    },
    MemoryBarrier {
        src_stage: BarrierStage,
        dst_stage: BarrierStage,
    },
    WriteValue {
        address: u64,
        kind: RecordedWriteValue,
    },
    WaitMemory {
        address: u64,
        compare: MemoryWaitCompare,
        value: u64,
        is_64bit: bool,
    },
    CopyMemoryVa {
        dst_va: u64,
        src_va: u64,
        size_bytes: u64,
    },
    ResolveQueryData {
        query_type: QueryType,
        num_queries: u32,
        dst_resource: u64,
        dst_offset: u64,
    },
}

#[derive(Clone)]
pub struct RecordedTouch {
    pub descriptor: Arc<PipelineStateDescriptor>,
    pub variant: DrawVariantKey,
    pub uses_index_buffer: bool,
    pub topology_set: bool,
    pub vertex_slot_ranges_set: Vec<(usize, usize)>,
    pub index_format_set: bool,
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
            bound_rtv_subresources: Vec::new(),
            bound_dsv_format: PixelFormat::Unknown,
            bound_dsv_resource: None,
            bound_dsv_subresource: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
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
            local_rx: None,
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
        self.bound_rtv_subresources.clear();
        self.bound_dsv_format = PixelFormat::Unknown;
        self.bound_dsv_resource = None;
        self.bound_dsv_subresource = None;
        self.viewports.clear();
        self.scissors.clear();
        self.stencil_ref = None;
        self.blend_factor = None;
        self.last_depth_bounds = None;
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
