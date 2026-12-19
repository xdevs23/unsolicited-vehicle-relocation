// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BarrierStage, ContentDigest, DrawVariantKey, ImageViewSpec, PipelineStateDescriptor,
    PixelFormat, ScissorOp, ViewportOp,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtvDescriptor {
    pub resource_handle: Option<u64>,
    pub format: PixelFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsvDescriptor {
    pub resource_handle: Option<u64>,
    pub format: PixelFormat,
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
pub struct BoundRootView {
    pub param_index: u32,
    pub source: RootViewSource,
}

#[derive(Clone, Copy)]
pub struct RootBindingView<'a> {
    pub pipeline_digest: ContentDigest,
    pub variant: &'a DrawVariantKey,
    pub root_views: &'a [BoundRootView],
    pub root_tables: &'a [(u32, u64)],
}

impl RecordedDrawState {
    #[must_use]
    pub fn root_bindings(&self) -> RootBindingView<'_> {
        RootBindingView {
            pipeline_digest: self.pipeline_digest,
            variant: &self.variant,
            root_views: &self.root_views,
            root_tables: &self.root_tables,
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
    },
    RawUmaBuffer {
        gpu_va: u64,
        size: u64,
    },
    Image {
        resource_handle: u64,
        is_uav: bool,
        view: Option<ImageViewSpec>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordedDrawState {
    pub pipeline_digest: ContentDigest,
    pub variant: DrawVariantKey,
    pub pso_descriptor: Arc<PipelineStateDescriptor>,
    pub rtv_resources: Vec<Option<u64>>,
    pub dsv_resource: Option<u64>,
    pub viewport: Option<ViewportOp>,
    pub scissor: Option<ScissorOp>,
    pub stencil_ref: Option<u32>,
    pub blend_factor: Option<[f32; 4]>,
    pub vertex_buffers: Vec<Option<BoundVertexBuffer>>,
    pub index_buffer: Option<BoundIndexBuffer>,
    pub root_constants: Vec<u32>,
    pub root_views: Vec<BoundRootView>,
    pub root_tables: Vec<(u32, u64)>,
    pub root_signature: Option<u64>,
    pub bound_sampler_heap: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedDispatchState {
    pub pipeline_digest: ContentDigest,
    pub variant: DrawVariantKey,
    pub root_constants: Vec<u32>,
    pub root_views: Vec<BoundRootView>,
    pub root_tables: Vec<(u32, u64)>,
    pub root_signature: Option<u64>,
    pub bound_sampler_heap: Option<u64>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordedWriteValue {
    Value32(u32),
    Value64(u64),
    GpuTimestamp,
    SystemTimestamp,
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
    ClearColor {
        resource: u64,
        view_format: PixelFormat,
        color: [f32; 4],
        rects: Vec<ScissorOp>,
    },
    ClearDepthStencil {
        resource: u64,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: Vec<ScissorOp>,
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
    MemoryBarrier {
        src_stage: BarrierStage,
        dst_stage: BarrierStage,
    },
    WriteValue {
        address: u64,
        kind: RecordedWriteValue,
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
