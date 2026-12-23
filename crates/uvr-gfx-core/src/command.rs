// SPDX-License-Identifier: MIT

use crate::gpl::{PipelineHandle, ResourceHeapSetHandle, SamplerHeapSetHandle};
use crate::image::{ImageHandle, ImageSubresourceRange, ImageViewSpec};
use crate::memory::BufferHandle;
use crate::pixel_format::PixelFormat;
use crate::sampler::SamplerDesc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FillBufferOp {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub size: u64,
    pub value: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferCopyOp {
    pub src: BufferHandle,
    pub src_offset: u64,
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferImageCopyOp {
    pub buffer: BufferHandle,
    pub buffer_offset: u64,
    pub row_length_texels: u32,
    pub image_height_texels: u32,
    pub image: ImageHandle,
    pub mip_level: u32,
    pub array_layer: u32,
    pub image_offset: [u32; 3],
    pub image_extent: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageCopyOp {
    pub src: ImageHandle,
    pub src_mip: u32,
    pub src_layer: u32,
    pub src_offset: [u32; 3],
    pub dst: ImageHandle,
    pub dst_mip: u32,
    pub dst_layer: u32,
    pub dst_offset: [u32; 3],
    pub extent: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResolveImageOp {
    pub src_image: ImageHandle,
    pub src_mip_level: u32,
    pub src_array_layer: u32,
    pub dst_image: ImageHandle,
    pub dst_mip_level: u32,
    pub dst_array_layer: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExportImageOp {
    pub src: ImageHandle,
    pub dst: ImageHandle,
    pub subresource: ImageSubresourceRange,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClearColorOp {
    pub image: ImageHandle,
    pub view_format: PixelFormat,
    pub color: [f32; 4],
    pub rects: Vec<ScissorOp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClearColorSubresourceOp {
    pub clear: ClearColorOp,
    pub subresource: ImageSubresourceRange,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClearDepthStencilOp {
    pub image: ImageHandle,
    pub depth: Option<f32>,
    pub stencil: Option<u8>,
    pub rects: Vec<ScissorOp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClearDepthStencilSubresourceOp {
    pub clear: ClearDepthStencilOp,
    pub subresource: ImageSubresourceRange,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderingAttachment {
    pub image: ImageHandle,
    pub format: PixelFormat,
    pub subresource: ImageSubresourceRange,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RenderingPassOp {
    pub color_attachments: Vec<Option<ImageHandle>>,
    pub color_attachment_formats: Vec<PixelFormat>,
    pub depth_stencil: Option<ImageHandle>,
    pub width: u32,
    pub height: u32,
}

impl RenderingPassOp {
    #[must_use]
    pub fn to_subresource_pass(&self) -> RenderingPassSubresourceOp {
        let default_sub = ImageSubresourceRange {
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 0,
        };
        let color_attachments = self
            .color_attachments
            .iter()
            .enumerate()
            .map(|(idx, image)| {
                image.map(|image| RenderingAttachment {
                    image,
                    format: self
                        .color_attachment_formats
                        .get(idx)
                        .copied()
                        .unwrap_or(PixelFormat::Unknown),
                    subresource: default_sub,
                })
            })
            .collect();
        let depth_stencil = self.depth_stencil.map(|image| RenderingAttachment {
            image,
            format: PixelFormat::Unknown,
            subresource: default_sub,
        });
        RenderingPassSubresourceOp {
            color_attachments,
            depth_stencil,
            width: self.width,
            height: self.height,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RenderingPassSubresourceOp {
    pub color_attachments: Vec<Option<RenderingAttachment>>,
    pub depth_stencil: Option<RenderingAttachment>,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportOp {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScissorOp {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexBufferBind {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexBufferBind {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub index_32bit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PushConstantsOp {
    pub pipeline: PipelineHandle,
    pub offset: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorResourceRef {
    Buffer {
        buffer: BufferHandle,
        offset: u64,
        range: u64,
    },
    Image {
        image: ImageHandle,
        view: Option<ImageViewSpec>,
    },
    Sampler(SamplerDesc),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorBindingWrite {
    pub set: u32,
    pub binding: u32,
    pub resource: DescriptorResourceRef,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BindDescriptorsOp {
    pub pipeline: PipelineHandle,
    pub is_compute: bool,
    pub writes: Vec<DescriptorBindingWrite>,
    pub sampler_heap: Option<SamplerHeapSetHandle>,
    pub resource_heap: Option<ResourceHeapSetHandle>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawOp {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawIndexedOp {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DispatchOp {
    pub group_x: u32,
    pub group_y: u32,
    pub group_z: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawIndirectOp {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
    pub count_buffer: Option<(BufferHandle, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawIndexedIndirectOp {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
    pub count_buffer: Option<(BufferHandle, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DispatchIndirectOp {
    pub buffer: BufferHandle,
    pub offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawMeshTasksOp {
    pub group_x: u32,
    pub group_y: u32,
    pub group_z: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawMeshTasksIndirectOp {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
    pub count_buffer: Option<(BufferHandle, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierStage {
    All,
    Copy,
    Compute,
    Graphics,
    Host,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryBarrierOp {
    pub src_stage: BarrierStage,
    pub dst_stage: BarrierStage,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RecordedGpuOp {
    CopyBuffer(BufferCopyOp),
    FillBuffer(FillBufferOp),
    CopyBufferToImage(BufferImageCopyOp),
    CopyImageToBuffer(BufferImageCopyOp),
    CopyImage(ImageCopyOp),
    ResolveImage(ResolveImageOp),
    ExportImage(ExportImageOp),
    ClearColorImage(ClearColorOp),
    ClearColorSubresource(ClearColorSubresourceOp),
    ClearDepthStencilImage(ClearDepthStencilOp),
    ClearDepthStencilSubresource(ClearDepthStencilSubresourceOp),
    BeginRendering(RenderingPassOp),
    BeginRenderingSubresource(RenderingPassSubresourceOp),
    EndRendering,
    SetViewport(ViewportOp),
    SetViewports(Vec<ViewportOp>),
    SetScissor(ScissorOp),
    SetScissors(Vec<ScissorOp>),
    SetStencilReference(u32),
    SetBlendConstants([f32; 4]),
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    BindGraphicsPipeline(PipelineHandle),
    BindComputePipeline(PipelineHandle),
    BindVertexBuffers {
        first_binding: u32,
        buffers: Vec<VertexBufferBind>,
    },
    BindIndexBuffer(IndexBufferBind),
    PushConstants(PushConstantsOp),
    BindDescriptors(BindDescriptorsOp),
    Draw(DrawOp),
    DrawIndexed(DrawIndexedOp),
    DrawIndirect(DrawIndirectOp),
    DrawIndexedIndirect(DrawIndexedIndirectOp),
    Dispatch(DispatchOp),
    DispatchIndirect(DispatchIndirectOp),
    DrawMeshTasks(DrawMeshTasksOp),
    DrawMeshTasksIndirect(DrawMeshTasksIndirectOp),
    MemoryBarrier(MemoryBarrierOp),
}
