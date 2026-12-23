// SPDX-License-Identifier: MIT

use std::num::{NonZeroU32, NonZeroU64};

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, BlendFactor, BlendOp, BufferDesc, BufferHandle, BufferImageCopyOp,
    BufferUsageFlags, ClearColorOp, ClearDepthStencilOp, CompareOp, CompiledShaderStage,
    ContentDigest, CullMode, DepthStencilFlags, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef, DispatchOp, DrawOp,
    DrawVariantKey, ExportImageOp, FillMode, ImageComponentType, ImageDesc, ImageDimension,
    ImageHandle, ImageSubresourceRange, ImageUsageFlags, ImageViewKind, IndexStripCut, LogicOp,
    MemoryRole, PipelineBlendSummary, PipelineDepthStencilSummary, PipelineHandle, PipelineKind,
    PipelineLayoutDesc, PipelineLayoutHandle, PipelineRasterizerSummary, PipelineStageMask,
    PipelineStateDescriptor, PipelineStreamOutputSummary, PipelineTopologyClass,
    PipelineViewInstancingSummary, PixelFormat, PrimitiveTopology, PushConstantsOp,
    RasterizerFlags, RecordedGpuOp, RenderTargetBlendSummary, RenderingPassOp, ScissorOp,
    StencilOp, StencilOpSummary, ViewportOp,
};

use super::super::{GatedDevice, len_u64, must};
use super::shaders::{
    UNORM16_STEP_BITS, constant_depth_vertex, material_classifier, white_fragment,
};
use crate::sync::QueueStep;

pub(super) const SIDE: u32 = 64;
pub(super) const ID_COUNT: u32 = 181;
pub(super) const STENCIL: u8 = 0x5A;
pub(super) const DEPTH_USAGE: ImageUsageFlags = ImageUsageFlags::SAMPLED
    .union(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    .union(ImageUsageFlags::TRANSFER_SRC)
    .union(ImageUsageFlags::TRANSFER_DST);
pub(super) const COLOR_USAGE: ImageUsageFlags = ImageUsageFlags::SAMPLED
    .union(ImageUsageFlags::STORAGE)
    .union(ImageUsageFlags::COLOR_ATTACHMENT)
    .union(ImageUsageFlags::TRANSFER_SRC)
    .union(ImageUsageFlags::TRANSFER_DST);
pub(super) const WHOLE_IMAGE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 0,
    base_layer: 0,
    layer_count: 0,
};

pub(super) fn nz(value: u32) -> NonZeroU32 {
    let Some(value) = NonZeroU32::new(value) else {
        panic!("dimension must be non-zero");
    };
    value
}

pub(super) fn index(value: u32) -> usize {
    must(usize::try_from(value), "index fits usize")
}

pub(super) fn unorm16_depth(id: u32) -> f32 {
    let id = must(u16::try_from(id), "id fits u16");
    f32::from(id) * f32::from_bits(UNORM16_STEP_BITS)
}

pub(super) fn image_desc(side: u32, layers: u32, mips: u32, format: PixelFormat) -> ImageDesc {
    ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: nz(side),
        height: nz(side),
        depth_or_layers: nz(layers),
        mip_levels: nz(mips),
        format,
        sample_count: NonZeroU32::MIN,
        usage: if format.is_depth_stencil() {
            DEPTH_USAGE
        } else {
            COLOR_USAGE
        },
    }
}

pub(super) fn create_image(rig: &mut GatedDevice, desc: &ImageDesc) -> ImageHandle {
    let ctx = rig.ctx.allocator_context();
    must(
        rig.memory
            .images
            .create(&ctx, &mut rig.memory.allocator, desc),
        "create image",
    )
}

pub(super) fn create_buffer(rig: &mut GatedDevice, bytes: usize, role: MemoryRole) -> BufferHandle {
    let Some(size) = NonZeroU64::new(len_u64(bytes)) else {
        panic!("buffer size must be non-zero");
    };
    let ctx = rig.ctx.allocator_context();
    let desc = BufferDesc {
        size,
        usage: BufferUsageFlags::TRANSFER_SRC | BufferUsageFlags::TRANSFER_DST,
        role,
    };
    must(
        rig.memory
            .buffers
            .create(&ctx, &mut rig.memory.allocator, &desc),
        "create buffer",
    )
}

pub(super) fn mapped_ptr(rig: &GatedDevice, buffer: BufferHandle) -> *mut u8 {
    let record = must(rig.memory.buffers.get(buffer), "buffer record");
    let Some(mapped) = record.allocation.mapped.as_ref() else {
        panic!("buffer must be host mapped");
    };
    mapped.as_ptr()
}

pub(super) fn read_words<const N: usize>(
    rig: &GatedDevice,
    buffer: BufferHandle,
    count: u32,
) -> Vec<[u8; N]> {
    let bytes = index(count) * N;
    // SAFETY: `buffer` was created with at least `bytes` mapped bytes and every GPU writer has completed.
    let data = unsafe { std::slice::from_raw_parts(mapped_ptr(rig, buffer), bytes) };
    data.as_chunks::<N>().0.to_vec()
}

pub(super) fn write_bytes(rig: &GatedDevice, buffer: BufferHandle, data: &[u8]) {
    // SAFETY: `buffer` was created with `data.len()` mapped bytes and is unused by the GPU.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped_ptr(rig, buffer), data.len());
    }
}

pub(super) fn run(rig: &mut GatedDevice, ops: &[RecordedGpuOp]) {
    match rig.submit_ops_step(ops, &[]) {
        QueueStep::Done(ticket) => rig.wait(ticket),
        QueueStep::Wait(ticket) => panic!("submit must not wait on the CPU for {ticket:?}"),
    }
}

pub(super) fn copy_region(
    image: ImageHandle,
    buffer: BufferHandle,
    side: u32,
    mip: u32,
    layer: u32,
) -> BufferImageCopyOp {
    BufferImageCopyOp {
        buffer,
        buffer_offset: 0,
        row_length_texels: 0,
        image_height_texels: 0,
        image,
        mip_level: mip,
        array_layer: layer,
        image_offset: [0; 3],
        image_extent: [side, side, 1],
    }
}

pub(super) const fn export(src: ImageHandle, dst: ImageHandle) -> RecordedGpuOp {
    RecordedGpuOp::ExportImage(ExportImageOp {
        src,
        dst,
        subresource: WHOLE_IMAGE,
    })
}

pub(super) fn clear_depth_stencil(image: ImageHandle, depth: f32, stencil: u8) -> RecordedGpuOp {
    RecordedGpuOp::ClearDepthStencilImage(ClearDepthStencilOp {
        image,
        depth: Some(depth),
        stencil: Some(stencil),
        rects: Vec::new(),
    })
}

pub(super) fn depth_bits(
    rig: &mut GatedDevice,
    image: ImageHandle,
    side: u32,
    mip: u32,
    layer: u32,
) -> Vec<u32> {
    let texels = side * side;
    let format = must(rig.memory.images.get(image), "depth image").vk_format;
    let buffer = create_buffer(rig, index(texels) * 4, MemoryRole::Readback);
    run(
        rig,
        &[RecordedGpuOp::CopyImageToBuffer(copy_region(
            image, buffer, side, mip, layer,
        ))],
    );
    match format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => {
            read_words::<2>(rig, buffer, texels)
                .into_iter()
                .map(|raw| (f32::from(u16::from_le_bytes(raw)) / 65_535.0).to_bits())
                .collect()
        }
        _ => read_words::<4>(rig, buffer, texels)
            .into_iter()
            .map(u32::from_le_bytes)
            .collect(),
    }
}

pub(super) fn unorm16_texels(
    rig: &mut GatedDevice,
    image: ImageHandle,
    side: u32,
    mip: u32,
    layer: u32,
) -> Vec<u16> {
    let texels = side * side;
    let buffer = create_buffer(rig, index(texels) * 2, MemoryRole::Readback);
    run(
        rig,
        &[RecordedGpuOp::CopyImageToBuffer(copy_region(
            image, buffer, side, mip, layer,
        ))],
    );
    read_words::<2>(rig, buffer, texels)
        .into_iter()
        .map(u16::from_le_bytes)
        .collect()
}

pub(super) fn create_layout(rig: &GatedDevice, desc: &PipelineLayoutDesc) -> PipelineLayoutHandle {
    must(
        rig.pipelines
            .create_pipeline_layout(&rig.ctx.device, &rig.ctx.capabilities, desc),
        "create pipeline layout",
    )
}

pub(super) fn classifier_ops(rig: &GatedDevice, target: ImageHandle) -> Vec<RecordedGpuOp> {
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings: vec![DescriptorBindingSpec {
                set: 0,
                binding: 0,
                kind: DescriptorBindingKind::StorageTexture,
                count: 1,
                stages: PipelineStageMask::COMPUTE,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: Some(ImageComponentType::Float),
                image_view_kind: Some(ImageViewKind::Dim2D),
            }],
            push_constant_bytes: 0,
        },
    );
    let pipeline = must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &material_classifier(SIDE, ID_COUNT),
            layout,
        ),
        "create classifier",
    )
    .handle;
    vec![
        RecordedGpuOp::BindComputePipeline(pipeline),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline,
            is_compute: true,
            writes: vec![DescriptorBindingWrite {
                set: 0,
                binding: 0,
                resource: DescriptorResourceRef::Image {
                    image: target,
                    view: None,
                },
            }],
            sampler_heap: None,
            resource_heap: None,
        }),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: SIDE / 8,
            group_y: SIDE / 8,
            group_z: 1,
        }),
    ]
}

pub(super) fn depth_draw_pipeline(
    rig: &GatedDevice,
    depth_func: CompareOp,
    flags: DepthStencilFlags,
) -> PipelineHandle {
    let layout = create_layout(
        rig,
        &PipelineLayoutDesc {
            bindings: Vec::new(),
            push_constant_bytes: 4,
        },
    );
    let target = RenderTargetBlendSummary {
        blend_enable: false,
        logic_op_enable: false,
        src_blend: BlendFactor::One,
        dst_blend: BlendFactor::Zero,
        blend_op: BlendOp::Add,
        src_blend_alpha: BlendFactor::One,
        dst_blend_alpha: BlendFactor::Zero,
        blend_op_alpha: BlendOp::Add,
        logic_op: LogicOp::Noop,
        write_mask: 0x0F,
    };
    let face = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Equal,
    };
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::default(),
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: Vec::new(),
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: vec![PixelFormat::Rgba8Unorm],
        depth_format: PixelFormat::D16UnormS8Uint,
        sample_count: 1,
        sample_quality: 0,
        topology_class: PipelineTopologyClass::Triangle,
        strip_cut: IndexStripCut::Disabled,
        blend: PipelineBlendSummary {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_targets: [target; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::None,
            depth_bias: 0,
            depth_bias_clamp_bits: 0,
            slope_scaled_depth_bias_bits: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0,
            front_face: face,
            back_face: face,
            flags,
        },
        input_elements: Vec::new(),
        stream_output: PipelineStreamOutputSummary::default(),
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: u32::MAX,
        flags: 0,
    };
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        vertex_strides: Vec::new(),
        index_format: PixelFormat::Unknown,
        bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
        bound_dsv_format: PixelFormat::D16UnormS8Uint,
    };
    let stages: [CompiledShaderStage; 2] = [constant_depth_vertex(), white_fragment()];
    must(
        rig.pipelines.create_monolithic_graphics_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &desc,
            &variant,
            &stages,
            layout,
        ),
        "create depth draw pipeline",
    )
    .handle
}

pub(super) fn depth_draw_ops(
    pipeline: PipelineHandle,
    color: ImageHandle,
    depth: ImageHandle,
    quads: &[(f32, ScissorOp)],
) -> Vec<RecordedGpuOp> {
    let mut ops = vec![
        RecordedGpuOp::BeginRendering(RenderingPassOp {
            color_attachments: vec![Some(color)],
            color_attachment_formats: vec![PixelFormat::Rgba8Unorm],
            depth_stencil: Some(depth),
            width: SIDE,
            height: SIDE,
        }),
        RecordedGpuOp::BindGraphicsPipeline(pipeline),
        RecordedGpuOp::SetViewport(ViewportOp {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }),
        RecordedGpuOp::SetStencilReference(u32::from(STENCIL)),
        RecordedGpuOp::SetBlendConstants([1.0; 4]),
        RecordedGpuOp::SetDepthBounds { min: 0.0, max: 1.0 },
    ];
    for &(z, scissor) in quads {
        ops.push(RecordedGpuOp::SetScissor(scissor));
        ops.push(RecordedGpuOp::PushConstants(PushConstantsOp {
            pipeline,
            offset: 0,
            data: z.to_le_bytes().to_vec(),
        }));
        ops.push(RecordedGpuOp::Draw(DrawOp {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }));
    }
    ops.push(RecordedGpuOp::EndRendering);
    ops
}

pub(super) const FULL_SCISSOR: ScissorOp = ScissorOp {
    x: 0,
    y: 0,
    width: SIDE,
    height: SIDE,
};

pub(super) fn clear_color(image: ImageHandle) -> RecordedGpuOp {
    RecordedGpuOp::ClearColorImage(ClearColorOp {
        image,
        view_format: PixelFormat::Rgba8Unorm,
        color: [0.0; 4],
        rects: Vec::new(),
    })
}
