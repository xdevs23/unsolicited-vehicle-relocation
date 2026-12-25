// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BindDescriptorsOp, CompareOp, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef, DispatchOp, DrawOp,
    GpuFeatureFlags, ImageComponentType, ImageViewKind, MemoryRole, PipelineLayoutDesc,
    PipelineStageMask, PixelFormat, PushConstantsOp, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RecordedGpuOp, RenderingPassOp, ResourceHeapSlot,
    ResourceHeapUpdate, ScissorOp, ViewportOp, sampler_heap_stage_mask,
};

use super::super::{GatedDevice, must};
use super::compare_sampling::{
    Fetch, dispatch_sampling, lit, mip_view, nearest_sampler, read_target, sampling_pipeline,
};
use super::compare_sampling_writer_shaders::{
    SIDE, TEXELS, color_draw_pipeline, create_heap, fill_clear, graphics_compare_fragment,
    storage_fill_shader, update_heap,
};
use super::rig::{
    copy_region, create_buffer, create_image, create_layout, image_desc, index, read_words, run,
};
use super::shaders::white_fragment;

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_mirror_refreshes_after_fixed_storage_texture_write() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let compare = sampling_pipeline(&rig, Fetch::Compare);
    let writer_layout = create_layout(
        &rig,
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
    let writer = must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &storage_fill_shader(false, 0.8),
            writer_layout,
        ),
        "writer",
    )
    .handle;
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let [before, after] =
        [(); 2].map(|()| create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float)));
    let mut ops = vec![fill_clear(source, format, 0.2)];
    ops.extend(dispatch_sampling(
        compare,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        before,
    ));
    ops.extend([
        RecordedGpuOp::BindComputePipeline(writer),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: writer,
            is_compute: true,
            writes: vec![DescriptorBindingWrite {
                set: 0,
                binding: 0,
                resource: DescriptorResourceRef::Image {
                    image: source,
                    view: None,
                },
            }],
            sampler_heap: None,
            resource_heap: None,
        }),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: 1,
            group_y: 1,
            group_z: 1,
        }),
    ]);
    ops.extend(dispatch_sampling(
        compare,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        after,
    ));
    run(&mut rig, &ops);
    assert_eq!(
        read_target(&mut rig, before),
        vec![lit(false); index(TEXELS)]
    );
    assert_eq!(read_target(&mut rig, after), vec![lit(true); index(TEXELS)]);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_mirror_refreshes_after_resource_heap_storage_write() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let compare = sampling_pipeline(&rig, Fetch::Compare);
    let max_count = rig.ctx.capabilities.max_resource_heap_descriptors();
    let heap_stages = sampler_heap_stage_mask(
        rig.ctx
            .capabilities
            .features
            .contains(GpuFeatureFlags::MESH_SHADERS),
    );
    let writer_layout = create_layout(
        &rig,
        &PipelineLayoutDesc {
            bindings: vec![DescriptorBindingSpec {
                set: RESOURCE_HEAP_STORAGE_IMAGE_SET,
                binding: RESOURCE_HEAP_BINDING,
                kind: DescriptorBindingKind::StorageTexture,
                count: max_count,
                stages: heap_stages,
                shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count },
                image_component_type: Some(ImageComponentType::Float),
                image_view_kind: Some(ImageViewKind::Dim2D),
            }],
            push_constant_bytes: 0,
        },
    );
    let writer = must(
        rig.pipelines.create_compute_pipeline(
            &rig.ctx.device,
            &rig.ctx.capabilities,
            &storage_fill_shader(true, 0.8),
            writer_layout,
        ),
        "heap writer",
    )
    .handle;
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let heap = create_heap(&mut rig, 16);
    update_heap(
        &mut rig,
        heap,
        &[ResourceHeapUpdate {
            index: 0,
            slot: ResourceHeapSlot::StorageImage {
                image: source,
                view: None,
            },
        }],
    );
    let [before, after] =
        [(); 2].map(|()| create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float)));
    let mut ops = vec![fill_clear(source, format, 0.2)];
    ops.extend(dispatch_sampling(
        compare,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        before,
    ));
    ops.extend([
        RecordedGpuOp::BindComputePipeline(writer),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: writer,
            is_compute: true,
            writes: Vec::new(),
            sampler_heap: None,
            resource_heap: Some(heap),
        }),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: 1,
            group_y: 1,
            group_z: 1,
        }),
    ]);
    ops.extend(dispatch_sampling(
        compare,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        after,
    ));
    run(&mut rig, &ops);
    assert_eq!(
        read_target(&mut rig, before),
        vec![lit(false); index(TEXELS)]
    );
    assert_eq!(read_target(&mut rig, after), vec![lit(true); index(TEXELS)]);
}

const VIEWPORT: ViewportOp = ViewportOp {
    x: 0.0,
    y: 0.0,
    width: 8.0,
    height: 8.0,
    min_depth: 0.0,
    max_depth: 1.0,
};

const SCISSOR: ScissorOp = ScissorOp {
    x: 0,
    y: 0,
    width: SIDE,
    height: SIDE,
};

#[test]
#[ignore = "requires a Vulkan device"]
fn compare_mirror_refreshes_after_color_attachment_draw() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::Rgba8Unorm;
    let compute_cmp = sampling_pipeline(&rig, Fetch::Compare);
    let write_color = color_draw_pipeline(&rig, Vec::new(), white_fragment());
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let [before, after] =
        [(); 2].map(|()| create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float)));
    let mut ops = vec![fill_clear(source, format, 0.0)];
    ops.extend(dispatch_sampling(
        compute_cmp,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        before,
    ));
    ops.extend([
        RecordedGpuOp::BeginRendering(RenderingPassOp {
            color_attachments: vec![Some(source)],
            color_attachment_formats: vec![format],
            depth_stencil: None,
            width: SIDE,
            height: SIDE,
        }),
        RecordedGpuOp::BindGraphicsPipeline(write_color),
        RecordedGpuOp::SetViewport(VIEWPORT),
        RecordedGpuOp::SetScissor(SCISSOR),
        RecordedGpuOp::PushConstants(PushConstantsOp {
            pipeline: write_color,
            offset: 0,
            data: 0.5_f32.to_le_bytes().to_vec(),
        }),
        RecordedGpuOp::Draw(DrawOp {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }),
        RecordedGpuOp::EndRendering,
    ]);
    ops.extend(dispatch_sampling(
        compute_cmp,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        after,
    ));
    run(&mut rig, &ops);
    assert_eq!(
        read_target(&mut rig, before),
        vec![lit(false); index(TEXELS)]
    );
    assert_eq!(read_target(&mut rig, after), vec![lit(true); index(TEXELS)]);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn graphics_pipeline_compare_sampling_refreshes_mirror_before_render_pass() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::Rgba8Unorm;
    let gfx_cmp = color_draw_pipeline(
        &rig,
        vec![
            DescriptorBindingSpec {
                set: 0,
                binding: 0,
                kind: DescriptorBindingKind::SampledTexture,
                count: 1,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: Some(ImageComponentType::DepthCompare),
                image_view_kind: Some(ImageViewKind::Dim2D),
            },
            DescriptorBindingSpec {
                set: 0,
                binding: 1,
                kind: DescriptorBindingKind::Sampler,
                count: 1,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: None,
                image_view_kind: None,
            },
        ],
        graphics_compare_fragment(),
    );
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let color_out = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    run(
        &mut rig,
        &[
            fill_clear(source, format, 0.9),
            fill_clear(color_out, format, 0.0),
            RecordedGpuOp::BeginRendering(RenderingPassOp {
                color_attachments: vec![Some(color_out)],
                color_attachment_formats: vec![format],
                depth_stencil: None,
                width: SIDE,
                height: SIDE,
            }),
            RecordedGpuOp::BindGraphicsPipeline(gfx_cmp),
            RecordedGpuOp::SetViewport(VIEWPORT),
            RecordedGpuOp::SetScissor(SCISSOR),
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: gfx_cmp,
                is_compute: false,
                writes: vec![
                    DescriptorBindingWrite {
                        set: 0,
                        binding: 0,
                        resource: DescriptorResourceRef::Image {
                            image: source,
                            view: Some(mip_view(format, 0)),
                        },
                    },
                    DescriptorBindingWrite {
                        set: 0,
                        binding: 1,
                        resource: DescriptorResourceRef::Sampler(nearest_sampler(Some(
                            CompareOp::LessOrEqual,
                        ))),
                    },
                ],
                sampler_heap: None,
                resource_heap: None,
            }),
            RecordedGpuOp::PushConstants(PushConstantsOp {
                pipeline: gfx_cmp,
                offset: 0,
                data: 0.5_f32.to_le_bytes().to_vec(),
            }),
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::EndRendering,
        ],
    );
    let readback = create_buffer(&mut rig, index(TEXELS) * 4, MemoryRole::Readback);
    run(
        &mut rig,
        &[RecordedGpuOp::CopyImageToBuffer(copy_region(
            color_out, readback, SIDE, 0, 0,
        ))],
    );
    assert_eq!(
        read_words::<4>(&rig, readback, TEXELS),
        vec![[0xFF; 4]; index(TEXELS)]
    );
}
