// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BarrierStage, BindDescriptorsOp, BufferCopyOp, BufferHandle, CompareOp, DescriptorBindingKind,
    DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    DispatchOp, DrawOp, ImageComponentType, ImageCopyOp, ImageHandle, ImageViewKind,
    MemoryBarrierOp, MemoryRole, PipelineHandle, PipelineStageMask, PixelFormat, PushConstantsOp,
    RecordedGpuOp, RenderingPassOp, ScissorOp, ViewportOp,
};

use super::super::GatedDevice;
use super::compare_sampling::{
    Fetch, dispatch_sampling, lit, mip_view, nearest_sampler, read_target, sampling_pipeline,
};
use super::compare_sampling_audit_shaders::{compare_2d_push_shader, compare_pipeline};
use super::compare_sampling_writer_shaders::{
    SIDE, TEXELS, color_draw_pipeline, fill_clear, graphics_compare_fragment,
    graphics_storage_write_fragment,
};
use super::rig::{
    clear_depth_stencil, copy_region, create_buffer, create_image, image_desc, index, read_words,
    run,
};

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

fn compute_compare_bind(
    pipeline: PipelineHandle,
    source: ImageHandle,
    target: ImageHandle,
) -> RecordedGpuOp {
    RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
        pipeline,
        is_compute: true,
        writes: vec![
            DescriptorBindingWrite {
                set: 0,
                binding: 0,
                resource: DescriptorResourceRef::Image {
                    image: source,
                    view: Some(mip_view(PixelFormat::R32Float, 0)),
                },
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 1,
                resource: DescriptorResourceRef::Sampler(nearest_sampler(Some(
                    CompareOp::LessOrEqual,
                ))),
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 2,
                resource: DescriptorResourceRef::Image {
                    image: target,
                    view: None,
                },
            },
        ],
        sampler_heap: None,
        resource_heap: None,
    })
}

#[test]
#[ignore = "requires a Vulkan device"]
fn cross_format_depth_copy_and_larger_compare_refresh_succeed_in_one_submit() {
    let mut rig = GatedDevice::open();
    let depth_src = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::D32Float));
    let color_dst = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::R32Float));
    let big_side = 64u32;
    let big_src = create_image(&mut rig, &image_desc(big_side, 1, 1, PixelFormat::R32Float));
    let cmp_out = create_image(
        &mut rig,
        &image_desc(big_side, 1, 1, PixelFormat::Rgba32Float),
    );
    let pipeline = compare_pipeline(&rig, ImageViewKind::Dim2D, 12, &compare_2d_push_shader());
    let mut pc = Vec::with_capacity(12);
    pc.extend_from_slice(&64.0_f32.to_le_bytes());
    pc.extend_from_slice(&64.0_f32.to_le_bytes());
    pc.extend_from_slice(&0.5_f32.to_le_bytes());

    run(
        &mut rig,
        &[
            clear_depth_stencil(depth_src, 0.625, 0),
            fill_clear(big_src, PixelFormat::R32Float, 0.75),
            RecordedGpuOp::CopyImage(ImageCopyOp {
                src: depth_src,
                src_mip: 0,
                src_layer: 0,
                src_offset: [0; 3],
                dst: color_dst,
                dst_mip: 0,
                dst_layer: 0,
                dst_offset: [0; 3],
                extent: [SIDE, SIDE, 1],
            }),
            RecordedGpuOp::BindComputePipeline(pipeline),
            RecordedGpuOp::PushConstants(PushConstantsOp {
                pipeline,
                offset: 0,
                data: pc,
            }),
            compute_compare_bind(pipeline, big_src, cmp_out),
            RecordedGpuOp::Dispatch(DispatchOp {
                group_x: big_side,
                group_y: big_side,
                group_z: 1,
            }),
        ],
    );

    let depth_readback = create_buffer(&mut rig, index(TEXELS) * 4, MemoryRole::Readback);
    let cmp_texels = big_side * big_side;
    let cmp_readback = create_buffer(&mut rig, index(cmp_texels) * 16, MemoryRole::Readback);
    run(
        &mut rig,
        &[
            RecordedGpuOp::CopyImageToBuffer(copy_region(color_dst, depth_readback, SIDE, 0, 0)),
            RecordedGpuOp::CopyImageToBuffer(copy_region(cmp_out, cmp_readback, big_side, 0, 0)),
        ],
    );
    let copied: Vec<u32> = read_words::<4>(&rig, depth_readback, TEXELS)
        .into_iter()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(copied, vec![0.625_f32.to_bits(); index(TEXELS)]);
    let compared: Vec<[u32; 4]> = read_words::<16>(&rig, cmp_readback, cmp_texels)
        .into_iter()
        .map(|raw| {
            let words = raw.as_chunks::<4>().0;
            [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes)
        })
        .collect();
    assert_eq!(compared, vec![lit(true); index(cmp_texels)]);
}

fn storage_write_then_compare_pass_ops(
    gfx_write: PipelineHandle,
    gfx_cmp: PipelineHandle,
    source: ImageHandle,
    color_out: ImageHandle,
) -> Vec<RecordedGpuOp> {
    let draw = RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    vec![
        fill_clear(source, PixelFormat::R32Float, 0.2),
        fill_clear(color_out, PixelFormat::Rgba8Unorm, 0.0),
        RecordedGpuOp::BeginRendering(RenderingPassOp {
            color_attachments: vec![Some(color_out)],
            color_attachment_formats: vec![PixelFormat::Rgba8Unorm],
            depth_stencil: None,
            width: SIDE,
            height: SIDE,
        }),
        RecordedGpuOp::SetViewport(VIEWPORT),
        RecordedGpuOp::SetScissor(SCISSOR),
        RecordedGpuOp::BindGraphicsPipeline(gfx_write),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: gfx_write,
            is_compute: false,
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
        RecordedGpuOp::PushConstants(PushConstantsOp {
            pipeline: gfx_write,
            offset: 0,
            data: 0.5_f32.to_le_bytes().to_vec(),
        }),
        draw.clone(),
        RecordedGpuOp::BindGraphicsPipeline(gfx_cmp),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: gfx_cmp,
            is_compute: false,
            writes: vec![
                DescriptorBindingWrite {
                    set: 0,
                    binding: 0,
                    resource: DescriptorResourceRef::Image {
                        image: source,
                        view: Some(mip_view(PixelFormat::R32Float, 0)),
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
        draw,
        RecordedGpuOp::EndRendering,
        RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::All,
            dst_stage: BarrierStage::All,
        }),
    ]
}

#[test]
#[ignore = "requires a Vulkan device"]
fn storage_write_before_compare_bind_in_same_render_pass_refreshes_on_later_submit() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let gfx_write = color_draw_pipeline(
        &rig,
        vec![DescriptorBindingSpec {
            set: 0,
            binding: 0,
            kind: DescriptorBindingKind::StorageTexture,
            count: 1,
            stages: PipelineStageMask::FRAGMENT,
            shape: DescriptorBindingShape::Fixed,
            image_component_type: Some(ImageComponentType::Float),
            image_view_kind: Some(ImageViewKind::Dim2D),
        }],
        graphics_storage_write_fragment(0.8),
    );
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
    let compute_cmp = sampling_pipeline(&rig, Fetch::Compare);
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let color_out = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba8Unorm));
    let later_out = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float));

    let pass_ops = storage_write_then_compare_pass_ops(gfx_write, gfx_cmp, source, color_out);
    run(&mut rig, &pass_ops);

    let ops = dispatch_sampling(
        compute_cmp,
        (source, mip_view(format, 0)),
        nearest_sampler(Some(CompareOp::LessOrEqual)),
        later_out,
    );
    run(&mut rig, &ops);
    assert_eq!(
        read_target(&mut rig, later_out),
        vec![lit(true); index(TEXELS)]
    );
}

#[test]
#[ignore = "requires a Vulkan device"]
fn compute_compare_mirror_refresh_restores_previously_bound_compute_pipeline() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let compare = sampling_pipeline(&rig, Fetch::Compare);
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let [first_out, second_out] =
        [(); 2].map(|()| create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float)));
    let dispatch = RecordedGpuOp::Dispatch(DispatchOp {
        group_x: 1,
        group_y: 1,
        group_z: 1,
    });
    run(
        &mut rig,
        &[
            fill_clear(source, format, 0.2),
            RecordedGpuOp::BindComputePipeline(compare),
            compute_compare_bind(compare, source, first_out),
            dispatch.clone(),
            fill_clear(source, format, 0.8),
            compute_compare_bind(compare, source, second_out),
            dispatch,
        ],
    );
    assert_eq!(
        read_target(&mut rig, first_out),
        vec![lit(false); index(TEXELS)]
    );
    assert_eq!(
        read_target(&mut rig, second_out),
        vec![lit(true); index(TEXELS)]
    );
}

#[test]
#[ignore = "requires a Vulkan device"]
fn failed_submit_rollback_preserves_stale_mirror_until_next_compare_submit() {
    let mut rig = GatedDevice::open();
    let format = PixelFormat::R32Float;
    let compare = sampling_pipeline(&rig, Fetch::Compare);
    let source = create_image(&mut rig, &image_desc(SIDE, 1, 1, format));
    let target = create_image(&mut rig, &image_desc(SIDE, 1, 1, PixelFormat::Rgba32Float));
    let scratch = create_buffer(&mut rig, 64, MemoryRole::Readback);
    let dispatch = RecordedGpuOp::Dispatch(DispatchOp {
        group_x: 1,
        group_y: 1,
        group_z: 1,
    });
    run(
        &mut rig,
        &[
            fill_clear(source, format, 0.2),
            RecordedGpuOp::BindComputePipeline(compare),
            compute_compare_bind(compare, source, target),
            dispatch.clone(),
        ],
    );
    run(&mut rig, &[fill_clear(source, format, 0.8)]);
    let synced_before = rig
        .memory
        .images
        .get(source)
        .ok()
        .and_then(|rec| rec.compare_mirror.as_ref())
        .and_then(|state| state.synced_version(0, 0));
    let failing = [
        RecordedGpuOp::BindComputePipeline(compare),
        compute_compare_bind(compare, source, target),
        dispatch.clone(),
        RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: BufferHandle::new(NonZeroU64::MAX),
            src_offset: 0,
            dst: scratch,
            dst_offset: 0,
            size: 16,
        }),
    ];
    assert!(rig.try_submit_ops_step(&failing, &[]).is_err());
    let synced_after = rig
        .memory
        .images
        .get(source)
        .ok()
        .and_then(|rec| rec.compare_mirror.as_ref())
        .and_then(|state| state.synced_version(0, 0));
    assert_eq!(synced_after, synced_before);
    run(
        &mut rig,
        &[
            RecordedGpuOp::BindComputePipeline(compare),
            compute_compare_bind(compare, source, target),
            dispatch,
        ],
    );
    assert_eq!(
        read_target(&mut rig, target),
        vec![lit(true); index(TEXELS)]
    );
}
