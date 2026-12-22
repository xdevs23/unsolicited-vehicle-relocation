// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, BindDescriptorsOp, CompareOp, DepthStencilFlags, DescriptorBindingKind,
    DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    DrawOp, ImageComponentType, ImageHandle, ImageViewKind, MemoryBarrierOp,
    PipelineDepthStencilSummary, PipelineHandle, PipelineStageMask, PixelFormat, RecordedGpuOp,
    RenderingPassOp, ResourceHeapSetHandle, StencilOp, StencilOpSummary,
};

use super::{
    build_rendering_info, choose_depth_attachment_layout, collect_pass_descriptor_transitions,
    null_color_attachment_info, pass_writes_depth_stencil,
};
use crate::command_descriptors::resolve_descriptor_bindings;
use crate::command_resource_heap::collect_pass_resource_heaps;
use crate::pipeline_layout::depth_stencil_writes_attachment;

fn img(id: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test image id must be non-zero");
    };
    ImageHandle::new(nz)
}

fn pipe(id: u64) -> PipelineHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test pipeline id must be non-zero");
    };
    PipelineHandle::new(nz)
}

fn heap(id: u64) -> ResourceHeapSetHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test heap id must be non-zero");
    };
    ResourceHeapSetHandle::new(nz)
}

fn tex_spec(set: u32, binding: u32, kind: DescriptorBindingKind) -> DescriptorBindingSpec {
    DescriptorBindingSpec {
        set,
        binding,
        kind,
        count: 1,
        stages: PipelineStageMask::FRAGMENT,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: Some(ImageComponentType::Float),
        image_view_kind: Some(ImageViewKind::Dim2D),
    }
}

fn img_write(set: u32, binding: u32, image: ImageHandle) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set,
        binding,
        resource: DescriptorResourceRef::Image { image, view: None },
    }
}

#[test]
fn collects_pretransitions_across_batched_draws_skipping_attachments_and_honoring_general() {
    let att_color = img(1);
    let att_depth = img(2);
    let tex_a = img(10);
    let tex_b = img(11);
    let tex_c = img(12);
    let tex_after = img(13);
    let p_storage = pipe(1);
    let p_sampled = pipe(2);

    let storage_bindings = [
        tex_spec(3, 0, DescriptorBindingKind::StorageTexture),
        tex_spec(1, 0, DescriptorBindingKind::SampledTexture),
    ];
    let sampled_bindings = [
        tex_spec(1, 0, DescriptorBindingKind::SampledTexture),
        tex_spec(1, 1, DescriptorBindingKind::SampledTexture),
        tex_spec(1, 2, DescriptorBindingKind::SampledTexture),
    ];

    let upcoming = [
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: p_storage,
            is_compute: false,
            writes: vec![img_write(3, 0, tex_b), img_write(1, 0, tex_a)],
            sampler_heap: None,
            resource_heap: Some(heap(1)),
        }),
        RecordedGpuOp::Draw(DrawOp {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: p_sampled,
            is_compute: false,
            writes: vec![
                img_write(1, 0, tex_b),
                img_write(1, 1, tex_c),
                img_write(1, 2, att_color),
            ],
            sampler_heap: None,
            resource_heap: Some(heap(2)),
        }),
        RecordedGpuOp::Draw(DrawOp {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }),
        RecordedGpuOp::EndRendering,
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: p_sampled,
            is_compute: false,
            writes: vec![img_write(1, 0, tex_after)],
            sampler_heap: None,
            resource_heap: Some(heap(3)),
        }),
    ];

    let transitions =
        collect_pass_descriptor_transitions(&[att_color, att_depth], &upcoming, |bind| {
            let bindings = if bind.pipeline == p_storage {
                storage_bindings.as_slice()
            } else if bind.pipeline == p_sampled {
                sampled_bindings.as_slice()
            } else {
                return None;
            };
            Some(resolve_descriptor_bindings(
                bindings,
                &bind.writes,
                |_, _, _, _, _| true,
            ))
        });

    assert_eq!(
        transitions,
        vec![
            (tex_a, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            (tex_b, vk::ImageLayout::GENERAL),
            (tex_c, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ]
    );
    assert_eq!(
        collect_pass_resource_heaps(&upcoming),
        vec![heap(1), heap(2)]
    );
}

#[test]
fn stops_pretransitions_at_memory_barrier() {
    let att_color = img(1);
    let tex_a = img(10);
    let tex_after = img(13);
    let p_sampled = pipe(2);
    let sampled_bindings = [tex_spec(1, 0, DescriptorBindingKind::SampledTexture)];
    let barrier_stopped = [
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: p_sampled,
            is_compute: false,
            writes: vec![img_write(1, 0, tex_a)],
            sampler_heap: None,
            resource_heap: Some(heap(4)),
        }),
        RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Graphics,
            dst_stage: BarrierStage::Graphics,
        }),
        RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
            pipeline: p_sampled,
            is_compute: false,
            writes: vec![img_write(1, 0, tex_after)],
            sampler_heap: None,
            resource_heap: Some(heap(5)),
        }),
    ];
    let stopped_transitions =
        collect_pass_descriptor_transitions(&[att_color], &barrier_stopped, |bind| {
            (bind.pipeline == p_sampled).then(|| {
                resolve_descriptor_bindings(&sampled_bindings, &bind.writes, |_, _, _, _, _| true)
            })
        });
    assert_eq!(
        stopped_transitions,
        vec![(tex_a, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
    );
    assert_eq!(collect_pass_resource_heaps(&barrier_stopped), vec![heap(4)]);
}

#[test]
fn depth_attachment_layout_stays_read_only_for_heap_sampled_readonly_dsv_passes() {
    let readonly_pipe = pipe(10);
    let writable_pipe = pipe(11);
    let draw = RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    let readonly_pass = [
        RecordedGpuOp::BindGraphicsPipeline(readonly_pipe),
        draw.clone(),
        RecordedGpuOp::EndRendering,
    ];
    let writable_pass = [
        RecordedGpuOp::BindGraphicsPipeline(readonly_pipe),
        draw.clone(),
        RecordedGpuOp::BindGraphicsPipeline(writable_pipe),
        draw,
        RecordedGpuOp::EndRendering,
    ];
    let lookup = |handle: PipelineHandle| {
        if handle == readonly_pipe {
            Some(false)
        } else if handle == writable_pipe {
            Some(true)
        } else {
            None
        }
    };
    assert!(!pass_writes_depth_stencil(None, &readonly_pass, lookup));
    assert!(pass_writes_depth_stencil(None, &writable_pass, lookup));

    assert_eq!(
        choose_depth_attachment_layout(false, true, 1, 0, false),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    );
    assert_eq!(
        choose_depth_attachment_layout(false, true, 1, 0, true),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    );
    assert_eq!(
        choose_depth_attachment_layout(false, true, 1, 1, false),
        vk::ImageLayout::GENERAL
    );
    assert_eq!(
        choose_depth_attachment_layout(true, false, 0, 0, false),
        vk::ImageLayout::GENERAL
    );
    assert_eq!(
        choose_depth_attachment_layout(false, false, 1, 0, false),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    );

    let face = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    let mut ds = PipelineDepthStencilSummary {
        depth_func: CompareOp::Less,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0,
        front_face: face,
        back_face: face,
        flags: DepthStencilFlags::DEPTH_ENABLE,
    };
    assert!(!depth_stencil_writes_attachment(&ds, PixelFormat::D32Float));
    ds.flags = DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_WRITE_ALL;
    assert!(depth_stencil_writes_attachment(&ds, PixelFormat::D32Float));
    ds.flags = DepthStencilFlags::STENCIL_ENABLE;
    ds.stencil_write_mask = 0xFF;
    assert!(depth_stencil_writes_attachment(
        &ds,
        PixelFormat::D24UnormS8Uint
    ));
}

#[test]
fn positional_null_color_attachments_and_attachmentless_rendering_info_are_valid() {
    let rt1 = img(7);
    let pass = RenderingPassOp {
        color_attachments: vec![None, Some(rt1)],
        color_attachment_formats: vec![PixelFormat::Unknown, PixelFormat::Rgba8Unorm],
        depth_stencil: None,
        width: 128,
        height: 64,
    };
    let sub = pass.to_subresource_pass();
    assert_eq!(sub.color_attachments.len(), 2);
    assert!(sub.color_attachments[0].is_none());
    let Some(slot1) = sub.color_attachments[1] else {
        panic!("expected Some attachment at slot 1");
    };
    assert_eq!(slot1.image, rt1);
    assert_eq!(slot1.format, PixelFormat::Rgba8Unorm);

    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: 128,
            height: 64,
        },
    };
    let null_att = null_color_attachment_info();
    assert_eq!(null_att.image_view, vk::ImageView::null());
    let color_infos = [
        null_att,
        vk::RenderingAttachmentInfo::default()
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
    ];
    let sparse_info = build_rendering_info(area, 1, &color_infos, None, None);
    assert_eq!(sparse_info.color_attachment_count, 2);
    assert!(!sparse_info.p_color_attachments.is_null());
    assert!(sparse_info.p_depth_attachment.is_null());
    assert!(sparse_info.p_stencil_attachment.is_null());

    let uav_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: 256,
            height: 128,
        },
    };
    let uav_only = build_rendering_info(uav_area, 0, &[], None, None);
    assert_eq!(uav_only.color_attachment_count, 0);
    assert!(uav_only.p_color_attachments.is_null());
    assert!(uav_only.p_depth_attachment.is_null());
    assert!(uav_only.p_stencil_attachment.is_null());
    assert_eq!(uav_only.layer_count, 1);
    assert_eq!(uav_only.render_area, uav_area);
}
