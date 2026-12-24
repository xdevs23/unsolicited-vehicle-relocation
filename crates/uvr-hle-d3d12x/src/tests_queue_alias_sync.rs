// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, BufferImageCopyOp, ClearColorOp, ClearColorSubresourceOp,
    ClearDepthStencilOp, ClearDepthStencilSubresourceOp, DescriptorBindingWrite,
    DescriptorResourceRef, DispatchOp, DrawOp, ExportImageOp, ImageHandle, ImageSubresourceRange,
    PipelineHandle, PixelFormat, RecordedGpuOp, RenderingPassOp, STORAGE_IMAGE_SET, ScissorOp,
};

use super::{WHOLE_IMAGE, insert_alias_exports};
use crate::abi::D3D12ResourceDesc;
use crate::depth_color_alias::AliasIdentity;
use crate::state::ObjectTables;
use crate::tests::direct::DirectTables;
use crate::tests::render_present_tests::tex2d_desc;

const SAMPLED_IMAGE_SET: u32 = 1;

fn nz(id: u64) -> NonZeroU64 {
    let Some(id) = NonZeroU64::new(id) else {
        panic!("id must be non-zero");
    };
    id
}

fn image(id: u64) -> ImageHandle {
    ImageHandle::new(nz(id))
}

fn pipeline(id: u64) -> PipelineHandle {
    PipelineHandle::new(nz(id))
}

struct AliasRig {
    dt: DirectTables,
    dev: u64,
    color: ImageHandle,
    depth: ImageHandle,
}

const READ_ONLY_DEPTH: u64 = 1;
const DEPTH_WRITING: u64 = 2;

impl AliasRig {
    fn new(shape: impl Fn(u32) -> D3D12ResourceDesc) -> Self {
        let mut dt = DirectTables::new();
        let dev = dt.create_device(None, None).handle;
        let (color, depth) = (image(1), image(2));
        let Some(state) = dt.tables.devices.get_mut(&dev) else {
            panic!("device must exist");
        };
        for (handle, format) in [(color, 56), (depth, 118)] {
            let Some(identity) = AliasIdentity::from_resource(0x1000, &shape(format), false) else {
                panic!("format {format} must join an alias group");
            };
            state.depth_aliases.register(handle, identity);
        }
        state.pipeline_writes_depth = HashMap::from([
            (pipeline(READ_ONLY_DEPTH), false),
            (pipeline(DEPTH_WRITING), true),
        ]);
        Self {
            dt,
            dev,
            color,
            depth,
        }
    }

    fn flat() -> Self {
        Self::new(|format| tex2d_desc(64, 32, format, 0))
    }

    fn tables(&mut self) -> &mut ObjectTables {
        &mut self.dt.tables
    }

    fn submit(&mut self, mut ops: Vec<RecordedGpuOp>) -> Vec<RecordedGpuOp> {
        let dev = self.dev;
        let before = ops.len();
        let plan = insert_alias_exports(self.tables(), dev, &[], 0, 0, &mut ops);
        assert_eq!(plan.has_exports, ops.len() > before);
        ops
    }

    fn pass(&self, pipe: u64, descriptors: &[DescriptorBindingWrite]) -> Vec<RecordedGpuOp> {
        vec![
            RecordedGpuOp::BeginRendering(RenderingPassOp {
                color_attachments: Vec::new(),
                color_attachment_formats: Vec::new(),
                depth_stencil: Some(self.depth),
                width: 64,
                height: 32,
            }),
            RecordedGpuOp::BindGraphicsPipeline(pipeline(pipe)),
            bind(pipe, false, descriptors),
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::EndRendering,
        ]
    }

    const fn to_depth(&self) -> RecordedGpuOp {
        export(self.color, self.depth)
    }

    const fn to_color(&self) -> RecordedGpuOp {
        export(self.depth, self.color)
    }
}

const fn export(src: ImageHandle, dst: ImageHandle) -> RecordedGpuOp {
    RecordedGpuOp::ExportImage(ExportImageOp {
        src,
        dst,
        subresource: WHOLE_IMAGE,
    })
}

const fn view(set: u32, image: ImageHandle) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set,
        binding: 0,
        resource: DescriptorResourceRef::Image { image, view: None },
    }
}

fn bind(pipe: u64, is_compute: bool, writes: &[DescriptorBindingWrite]) -> RecordedGpuOp {
    RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
        pipeline: pipeline(pipe),
        is_compute,
        writes: writes.to_vec(),
        sampler_heap: None,
        resource_heap: None,
    })
}

fn dispatch(writes: &[DescriptorBindingWrite]) -> Vec<RecordedGpuOp> {
    vec![
        RecordedGpuOp::BindComputePipeline(pipeline(READ_ONLY_DEPTH)),
        bind(READ_ONLY_DEPTH, true, writes),
        RecordedGpuOp::Dispatch(DispatchOp {
            group_x: 1,
            group_y: 1,
            group_z: 1,
        }),
    ]
}

fn export_positions(ops: &[RecordedGpuOp]) -> Vec<usize> {
    ops.iter()
        .enumerate()
        .filter(|(_, op)| matches!(op, RecordedGpuOp::ExportImage(_)))
        .map(|(idx, _)| idx)
        .collect()
}

const fn clear_depth(
    image: ImageHandle,
    depth: Option<f32>,
    rects: Vec<ScissorOp>,
) -> ClearDepthStencilOp {
    ClearDepthStencilOp {
        image,
        depth,
        stencil: Some(0),
        rects,
    }
}

#[test]
fn read_only_depth_passes_share_one_export_after_a_storage_write() {
    let mut rig = AliasRig::flat();
    let mut ops = dispatch(&[view(STORAGE_IMAGE_SET, rig.color)]);
    ops.extend(rig.pass(READ_ONLY_DEPTH, &[]));
    ops.extend(rig.pass(READ_ONLY_DEPTH, &[]));
    let planned = rig.submit(ops);
    assert_eq!(export_positions(&planned), vec![3]);
    assert_eq!(planned[3], rig.to_depth());
    assert!(matches!(planned[4], RecordedGpuOp::BeginRendering(_)));
}

#[test]
fn export_for_a_descriptor_used_late_in_a_pass_lands_before_the_pass_begins() {
    let mut rig = AliasRig::flat();
    let clear =
        RecordedGpuOp::ClearDepthStencilImage(clear_depth(rig.depth, Some(1.0), Vec::new()));
    assert_eq!(rig.submit(vec![clear]).len(), 1);
    let pass = rig.pass(READ_ONLY_DEPTH, &[view(SAMPLED_IMAGE_SET, rig.color)]);
    let planned = rig.submit(pass);
    assert_eq!(export_positions(&planned), vec![0]);
    assert_eq!(planned[0], rig.to_color());
}

#[test]
fn compute_exports_land_before_the_compute_pipeline_is_bound() {
    let mut rig = AliasRig::flat();
    let depth_pass = rig.pass(DEPTH_WRITING, &[]);
    assert_eq!(rig.submit(depth_pass).len(), 5);
    let planned = rig.submit(dispatch(&[view(SAMPLED_IMAGE_SET, rig.color)]));
    assert_eq!(planned[0], rig.to_color());
    assert!(matches!(planned[1], RecordedGpuOp::BindComputePipeline(_)));
}

#[test]
fn storage_binding_loads_newer_depth_before_partially_overwriting_it() {
    let mut rig = AliasRig::flat();
    let depth_pass = rig.pass(DEPTH_WRITING, &[]);
    assert_eq!(rig.submit(depth_pass).len(), 5);
    let mut ops = dispatch(&[view(STORAGE_IMAGE_SET, rig.color)]);
    ops.extend(rig.pass(READ_ONLY_DEPTH, &[]));
    let planned = rig.submit(ops);
    assert_eq!(export_positions(&planned), vec![0, 4]);
    assert_eq!(planned[0], rig.to_color());
    assert_eq!(planned[4], rig.to_depth());
}

#[test]
fn only_depth_clears_that_cover_the_image_skip_the_export() {
    let partial_rect = vec![ScissorOp {
        x: 0,
        y: 0,
        width: 8,
        height: 8,
    }];
    let cases = [
        (Some(1.0), Vec::new(), false),
        (Some(1.0), partial_rect, true),
        (None, Vec::new(), false),
    ];
    for (depth_value, rects, expects_export) in cases {
        let mut rig = AliasRig::flat();
        assert_eq!(
            rig.submit(dispatch(&[view(STORAGE_IMAGE_SET, rig.color)]))
                .len(),
            3
        );
        let clears_depth = depth_value.is_some();
        let clear = clear_depth(rig.depth, depth_value, rects);
        let planned = rig.submit(vec![RecordedGpuOp::ClearDepthStencilImage(clear)]);
        assert_eq!(!export_positions(&planned).is_empty(), expects_export);
        let sampled = rig.submit(dispatch(&[view(SAMPLED_IMAGE_SET, rig.color)]));
        assert_eq!(!export_positions(&sampled).is_empty(), clears_depth);
    }
}

#[test]
fn clearing_one_mip_or_layer_first_exports_the_newer_sibling() {
    let mut rig = AliasRig::new(|format| D3D12ResourceDesc {
        mip_levels: 3,
        depth_or_array_size: 2,
        ..tex2d_desc(64, 32, format, 0)
    });
    let clear = |rig: &AliasRig, subresource| {
        vec![RecordedGpuOp::ClearDepthStencilSubresource(
            ClearDepthStencilSubresourceOp {
                clear: clear_depth(rig.depth, Some(1.0), Vec::new()),
                subresource,
            },
        )]
    };
    let one_mip = ImageSubresourceRange {
        base_mip: 1,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
    };
    let one_layer = ImageSubresourceRange {
        base_layer: 1,
        layer_count: 1,
        ..WHOLE_IMAGE
    };
    for (subresource, expected) in [
        (one_mip, vec![0]),
        (one_layer, vec![0]),
        (WHOLE_IMAGE, vec![]),
    ] {
        let storage = dispatch(&[view(STORAGE_IMAGE_SET, rig.color)]);
        assert!(rig.submit(storage).len() >= 3);
        let ops = clear(&rig, subresource);
        assert_eq!(export_positions(&rig.submit(ops)), expected);
    }
}

#[test]
fn uploads_and_readbacks_take_part_in_write_tracking() {
    let mut rig = AliasRig::flat();
    let copy = |image| BufferImageCopyOp {
        buffer: BufferHandle::new(NonZeroU64::MIN),
        buffer_offset: 0,
        row_length_texels: 0,
        image_height_texels: 0,
        image,
        mip_level: 0,
        array_layer: 0,
        image_offset: [0; 3],
        image_extent: [64, 32, 1],
    };
    let planned = rig.submit(vec![
        RecordedGpuOp::CopyBufferToImage(copy(rig.color)),
        RecordedGpuOp::CopyImageToBuffer(copy(rig.depth)),
        RecordedGpuOp::CopyBufferToImage(copy(rig.depth)),
        RecordedGpuOp::CopyImageToBuffer(copy(rig.color)),
    ]);
    assert_eq!(export_positions(&planned), vec![1, 4]);
    assert_eq!(
        (&planned[1], &planned[4]),
        (&rig.to_depth(), &rig.to_color())
    );
}

#[test]
fn images_uploaded_ahead_of_the_submit_count_as_written() {
    let mut rig = AliasRig::flat();
    let (dev, color, depth) = (rig.dev, rig.color, rig.depth);
    let mut ops = rig.pass(READ_ONLY_DEPTH, &[]);
    let plan = insert_alias_exports(rig.tables(), dev, &[color], 0, 0, &mut ops);
    assert!(plan.has_exports);
    assert_eq!(ops[0], rig.to_depth());
    assert_eq!(plan.written_images, Vec::new());
    assert_eq!(plan.refreshed_images, vec![depth]);
}

#[test]
fn uma_prefix_uploads_advance_alias_version_without_marking_image_gpu_written() {
    let mut rig = AliasRig::flat();
    let (dev, color, depth) = (rig.dev, rig.color, rig.depth);
    let copy = BufferImageCopyOp {
        buffer: BufferHandle::new(NonZeroU64::MIN),
        buffer_offset: 0,
        row_length_texels: 0,
        image_height_texels: 0,
        image: color,
        mip_level: 0,
        array_layer: 0,
        image_offset: [0; 3],
        image_extent: [64, 32, 1],
    };
    let mut ops = vec![RecordedGpuOp::CopyBufferToImage(copy)];
    let prefix_count = ops.len();
    ops.extend(rig.pass(READ_ONLY_DEPTH, &[]));
    let plan = insert_alias_exports(rig.tables(), dev, &[], prefix_count, 0, &mut ops);
    assert!(plan.has_exports);
    assert_eq!(ops[1], rig.to_depth());
    assert_eq!(plan.written_images, Vec::new());
    assert_eq!(plan.refreshed_images, vec![depth]);
}

#[test]
fn dual_sampled_and_storage_bind_on_same_alias_group_refreshes_before_write() {
    let mut rig = AliasRig::flat();
    let depth_pass = rig.pass(DEPTH_WRITING, &[]);
    assert_eq!(rig.submit(depth_pass).len(), 5);

    let mut ops = dispatch(&[
        view(SAMPLED_IMAGE_SET, rig.depth),
        view(STORAGE_IMAGE_SET, rig.color),
    ]);
    ops.extend(rig.pass(READ_ONLY_DEPTH, &[]));
    let planned = rig.submit(ops);
    assert_eq!(export_positions(&planned), vec![0, 4]);
    assert_eq!(planned[0], rig.to_color());
    assert_eq!(planned[4], rig.to_depth());
}

#[test]
fn depth_export_before_stencil_init_clear_does_not_shift_init_range_into_real_uav_write() {
    let mut rig = AliasRig::flat();
    let (dev_h, depth_img) = (rig.dev, rig.depth);
    let companion = image(3);
    if let Some(dev) = rig.tables().devices.get_mut(&dev_h) {
        dev.image_tracking
            .stencil_aliases
            .pair_companion(depth_img, companion);
        dev.pipeline_reads_stencil
            .extend([(pipeline(DEPTH_WRITING), true)]);
        dev.pipeline_writes_stencil
            .extend([(pipeline(DEPTH_WRITING), true)]);
    }
    assert_eq!(
        rig.submit(dispatch(&[view(STORAGE_IMAGE_SET, rig.color)]))
            .len(),
        3
    );
    let partial_upload = BufferImageCopyOp {
        buffer: BufferHandle::new(NonZeroU64::MIN),
        buffer_offset: 0,
        row_length_texels: 0,
        image_height_texels: 0,
        image: rig.depth,
        mip_level: 0,
        array_layer: 0,
        image_offset: [0; 3],
        image_extent: [16, 16, 1],
    };
    let init_clear = RecordedGpuOp::ClearColorSubresource(ClearColorSubresourceOp {
        clear: ClearColorOp {
            image: companion,
            view_format: PixelFormat::R8Uint,
            color: [0.0; 4],
            rects: Vec::new(),
        },
        subresource: WHOLE_IMAGE,
    });
    let mut ops = vec![RecordedGpuOp::CopyBufferToImage(partial_upload), init_clear];
    ops.extend(rig.pass(DEPTH_WRITING, &[]));
    let dev = rig.dev;
    let plan = insert_alias_exports(rig.tables(), dev, &[], 1, 1, &mut ops);
    assert!(plan.has_exports);
    let stencil_exports: Vec<ExportImageOp> = ops
        .iter()
        .filter_map(|op| match *op {
            RecordedGpuOp::ExportImage(exp) if exp.src == companion || exp.dst == companion => {
                Some(exp)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        stencil_exports,
        [],
        "init clear shifted by depth export must not look like a real UAV write"
    );
}
