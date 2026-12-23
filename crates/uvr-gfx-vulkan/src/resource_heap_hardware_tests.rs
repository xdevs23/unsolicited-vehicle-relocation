// SPDX-License-Identifier: MIT

use std::num::NonZeroU32;

use uvr_gfx_core::{
    ComponentSwizzle, ImageDesc, ImageDimension, ImageHandle, ImageUsageFlags, ImageViewSpec,
    PixelFormat, ResourceHeapSlot, ResourceHeapUpdate,
};

use super::{GatedDevice, must};
use crate::resource_heap_update::ResourceHeapUpdateContext;

fn create_image(rig: &mut GatedDevice, format: PixelFormat, usage: ImageUsageFlags) -> ImageHandle {
    let Some(side) = NonZeroU32::new(16) else {
        panic!("16 is non-zero");
    };
    let desc = ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: side,
        height: side,
        depth_or_layers: NonZeroU32::MIN,
        mip_levels: NonZeroU32::MIN,
        format,
        sample_count: NonZeroU32::MIN,
        usage: usage | ImageUsageFlags::SAMPLED,
    };
    let ctx = rig.ctx.allocator_context();
    must(
        rig.memory
            .images
            .create(&ctx, &mut rig.memory.allocator, &desc),
        "create image",
    )
}

fn heap_refs(rig: &GatedDevice, image: ImageHandle) -> (u32, u32) {
    let record = must(rig.memory.images.get(image), "image record");
    (
        record.resource_heap_sampled_refs,
        record.resource_heap_storage_refs,
    )
}

#[test]
#[ignore = "requires a Vulkan device"]
fn swizzled_heap_views_bind_as_sampled_and_storage_images_including_split_depth_pairs() {
    let mut rig = GatedDevice::open();
    let color = create_image(&mut rig, PixelFormat::R16Unorm, ImageUsageFlags::STORAGE);
    let companion = create_image(&mut rig, PixelFormat::R16Unorm, ImageUsageFlags::STORAGE);
    let depth = create_image(
        &mut rig,
        PixelFormat::D16Unorm,
        ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let view = Some(ImageViewSpec {
        format: PixelFormat::R16Unorm,
        swizzle: [
            ComponentSwizzle::R,
            ComponentSwizzle::Zero,
            ComponentSwizzle::Zero,
            ComponentSwizzle::One,
        ],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
        view_kind: None,
    });
    let slot = |image, storage_image| ResourceHeapSlot::SampledAndStorageImage {
        image,
        storage_image,
        view,
    };
    let updates = [
        ResourceHeapUpdate {
            index: 0,
            slot: slot(color, color),
        },
        ResourceHeapUpdate {
            index: 1,
            slot: slot(depth, companion),
        },
    ];
    let null_descriptor = rig.memory.commands.null_descriptor();
    let heap = must(
        rig.memory.resource_heaps.create(
            &rig.ctx.allocator_context(),
            &mut rig.memory.allocator,
            null_descriptor,
            4,
        ),
        "create resource heap",
    );
    let mut ctx = ResourceHeapUpdateContext {
        device: &rig.ctx.device,
        completion: &rig.ctx.completion,
        buffers: &mut rig.memory.buffers,
        images: &mut rig.memory.images,
        buffer_limits: rig.memory.commands.buffer_descriptor_limits(),
        null_descriptor,
        atom_size: rig.atom_size,
    };
    must(
        rig.memory.resource_heaps.update(&mut ctx, heap, &updates),
        "update resource heap",
    );
    assert_eq!(heap_refs(&rig, color), (1, 1));
    assert_eq!(heap_refs(&rig, depth), (1, 0));
    assert_eq!(heap_refs(&rig, companion), (0, 1));

    must(
        rig.memory.resource_heaps.destroy(
            &rig.ctx.device,
            &rig.ctx.completion,
            &mut rig.memory.buffers,
            &mut rig.memory.images,
            &mut rig.memory.allocator,
            heap,
        ),
        "destroy resource heap",
    );
    for image in [color, depth, companion] {
        assert_eq!(heap_refs(&rig, image), (0, 0));
    }
}
