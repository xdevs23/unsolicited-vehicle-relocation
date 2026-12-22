// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, ImageDesc, ImageHandle, PressureCause};

use crate::allocator::{AllocatorContext, VulkanAllocator, query_image_memory_requirements};
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_views::{
    CreatedImageViews, ImageSpec, create_image_views, destroy_created_image_views,
};
use crate::slab::{DedicatedRequirement, MemoryAllocation};

pub(crate) struct RawCreatedImage {
    pub image: vk::Image,
    pub mem_reqs: vk::MemoryRequirements,
    pub dedicated_req: DedicatedRequirement,
}

pub(crate) fn create_raw_image(
    device: &ash::Device,
    queue_families: &[u32],
    spec: &ImageSpec,
) -> Result<vk::Image, VulkanError> {
    let mut srgb_pair = [vk::Format::UNDEFINED; 2];
    let view_formats = spec
        .mutable_view_policy
        .format_list_slice(spec.format, &mut srgb_pair);
    let mut format_list_info = (!view_formats.is_empty())
        .then(|| vk::ImageFormatListCreateInfo::default().view_formats(view_formats));
    let mut create_info = vk::ImageCreateInfo::default()
        .flags(spec.create_flags)
        .image_type(spec.image_type)
        .format(spec.format)
        .extent(spec.extent)
        .mip_levels(spec.mip_levels)
        .array_layers(spec.array_layers)
        .samples(spec.samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(spec.usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if let Some(info) = format_list_info.as_mut() {
        create_info = create_info.push_next(info);
    }
    if queue_families.len() > 1 {
        create_info = create_info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(queue_families);
    } else {
        create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    // SAFETY: `device` is live and `queue_families` and `format_list_info` outlive `create_info`.
    unsafe { device.create_image(&create_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateImage, err))
}

pub(crate) fn create_raw_image_and_query(
    device: &ash::Device,
    queue_families: &[u32],
    spec: &ImageSpec,
) -> Result<RawCreatedImage, VulkanError> {
    let image = create_raw_image(device, queue_families, spec)?;
    let (mem_reqs, dedicated_req) = query_image_memory_requirements(device, image);
    Ok(RawCreatedImage {
        image,
        mem_reqs,
        dedicated_req,
    })
}

pub(crate) fn allocate_image_backing(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    raw: &RawCreatedImage,
) -> Result<MemoryAllocation, VulkanError> {
    match allocator.allocate_for_image_requirements(ctx, raw.image, raw.mem_reqs, raw.dedicated_req)
    {
        Ok(allocation) => Ok(allocation),
        Err(err) => {
            // SAFETY: `raw.image` was just created and allocation failed before binding.
            unsafe { ctx.device.destroy_image(raw.image, None) };
            Err(err)
        }
    }
}

pub(crate) fn bind_image_and_create_views(
    device: &ash::Device,
    image: vk::Image,
    allocation: &MemoryAllocation,
    spec: &ImageSpec,
) -> Result<CreatedImageViews, VulkanError> {
    // SAFETY: `image` is unique to this creation and externally synchronized; `allocation.memory` belongs to `device` and `allocation.offset` satisfies alignment.
    unsafe { device.bind_image_memory(image, allocation.memory, allocation.offset) }
        .map_err(|err| VulkanError::driver(GfxOperation::BindImageMemory, err))?;
    create_image_views(device, image, spec)
}

pub(crate) fn rollback_image_alloc(
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    image: vk::Image,
    allocation: MemoryAllocation,
) -> Result<(), VulkanError> {
    // SAFETY: `image` has no remaining live views and setup failed before escaping.
    unsafe { device.destroy_image(image, None) };
    let freed = allocator.free_allocation(device, allocation)?;
    if freed > 0 {
        allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
    }
    Ok(())
}

pub(crate) fn rollback_image_alloc_logging(
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    image: vk::Image,
    allocation: MemoryAllocation,
) {
    if let Err(rb_err) = rollback_image_alloc(device, allocator, image, allocation) {
        eprintln!("uvr-gfx-vulkan: image rollback failed after setup error: {rb_err}");
    }
}

pub(crate) struct BoundImageCommit<'a> {
    pub desc: &'a ImageDesc,
    pub spec: ImageSpec,
    pub image: vk::Image,
    pub allocation: MemoryAllocation,
}

pub(crate) fn commit_or_rollback_bound_image(
    images: &mut ImageTable,
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    commit: BoundImageCommit<'_>,
    views_res: Result<CreatedImageViews, VulkanError>,
) -> Result<ImageHandle, VulkanError> {
    let BoundImageCommit {
        desc,
        spec,
        image,
        allocation,
    } = commit;
    match views_res {
        Ok(views) => match images.reserve_handle() {
            Ok(handle_nz) => {
                Ok(images.insert_created(handle_nz, desc, spec, image, allocation, views))
            }
            Err(err) => {
                destroy_created_image_views(device, views);
                rollback_image_alloc_logging(device, allocator, image, allocation);
                Err(err)
            }
        },
        Err(err) => {
            rollback_image_alloc_logging(device, allocator, image, allocation);
            Err(err)
        }
    }
}
