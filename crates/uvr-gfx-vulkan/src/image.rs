// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, GfxOperation, ImageComponentType, ImageDesc, ImageHandle,
    ImageSubresourceRange, ImageViewSpec, PixelFormat, PressureCause, SubmissionTicket,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::error::VulkanError;
use crate::image_format::{
    filter_image_usage, format_aspect_mask, format_sampling_swizzle, map_image_geometry,
    resolve_image_format_and_features, resolve_srgb_sibling_format, resolve_storage_32bit_mutable,
    storage_32bit_format_family,
};
use crate::image_views::{
    ImageHandles, ImageSpec, create_image_views, destroy_image_handles,
    select_color_attachment_view,
};
use crate::image_views_custom::{
    CustomViewSource, ResolvedImageViewKey, get_or_create_custom_view, plan_custom_attachment_view,
    plan_custom_sampled_view, plan_custom_storage_view,
};
use crate::pipeline_formats::map_sample_count;
use crate::slab::MemoryAllocation;

pub struct ImageRecord {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub sampled_view: Option<vk::ImageView>,
    pub attachment_view: Option<vk::ImageView>,
    pub alt_color_view: Option<(vk::Format, vk::ImageView)>,
    pub allocation: MemoryAllocation,
    pub pixel_format: PixelFormat,
    pub vk_format: vk::Format,
    pub mutable_view_format: Option<vk::Format>,
    pub storage_32bit_mutable: bool,
    pub view_type: vk::ImageViewType,
    pub sampling_swizzle: Option<vk::ComponentMapping>,
    pub usage: vk::ImageUsageFlags,
    pub aspect: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub current_layout: vk::ImageLayout,
    pub last_ticket: Option<SubmissionTicket>,
    custom_views: HashMap<ResolvedImageViewKey, vk::ImageView>,
}

impl ImageRecord {
    #[must_use]
    pub const fn sampling_view(&self) -> vk::ImageView {
        match self.sampled_view {
            Some(view) => view,
            None => self.view,
        }
    }

    #[must_use]
    pub const fn attachment_view(&self) -> vk::ImageView {
        match self.attachment_view {
            Some(view) => view,
            None => self.view,
        }
    }

    fn custom_view_source(&self, handle: ImageHandle) -> CustomViewSource {
        CustomViewSource {
            handle,
            image: self.image,
            view_type: self.view_type,
            pixel_format: self.pixel_format,
            vk_format: self.vk_format,
            alt_color_format: self.alt_color_view.map(|(fmt, _)| fmt),
            mutable_view_format: self.mutable_view_format,
            storage_32bit_mutable: self.storage_32bit_mutable,
            aspect: self.aspect,
            sampling_swizzle: self.sampling_swizzle,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            usage: self.usage,
        }
    }

    pub fn resolve_color_attachment_view(
        &self,
        requested_format: PixelFormat,
    ) -> Result<(vk::ImageView, bool), VulkanError> {
        select_color_attachment_view(
            self.pixel_format,
            self.vk_format,
            self.attachment_view(),
            self.alt_color_view,
            requested_format,
        )
        .map_err(VulkanError::from)
    }

    pub fn get_or_create_color_attachment_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        requested_format: PixelFormat,
        subresource: ImageSubresourceRange,
    ) -> Result<(vk::ImageView, bool, u32), VulkanError> {
        let src = self.custom_view_source(handle);
        let (key, uses_alt_format, layer_count) =
            plan_custom_attachment_view(&src, requested_format, true, subresource)?;
        let default_view = if uses_alt_format {
            self.alt_color_view
                .map_or_else(|| self.attachment_view(), |(_, view)| view)
        } else {
            self.attachment_view()
        };
        let view =
            get_or_create_custom_view(device, &mut self.custom_views, default_view, &src, key)?;
        Ok((view, uses_alt_format, layer_count))
    }

    pub fn get_or_create_depth_attachment_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        requested_format: PixelFormat,
        subresource: ImageSubresourceRange,
    ) -> Result<(vk::ImageView, u32), VulkanError> {
        let src = self.custom_view_source(handle);
        let (key, _, layer_count) =
            plan_custom_attachment_view(&src, requested_format, false, subresource)?;
        let default_view = self.attachment_view();
        let view =
            get_or_create_custom_view(device, &mut self.custom_views, default_view, &src, key)?;
        Ok((view, layer_count))
    }

    pub fn get_or_create_sampled_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        spec: Option<ImageViewSpec>,
    ) -> Result<vk::ImageView, VulkanError> {
        let default_view = self.sampling_view();
        let Some(spec) = spec else {
            return Ok(default_view);
        };
        let src = self.custom_view_source(handle);
        let key = plan_custom_sampled_view(&src, spec)?;
        get_or_create_custom_view(device, &mut self.custom_views, default_view, &src, key)
    }

    pub fn get_or_create_storage_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        spec: Option<ImageViewSpec>,
        expected_component: ImageComponentType,
    ) -> Result<vk::ImageView, VulkanError> {
        let default_view = self.view;
        let effective = spec.unwrap_or(ImageViewSpec {
            format: PixelFormat::Unknown,
            swizzle: [ComponentSwizzle::Identity; 4],
            base_mip: 0,
            mip_count: 0,
            base_layer: 0,
            layer_count: 0,
        });
        let src = self.custom_view_source(handle);
        let key = plan_custom_storage_view(&src, effective, expected_component)?;
        get_or_create_custom_view(device, &mut self.custom_views, default_view, &src, key)
    }

    fn take_handles(&mut self) -> ImageHandles {
        ImageHandles {
            image: self.image,
            view: self.view,
            sampled_view: self.sampled_view,
            attachment_view: self.attachment_view,
            alt_color_view: self.alt_color_view.map(|(_, v)| v),
            custom_views: self.custom_views.drain().map(|(_, v)| v).collect(),
        }
    }
}

fn rollback_image_alloc(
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

pub struct ImageTable {
    images: HashMap<ImageHandle, ImageRecord>,
    next_id: Option<NonZeroU64>,
}

fn create_raw_image(
    ctx: &AllocatorContext<'_>,
    spec: &ImageSpec,
) -> Result<vk::Image, VulkanError> {
    let mut format_list = [vk::Format::UNDEFINED; 3];
    let format_count = if let Some(alt) = spec.mutable_view_format {
        format_list[0] = spec.format;
        format_list[1] = alt;
        2
    } else if spec.storage_32bit_mutable
        && let Some(family) = storage_32bit_format_family(spec.format)
    {
        format_list = family;
        3
    } else {
        0
    };
    let mut format_list_info = (format_count > 0).then(|| {
        vk::ImageFormatListCreateInfo::default().view_formats(&format_list[..format_count])
    });
    let mut create_info = vk::ImageCreateInfo::default()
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
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        if spec.usage.contains(vk::ImageUsageFlags::STORAGE) {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        create_info = create_info.flags(flags).push_next(info);
    }
    if ctx.queue_families.len() > 1 {
        create_info = create_info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(ctx.queue_families);
    } else {
        create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    // SAFETY: `ctx.device` is live and `ctx.queue_families` and `format_list_info` outlive `create_info`.
    unsafe { ctx.device.create_image(&create_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateImage, err))
}

impl ImageTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            images: HashMap::new(),
            next_id: Some(NonZeroU64::MIN),
        }
    }

    pub fn create(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        desc: &ImageDesc,
    ) -> Result<ImageHandle, VulkanError> {
        let handle_nz = self
            .next_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let handle = ImageHandle::new(handle_nz);
        if self.images.contains_key(&handle) {
            return Err(VulkanError::from(GfxError::HandleSpaceExhausted));
        }

        let (vk_format, features) = resolve_image_format_and_features(ctx, desc.format)?;
        let aspect = format_aspect_mask(vk_format);
        let vk_usage = filter_image_usage(desc.usage, aspect, features);
        if vk_usage.is_empty() {
            return Err(VulkanError::from(GfxError::UnsupportedImageFormat {
                format: desc.format,
            }));
        }

        let alt_color_format = resolve_srgb_sibling_format(
            ctx,
            desc.format,
            vk_format,
            vk_usage,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::FormatFeatureFlags::COLOR_ATTACHMENT,
        );
        let mutable_view_format = alt_color_format.or_else(|| {
            resolve_srgb_sibling_format(
                ctx,
                desc.format,
                vk_format,
                vk_usage,
                vk::ImageUsageFlags::SAMPLED,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            )
        });
        let storage_32bit_mutable = resolve_storage_32bit_mutable(ctx, vk_format, vk_usage);
        let (image_type, view_type, extent, array_layers) = map_image_geometry(desc);
        let spec = ImageSpec {
            image_type,
            view_type,
            format: vk_format,
            alt_color_format,
            mutable_view_format,
            storage_32bit_mutable,
            aspect,
            sampling_swizzle: format_sampling_swizzle(desc.format, vk_format),
            extent,
            mip_levels: desc.mip_levels.get(),
            array_layers,
            samples: map_sample_count(desc.sample_count.get())?,
            usage: vk_usage,
        };
        let image = create_raw_image(ctx, &spec)?;

        let allocation = match allocator.allocate_for_image(ctx, image) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: `image` was just created and allocation failed before binding.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(err);
            }
        };

        // SAFETY: `image` and `allocation.memory` belong to `ctx.device` and `allocation.offset` satisfies alignment.
        if let Err(err) = unsafe {
            ctx.device
                .bind_image_memory(image, allocation.memory, allocation.offset)
        } {
            rollback_image_alloc(ctx.device, allocator, image, allocation)?;
            return Err(VulkanError::driver(GfxOperation::BindImageMemory, err));
        }

        let views = match create_image_views(ctx.device, image, &spec) {
            Ok(views) => views,
            Err(err) => {
                rollback_image_alloc(ctx.device, allocator, image, allocation)?;
                return Err(err);
            }
        };

        self.next_id = handle_nz.checked_add(1);
        let record = ImageRecord {
            image,
            view: views.view,
            sampled_view: views.sampled_view,
            attachment_view: views.attachment_view,
            alt_color_view: views.alt_color_view,
            allocation,
            pixel_format: desc.format,
            vk_format: spec.format,
            mutable_view_format: spec.mutable_view_format,
            storage_32bit_mutable: spec.storage_32bit_mutable,
            view_type: spec.view_type,
            sampling_swizzle: spec.sampling_swizzle,
            usage: spec.usage,
            aspect: spec.aspect,
            extent: spec.extent,
            mip_levels: spec.mip_levels,
            array_layers: spec.array_layers,
            current_layout: vk::ImageLayout::UNDEFINED,
            last_ticket: None,
            custom_views: HashMap::new(),
        };
        self.images.extend([(handle, record)]);
        Ok(handle)
    }

    pub fn destroy(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        handle: ImageHandle,
    ) -> Result<(), VulkanError> {
        let last_ticket = self
            .images
            .get(&handle)
            .ok_or(GfxError::InvalidImageHandle { handle })?
            .last_ticket;
        let still_in_flight = match last_ticket {
            Some(ticket) => !ctx.completion.is_completed(ticket)?,
            None => false,
        };
        let mut record = self
            .images
            .remove(&handle)
            .ok_or(GfxError::InvalidImageHandle { handle })?;
        let handles = record.take_handles();
        if let (true, Some(ticket)) = (still_in_flight, record.last_ticket) {
            allocator.retire_image(handles, record.allocation, ticket);
        } else {
            destroy_image_handles(ctx.device, handles);
            let freed = allocator.free_allocation(ctx.device, record.allocation)?;
            if freed > 0 {
                allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
            }
        }
        Ok(())
    }

    pub fn get(&self, handle: ImageHandle) -> Result<&ImageRecord, VulkanError> {
        self.images
            .get(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidImageHandle { handle }))
    }

    pub fn get_mut(&mut self, handle: ImageHandle) -> Result<&mut ImageRecord, VulkanError> {
        self.images
            .get_mut(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidImageHandle { handle }))
    }

    pub fn set_last_ticket(&mut self, handle: ImageHandle, ticket: SubmissionTicket) {
        if let Some(record) = self.images.get_mut(&handle) {
            record.last_ticket = Some(ticket);
        }
    }

    pub fn destroy_all(&mut self, device: &ash::Device, allocator: &mut VulkanAllocator) {
        for (_, mut record) in self.images.drain() {
            destroy_image_handles(device, record.take_handles());
            allocator.free_allocation_on_shutdown(device, record.allocation);
        }
    }
}
