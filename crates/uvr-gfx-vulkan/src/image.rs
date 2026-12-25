// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingKind, GfxError, ImageComponentType, ImageDesc, ImageHandle,
    ImageSubresourceRange, ImageViewKind, ImageViewSpec, PixelFormat, PressureCause,
    SubmissionTicket,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::compare_mirror_stage::CompareMirrorState;
use crate::error::VulkanError;
use crate::image_create::{
    BoundImageCommit, allocate_image_backing, bind_image_and_create_views,
    commit_or_rollback_bound_image, create_raw_image_and_query,
};
use crate::image_diagnostics::ImageDiagnostics;
use crate::image_export::ImageExportEndpoint;
use crate::image_format::{
    MutableViewPolicy, build_image_spec, cached_optimal_features, query_optimal_features,
};
use crate::image_views::{
    CreatedImageViews, ImageHandles, ImageSpec, destroy_image_handles, select_color_attachment_view,
};
use crate::image_views_custom::{
    CustomViewSource, ImageViewPlan, ResolvedImageViewKey, get_or_create_custom_view,
    plan_custom_attachment_view, plan_custom_sampled_view, plan_custom_storage_view,
};
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_state::image_heap_target_layout;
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
    pub mutable_view_policy: MutableViewPolicy,
    pub image_type: vk::ImageType,
    pub view_type: vk::ImageViewType,
    pub create_flags: vk::ImageCreateFlags,
    pub samples: vk::SampleCountFlags,
    pub sampling_swizzle: Option<vk::ComponentMapping>,
    pub usage: vk::ImageUsageFlags,
    pub aspect: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub current_layout: vk::ImageLayout,
    pub resource_heap_sampled_refs: u32,
    pub resource_heap_storage_refs: u32,
    pub tickets: QueueTicketSet,
    pub(crate) content_version: u64,
    pub(crate) compare_mirror: Option<CompareMirrorState>,
    custom_views: HashMap<ResolvedImageViewKey, vk::ImageView>,
}

impl ImageRecord {
    #[must_use]
    pub(crate) fn compare_mirror_handle(&self) -> Option<ImageHandle> {
        self.compare_mirror.as_ref().map(|state| state.mirror)
    }
    #[must_use]
    pub const fn heap_target_layout(&self) -> vk::ImageLayout {
        image_heap_target_layout(self.usage, self.aspect)
    }

    #[must_use]
    pub const fn is_in_resource_heap(&self) -> bool {
        self.resource_heap_sampled_refs > 0 || self.resource_heap_storage_refs > 0
    }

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
            image_type: self.image_type,
            view_type: self.view_type,
            create_flags: self.create_flags,
            samples: self.samples,
            pixel_format: self.pixel_format,
            vk_format: self.vk_format,
            alt_color_format: self.alt_color_view.map(|(fmt, _)| fmt),
            mutable_view_policy: self.mutable_view_policy,
            aspect: self.aspect,
            sampling_swizzle: self.sampling_swizzle,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            usage: self.usage,
        }
    }

    pub(crate) fn plan_sampled_view(
        &self,
        handle: ImageHandle,
        view_spec: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) -> Result<ImageViewPlan, GfxError> {
        let src = self.custom_view_source(handle);
        plan_custom_sampled_view(&src, view_spec, expected_component, expected_view_kind)
    }

    pub(crate) fn plan_storage_view(
        &self,
        handle: ImageHandle,
        view_spec: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) -> Result<ImageViewPlan, GfxError> {
        let src = self.custom_view_source(handle);
        plan_custom_storage_view(&src, view_spec, expected_component, expected_view_kind)
    }

    pub(crate) fn export_endpoint(&self, handle: ImageHandle) -> ImageExportEndpoint {
        ImageExportEndpoint {
            handle,
            image_type: self.image_type,
            samples: self.samples,
            vk_format: self.vk_format,
            mutable_view_policy: self.mutable_view_policy,
            usage: self.usage,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
        }
    }

    pub(crate) fn get_or_create_resolved_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        key: ResolvedImageViewKey,
    ) -> Result<vk::ImageView, VulkanError> {
        let src = self.custom_view_source(handle);
        get_or_create_custom_view(device, &mut self.custom_views, self.view, &src, Some(key))
    }

    #[must_use]
    pub fn supports_descriptor_view(
        &self,
        handle: ImageHandle,
        kind: DescriptorBindingKind,
        view_spec: Option<ImageViewSpec>,
        expected_view_kind: Option<ImageViewKind>,
        expected_component: Option<ImageComponentType>,
    ) -> bool {
        let src = self.custom_view_source(handle);
        let plan = match kind {
            DescriptorBindingKind::SampledTexture => {
                plan_custom_sampled_view(&src, view_spec, expected_component, expected_view_kind)
            }
            DescriptorBindingKind::StorageTexture => {
                plan_custom_storage_view(&src, view_spec, expected_component, expected_view_kind)
            }
            DescriptorBindingKind::UniformBuffer
            | DescriptorBindingKind::StorageBuffer
            | DescriptorBindingKind::Sampler => return false,
        };
        matches!(plan, Ok(ImageViewPlan::Default | ImageViewPlan::Custom(_)))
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
        let (key, uses_alt, layers) =
            plan_custom_attachment_view(&src, requested_format, true, subresource)?;
        let default = if uses_alt {
            self.alt_color_view
                .map_or_else(|| self.attachment_view(), |(_, v)| v)
        } else {
            self.attachment_view()
        };
        let view = get_or_create_custom_view(device, &mut self.custom_views, default, &src, key)?;
        Ok((view, uses_alt, layers))
    }

    pub fn get_or_create_depth_attachment_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        requested_format: PixelFormat,
        subresource: ImageSubresourceRange,
    ) -> Result<(vk::ImageView, u32), VulkanError> {
        let src = self.custom_view_source(handle);
        let (key, _, layers) =
            plan_custom_attachment_view(&src, requested_format, false, subresource)?;
        let default = self.attachment_view();
        let view = get_or_create_custom_view(device, &mut self.custom_views, default, &src, key)?;
        Ok((view, layers))
    }

    pub fn get_or_create_sampled_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        spec: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) -> Result<Option<vk::ImageView>, VulkanError> {
        let default = self.sampling_view();
        let src = self.custom_view_source(handle);
        match plan_custom_sampled_view(&src, spec, expected_component, expected_view_kind)? {
            ImageViewPlan::Default => Ok(Some(default)),
            ImageViewPlan::Custom(key) => {
                get_or_create_custom_view(device, &mut self.custom_views, default, &src, Some(key))
                    .map(Some)
            }
            ImageViewPlan::Incompatible(_) => Ok(None),
        }
    }

    pub(crate) fn get_or_create_storage_view(
        &mut self,
        device: &ash::Device,
        handle: ImageHandle,
        spec: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) -> Result<Option<(vk::ImageView, vk::Format)>, VulkanError> {
        let (default, default_format) = (self.view, self.vk_format);
        let src = self.custom_view_source(handle);
        match plan_custom_storage_view(&src, spec, expected_component, expected_view_kind)? {
            ImageViewPlan::Default => Ok(Some((default, default_format))),
            ImageViewPlan::Custom(key) => {
                get_or_create_custom_view(device, &mut self.custom_views, default, &src, Some(key))
                    .map(|view| Some((view, key.format)))
            }
            ImageViewPlan::Incompatible(_) => Ok(None),
        }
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

pub struct ImageTable {
    images: HashMap<ImageHandle, ImageRecord>,
    format_features: HashMap<vk::Format, vk::FormatFeatureFlags>,
    mirrored_sources: HashSet<ImageHandle>,
    next_id: Option<NonZeroU64>,
    pub(crate) diagnostics: ImageDiagnostics,
}

impl ImageTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            images: HashMap::new(),
            format_features: HashMap::new(),
            mirrored_sources: HashSet::new(),
            next_id: Some(NonZeroU64::MIN),
            diagnostics: ImageDiagnostics::default(),
        }
    }

    pub(crate) fn mirrored_sources(&self) -> impl Iterator<Item = &ImageHandle> {
        self.mirrored_sources.iter()
    }

    pub(crate) fn set_compare_mirror(
        &mut self,
        source: ImageHandle,
        mirror: ImageHandle,
    ) -> Result<(), VulkanError> {
        self.get_mut(source)?.compare_mirror = Some(CompareMirrorState::new(mirror));
        self.mirrored_sources.extend([source]);
        Ok(())
    }

    pub(crate) fn optimal_features(
        &mut self,
        ctx: &AllocatorContext<'_>,
        format: vk::Format,
    ) -> vk::FormatFeatureFlags {
        cached_optimal_features(&mut self.format_features, format, |fmt| {
            query_optimal_features(ctx, fmt)
        })
    }

    pub(crate) fn prepare_spec(
        &mut self,
        ctx: &AllocatorContext<'_>,
        desc: &ImageDesc,
    ) -> Result<ImageSpec, VulkanError> {
        build_image_spec(ctx, &mut self.format_features, desc)
    }

    pub(crate) fn reserve_handle(&self) -> Result<NonZeroU64, VulkanError> {
        let handle_nz = self
            .next_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        if self.images.contains_key(&ImageHandle::new(handle_nz)) {
            return Err(VulkanError::from(GfxError::HandleSpaceExhausted));
        }
        Ok(handle_nz)
    }

    pub(crate) fn insert_created(
        &mut self,
        handle_nz: NonZeroU64,
        desc: &ImageDesc,
        spec: ImageSpec,
        image: vk::Image,
        allocation: MemoryAllocation,
        views: CreatedImageViews,
    ) -> ImageHandle {
        let handle = ImageHandle::new(handle_nz);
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
            mutable_view_policy: spec.mutable_view_policy,
            image_type: spec.image_type,
            view_type: spec.view_type,
            create_flags: spec.create_flags,
            samples: spec.samples,
            sampling_swizzle: spec.sampling_swizzle,
            usage: spec.usage,
            aspect: spec.aspect,
            extent: spec.extent,
            mip_levels: spec.mip_levels,
            array_layers: spec.array_layers,
            current_layout: vk::ImageLayout::UNDEFINED,
            resource_heap_sampled_refs: 0,
            resource_heap_storage_refs: 0,
            tickets: QueueTicketSet::default(),
            content_version: 1,
            compare_mirror: None,
            custom_views: HashMap::new(),
        };
        self.images.extend([(handle, record)]);
        handle
    }

    pub(crate) fn ensure_handle_available(&self) -> Result<(), VulkanError> {
        self.reserve_handle().map(|_| ())
    }

    pub fn create(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        desc: &ImageDesc,
    ) -> Result<ImageHandle, VulkanError> {
        self.ensure_handle_available()?;
        let spec = self.prepare_spec(ctx, desc)?;
        let raw = create_raw_image_and_query(ctx.device, ctx.queue_families, &spec)?;
        let allocation = allocate_image_backing(ctx, allocator, &raw)?;
        let views_res = bind_image_and_create_views(ctx.device, raw.image, &allocation, &spec);
        commit_or_rollback_bound_image(
            self,
            ctx.device,
            allocator,
            BoundImageCommit {
                desc,
                spec,
                image: raw.image,
                allocation,
            },
            views_res,
        )
    }

    pub fn destroy(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        handle: ImageHandle,
    ) -> Result<(), VulkanError> {
        let tickets = self
            .images
            .get(&handle)
            .ok_or(GfxError::InvalidImageHandle { handle })?
            .tickets;
        let retire_after = tickets.pending_tickets(ctx.completion)?;
        let mut record = self
            .images
            .remove(&handle)
            .ok_or(GfxError::InvalidImageHandle { handle })?;
        let handles = record.take_handles();
        if retire_after.is_empty() {
            destroy_image_handles(ctx.device, handles);
            let freed = allocator.free_allocation(ctx.device, record.allocation)?;
            if freed > 0 {
                allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
            }
        } else {
            allocator.retire_image(handles, record.allocation, retire_after);
        }
        self.mirrored_sources.retain(|&h| h != handle);
        match record.compare_mirror {
            Some(state) => self.destroy(ctx, allocator, state.mirror),
            None => Ok(()),
        }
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

    pub fn record_ticket(&mut self, handle: ImageHandle, ticket: SubmissionTicket) {
        if let Some(record) = self.images.get_mut(&handle) {
            record.tickets.record(ticket);
        }
    }

    pub fn record_tickets(&mut self, handle: ImageHandle, tickets: QueueTicketSet) {
        if let Some(record) = self.images.get_mut(&handle) {
            record.tickets.merge(tickets);
        }
    }

    pub fn destroy_all(&mut self, device: &ash::Device, allocator: &mut VulkanAllocator) {
        self.mirrored_sources.clear();
        for (_, mut record) in self.images.drain() {
            destroy_image_handles(device, record.take_handles());
            allocator.free_allocation_on_shutdown(device, record.allocation);
        }
    }
}
