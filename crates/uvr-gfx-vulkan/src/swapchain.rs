// SPDX-License-Identifier: MIT

use std::num::NonZeroU32;
use std::sync::Arc;

use ash::vk;
use uvr_gfx_core::{
    ColorSpacePreference, GfxError, GfxOperation, ImageHandle, PresentPolicy,
    PresentationFailureKind, ProbeFailureKind, SubmissionTicket, SurfaceExtent, SurfaceHandleOwner,
    Swapchain, SwapchainConfig, SwapchainInfo,
};

use crate::device::VulkanDeviceInner;
use crate::error::VulkanError;
use crate::mapping::DeviceExtensionSet;
use crate::surface::{
    SurfaceGuard, compute_swapchain_image_count, create_surface, map_present_mode,
    map_surface_format, query_surface_capabilities, resolve_surface_extent, select_composite_alpha,
    select_present_mode, select_surface_format,
};
use crate::swapchain_clear::present_swapchain_clear;
use crate::swapchain_present::present_swapchain_image;
use crate::swapchain_resources::PresentResources;

pub struct VulkanSwapchain {
    pub(crate) swapchain: Option<vk::SwapchainKHR>,
    pub(crate) images: Vec<vk::Image>,
    surface: vk::SurfaceKHR,
    pub(crate) swapchain_loader: ash::khr::swapchain::Device,
    surface_loader: ash::khr::surface::Instance,
    pub(crate) surface_owner: Option<Arc<dyn SurfaceHandleOwner>>,
    pub(crate) device: Arc<VulkanDeviceInner>,
    pub(crate) present: PresentResources,
    policy: PresentPolicy,
    color_space: ColorSpacePreference,
    held_images: NonZeroU32,
    pub(crate) info: SwapchainInfo,
}

impl VulkanSwapchain {
    pub fn new(
        device: Arc<VulkanDeviceInner>,
        config: &SwapchainConfig,
    ) -> Result<Self, VulkanError> {
        if !device
            .enabled_extensions()
            .contains(DeviceExtensionSet::SWAPCHAIN)
        {
            return Err(VulkanError::from(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::SurfaceUnsupported,
            }));
        }

        let inst = device.instance();
        let surface_loader = ash::khr::surface::Instance::new(inst.entry(), inst.raw());
        let (raw_surface, surface_owner) = create_surface(&device, &config.target)?;
        let surface_guard = SurfaceGuard::new(surface_loader.clone(), raw_surface, surface_owner);

        let pdevice = device.physical_device();
        let graphics_family = device.queue_selection().graphics;
        // SAFETY: `pdevice` and `raw_surface` belong to `inst`, and `graphics_family` is a
        // valid queue family index for `pdevice`.
        let supported = unsafe {
            surface_loader.get_physical_device_surface_support(
                pdevice,
                graphics_family,
                raw_surface,
            )
        }
        .map_err(|err| VulkanError::driver(GfxOperation::QuerySurface, err))?;

        if !supported {
            return Err(VulkanError::from(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::NoPresentCapableQueue,
            }));
        }

        let swapchain_loader = ash::khr::swapchain::Device::new(inst.raw(), device.raw());
        let params = SwapchainBuildParams {
            surface: raw_surface,
            requested_extent: config.extent,
            policy: config.policy,
            color_space: config.color_space,
            held_images: config.held_images,
            old_swapchain: vk::SwapchainKHR::null(),
            operation: GfxOperation::CreateSwapchain,
        };
        let (swapchain, images, info) =
            build_swapchain(&device, &surface_loader, &swapchain_loader, &params)?;
        let present = match PresentResources::new(device.raw(), graphics_family, images.len()) {
            Ok(present) => present,
            Err(err) => {
                // SAFETY: `swapchain` was just created and present resource initialization failed.
                unsafe {
                    swapchain_loader.destroy_swapchain(swapchain, None);
                }
                return Err(err);
            }
        };

        let (surface, surface_owner) = surface_guard.into_owned();

        Ok(Self {
            swapchain: Some(swapchain),
            images,
            surface,
            swapchain_loader,
            surface_loader,
            surface_owner,
            device,
            present,
            policy: config.policy,
            color_space: config.color_space,
            held_images: config.held_images,
            info,
        })
    }
}

struct SwapchainBuildParams {
    surface: vk::SurfaceKHR,
    requested_extent: SurfaceExtent,
    policy: PresentPolicy,
    color_space: ColorSpacePreference,
    held_images: NonZeroU32,
    old_swapchain: vk::SwapchainKHR,
    operation: GfxOperation,
}

fn build_swapchain(
    device: &VulkanDeviceInner,
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    params: &SwapchainBuildParams,
) -> Result<(vk::SwapchainKHR, Vec<vk::Image>, SwapchainInfo), VulkanError> {
    let pdevice = device.physical_device();

    // SAFETY: `pdevice` and `params.surface` belong to the live instance owned by `device`.
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(pdevice, params.surface) }
            .map_err(|err| VulkanError::driver(GfxOperation::QuerySurface, err))?;
    let chosen_format = select_surface_format(&formats, params.color_space)?;

    // SAFETY: `pdevice` and `params.surface` belong to the live instance owned by `device`.
    let modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(pdevice, params.surface)
    }
    .map_err(|err| VulkanError::driver(GfxOperation::QuerySurface, err))?;
    let chosen_mode = select_present_mode(&modes, params.policy)?;

    let caps = query_surface_capabilities(device, surface_loader, params.surface, chosen_mode)?;
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    {
        return Err(VulkanError::from(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedImageUsage,
        }));
    }

    let extent = resolve_surface_extent(&caps, params.requested_extent)?;
    let image_count = compute_swapchain_image_count(
        caps.min_image_count,
        caps.max_image_count,
        params.held_images,
    );

    let pre_transform = if caps
        .supported_transforms
        .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
    {
        vk::SurfaceTransformFlagsKHR::IDENTITY
    } else {
        caps.current_transform
    };
    let composite_alpha = select_composite_alpha(caps.supported_composite_alpha)?;

    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }

    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(params.surface)
        .min_image_count(image_count)
        .image_format(chosen_format.format)
        .image_color_space(chosen_format.color_space)
        .image_extent(vk::Extent2D {
            width: extent.width.get(),
            height: extent.height.get(),
        })
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(pre_transform)
        .composite_alpha(composite_alpha)
        .present_mode(chosen_mode)
        .clipped(true)
        .old_swapchain(params.old_swapchain);

    // SAFETY: `params.surface` and `params.old_swapchain` (if non-null) belong to `device`,
    // and all swapchain parameters were validated against live surface capabilities.
    let swapchain = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
        .map_err(|err| VulkanError::driver(params.operation, err))?;

    // SAFETY: `swapchain` was just created by `swapchain_loader`.
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }.map_err(|err| {
        // SAFETY: `swapchain` was just created and failed image query; destroy it before returning.
        unsafe {
            swapchain_loader.destroy_swapchain(swapchain, None);
        }
        VulkanError::driver(params.operation, err)
    })?;
    let actual_image_count = u32::try_from(images.len()).map_err(|_| {
        // SAFETY: `swapchain` was just created and its image count overflows `u32`; destroy it.
        unsafe {
            swapchain_loader.destroy_swapchain(swapchain, None);
        }
        VulkanError::from(GfxError::CapabilityProbeFailed {
            detail: ProbeFailureKind::DriverQueryFailed,
        })
    })?;

    Ok((
        swapchain,
        images,
        SwapchainInfo {
            extent,
            image_count: actual_image_count,
            format: map_surface_format(chosen_format.format),
            present_mode: map_present_mode(chosen_mode),
        },
    ))
}

impl Swapchain for VulkanSwapchain {
    fn info(&self) -> SwapchainInfo {
        self.info
    }

    fn recreate(&mut self, extent: SurfaceExtent) -> Result<SwapchainInfo, GfxError> {
        self.device.wait_idle()?;

        let old = self.swapchain.take();
        self.images.clear();
        let params = SwapchainBuildParams {
            surface: self.surface,
            requested_extent: extent,
            policy: self.policy,
            color_space: self.color_space,
            held_images: self.held_images,
            old_swapchain: old.unwrap_or_else(vk::SwapchainKHR::null),
            operation: GfxOperation::RecreateSwapchain,
        };
        let build_result = build_swapchain(
            &self.device,
            &self.surface_loader,
            &self.swapchain_loader,
            &params,
        );

        if let Some(old_handle) = old {
            // SAFETY: `old_handle` was taken from `self.swapchain`, `wait_idle` completed
            // before recreation, and Vulkan requires destroying a retired swapchain handle
            // regardless of whether recreation succeeded or failed.
            unsafe {
                self.swapchain_loader.destroy_swapchain(old_handle, None);
            }
        }

        let (new_swapchain, new_images, new_info) = build_result?;
        if let Err(err) = self
            .present
            .recreate_semaphores(self.device.raw(), new_images.len())
        {
            // SAFETY: `new_swapchain` was just created and semaphore recreation failed.
            unsafe {
                self.swapchain_loader.destroy_swapchain(new_swapchain, None);
            }
            self.present.needs_recreate = true;
            return Err(GfxError::from(err));
        }
        self.swapchain = Some(new_swapchain);
        self.images = new_images;
        self.info = new_info;
        self.present.last_present_ticket = None;
        self.present.needs_recreate = false;

        Ok(new_info)
    }

    fn present_image(
        &mut self,
        image: ImageHandle,
        wait_tickets: &[SubmissionTicket],
    ) -> Result<(), GfxError> {
        present_swapchain_image(self, image, wait_tickets)
    }

    fn present_clear(&mut self) -> Result<(), GfxError> {
        present_swapchain_clear(self)
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        if let Err(err) = self.device.wait_idle() {
            eprintln!("uvr-gfx-vulkan: wait_idle during swapchain drop failed: {err}");
        }
        self.present.destroy(self.device.raw());
        if let Some(swapchain) = self.swapchain.take() {
            self.images.clear();
            // SAFETY: `swapchain` is owned exclusively by `self` and destroyed before
            // `self.surface`, `self.surface_owner`, and `self.device`.
            unsafe {
                self.swapchain_loader.destroy_swapchain(swapchain, None);
            }
        }
        // SAFETY: `self.surface` has no remaining swapchains, `self.surface_owner` drops
        // after `Drop::drop` returns, and `self.device` keeps `VulkanInstance` alive.
        unsafe {
            self.surface_loader.destroy_surface(self.surface, None);
        }
        drop(self.surface_owner.take());
    }
}
