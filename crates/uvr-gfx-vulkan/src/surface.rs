// SPDX-License-Identifier: MIT

use std::num::NonZeroU32;
use std::sync::Arc;

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use uvr_gfx_core::{
    ColorSpacePreference, GfxError, GfxOperation, PresentModeKind, PresentPolicy, PresentTarget,
    PresentationFailureKind, SurfaceExtent, SurfaceFormatKind, SurfaceHandleOwner,
};

use crate::device::VulkanDeviceInner;
use crate::error::VulkanError;
use crate::instance::InstanceExtensionSet;

pub struct SurfaceGuard {
    loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    owner: Option<Arc<dyn SurfaceHandleOwner>>,
    active: bool,
}

impl SurfaceGuard {
    #[must_use]
    pub const fn new(
        loader: ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        owner: Option<Arc<dyn SurfaceHandleOwner>>,
    ) -> Self {
        Self {
            loader,
            surface,
            owner,
            active: true,
        }
    }

    pub fn into_owned(mut self) -> (vk::SurfaceKHR, Option<Arc<dyn SurfaceHandleOwner>>) {
        self.active = false;
        (self.surface, self.owner.take())
    }
}

impl Drop for SurfaceGuard {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: `self.surface` was created from `self.loader`'s instance, no swapchain
            // owns it while `self.active` is true, and `self.owner` drops after `Drop::drop`.
            unsafe {
                self.loader.destroy_surface(self.surface, None);
            }
        }
    }
}

#[must_use]
pub fn compute_swapchain_image_count(
    min_image_count: u32,
    max_image_count: u32,
    held_images: NonZeroU32,
) -> u32 {
    let desired = min_image_count
        .saturating_add(held_images.get())
        .saturating_sub(1);
    let clamped = if max_image_count != 0 {
        desired.min(max_image_count)
    } else {
        desired
    };
    clamped.max(min_image_count)
}

pub fn resolve_surface_extent(
    caps: &vk::SurfaceCapabilitiesKHR,
    requested: SurfaceExtent,
) -> Result<SurfaceExtent, GfxError> {
    if caps.current_extent.width == u32::MAX && caps.current_extent.height == u32::MAX {
        if caps.min_image_extent.width > caps.max_image_extent.width
            || caps.min_image_extent.height > caps.max_image_extent.height
        {
            return Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            });
        }
        let width = requested
            .width
            .get()
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width);
        let height = requested
            .height
            .get()
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height);
        SurfaceExtent::new(width, height)
    } else {
        SurfaceExtent::new(caps.current_extent.width, caps.current_extent.height)
    }
}

pub fn select_present_mode(
    available: &[vk::PresentModeKHR],
    policy: PresentPolicy,
) -> Result<vk::PresentModeKHR, GfxError> {
    let preferred = match policy {
        PresentPolicy::Fifo => vk::PresentModeKHR::FIFO,
        PresentPolicy::MailboxPreferFifo => vk::PresentModeKHR::MAILBOX,
        PresentPolicy::ImmediatePreferFifo => vk::PresentModeKHR::IMMEDIATE,
    };

    if available.contains(&preferred) {
        return Ok(preferred);
    }
    if available.contains(&vk::PresentModeKHR::FIFO) {
        return Ok(vk::PresentModeKHR::FIFO);
    }
    Err(GfxError::PresentationUnavailable {
        reason: PresentationFailureKind::SurfaceUnsupported,
    })
}

pub fn select_surface_format(
    available: &[vk::SurfaceFormatKHR],
    preference: ColorSpacePreference,
) -> Result<vk::SurfaceFormatKHR, GfxError> {
    let preferred_formats = match preference {
        ColorSpacePreference::SrgbNonLinear => {
            [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
        }
        ColorSpacePreference::UnormOnSrgbSurface => {
            [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
        }
    };

    for format in preferred_formats {
        if let Some(found) = available
            .iter()
            .find(|sf| sf.format == format && sf.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return Ok(*found);
        }
    }

    Err(GfxError::PresentationUnavailable {
        reason: PresentationFailureKind::NoCompatibleFormat,
    })
}

#[must_use]
pub fn map_surface_format(format: vk::Format) -> SurfaceFormatKind {
    match format {
        vk::Format::B8G8R8A8_SRGB => SurfaceFormatKind::B8G8R8A8Srgb,
        vk::Format::B8G8R8A8_UNORM => SurfaceFormatKind::B8G8R8A8Unorm,
        vk::Format::R8G8B8A8_SRGB => SurfaceFormatKind::R8G8B8A8Srgb,
        vk::Format::R8G8B8A8_UNORM => SurfaceFormatKind::R8G8B8A8Unorm,
        other => SurfaceFormatKind::Other(other.as_raw()),
    }
}

#[must_use]
pub fn map_present_mode(mode: vk::PresentModeKHR) -> PresentModeKind {
    match mode {
        vk::PresentModeKHR::FIFO => PresentModeKind::Fifo,
        vk::PresentModeKHR::MAILBOX => PresentModeKind::Mailbox,
        vk::PresentModeKHR::IMMEDIATE => PresentModeKind::Immediate,
        vk::PresentModeKHR::FIFO_RELAXED => PresentModeKind::FifoRelaxed,
        other => PresentModeKind::Other(other.as_raw()),
    }
}

pub fn select_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> Result<vk::CompositeAlphaFlagsKHR, GfxError> {
    let candidates = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ];
    for candidate in candidates {
        if supported.contains(candidate) {
            return Ok(candidate);
        }
    }
    Err(GfxError::PresentationUnavailable {
        reason: PresentationFailureKind::UnsupportedCompositeAlpha,
    })
}

pub fn create_surface(
    device: &VulkanDeviceInner,
    target: &PresentTarget,
) -> Result<(vk::SurfaceKHR, Option<Arc<dyn SurfaceHandleOwner>>), VulkanError> {
    let inst = device.instance();
    let exts = inst.extensions();

    match target {
        PresentTarget::Headless => {
            if !exts.contains(InstanceExtensionSet::HEADLESS_SURFACE) {
                return Err(VulkanError::from(GfxError::PresentationUnavailable {
                    reason: PresentationFailureKind::SurfaceUnsupported,
                }));
            }
            let loader = ash::ext::headless_surface::Instance::new(inst.entry(), inst.raw());
            let info = vk::HeadlessSurfaceCreateInfoEXT::default();
            // SAFETY: `VK_EXT_headless_surface` is enabled on `inst`, and `info` has no
            // external pointers.
            let surface = unsafe { loader.create_headless_surface(&info, None) }
                .map_err(|err| VulkanError::driver(GfxOperation::CreateSurface, err))?;
            Ok((surface, None))
        }
        PresentTarget::Window(owner) => {
            let display = owner.display_handle()?;
            let window = owner.window_handle()?;
            match (display.as_raw(), window.as_raw()) {
                (RawDisplayHandle::Wayland(wl_display), RawWindowHandle::Wayland(wl_window)) => {
                    if !exts.contains(InstanceExtensionSet::WAYLAND_SURFACE) {
                        return Err(VulkanError::from(GfxError::PresentationUnavailable {
                            reason: PresentationFailureKind::SurfaceUnsupported,
                        }));
                    }
                    let loader = ash::khr::wayland_surface::Instance::new(inst.entry(), inst.raw());
                    let info = vk::WaylandSurfaceCreateInfoKHR::default()
                        .display(wl_display.display.as_ptr())
                        .surface(wl_window.surface.as_ptr());
                    // SAFETY: `VK_KHR_wayland_surface` is enabled on `inst`, `display` and
                    // `window` borrow live pointers from `owner`, and the cloned `Arc` is
                    // retained until after `destroy_surface`.
                    let surface = unsafe { loader.create_wayland_surface(&info, None) }
                        .map_err(|err| VulkanError::driver(GfxOperation::CreateSurface, err))?;
                    Ok((surface, Some(Arc::clone(owner))))
                }
                _ => Err(VulkanError::from(GfxError::PresentationUnavailable {
                    reason: PresentationFailureKind::UnsupportedWindowHandle,
                })),
            }
        }
    }
}

pub fn query_surface_capabilities(
    device: &VulkanDeviceInner,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    present_mode: vk::PresentModeKHR,
) -> Result<vk::SurfaceCapabilitiesKHR, VulkanError> {
    let inst = device.instance();
    let exts = inst.extensions();
    let pdevice = device.physical_device();

    if exts.contains(InstanceExtensionSet::GET_SURFACE_CAPABILITIES2)
        && exts.contains(InstanceExtensionSet::SURFACE_MAINTENANCE1)
    {
        let caps2_loader =
            ash::khr::get_surface_capabilities2::Instance::new(inst.entry(), inst.raw());
        let mut mode_ext = vk::SurfacePresentModeEXT::default().present_mode(present_mode);
        let surface_info = vk::PhysicalDeviceSurfaceInfo2KHR::default()
            .surface(surface)
            .push_next(&mut mode_ext);
        let mut caps2 = vk::SurfaceCapabilities2KHR::default();
        // SAFETY: `VK_KHR_get_surface_capabilities2` and `VK_EXT_surface_maintenance1` are
        // enabled on `inst`, `mode_ext` outlives `surface_info`, and `surface` belongs to `inst`.
        unsafe {
            caps2_loader.get_physical_device_surface_capabilities2(
                pdevice,
                &surface_info,
                &mut caps2,
            )
        }
        .map_err(|err| VulkanError::driver(GfxOperation::QuerySurface, err))?;
        Ok(caps2.surface_capabilities)
    } else {
        // SAFETY: `pdevice` and `surface` belong to `inst`.
        unsafe { surface_loader.get_physical_device_surface_capabilities(pdevice, surface) }
            .map_err(|err| VulkanError::driver(GfxOperation::QuerySurface, err))
    }
}
