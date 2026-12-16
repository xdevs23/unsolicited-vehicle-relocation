// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char};

use ash::vk;
use bitflags::bitflags;
use uvr_gfx_core::{ApiVersion, GfxError, GfxOperation, ProbeFailureKind};

use crate::error::VulkanError;
use crate::mapping::{VK_API_1_2, VK_API_1_3, collect_extension_names, map_api_version};

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct InstanceExtensionSet: u8 {
        const SURFACE = 1 << 0;
        const WAYLAND_SURFACE = 1 << 1;
        const HEADLESS_SURFACE = 1 << 2;
        const GET_SURFACE_CAPABILITIES2 = 1 << 3;
        const SURFACE_MAINTENANCE1 = 1 << 4;
    }
}

pub struct VulkanInstance {
    instance: ash::Instance,
    entry: ash::Entry,
    api_version: ApiVersion,
    extensions: InstanceExtensionSet,
}

impl VulkanInstance {
    #[must_use]
    pub fn is_loader_available() -> bool {
        // SAFETY: `ash::Entry::load` dynamically opens the system Vulkan loader library
        // (`libvulkan.so.1`) without safe alternative in `ash`; loading and immediately
        // dropping the handle has no external preconditions.
        unsafe { ash::Entry::load() }.is_ok()
    }

    pub fn new(enable_presentation: bool) -> Result<Self, VulkanError> {
        // SAFETY: `ash::Entry::load` dynamically loads the platform Vulkan loader library;
        // `ash` provides no safe loader entry point, and the returned `Entry` is kept alive
        // inside `VulkanInstance` for the entire lifetime of `ash::Instance`.
        let entry = unsafe { ash::Entry::load()? };

        // SAFETY: `entry` was just loaded cleanly and `try_enumerate_instance_version` takes
        // no external pointers or handles.
        let loader_raw = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateInstance, err))?
            .unwrap_or(vk::API_VERSION_1_0);
        let loader_version = map_api_version(loader_raw);

        if loader_version < VK_API_1_2 {
            return Err(VulkanError::from(GfxError::CapabilityProbeFailed {
                detail: ProbeFailureKind::LoaderVersionUnsupported,
            }));
        }

        let api_version = loader_version.min(VK_API_1_3);
        let requested_raw =
            vk::make_api_version(0, api_version.major, api_version.minor, api_version.patch);

        // SAFETY: `entry` is a valid loaded Vulkan entry point; passing `None` enumerates
        // global instance extensions into an owned `Vec`.
        let available_props = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateInstance, err))?;

        let available = collect_extension_names(&available_props)?;
        let (enabled_names, extensions) =
            select_instance_extensions(&available, enable_presentation);
        let enabled_ptrs: Vec<*const c_char> =
            enabled_names.iter().map(|name| name.as_ptr()).collect();

        let app_name = c"uvr";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .engine_name(app_name)
            .api_version(requested_raw);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&enabled_ptrs);

        // SAFETY: `app_info` and `enabled_ptrs` remain valid for the duration of
        // `create_instance`, every extension name was verified against the loader's
        // enumerated extension list, and the resulting `Instance` is destroyed in `Drop`
        // before `entry` drops.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateInstance, err))?;

        Ok(Self {
            instance,
            entry,
            api_version,
            extensions,
        })
    }

    #[must_use]
    pub fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    #[must_use]
    pub fn raw(&self) -> &ash::Instance {
        &self.instance
    }

    #[must_use]
    pub const fn api_version(&self) -> ApiVersion {
        self.api_version
    }

    #[must_use]
    pub const fn extensions(&self) -> InstanceExtensionSet {
        self.extensions
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        // SAFETY: `self.instance` was created by `self.entry`, all child devices and surfaces
        // hold `Arc<VulkanInstance>` so none remain alive when `VulkanInstance::drop` runs,
        // and `self.entry` is still alive during this call.
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

fn select_instance_extensions(
    available: &BTreeSet<CString>,
    enable_presentation: bool,
) -> (Vec<&'static CStr>, InstanceExtensionSet) {
    let mut enabled = Vec::new();
    let mut flags = InstanceExtensionSet::empty();

    if !enable_presentation || !available.contains(ash::khr::surface::NAME) {
        return (enabled, flags);
    }

    enabled.push(ash::khr::surface::NAME);
    flags.insert(InstanceExtensionSet::SURFACE);

    if available.contains(ash::khr::wayland_surface::NAME) {
        enabled.push(ash::khr::wayland_surface::NAME);
        flags.insert(InstanceExtensionSet::WAYLAND_SURFACE);
    }
    if available.contains(ash::ext::headless_surface::NAME) {
        enabled.push(ash::ext::headless_surface::NAME);
        flags.insert(InstanceExtensionSet::HEADLESS_SURFACE);
    }
    if available.contains(ash::khr::get_surface_capabilities2::NAME) {
        enabled.push(ash::khr::get_surface_capabilities2::NAME);
        flags.insert(InstanceExtensionSet::GET_SURFACE_CAPABILITIES2);

        if available.contains(ash::ext::surface_maintenance1::NAME) {
            enabled.push(ash::ext::surface_maintenance1::NAME);
            flags.insert(InstanceExtensionSet::SURFACE_MAINTENANCE1);
        }
    }

    (enabled, flags)
}
