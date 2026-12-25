// SPDX-License-Identifier: MIT

mod allocator;
mod buffer;
mod cache_probe;
mod command_barrier;
mod command_clear;
mod command_descriptor_bind;
mod command_descriptors;
mod command_indirect;
mod command_pool;
mod command_pool_slot;
mod command_record;
mod command_record_state;
mod command_render;
mod command_resource_heap;
mod command_slot_ring;
mod command_timestamps;
mod command_transfer;
#[forbid(unsafe_code)]
mod command_transfer_validate;
mod command_viewport;
#[forbid(unsafe_code)]
mod compare_mirror_stage;
#[forbid(unsafe_code)]
mod depth_copy_stage;
mod descriptor_arena;
mod device;
mod device_create;
mod device_memory;
mod device_ops;
mod device_ops_pipelines;
mod error;
mod ext_features;
mod feature_flags;
mod features;
mod features_core;
mod hud_bitmap;
mod hud_canvas;
mod hud_font;
mod hud_format;
mod hud_render;
#[cfg(test)]
mod hud_render_tests;
mod image;
mod image_create;
#[forbid(unsafe_code)]
mod image_diagnostics;
mod image_export;
#[forbid(unsafe_code)]
mod image_export_compare_shaders;
mod image_export_pipelines;
#[forbid(unsafe_code)]
mod image_export_shaders;
mod image_format;
#[forbid(unsafe_code)]
mod image_mutable_format;
#[forbid(unsafe_code)]
mod image_view_compat;
mod image_views;
mod image_views_custom;
mod instance;
mod mapping;
mod memory_select;
#[cfg(test)]
mod memory_select_tests;
mod pipeline_build;
mod pipeline_formats;
mod pipeline_layout;
mod pipeline_retire;
mod pipeline_state;
#[cfg(test)]
mod pipeline_state_tests;
mod pipeline_table;
mod pixel_format;
mod pressure;
mod probe;
mod probe_formats;
mod probe_queries;
#[forbid(unsafe_code)]
mod queue_tickets;
mod resource_heap_batch;
mod resource_heap_commit;
mod resource_heap_raw;
mod resource_heap_set;
mod resource_heap_slot_images;
mod resource_heap_state;
mod resource_heap_update;
mod sampler;
mod sampler_heap_set;
mod slab;
mod staging;
mod staging_alloc;
mod staging_batch;
mod staging_cursor;
mod staging_upload;
mod submission_timing;
mod surface;
mod swapchain;
mod swapchain_clear;
mod swapchain_present;
mod swapchain_resources;
mod sync;
mod sync_queue;
mod sync_tracker;
mod sync_uring;
mod sync_waiter;
mod tlsf;
#[cfg(test)]
mod viewport_tests;
mod wayland_events;
#[cfg(test)]
mod wayland_events_tests;
mod wayland_hud;
mod wayland_provider;
mod wayland_reactor;

use std::sync::Arc;

use uvr_gfx_core::{
    DeviceOpenRequest, GfxError, GpuCapabilities, GraphicsBackend, GraphicsBackendSlot,
    GraphicsDevice, HudOverlayConsumer, HudOverlayConsumerSlot, PresentSurfaceProvider,
    PresentSurfaceProviderSlot, WindowKeySinkConsumer, WindowKeySinkConsumerSlot,
};
use uvr_registry_core::LayerStore;

use crate::device::VulkanDevice;
use crate::instance::VulkanInstance;
use crate::probe::probe_and_select_device;
use crate::wayland_provider::WaylandPresentProvider;

struct VulkanBackend;

impl GraphicsBackend for VulkanBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }

    fn is_available(&self) -> bool {
        VulkanInstance::is_loader_available()
    }

    fn probe_capabilities(&self) -> Result<GpuCapabilities, GfxError> {
        let instance = VulkanInstance::new(true)?;
        let probed = probe_and_select_device(&instance, None, true)?;
        Ok(probed.capabilities)
    }

    fn open_device(
        &self,
        request: &DeviceOpenRequest,
    ) -> Result<Arc<dyn GraphicsDevice>, GfxError> {
        let instance = Arc::new(VulkanInstance::new(request.enable_presentation)?);
        let probed = probe_and_select_device(
            &instance,
            request.preferred_device_uuid,
            request.enable_presentation,
        )?;
        let device = VulkanDevice::open(instance, probed, request)?;
        Ok(Arc::new(device))
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<GraphicsBackendSlot>(Arc::new(VulkanBackend));
    let wayland_provider = Arc::new(WaylandPresentProvider::new());
    store.register::<PresentSurfaceProviderSlot>(
        Arc::clone(&wayland_provider) as Arc<dyn PresentSurfaceProvider>
    );
    store.register::<HudOverlayConsumerSlot>(
        Arc::clone(&wayland_provider) as Arc<dyn HudOverlayConsumer>
    );
    store.register::<WindowKeySinkConsumerSlot>(wayland_provider as Arc<dyn WindowKeySinkConsumer>);
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use ash::vk;
    use uvr_gfx_core::{
        ApiVersion, ColorSpacePreference, DeviceKind, GfxError, MemoryBudget, MemoryHeapInfo,
        MemoryPressure, PresentPolicy, PresentationFailureKind, ProbeFailureKind,
        QueueCapabilityFlags, QueueFamilyInfo, QueueRole, SurfaceExtent,
    };

    use crate::cache_probe::build_noop_compute_spirv;
    use crate::mapping::effective_api_version;
    use crate::pressure::derive_memory_pressure;
    use crate::probe::{select_best_device_index, select_queue_families};
    use crate::surface::{
        compute_swapchain_image_count, resolve_surface_extent, select_composite_alpha,
        select_present_mode, select_surface_format,
    };

    #[test]
    fn device_selection_ranks_deterministically_and_detects_ties_and_duplicate_uuids() {
        let uuid_a = [1u8; 16];
        let uuid_b = [2u8; 16];
        let uuid_c = [3u8; 16];

        assert_eq!(
            select_best_device_index(&[], None),
            Err(GfxError::CapabilityProbeFailed {
                detail: ProbeFailureKind::NoCompatibleDevice,
            })
        );

        let mixed = [(DeviceKind::Cpu, uuid_a), (DeviceKind::Discrete, uuid_b)];
        assert_eq!(select_best_device_index(&mixed, None), Ok(1));

        let tied = [
            (DeviceKind::Discrete, uuid_a),
            (DeviceKind::Discrete, uuid_b),
        ];
        assert_eq!(
            select_best_device_index(&tied, None),
            Err(GfxError::AmbiguousPhysicalDevice)
        );
        assert_eq!(select_best_device_index(&tied, Some(uuid_b)), Ok(1));
        assert_eq!(
            select_best_device_index(&tied, Some(uuid_c)),
            Err(GfxError::DeviceUnavailable)
        );

        let dup_uuid = [
            (DeviceKind::Discrete, uuid_a),
            (DeviceKind::Discrete, uuid_a),
        ];
        assert_eq!(
            select_best_device_index(&dup_uuid, Some(uuid_a)),
            Err(GfxError::AmbiguousPhysicalDevice)
        );
    }

    #[test]
    fn queue_selection_aliases_compute_to_graphics_and_picks_dedicated_transfer() {
        let families = [
            QueueFamilyInfo {
                family_index: 0,
                capabilities: QueueCapabilityFlags::GRAPHICS
                    | QueueCapabilityFlags::COMPUTE
                    | QueueCapabilityFlags::TRANSFER,
                queue_count: 1,
                timestamp_valid_bits: 36,
                min_image_transfer_granularity: [1, 1, 1],
            },
            QueueFamilyInfo {
                family_index: 1,
                capabilities: QueueCapabilityFlags::COMPUTE | QueueCapabilityFlags::TRANSFER,
                queue_count: 4,
                timestamp_valid_bits: 36,
                min_image_transfer_granularity: [1, 1, 1],
            },
            QueueFamilyInfo {
                family_index: 2,
                capabilities: QueueCapabilityFlags::TRANSFER,
                queue_count: 2,
                timestamp_valid_bits: 36,
                min_image_transfer_granularity: [1, 1, 1],
            },
        ];

        let Some(selection) = select_queue_families(&families) else {
            panic!("expected valid queue family selection");
        };
        assert_eq!(selection.family_for_role(QueueRole::Graphics), 0);
        assert_eq!(selection.family_for_role(QueueRole::Compute), 0);
        assert_eq!(selection.family_for_role(QueueRole::Transfer), 2);
    }

    #[test]
    fn memory_pressure_derives_from_live_budget_facts_and_reports_none_when_absent() {
        let heaps = [
            MemoryHeapInfo {
                heap_index: 0,
                size_bytes: 12_000,
                device_local: true,
            },
            MemoryHeapInfo {
                heap_index: 1,
                size_bytes: 32_000,
                device_local: false,
            },
        ];

        assert_eq!(derive_memory_pressure(&heaps, None), None);

        let nominal = [
            MemoryBudget {
                heap_index: 0,
                budget_bytes: 10_000,
                usage_bytes: 4_000,
            },
            MemoryBudget {
                heap_index: 1,
                budget_bytes: 20_000,
                usage_bytes: 5_000,
            },
        ];
        assert_eq!(
            derive_memory_pressure(&heaps, Some(&nominal)),
            Some(MemoryPressure::Nominal)
        );

        let elevated = [
            MemoryBudget {
                heap_index: 0,
                budget_bytes: 10_000,
                usage_bytes: 10_000,
            },
            MemoryBudget {
                heap_index: 1,
                budget_bytes: 20_000,
                usage_bytes: 5_000,
            },
        ];
        assert_eq!(
            derive_memory_pressure(&heaps, Some(&elevated)),
            Some(MemoryPressure::Elevated)
        );

        let critical = [
            MemoryBudget {
                heap_index: 0,
                budget_bytes: 10_000,
                usage_bytes: 10_001,
            },
            MemoryBudget {
                heap_index: 1,
                budget_bytes: 20_000,
                usage_bytes: 5_000,
            },
        ];
        assert_eq!(
            derive_memory_pressure(&heaps, Some(&critical)),
            Some(MemoryPressure::Critical)
        );
    }

    #[test]
    fn swapchain_validation_handles_bounds_modes_formats_and_composite_alpha() {
        let one = NonZeroU32::MIN;
        let Some(two) = NonZeroU32::new(2) else {
            panic!("2 is non-zero");
        };
        assert_eq!(compute_swapchain_image_count(2, 0, one), 2);
        assert_eq!(compute_swapchain_image_count(2, 0, two), 3);
        assert_eq!(compute_swapchain_image_count(2, 2, two), 2);

        let Ok(requested) = SurfaceExtent::new(1920, 1080) else {
            panic!("non-zero extent must construct");
        };
        let dynamic_caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            max_image_extent: vk::Extent2D {
                width: 1280,
                height: 720,
            },
            ..vk::SurfaceCapabilitiesKHR::default()
        };
        assert_eq!(
            resolve_surface_extent(&dynamic_caps, requested),
            SurfaceExtent::new(1280, 720)
        );

        let inverted_caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 200,
                height: 64,
            },
            max_image_extent: vk::Extent2D {
                width: 100,
                height: 720,
            },
            ..vk::SurfaceCapabilitiesKHR::default()
        };
        assert_eq!(
            resolve_surface_extent(&inverted_caps, requested),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            })
        );

        let modes = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(
            select_present_mode(&modes, PresentPolicy::MailboxPreferFifo),
            Ok(vk::PresentModeKHR::MAILBOX)
        );
        assert_eq!(
            select_present_mode(&modes, PresentPolicy::ImmediatePreferFifo),
            Ok(vk::PresentModeKHR::FIFO)
        );
        assert_eq!(
            select_present_mode(
                &[vk::PresentModeKHR::SHARED_DEMAND_REFRESH],
                PresentPolicy::Fifo
            ),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::SurfaceUnsupported,
            })
        );

        let formats = [
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_SRGB,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        assert_eq!(
            select_surface_format(&formats, ColorSpacePreference::SrgbNonLinear).map(|f| f.format),
            Ok(vk::Format::B8G8R8A8_SRGB)
        );
        assert_eq!(
            select_surface_format(&formats[..1], ColorSpacePreference::SrgbNonLinear),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::NoCompatibleFormat,
            })
        );

        assert_eq!(
            select_composite_alpha(vk::CompositeAlphaFlagsKHR::empty()),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::UnsupportedCompositeAlpha,
            })
        );
        assert_eq!(
            select_composite_alpha(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED),
            Ok(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
        );
    }

    #[test]
    fn noop_compute_spirv_has_valid_magic_and_version_1_5() {
        let Ok(words) = build_noop_compute_spirv() else {
            panic!("noop compute shader must assemble");
        };
        assert!(words.len() >= 5);
        assert_eq!(words[0], spirv::MAGIC_NUMBER);
        assert_eq!(words[1], 0x0001_0500);
    }

    #[test]
    fn effective_api_version_compares_tuples_without_variant_bits() {
        let inst_v12 = ApiVersion {
            major: 1,
            minor: 2,
            patch: 0,
        };
        let dev_v13_variant = vk::make_api_version(1, 1, 3, 280);
        assert_eq!(effective_api_version(inst_v12, dev_v13_variant), inst_v12);
    }
}
