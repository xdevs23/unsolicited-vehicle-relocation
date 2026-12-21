// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, DeviceOpenRequest, GfxError, GpuCapabilities, GpuFeatureFlags, PressureCause,
    QueueRole,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::BufferTable;
use crate::cache_probe::run_pipeline_cache_probe;
use crate::command_pool::{CommandSubmitter, CommandSubmitterConfig};
use crate::command_record::{BufferDescriptorLimits, NullDescriptorSupport};
use crate::device_create::create_logical_device;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::instance::VulkanInstance;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask};
use crate::pipeline_table::PipelineTable;
use crate::pressure::{PendingPressureEvent, PressureMonitor, build_heap_pressures};
use crate::probe::{ProbedDevice, QueueSelection, query_memory_budgets};
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::staging::StagingRing;
use crate::sync::CompletionEngine;

pub struct MemorySubsystem {
    pub allocator: VulkanAllocator,
    pub buffers: BufferTable,
    pub images: ImageTable,
    pub staging: StagingRing,
    pub commands: CommandSubmitter,
    pub sampler_heaps: SamplerHeapSetPool,
    pub depth_copy_scratch: Option<(BufferHandle, u64)>,
}

pub struct VulkanDeviceInner {
    device: ash::Device,
    mesh_shader: Option<ash::ext::mesh_shader::Device>,
    physical_device: vk::PhysicalDevice,
    enabled_extensions: DeviceExtensionSet,
    queue_selection: QueueSelection,
    queue_families: Vec<u32>,
    capabilities: GpuCapabilities,
    completion: CompletionEngine,
    pressure: PressureMonitor,
    memory_state: Mutex<MemorySubsystem>,
    pipeline_table: PipelineTable,
    instance: Arc<VulkanInstance>,
}

impl VulkanDeviceInner {
    #[must_use]
    pub fn raw(&self) -> &ash::Device {
        &self.device
    }

    #[must_use]
    pub fn mesh_shader(&self) -> Option<&ash::ext::mesh_shader::Device> {
        self.mesh_shader.as_ref()
    }

    #[must_use]
    pub const fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    #[must_use]
    pub const fn enabled_extensions(&self) -> DeviceExtensionSet {
        self.enabled_extensions
    }

    #[must_use]
    pub const fn queue_selection(&self) -> QueueSelection {
        self.queue_selection
    }

    #[must_use]
    pub fn instance(&self) -> &VulkanInstance {
        &self.instance
    }

    #[must_use]
    pub const fn capabilities(&self) -> &GpuCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub const fn completion(&self) -> &CompletionEngine {
        &self.completion
    }

    #[must_use]
    pub const fn pressure(&self) -> &PressureMonitor {
        &self.pressure
    }

    pub fn own_allocated_by_heap(&self) -> Result<Vec<u64>, GfxError> {
        let guard = self
            .memory_state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        Ok(guard.allocator.own_allocated_by_heap().to_vec())
    }

    fn allocator_context(&self) -> AllocatorContext<'_> {
        AllocatorContext {
            instance: &self.instance,
            physical_device: self.physical_device,
            device: &self.device,
            capabilities: &self.capabilities,
            has_memory_budget: self
                .enabled_extensions
                .contains(DeviceExtensionSet::MEMORY_BUDGET),
            has_maintenance5: self
                .enabled_extensions
                .contains(DeviceExtensionSet::MAINTENANCE5),
            queue_families: &self.queue_families,
            completion: &self.completion,
        }
    }

    pub fn dispatch_pressure(
        &self,
        cause: PressureCause,
        own_allocated: &[u64],
        pending_request: Option<(u32, u64)>,
        allocation_failed: bool,
    ) -> Result<(), GfxError> {
        let budgets = query_memory_budgets(
            &self.instance,
            self.physical_device,
            self.capabilities.memory_heaps.len(),
            self.enabled_extensions
                .contains(DeviceExtensionSet::MEMORY_BUDGET),
        );
        let heaps = build_heap_pressures(
            &self.capabilities.memory_heaps,
            budgets.as_deref(),
            own_allocated,
        );
        let report =
            self.pressure
                .sample_and_dispatch(cause, heaps, pending_request, allocation_failed)?;
        debug_assert_eq!(report.cause, cause);
        Ok(())
    }

    fn flush_pressure_events(
        &self,
        events: Vec<PendingPressureEvent>,
        own_allocated: &[u64],
    ) -> Result<(), GfxError> {
        for event in events {
            self.dispatch_pressure(
                event.cause,
                own_allocated,
                event.pending_request,
                event.allocation_failed,
            )?;
        }
        Ok(())
    }

    pub fn wait_idle(&self) -> Result<(), VulkanError> {
        self.completion.wait_queues_idle()
    }

    pub fn with_memory_state<T, F>(&self, op: F) -> Result<T, GfxError>
    where
        F: FnOnce(&AllocatorContext<'_>, &mut MemorySubsystem) -> Result<T, VulkanError>,
    {
        let ctx = self.allocator_context();
        let mut guard = self
            .memory_state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        let result = op(&ctx, &mut guard);
        let (events, own_alloc) = guard.allocator.take_pressure_events();
        drop(guard);
        let flush = self.flush_pressure_events(events, &own_alloc);
        let value = result.map_err(GfxError::from)?;
        flush?;
        Ok(value)
    }

    #[must_use]
    pub const fn pipelines(&self) -> &PipelineTable {
        &self.pipeline_table
    }
}

impl Drop for VulkanDeviceInner {
    fn drop(&mut self) {
        if self.wait_idle().is_err() {
            self.completion.mark_failed();
        }
        self.pipeline_table.destroy_all(&self.device);
        let guard = match self.memory_state.get_mut() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let MemorySubsystem {
            allocator,
            buffers,
            images,
            staging,
            commands,
            sampler_heaps,
            depth_copy_scratch,
        } = guard;
        *depth_copy_scratch = None;
        sampler_heaps.destroy_all(&self.device);
        commands.destroy(&self.device);
        images.destroy_all(&self.device, allocator);
        buffers.destroy_all(&self.device, allocator);
        staging.destroy(&self.device, allocator);
        allocator.destroy_all(&self.device);
        self.completion.shutdown_and_destroy();
        // SAFETY: All child pipelines, libraries, layouts, caches, swapchains, buffers, slabs,
        // pools, and semaphores have been destroyed, and `self.instance` drops after this impl.
        unsafe {
            self.device.destroy_device(None);
        }
    }
}

pub struct VulkanDevice {
    pub(crate) inner: Arc<VulkanDeviceInner>,
}

fn build_submitter_config(
    probed: &ProbedDevice,
    use_sync2: bool,
    use_viewport_with_count: bool,
) -> CommandSubmitterConfig {
    let null_descriptor = if probed
        .plan
        .enabled_features
        .contains(SupportedFeatureMask::NULL_DESCRIPTOR)
    {
        NullDescriptorSupport::Enabled
    } else {
        NullDescriptorSupport::Disabled
    };
    let limits = &probed.capabilities.limits;
    CommandSubmitterConfig {
        use_sync2,
        use_viewport_with_count,
        null_descriptor,
        buffer_descriptor_limits: BufferDescriptorLimits {
            min_uniform_offset_alignment: limits.min_uniform_buffer_offset_alignment.get(),
            min_storage_offset_alignment: limits.min_storage_buffer_offset_alignment.get(),
            max_uniform_buffer_range: u64::from(limits.max_uniform_buffer_range),
            max_storage_buffer_range: u64::from(limits.max_storage_buffer_range),
        },
        sampler_caps: probed.sampler_caps,
    }
}

fn init_subsystems(
    instance: &VulkanInstance,
    raw_device: &ash::Device,
    probed: &ProbedDevice,
    graphics_family: u32,
    transfer_family: u32,
) -> Result<(CompletionEngine, MemorySubsystem, PipelineTable), VulkanError> {
    // SAFETY: `raw_device` was created with queue index 0 in `graphics_family`.
    let graphics_queue = unsafe { raw_device.get_device_queue(graphics_family, 0) };
    let transfer_queue = (transfer_family != graphics_family).then(|| {
        // SAFETY: `raw_device` was created with queue index 0 in `transfer_family`.
        unsafe { raw_device.get_device_queue(transfer_family, 0) }
    });

    let use_sync2 = probed
        .capabilities
        .features
        .contains(GpuFeatureFlags::SYNCHRONIZATION2);
    let use_viewport_with_count = probed.plan.enable_v13
        && probed
            .capabilities
            .features
            .contains(GpuFeatureFlags::MULTI_VIEWPORT);
    let use_sync_fd = probed
        .capabilities
        .features
        .contains(GpuFeatureFlags::SYNC_FD_EXPORT);

    let mut completion = CompletionEngine::new(
        instance,
        raw_device.clone(),
        graphics_queue,
        transfer_queue,
        use_sync2,
        use_sync_fd,
    )?;

    let mut staging = match StagingRing::new(
        raw_device,
        transfer_family,
        probed
            .capabilities
            .limits
            .optimal_buffer_copy_offset_alignment
            .get(),
        probed.capabilities.limits.non_coherent_atom_size.get(),
        use_sync2,
    ) {
        Ok(ring) => ring,
        Err(err) => {
            completion.shutdown_and_destroy();
            return Err(err);
        }
    };

    let mut allocator = VulkanAllocator::new(probed.capabilities.memory_heaps.len());
    let mut commands = match CommandSubmitter::new(
        raw_device,
        graphics_family,
        transfer_family,
        build_submitter_config(probed, use_sync2, use_viewport_with_count),
    ) {
        Ok(submitter) => submitter,
        Err(err) => {
            staging.destroy(raw_device, &mut allocator);
            completion.shutdown_and_destroy();
            return Err(err);
        }
    };

    let pipelines = match PipelineTable::new(
        raw_device,
        probed.format_support,
        probed.plan.enable_v13,
        use_viewport_with_count,
    ) {
        Ok(table) => table,
        Err(err) => {
            commands.destroy(raw_device);
            staging.destroy(raw_device, &mut allocator);
            completion.shutdown_and_destroy();
            return Err(err);
        }
    };

    let memory = MemorySubsystem {
        allocator,
        buffers: BufferTable::new(),
        images: ImageTable::new(),
        staging,
        commands,
        sampler_heaps: SamplerHeapSetPool::new(),
        depth_copy_scratch: None,
    };
    Ok((completion, memory, pipelines))
}

impl VulkanDevice {
    pub fn open(
        instance: Arc<VulkanInstance>,
        probed: ProbedDevice,
        request: &DeviceOpenRequest,
    ) -> Result<Self, VulkanError> {
        if !probed
            .capabilities
            .features
            .contains(GpuFeatureFlags::TIMELINE_SEMAPHORE)
        {
            return Err(VulkanError::from(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::TIMELINE_SEMAPHORE,
            }));
        }

        let raw_device = create_logical_device(&instance, &probed)?;
        let graphics_family = probed.queue_selection.family_for_role(QueueRole::Graphics);
        let transfer_family = probed.queue_selection.family_for_role(QueueRole::Transfer);
        let queue_families = if transfer_family == graphics_family {
            vec![graphics_family]
        } else {
            vec![graphics_family, transfer_family]
        };

        let (completion, memory, pipelines) = match init_subsystems(
            &instance,
            &raw_device,
            &probed,
            graphics_family,
            transfer_family,
        ) {
            Ok(parts) => parts,
            Err(err) => {
                // SAFETY: `init_subsystems` cleaned up all child handles before returning `Err`.
                unsafe { raw_device.destroy_device(None) };
                return Err(err);
            }
        };

        let enable_v13 = probed.plan.enable_v13;
        let cache_control =
            enable_v13 && probed.plan.vk13.pipeline_creation_cache_control == vk::TRUE;
        let mesh_shader = probed
            .plan
            .enabled_extensions
            .contains(DeviceExtensionSet::MESH_SHADER)
            .then(|| ash::ext::mesh_shader::Device::new(instance.raw(), &raw_device));

        let mut inner = VulkanDeviceInner {
            device: raw_device,
            mesh_shader,
            physical_device: probed.physical_device,
            enabled_extensions: probed.plan.enabled_extensions,
            queue_selection: probed.queue_selection,
            queue_families,
            capabilities: probed.capabilities,
            completion,
            pressure: PressureMonitor::new(),
            memory_state: Mutex::new(memory),
            pipeline_table: pipelines,
            instance,
        };

        if request.run_pipeline_cache_probe {
            let probe_result = run_pipeline_cache_probe(inner.raw(), enable_v13, cache_control)?;
            inner.capabilities.pipeline_cache_probe = Some(probe_result);
        }

        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}
