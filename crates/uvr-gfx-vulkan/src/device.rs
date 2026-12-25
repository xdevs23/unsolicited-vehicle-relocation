// SPDX-License-Identifier: MIT

use std::sync::Arc;

use ash::vk;
use uvr_gfx_core::{
    DeviceOpenRequest, GfxError, GpuCapabilities, GpuFeatureFlags, PressureCause, QueueRole,
};

use crate::allocator::VulkanAllocator;
use crate::buffer::BufferTable;
use crate::cache_probe::run_pipeline_cache_probe;
use crate::command_pool::{CommandSubmitter, CommandSubmitterConfig};
use crate::command_record::{BufferDescriptorLimits, NullDescriptorSupport};
use crate::command_timestamps::TimestampQueryConfig;
use crate::device_create::create_logical_device;
pub use crate::device_memory::MemorySubsystem;
use crate::device_memory::{MemoryActorContext, MemoryActorHandle, MemoryOpOutcome};
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::instance::VulkanInstance;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask};
use crate::pipeline_table::PipelineTable;
use crate::pressure::{PendingPressureEvent, PressureMonitor, build_heap_pressures};
use crate::probe::{ProbedDevice, QueueSelection, query_memory_budgets};
use crate::resource_heap_set::ResourceHeapSetPool;
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::staging::StagingRing;
use crate::submission_timing::SubmissionTimingCounters;
use crate::sync::CompletionEngine;

pub struct VulkanDeviceInner {
    device: ash::Device,
    mesh_shader: Option<ash::ext::mesh_shader::Device>,
    physical_device: vk::PhysicalDevice,
    enabled_extensions: DeviceExtensionSet,
    queue_selection: QueueSelection,
    capabilities: Arc<GpuCapabilities>,
    completion: Arc<CompletionEngine>,
    pressure: PressureMonitor,
    memory_actor: MemoryActorHandle,
    submission_timing: Arc<SubmissionTimingCounters>,
    pipeline_table: Arc<PipelineTable>,
    instance: Arc<VulkanInstance>,
}

impl VulkanDeviceInner {
    #[must_use]
    pub fn raw(&self) -> &ash::Device {
        &self.device
    }

    #[must_use]
    pub fn mesh_shader(&self) -> Option<ash::ext::mesh_shader::Device> {
        self.mesh_shader.clone()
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
    pub fn capabilities(&self) -> &GpuCapabilities {
        &self.capabilities
    }

    #[must_use]
    pub fn completion(&self) -> &CompletionEngine {
        &self.completion
    }

    #[must_use]
    pub const fn pressure(&self) -> &PressureMonitor {
        &self.pressure
    }

    pub fn own_allocated_by_heap(&self) -> Result<Vec<u64>, GfxError> {
        self.memory_actor.own_allocated_by_heap()
    }

    pub fn dispatch_pressure(
        &self,
        cause: PressureCause,
        own_allocated: &[u64],
        pending_request: Option<(u32, u64)>,
        allocation_failed: bool,
    ) {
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
                .sample_and_dispatch(cause, heaps, pending_request, allocation_failed);
        debug_assert_eq!(report.cause, cause);
    }

    fn flush_pressure_events(&self, events: Vec<PendingPressureEvent>, own_allocated: &[u64]) {
        for event in events {
            self.dispatch_pressure(
                event.cause,
                own_allocated,
                event.pending_request,
                event.allocation_failed,
            );
        }
    }

    pub fn wait_idle(&self) -> Result<(), VulkanError> {
        self.completion.wait_queues_idle()
    }

    pub(crate) const fn memory_actor(&self) -> &MemoryActorHandle {
        &self.memory_actor
    }

    pub(crate) fn submission_timing(&self) -> &SubmissionTimingCounters {
        &self.submission_timing
    }

    pub(crate) fn finish_memory_op<T>(&self, outcome: MemoryOpOutcome<T>) -> Result<T, GfxError> {
        self.flush_pressure_events(outcome.pressure_events, &outcome.own_allocated);
        outcome.result.map_err(GfxError::from)
    }

    #[must_use]
    pub fn pipelines(&self) -> &PipelineTable {
        &self.pipeline_table
    }

    #[must_use]
    pub fn pipelines_arc(&self) -> Arc<PipelineTable> {
        Arc::clone(&self.pipeline_table)
    }
}

impl Drop for VulkanDeviceInner {
    fn drop(&mut self) {
        if let Err(err) = self.wait_idle() {
            eprintln!("uvr-gfx-vulkan: wait_idle during device drop failed: {err}");
            self.completion.mark_failed();
        }
        self.pipeline_table.destroy_all(&self.device);
        self.memory_actor.shutdown();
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
    let graphics_timestamp_valid_bits = probed
        .capabilities
        .primary_graphics_queue_family()
        .map_or(0, |f| f.timestamp_valid_bits);
    let timestamp_query = if graphics_timestamp_valid_bits > 0 {
        TimestampQueryConfig {
            valid_bits: graphics_timestamp_valid_bits,
            period_ns: probed.timestamp_period_ns,
        }
    } else {
        TimestampQueryConfig::unsupported()
    };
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
        timestamp_query,
        depth_range_unrestricted: probed
            .plan
            .enabled_extensions
            .contains(crate::mapping::DeviceExtensionSet::DEPTH_RANGE_UNRESTRICTED),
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

    let completion = CompletionEngine::new(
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

    let cache_control = probed.plan.supports_pipeline_cache_control();
    let pipelines = match PipelineTable::new(
        probed.format_support,
        probed.plan.enable_v13,
        cache_control,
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
        resource_heaps: ResourceHeapSetPool::new(),
        depth_copy_scratch: None,
        compare_mirror_scratch: None,
    };
    Ok((completion, memory, pipelines))
}

fn maybe_run_cache_probe(
    raw_device: &ash::Device,
    probed: &mut ProbedDevice,
    request: &DeviceOpenRequest,
) -> Result<(), VulkanError> {
    if !request.run_pipeline_cache_probe {
        return Ok(());
    }
    let enable_v13 = probed.plan.enable_v13;
    let cache_control = probed.plan.supports_pipeline_cache_control();
    let probe_result = run_pipeline_cache_probe(raw_device, enable_v13, cache_control)?;
    probed.capabilities.pipeline_cache_probe = Some(probe_result);
    Ok(())
}

impl VulkanDevice {
    pub fn open(
        instance: Arc<VulkanInstance>,
        mut probed: ProbedDevice,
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
        if let Err(err) = maybe_run_cache_probe(&raw_device, &mut probed, request) {
            // SAFETY: `raw_device` has no child handles yet because probe cleans up its own objects.
            unsafe { raw_device.destroy_device(None) };
            return Err(err);
        }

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

        let mesh_shader = probed
            .plan
            .enabled_extensions
            .contains(DeviceExtensionSet::MESH_SHADER)
            .then(|| ash::ext::mesh_shader::Device::new(instance.raw(), &raw_device));
        let capabilities = Arc::new(probed.capabilities);
        let completion = Arc::new(completion);
        let pipelines = Arc::new(pipelines);

        let memory_context = MemoryActorContext {
            instance: Arc::clone(&instance),
            physical_device: probed.physical_device,
            device: raw_device.clone(),
            capabilities: Arc::clone(&capabilities),
            has_memory_budget: probed
                .plan
                .enabled_extensions
                .contains(DeviceExtensionSet::MEMORY_BUDGET),
            has_maintenance5: probed
                .plan
                .enabled_extensions
                .contains(DeviceExtensionSet::MAINTENANCE5),
            queue_families,
            completion: Arc::clone(&completion),
        };

        let submission_timing = memory.commands.timing();
        let memory_actor = match MemoryActorHandle::spawn(memory_context, memory) {
            Ok(handle) => handle,
            Err(err) => {
                pipelines.destroy_all(&raw_device);
                completion.shutdown_and_destroy();
                // SAFETY: `MemoryActorHandle::spawn` dropped the subsystem handles and `pipelines`/`completion` were destroyed above.
                unsafe { raw_device.destroy_device(None) };
                return Err(err);
            }
        };

        let inner = VulkanDeviceInner {
            device: raw_device,
            mesh_shader,
            physical_device: probed.physical_device,
            enabled_extensions: probed.plan.enabled_extensions,
            queue_selection: probed.queue_selection,
            capabilities,
            completion,
            pressure: PressureMonitor::new(),
            memory_actor,
            submission_timing,
            pipeline_table: pipelines,
            instance,
        };

        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}

#[cfg(test)]
#[path = "device_upload_hardware_tests.rs"]
mod upload_hardware_tests;
