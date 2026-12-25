// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferCopyOp, BufferDesc, BufferHandle, BufferUsageFlags, MemoryRole, RecordedGpuOp,
    StagingUploadResult, SubmissionTicket, UploadRoute,
};

use super::*;
use crate::allocator::AllocatorContext;
use crate::command_pool::SubmitResources;
use crate::staging_batch::{OwnedBufferUpload, UploadBatchState, UploadBatchStepOutcome};
use crate::staging_upload::{UploadRequest, execute_upload_batch_step, execute_upload_step};
use crate::sync::QueueStep;

const BUFFER_BYTES: usize = 64 * 1024;
const PAGE_BYTES: usize = 4096;
const LAST_GATE: u64 = u32::MAX as u64;
const OLD: u8 = 0x11;
const NEW: u8 = 0xEE;

fn must<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err:?}"),
    }
}

fn len_u64(len: usize) -> u64 {
    must(u64::try_from(len), "length fits u64")
}

struct RigContext {
    instance: VulkanInstance,
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    capabilities: GpuCapabilities,
    queue_families: Vec<u32>,
    completion: CompletionEngine,
}

impl RigContext {
    fn allocator_context(&self) -> AllocatorContext<'_> {
        AllocatorContext {
            instance: &self.instance,
            physical_device: self.physical_device,
            device: &self.device,
            capabilities: &self.capabilities,
            has_memory_budget: false,
            has_maintenance5: false,
            queue_families: &self.queue_families,
            completion: &self.completion,
        }
    }
}

struct GatedDevice {
    ctx: RigContext,
    memory: MemorySubsystem,
    pipelines: PipelineTable,
    gate: vk::Semaphore,
    atom_size: u64,
}

impl GatedDevice {
    fn open() -> Self {
        let instance = must(VulkanInstance::new(false), "create instance");
        let mut probed = must(
            crate::probe::probe_and_select_device(&instance, None, false),
            "select device",
        );
        probed
            .capabilities
            .features
            .remove(GpuFeatureFlags::SYNC_FD_EXPORT);
        let device = must(create_logical_device(&instance, &probed), "create device");
        let graphics_family = probed.queue_selection.family_for_role(QueueRole::Graphics);
        let transfer_family = probed.queue_selection.family_for_role(QueueRole::Transfer);
        let mut queue_families = vec![graphics_family, transfer_family];
        queue_families.dedup();
        let (completion, memory, pipelines) = must(
            init_subsystems(
                &instance,
                &device,
                &probed,
                graphics_family,
                transfer_family,
            ),
            "init subsystems",
        );
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: `device` is live and `type_info` outlives the call.
        let gate = must(
            unsafe { device.create_semaphore(&info, None) },
            "create gate",
        );
        let atom_size = probed.capabilities.limits.non_coherent_atom_size.get();
        Self {
            ctx: RigContext {
                instance,
                device,
                physical_device: probed.physical_device,
                capabilities: probed.capabilities,
                queue_families,
                completion,
            },
            memory,
            pipelines,
            gate,
            atom_size,
        }
    }

    fn block_graphics_queue_until_gate(&self, value: u64) {
        // SAFETY: Queue index 0 of the graphics family was created by `create_logical_device`.
        let queue = unsafe {
            self.ctx
                .device
                .get_device_queue(self.ctx.queue_families[0], 0)
        };
        let waits = [self.gate];
        let values = [value];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .push_next(&mut timeline);
        // SAFETY: The queue actor is idle between synchronous asks, so this thread is the only queue user.
        must(
            unsafe {
                self.ctx
                    .device
                    .queue_submit(queue, &[submit], vk::Fence::null())
            },
            "submit gate wait",
        );
    }

    fn open_gate(&self, value: u64) {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.gate)
            .value(value);
        // SAFETY: `gate` is a live timeline semaphore whose current value is below `value`.
        must(
            unsafe { self.ctx.device.signal_semaphore(&info) },
            "signal gate",
        );
    }

    fn create(&mut self, role: MemoryRole, usage: BufferUsageFlags) -> BufferHandle {
        let Some(size) = NonZeroU64::new(len_u64(BUFFER_BYTES)) else {
            panic!("buffer size is non-zero");
        };
        let ctx = self.ctx.allocator_context();
        must(
            self.memory.buffers.create(
                &ctx,
                &mut self.memory.allocator,
                &BufferDesc { size, usage, role },
            ),
            "create buffer",
        )
    }

    fn create_dynamic(&mut self) -> BufferHandle {
        self.create(
            MemoryRole::Dynamic,
            BufferUsageFlags::STORAGE
                | BufferUsageFlags::TRANSFER_SRC
                | BufferUsageFlags::TRANSFER_DST,
        )
    }

    fn create_readback(&mut self) -> BufferHandle {
        self.create(MemoryRole::Readback, BufferUsageFlags::TRANSFER_DST)
    }

    fn upload_batch(&mut self, uploads: Vec<OwnedBufferUpload>) -> UploadBatchStepOutcome {
        let ctx = self.ctx.allocator_context();
        must(
            execute_upload_batch_step(
                &ctx,
                &mut self.memory.allocator,
                &mut self.memory.buffers,
                &mut self.memory.staging,
                self.memory.resource_heaps.active_tickets(),
                UploadBatchState::new(uploads),
                self.atom_size,
            ),
            "upload batch",
        )
    }

    fn upload_without_wait(&mut self, uploads: Vec<OwnedBufferUpload>) -> Vec<StagingUploadResult> {
        match self.upload_batch(uploads) {
            UploadBatchStepOutcome::Done(results) => results
                .into_iter()
                .map(|result| must(result, "upload"))
                .collect(),
            UploadBatchStepOutcome::Wait { ticket, .. } => {
                panic!("upload must not wait on the CPU for {ticket:?}")
            }
        }
    }

    fn submit_copy(
        &mut self,
        src: BufferHandle,
        dst: BufferHandle,
        waits: &[SubmissionTicket],
    ) -> SubmissionTicket {
        match self.submit_copy_step(src, dst, waits) {
            QueueStep::Done(ticket) => ticket,
            QueueStep::Wait(ticket) => panic!("submit must not wait on the CPU for {ticket:?}"),
        }
    }

    fn submit_copy_step(
        &mut self,
        src: BufferHandle,
        dst: BufferHandle,
        waits: &[SubmissionTicket],
    ) -> QueueStep<SubmissionTicket> {
        let copy = RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src,
            src_offset: 0,
            dst,
            dst_offset: 0,
            size: len_u64(BUFFER_BYTES),
        });
        self.submit_ops_step(&[copy], waits)
    }

    fn try_submit_ops_step(
        &mut self,
        ops: &[RecordedGpuOp],
        waits: &[SubmissionTicket],
    ) -> Result<QueueStep<SubmissionTicket>, VulkanError> {
        let ctx = self.ctx.allocator_context();
        let staged_ops =
            crate::depth_copy_stage::stage_cross_format_depth_copies(&ctx, &mut self.memory, ops)?;
        let (staged_ops, compare_commit) = crate::compare_mirror_stage::stage_compare_mirrors(
            &ctx,
            &mut self.memory,
            &self.pipelines,
            staged_ops,
        )?;
        let mut resources = SubmitResources {
            allocator: &mut self.memory.allocator,
            buffers: &mut self.memory.buffers,
            images: &mut self.memory.images,
            pipelines: &self.pipelines,
            sampler_heaps: &mut self.memory.sampler_heaps,
            resource_heaps: &mut self.memory.resource_heaps,
            mesh_shader: None,
            stencil_export_scratch: self.memory.depth_copy_scratch.map(|(handle, _)| handle),
            compare_mirror_scratch: self.memory.compare_mirror_scratch.map(|(handle, _)| handle),
        };
        let step = self.memory.commands.submit_ops(
            &ctx,
            &mut resources,
            QueueRole::Graphics,
            staged_ops.as_ref(),
            waits,
        )?;
        if matches!(step, QueueStep::Done(_)) {
            compare_commit.apply(&mut self.memory.images);
        }
        Ok(step)
    }

    fn submit_ops_step(
        &mut self,
        ops: &[RecordedGpuOp],
        waits: &[SubmissionTicket],
    ) -> QueueStep<SubmissionTicket> {
        must(self.try_submit_ops_step(ops, waits), "submit ops")
    }

    fn is_completed(&self, ticket: SubmissionTicket) -> bool {
        must(self.ctx.completion.is_completed(ticket), "query ticket")
    }

    fn wait(&self, ticket: SubmissionTicket) {
        must(self.ctx.completion.wait_ticket(ticket), "wait ticket");
    }

    fn read(&self, handle: BufferHandle) -> Vec<u8> {
        let record = must(self.memory.buffers.get(handle), "buffer record");
        let Some(mapped) = record.allocation.mapped.as_ref() else {
            panic!("readback buffer must be host mapped");
        };
        // SAFETY: The allocation is persistently mapped for `BUFFER_BYTES` and every GPU writer has completed.
        unsafe { std::slice::from_raw_parts(mapped.as_ptr(), BUFFER_BYTES) }.to_vec()
    }
}

impl Drop for GatedDevice {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        // SAFETY: `gate` is a live timeline semaphore owned by this rig.
        let opened = unsafe { device.get_semaphore_counter_value(self.gate) };
        if opened != Ok(LAST_GATE) {
            self.open_gate(LAST_GATE);
        }
        // SAFETY: The gate is open, so every submission completes before the objects are destroyed.
        if let Err(err) = unsafe { device.device_wait_idle() } {
            eprintln!("device_wait_idle failed: {err}");
        }
        self.memory.commands.destroy(device);
        self.memory.resource_heaps.destroy_all(
            device,
            &mut self.memory.buffers,
            &mut self.memory.images,
            &mut self.memory.allocator,
        );
        self.memory
            .images
            .destroy_all(device, &mut self.memory.allocator);
        self.memory
            .buffers
            .destroy_all(device, &mut self.memory.allocator);
        self.memory
            .staging
            .destroy(device, &mut self.memory.allocator);
        self.memory.allocator.destroy_all(device);
        self.pipelines.destroy_all(device);
        self.ctx.completion.shutdown_and_destroy();
        // SAFETY: The device is idle and all child objects were destroyed above.
        unsafe {
            device.destroy_semaphore(self.gate, None);
            device.destroy_device(None);
        }
    }
}

fn upload(dst: BufferHandle, page: usize, pages: usize, fill: u8) -> OwnedBufferUpload {
    OwnedBufferUpload {
        dst,
        dst_offset: len_u64(page * PAGE_BYTES),
        data: vec![fill; pages * PAGE_BYTES],
        len_u64: len_u64(pages * PAGE_BYTES),
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn in_flight_dynamic_buffer_update_is_ordered_on_the_gpu_between_reader_submissions() {
    let mut rig = GatedDevice::open();
    let source = rig.create_dynamic();
    let seen_by_a = rig.create_readback();
    let seen_by_b = rig.create_readback();
    let page_count = BUFFER_BYTES / PAGE_BYTES;

    let initial = rig.upload_without_wait(vec![upload(source, 0, page_count, OLD)]);
    assert_eq!(initial[0].route, UploadRoute::DirectWrite);
    assert_eq!(initial[0].ticket, None);

    rig.block_graphics_queue_until_gate(1);
    let submit_a = rig.submit_copy(source, seen_by_a, &[]);
    assert!(!rig.is_completed(submit_a));

    let updates = rig.upload_without_wait(vec![
        upload(source, 2, 3, NEW),
        upload(source, 9, 1, NEW),
        upload(source, 4, 2, NEW),
    ]);
    let tickets: Vec<_> = updates.iter().filter_map(|res| res.ticket).collect();
    assert_eq!(tickets.len(), updates.len());
    assert!(
        updates
            .iter()
            .all(|res| res.route == UploadRoute::StagedCopy)
    );
    assert_ne!(tickets[0], tickets[2]);

    let submit_b = rig.submit_copy(source, seen_by_b, &tickets);
    assert!(!rig.is_completed(submit_a));
    assert!(tickets.iter().all(|&ticket| !rig.is_completed(ticket)));
    assert!(!rig.is_completed(submit_b));

    rig.open_gate(1);
    rig.wait(submit_b);

    assert_eq!(rig.read(seen_by_a), vec![OLD; BUFFER_BYTES]);
    let mut expected_b = vec![OLD; BUFFER_BYTES];
    for page in [2, 3, 4, 5, 9] {
        expected_b[page * PAGE_BYTES..(page + 1) * PAGE_BYTES].fill(NEW);
    }
    assert_eq!(rig.read(seen_by_b), expected_b);

    let idle_again = rig.upload_without_wait(vec![upload(source, 0, 1, OLD)]);
    assert_eq!(idle_again[0].route, UploadRoute::DirectWrite);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn single_upload_to_in_flight_dynamic_buffer_waits_on_the_gpu_and_only_untransferable_ones_block() {
    let mut rig = GatedDevice::open();
    let source = rig.create_dynamic();
    let untransferable = rig.create(MemoryRole::Dynamic, BufferUsageFlags::TRANSFER_SRC);
    let sink = rig.create_readback();
    let page_count = BUFFER_BYTES / PAGE_BYTES;
    let initial = rig.upload_without_wait(vec![
        upload(source, 0, page_count, OLD),
        upload(untransferable, 0, page_count, OLD),
    ]);
    assert!(
        initial
            .iter()
            .all(|res| res.route == UploadRoute::DirectWrite)
    );

    rig.block_graphics_queue_until_gate(1);
    let reads_source = rig.submit_copy(source, sink, &[]);
    let payload = vec![NEW; PAGE_BYTES];
    let ctx = rig.ctx.allocator_context();
    let step = must(
        execute_upload_step(
            &ctx,
            &mut rig.memory.allocator,
            &mut rig.memory.buffers,
            &mut rig.memory.staging,
            rig.memory.resource_heaps.active_tickets(),
            &UploadRequest {
                dst: source,
                dst_offset: 0,
                data: &payload,
                len_u64: len_u64(PAGE_BYTES),
                atom_size: rig.atom_size,
            },
        ),
        "single upload",
    );
    let QueueStep::Done(result) = step else {
        panic!("single upload must not wait on the CPU");
    };
    assert_eq!(result.route, UploadRoute::StagedCopy);
    let Some(copy_ticket) = result.ticket else {
        panic!("staged copy must return its transfer ticket");
    };
    assert!(!rig.is_completed(reads_source));
    assert!(!rig.is_completed(copy_ticket));

    let reads_untransferable = rig.submit_copy(untransferable, sink, &[]);
    let UploadBatchStepOutcome::Wait { ticket, .. } =
        rig.upload_batch(vec![upload(untransferable, 0, 1, NEW)])
    else {
        panic!("a mapped buffer without a transfer path must wait for its reader");
    };
    assert_eq!(ticket, reads_untransferable);

    rig.open_gate(1);
    rig.wait(copy_ticket);
    assert_eq!(rig.read(source)[..PAGE_BYTES], payload[..]);
}

#[path = "command_slot_hardware_tests.rs"]
mod command_slots;

#[path = "image_export_hardware_tests.rs"]
mod image_export;

#[path = "resource_heap_hardware_tests.rs"]
mod resource_heap;
