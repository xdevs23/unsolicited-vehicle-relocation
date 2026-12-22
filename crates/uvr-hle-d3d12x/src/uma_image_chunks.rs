// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, GpuCapabilities, GraphicsDevice, MemoryPropertyFlags, QueueRole, SubmissionTicket,
};
use uvr_runtime_core::{DxMetricKind, SurfaceLayoutCalculator};

use crate::error::D3D12XError;
use crate::state::D3D12XInner;
use crate::uma_image_pack::{pack_uma_image_candidates, required_image_source_bytes};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageSourceInput, ImageUnreadableCommit, UmaImageCandidate,
    emit_uma_image_upload_prefix,
};
use crate::uma_mirror::UmaStagingSnapshot;
use crate::uma_staging_pool::{create_uma_staging_buffer, destroy_uma_staging_buffer};

#[must_use]
pub(crate) fn uma_image_chunk_budget_bytes(caps: &GpuCapabilities) -> u64 {
    let max_buf = caps
        .limits
        .max_buffer_size
        .unwrap_or(caps.limits.max_memory_allocation_size);
    let max_single = max_buf.min(caps.limits.max_memory_allocation_size);
    let storage_range = u64::from(caps.limits.max_storage_buffer_range);
    let host_visible_share = caps
        .memory_types
        .iter()
        .filter(|mt| mt.properties.contains(MemoryPropertyFlags::HOST_VISIBLE))
        .filter_map(|mt| {
            caps.memory_heaps
                .iter()
                .find(|heap| heap.heap_index == mt.heap_index)
        })
        .map(|heap| heap.size_bytes / 16)
        .max();
    let device_local_share = caps
        .memory_heaps
        .iter()
        .filter(|heap| heap.device_local)
        .map(|heap| heap.size_bytes / 16)
        .max();
    let mut budget = max_single.min(storage_range);
    if let Some(hv) = host_visible_share {
        budget = budget.min(hv);
    }
    if let Some(dl) = device_local_share {
        budget = budget.min(dl);
    }
    budget.max(4096).min(max_single)
}

fn estimate_candidate_bytes(
    cand: &UmaImageCandidate,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> u64 {
    match &cand.source {
        ImageSourceInput::PreRead(pre) => u64::try_from(pre.len()).unwrap_or(cand.byte_size),
        ImageSourceInput::LiveUma => {
            required_image_source_bytes(&cand.desc, cand.gpu_va, cand.byte_size, layout_calc)
                .map_or(cand.byte_size, |(req, _)| req)
        }
    }
}

pub(crate) fn partition_uma_image_chunks(
    candidates: Vec<UmaImageCandidate>,
    budget_bytes: u64,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Vec<Vec<UmaImageCandidate>> {
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0u64;
    for cand in candidates {
        let est = estimate_candidate_bytes(&cand, layout_calc).max(1);
        if !current.is_empty() && current_bytes.saturating_add(est) > budget_bytes {
            chunks.push(current);
            current = Vec::new();
            current_bytes = 0;
        }
        current_bytes = current_bytes.saturating_add(est);
        current.push(cand);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

struct ChunkStagingSlot {
    buffer: BufferHandle,
    capacity: u64,
    in_flight: Option<SubmissionTicket>,
}

struct DoubleBufferedChunkStaging<'a> {
    gpu_dev: &'a dyn GraphicsDevice,
    slots: [Option<ChunkStagingSlot>; 2],
    default_capacity: u64,
    max_single: u64,
}

impl<'a> DoubleBufferedChunkStaging<'a> {
    fn new(gpu_dev: &'a dyn GraphicsDevice, budget: u64) -> Self {
        let caps = gpu_dev.capabilities();
        let max_buf = caps
            .limits
            .max_buffer_size
            .unwrap_or(caps.limits.max_memory_allocation_size);
        let max_single = max_buf.min(caps.limits.max_memory_allocation_size);
        Self {
            gpu_dev,
            slots: [None, None],
            default_capacity: budget.min(max_single),
            max_single,
        }
    }

    fn acquire_slot(
        &mut self,
        slot_idx: usize,
        required: u64,
    ) -> Result<BufferHandle, D3D12XError> {
        if let Some(slot) = self.slots[slot_idx].as_mut() {
            if let Some(ticket) = slot.in_flight.take() {
                self.gpu_dev
                    .wait_ticket(ticket)
                    .map_err(D3D12XError::from)?;
            }
            if slot.capacity >= required {
                return Ok(slot.buffer);
            }
            let old = slot.buffer;
            self.slots[slot_idx] = None;
            destroy_uma_staging_buffer(self.gpu_dev, old);
        }
        let alloc_size = if required < self.default_capacity / 2 {
            required
                .checked_next_power_of_two()
                .unwrap_or(required)
                .min(self.default_capacity)
                .min(self.max_single)
        } else {
            required.max(self.default_capacity).min(self.max_single)
        };
        let buffer = create_uma_staging_buffer(self.gpu_dev, alloc_size)?;
        self.slots[slot_idx] = Some(ChunkStagingSlot {
            buffer,
            capacity: alloc_size,
            in_flight: None,
        });
        Ok(buffer)
    }

    fn record_in_flight(&mut self, slot_idx: usize, ticket: SubmissionTicket) {
        if let Some(slot) = self.slots[slot_idx].as_mut() {
            slot.in_flight = Some(ticket);
        }
    }

    fn wait_all(&mut self) -> Result<(), D3D12XError> {
        let mut first_err: Option<D3D12XError> = None;
        for slot in self.slots.iter_mut().flatten() {
            if let Some(ticket) = slot.in_flight.take()
                && let Err(err) = self.gpu_dev.wait_ticket(ticket).map_err(D3D12XError::from)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for DoubleBufferedChunkStaging<'_> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some(mut s) = slot.take() {
                if let Some(ticket) = s.in_flight.take()
                    && let Err(err) = self.gpu_dev.wait_ticket(ticket)
                {
                    eprintln!("uvr-hle-d3d12x: chunk staging wait failed during cleanup: {err}");
                }
                destroy_uma_staging_buffer(self.gpu_dev, s.buffer);
            }
        }
    }
}

pub(crate) fn preupload_overflow_uma_image_chunks(
    inner: &D3D12XInner,
    dev_handle: u64,
    role: QueueRole,
    snapshot: &mut UmaStagingSnapshot,
) -> Result<(), D3D12XError> {
    if snapshot.image_candidates.len() <= 1 {
        return Ok(());
    }
    let page_store_arc = inner.physical_page_store();
    let layout_calc_arc = inner.services.surface_layout_calculator();
    let layout_calc = layout_calc_arc.as_deref();
    let budget = uma_image_chunk_budget_bytes(snapshot.gpu_device.capabilities());
    let total_est: u64 = snapshot.image_candidates.iter().fold(0u64, |acc, cand| {
        acc.saturating_add(estimate_candidate_bytes(cand, layout_calc))
    });
    if total_est <= budget {
        return Ok(());
    }
    let all_candidates = std::mem::take(&mut snapshot.image_candidates);
    let chunks = partition_uma_image_chunks(all_candidates, budget, layout_calc);
    let gpu_dev = Arc::clone(&snapshot.gpu_device);
    let mut bytes = Vec::new();
    let mut staging_pool = DoubleBufferedChunkStaging::new(gpu_dev.as_ref(), budget);
    let mut all_digests: Vec<ImageDigestCommit> = Vec::new();
    let mut all_unreadable: Vec<ImageUnreadableCommit> = Vec::new();
    let mut slot_idx = 0usize;

    for chunk in &chunks {
        bytes.clear();
        let packed =
            pack_uma_image_candidates(chunk, layout_calc, page_store_arc.as_deref(), &mut bytes)?;
        all_digests.extend(packed.digest_commits);
        all_unreadable.extend(packed.unreadable_commits);
        if bytes.is_empty() || packed.uploads.is_empty() {
            continue;
        }
        let byte_len_u64 = u64::try_from(bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
        let staging = staging_pool.acquire_slot(slot_idx, byte_len_u64)?;
        let upload_info = gpu_dev
            .upload_buffer(staging, 0, &bytes)
            .map_err(D3D12XError::from)?;
        let mut copy_ops = Vec::with_capacity(packed.uploads.len() + 1);
        emit_uma_image_upload_prefix(Some(staging), &packed.uploads, &mut copy_ops);
        let ticket = gpu_dev
            .submit_ops(role, &copy_ops, &[])
            .map_err(D3D12XError::from)?;
        staging_pool.record_in_flight(slot_idx, ticket);
        slot_idx ^= 1;
        inner.record_dx_metric(DxMetricKind::UmaUpload, 1);
        inner.record_dx_metric(DxMetricKind::UmaUploadBytes, upload_info.bytes_copied);
    }

    staging_pool.wait_all()?;
    if !all_digests.is_empty() || !all_unreadable.is_empty() {
        inner
            .tables
            .commit_uma_image_sync(dev_handle, all_digests, all_unreadable)?;
    }
    Ok(())
}
