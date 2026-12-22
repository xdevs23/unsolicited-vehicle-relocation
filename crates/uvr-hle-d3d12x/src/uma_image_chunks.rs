// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{GpuCapabilities, MemoryPropertyFlags, QueueRole};

use crate::error::D3D12XError;
use crate::state::D3D12XInner;
use crate::uma_image_layout::{PreparedImageLayout, prepare_image_layouts};
use crate::uma_image_sync::UmaImageCandidate;
use crate::uma_mirror::UmaStagingSnapshot;
use crate::uma_upload_pipeline::{
    ChunkUploadRequest, PreparedImageChunk, UmaImagePreuploadResult,
    drain_idle_chunk_staging_slots, run_pipelined_chunk_uploads,
};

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

pub(crate) fn partition_prepared_image_chunks(
    candidates: Vec<UmaImageCandidate>,
    layouts: Vec<PreparedImageLayout>,
    budget_bytes: u64,
) -> Vec<PreparedImageChunk> {
    let mut chunks = Vec::new();
    let mut cur_cands = Vec::new();
    let mut cur_layouts = Vec::new();
    let mut current_bytes = 0u64;
    for (cand, layout) in candidates.into_iter().zip(layouts) {
        let est = layout.estimated_bytes.max(1);
        if !cur_cands.is_empty() && current_bytes.saturating_add(est) > budget_bytes {
            chunks.push(PreparedImageChunk {
                candidates: cur_cands,
                layouts: cur_layouts,
            });
            cur_cands = Vec::new();
            cur_layouts = Vec::new();
            current_bytes = 0;
        }
        current_bytes = current_bytes.saturating_add(est);
        cur_cands.push(cand);
        cur_layouts.push(layout);
    }
    if !cur_cands.is_empty() {
        chunks.push(PreparedImageChunk {
            candidates: cur_cands,
            layouts: cur_layouts,
        });
    }
    chunks
}

pub(crate) fn preupload_overflow_uma_image_chunks(
    inner: &D3D12XInner,
    dev_handle: u64,
    role: QueueRole,
    snapshot: &mut UmaStagingSnapshot,
) -> Result<UmaImagePreuploadResult, D3D12XError> {
    if snapshot.image_candidates.len() <= 1 {
        if snapshot.has_pooled_chunk_staging {
            drain_idle_chunk_staging_slots(inner, dev_handle, snapshot.gpu_device.as_ref());
        }
        return Ok(UmaImagePreuploadResult::default());
    }
    let page_store_arc = inner.physical_page_store();
    let layout_calc_arc = inner.services.surface_layout_calculator();
    let layout_calc = layout_calc_arc.as_deref();
    let budget = uma_image_chunk_budget_bytes(snapshot.gpu_device.capabilities());
    let layouts = prepare_image_layouts(&snapshot.image_candidates, layout_calc)?;
    let total_est: u64 = layouts.iter().fold(0u64, |acc, layout| {
        acc.saturating_add(layout.estimated_bytes)
    });
    if total_est <= budget {
        snapshot.prepared_image_layouts = Some(layouts);
        if snapshot.has_pooled_chunk_staging {
            drain_idle_chunk_staging_slots(inner, dev_handle, snapshot.gpu_device.as_ref());
        }
        return Ok(UmaImagePreuploadResult::default());
    }
    let all_candidates = std::mem::take(&mut snapshot.image_candidates);
    let chunks = partition_prepared_image_chunks(all_candidates, layouts, budget);
    let gpu_dev = Arc::clone(&snapshot.gpu_device);
    run_pipelined_chunk_uploads(
        &ChunkUploadRequest {
            inner,
            dev_handle,
            gpu_dev: gpu_dev.as_ref(),
            fallback_role: role,
            budget,
            layout_calc,
            page_store: page_store_arc.as_deref(),
        },
        &chunks,
    )
}
