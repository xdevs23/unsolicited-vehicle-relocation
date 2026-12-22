// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};

use uvr_runtime_core::PhysicalPageStore;

use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::uma_read::{
    LiveUmaReadabilityMap, append_aligned_uma_slice, probe_live_uma_range, read_live_uma_bytes,
};

struct RawUmaSpan {
    start: u64,
    end: u64,
    slices: Vec<(u64, u64)>,
}

enum LoadedUmaSpan {
    Coalesced(Vec<u8>),
    Individual(Vec<((u64, u64), Vec<u8>)>),
}

fn coalesce_readable_raw_spans(
    raw_slices: &BTreeSet<(u64, u64)>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Vec<RawUmaSpan>, D3D12XError> {
    debug_assert!(entry_align.is_power_of_two());
    let align_u64 = u64::try_from(entry_align).map_err(|_| D3D12XError::OutOfMemory)?;
    let mut candidates: Vec<(u64, u64, usize, u64)> = Vec::with_capacity(raw_slices.len());
    for &(gpu_va, size) in raw_slices {
        if size == 0 || max_buffer_size.is_some_and(|max| size > max) {
            continue;
        }
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        let Some(end) = gpu_va.checked_add(size) else {
            continue;
        };
        candidates.push((gpu_va, size, len, end));
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let readability = LiveUmaReadabilityMap::snapshot(page_store)?;
    let chunk_size = candidates.len().div_ceil(worker_count().get()).max(1);
    let chunks: Vec<&[(u64, u64, usize, u64)]> = candidates.chunks(chunk_size).collect();
    let readable_chunks = run_indexed_parallel(&chunks, |chunk| {
        let mut flags = Vec::with_capacity(chunk.len());
        for &(gpu_va, _, len, _) in *chunk {
            flags.push(probe_live_uma_range(gpu_va, len, page_store, &readability)?);
        }
        Ok(flags)
    })?;
    let mut aligned_spans: Vec<RawUmaSpan> = Vec::new();
    let mut unaligned_spans: Vec<RawUmaSpan> = Vec::new();
    for (chunk, flags) in chunks.into_iter().zip(readable_chunks) {
        for (&(gpu_va, size, _, end), readable) in chunk.iter().zip(flags) {
            if !readable {
                continue;
            }
            if !gpu_va.is_multiple_of(align_u64) {
                unaligned_spans.push(RawUmaSpan {
                    start: gpu_va,
                    end,
                    slices: vec![(gpu_va, size)],
                });
                continue;
            }
            if let Some(last) = aligned_spans.last_mut()
                && gpu_va <= last.end
                && isize::try_from(last.end.max(end) - last.start).is_ok()
            {
                last.end = last.end.max(end);
                last.slices.push((gpu_va, size));
            } else {
                aligned_spans.push(RawUmaSpan {
                    start: gpu_va,
                    end,
                    slices: vec![(gpu_va, size)],
                });
            }
        }
    }
    aligned_spans.extend(unaligned_spans);
    Ok(aligned_spans)
}

fn load_raw_uma_span(
    span: &RawUmaSpan,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<LoadedUmaSpan, D3D12XError> {
    let len = usize::try_from(span.end - span.start).map_err(|_| D3D12XError::OutOfMemory)?;
    if let Some(span_bytes) = read_live_uma_bytes(span.start, len, page_store)? {
        return Ok(LoadedUmaSpan::Coalesced(span_bytes));
    }
    if span.slices.len() <= 1 {
        return Ok(LoadedUmaSpan::Individual(Vec::new()));
    }
    let mut loaded = Vec::new();
    for &(gpu_va, size) in &span.slices {
        let Ok(slice_len) = usize::try_from(size) else {
            continue;
        };
        if let Some(slice_bytes) = read_live_uma_bytes(gpu_va, slice_len, page_store)? {
            loaded.push(((gpu_va, size), slice_bytes));
        }
    }
    Ok(LoadedUmaSpan::Individual(loaded))
}

pub(crate) fn pack_raw_uma_slices(
    raw_slices: &BTreeSet<(u64, u64)>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<(u64, u64), u64>, D3D12XError> {
    let spans = coalesce_readable_raw_spans(raw_slices, entry_align, max_buffer_size, page_store)?;
    if spans.is_empty() {
        return Ok(HashMap::new());
    }
    let loaded_spans = run_indexed_parallel(&spans, |span| load_raw_uma_span(span, page_store))?;
    let mut offsets = HashMap::with_capacity(raw_slices.len());
    for (span, loaded) in spans.into_iter().zip(loaded_spans) {
        match loaded {
            LoadedUmaSpan::Coalesced(span_bytes) => {
                let base_offset = append_aligned_uma_slice(bytes, entry_align, &span_bytes)?;
                for (gpu_va, size) in span.slices {
                    let rel = gpu_va - span.start;
                    let slice_offset = base_offset
                        .checked_add(rel)
                        .ok_or(D3D12XError::OutOfMemory)?;
                    offsets.extend([((gpu_va, size), slice_offset)]);
                }
            }
            LoadedUmaSpan::Individual(slice_list) => {
                for ((gpu_va, size), slice_bytes) in slice_list {
                    let offset_u64 = append_aligned_uma_slice(bytes, entry_align, &slice_bytes)?;
                    offsets.extend([((gpu_va, size), offset_u64)]);
                }
            }
        }
    }
    Ok(offsets)
}

#[cfg(test)]
#[path = "tests_uma_raw_pack.rs"]
mod tests;
