// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashMap};

use uvr_runtime_core::{PhysicalPageStore, SubmitStage};

use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel;
use crate::uma_read::{LiveUmaSource, append_aligned_uma_slice, read_live_uma_bytes_from};
use crate::uma_readability::{LiveUmaReadabilityMap, classify_live_uma_ranges};

const NATURAL_SLICE_ALIGN: usize = 16;
const NATURAL_SLICE_ALIGN_U64: u64 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanAlignment {
    Entry,
    Natural,
}

struct RawSliceCandidate {
    gpu_va: u64,
    size: u64,
    len: usize,
    end: u64,
    alignment: SpanAlignment,
}

struct RawUmaSpan {
    start: u64,
    end: u64,
    alignment: SpanAlignment,
    source: LiveUmaSource,
    slices: Vec<(u64, u64)>,
}

enum LoadedUmaSpan {
    Coalesced(Vec<u8>),
    Individual(Vec<((u64, u64), Vec<u8>)>),
}

fn push_candidate(
    candidates: &mut Vec<RawSliceCandidate>,
    gpu_va: u64,
    size: u64,
    max_buffer_size: Option<u64>,
    alignment: SpanAlignment,
) {
    if size == 0 || max_buffer_size.is_some_and(|max| size > max) {
        return;
    }
    let Ok(len) = usize::try_from(size) else {
        return;
    };
    let Some(end) = gpu_va.checked_add(size) else {
        return;
    };
    candidates.push(RawSliceCandidate {
        gpu_va,
        size,
        len,
        end,
        alignment,
    });
}

fn push_coalesced_span(
    spans: &mut Vec<RawUmaSpan>,
    gpu_va: u64,
    size: u64,
    end: u64,
    alignment: SpanAlignment,
    source: LiveUmaSource,
) {
    if let Some(last) = spans.last_mut()
        && last.source == source
        && gpu_va <= last.end
        && isize::try_from(last.end.max(end) - last.start).is_ok()
    {
        last.end = last.end.max(end);
        last.slices.push((gpu_va, size));
    } else {
        spans.push(RawUmaSpan {
            start: gpu_va,
            end,
            alignment,
            source,
            slices: vec![(gpu_va, size)],
        });
    }
}

fn coalesce_readable_raw_spans(
    raw_slices: &BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: &BTreeSet<(u64, u64)>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<RawUmaSpan>, D3D12XError> {
    debug_assert!(entry_align.is_power_of_two());
    let align_u64 = u64::try_from(entry_align).map_err(|_| D3D12XError::OutOfMemory)?;
    let mut candidates = Vec::with_capacity(raw_slices.len() + vb_ib_raw_slices.len());
    for &(gpu_va, size) in raw_slices {
        push_candidate(
            &mut candidates,
            gpu_va,
            size,
            max_buffer_size,
            SpanAlignment::Entry,
        );
    }
    for &(gpu_va, size) in vb_ib_raw_slices {
        if raw_slices.contains(&(gpu_va, size)) {
            continue;
        }
        push_candidate(
            &mut candidates,
            gpu_va,
            size,
            max_buffer_size,
            SpanAlignment::Natural,
        );
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let sources =
        classify_live_uma_ranges(&candidates, readability, |cand| (cand.gpu_va, cand.len))?;
    let mut aligned_spans: Vec<RawUmaSpan> = Vec::new();
    let mut unaligned_spans: Vec<RawUmaSpan> = Vec::new();
    let mut natural_spans: Vec<RawUmaSpan> = Vec::new();
    for (cand, source) in candidates.iter().zip(sources) {
        let Some(source) = source else {
            continue;
        };
        match cand.alignment {
            SpanAlignment::Entry => {
                if cand.gpu_va.is_multiple_of(align_u64) {
                    push_coalesced_span(
                        &mut aligned_spans,
                        cand.gpu_va,
                        cand.size,
                        cand.end,
                        SpanAlignment::Entry,
                        source,
                    );
                } else {
                    unaligned_spans.push(RawUmaSpan {
                        start: cand.gpu_va,
                        end: cand.end,
                        alignment: SpanAlignment::Entry,
                        source,
                        slices: vec![(cand.gpu_va, cand.size)],
                    });
                }
            }
            SpanAlignment::Natural => {
                push_coalesced_span(
                    &mut natural_spans,
                    cand.gpu_va,
                    cand.size,
                    cand.end,
                    SpanAlignment::Natural,
                    source,
                );
            }
        }
    }
    aligned_spans.extend(unaligned_spans);
    aligned_spans.extend(natural_spans);
    Ok(aligned_spans)
}

fn append_natural_aligned_uma_slice(
    bytes: &mut Vec<u8>,
    gpu_va: u64,
    src: &[u8],
) -> Result<u64, D3D12XError> {
    let mask = NATURAL_SLICE_ALIGN - 1;
    let phase = usize::try_from(gpu_va & (NATURAL_SLICE_ALIGN_U64 - 1))
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let pad = (phase + NATURAL_SLICE_ALIGN - (bytes.len() & mask)) & mask;
    let target_offset = bytes
        .len()
        .checked_add(pad)
        .ok_or(D3D12XError::OutOfMemory)?;
    let final_len = target_offset
        .checked_add(src.len())
        .ok_or(D3D12XError::OutOfMemory)?;
    let offset_u64 = u64::try_from(target_offset).map_err(|_| D3D12XError::OutOfMemory)?;
    bytes
        .try_reserve(final_len - bytes.len())
        .map_err(|_| D3D12XError::OutOfMemory)?;
    bytes.resize(target_offset, 0);
    bytes.extend_from_slice(src);
    Ok(offset_u64)
}

fn append_uma_slice_for_alignment(
    bytes: &mut Vec<u8>,
    alignment: SpanAlignment,
    entry_align: usize,
    gpu_va: u64,
    src: &[u8],
) -> Result<u64, D3D12XError> {
    match alignment {
        SpanAlignment::Entry => append_aligned_uma_slice(bytes, entry_align, src),
        SpanAlignment::Natural => append_natural_aligned_uma_slice(bytes, gpu_va, src),
    }
}

fn load_raw_uma_span(
    span: &RawUmaSpan,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<LoadedUmaSpan, D3D12XError> {
    let len = usize::try_from(span.end - span.start).map_err(|_| D3D12XError::OutOfMemory)?;
    if let Some(span_bytes) = read_live_uma_bytes_from(span.source, span.start, len, page_store)? {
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
        if let Some(slice_bytes) =
            read_live_uma_bytes_from(span.source, gpu_va, slice_len, page_store)?
        {
            loaded.push(((gpu_va, size), slice_bytes));
        }
    }
    Ok(LoadedUmaSpan::Individual(loaded))
}

pub(crate) fn pack_raw_uma_slices(
    raw_slices: &BTreeSet<(u64, u64)>,
    vb_ib_raw_slices: &BTreeSet<(u64, u64)>,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    readability: &LiveUmaReadabilityMap<'_>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<(u64, u64), u64>, D3D12XError> {
    let spans = coalesce_readable_raw_spans(
        raw_slices,
        vb_ib_raw_slices,
        entry_align,
        max_buffer_size,
        readability,
    )?;
    if spans.is_empty() {
        return Ok(HashMap::new());
    }
    let slice_count = raw_slices.len() + vb_ib_raw_slices.len();
    readability.profile().time(SubmitStage::ReadHash, || {
        load_and_append_raw_spans(
            spans,
            slice_count,
            entry_align,
            readability.page_store(),
            bytes,
        )
    })
}

fn load_and_append_raw_spans(
    spans: Vec<RawUmaSpan>,
    slice_count: usize,
    entry_align: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<HashMap<(u64, u64), u64>, D3D12XError> {
    let loaded_spans = run_indexed_parallel(&spans, |span| load_raw_uma_span(span, page_store))?;
    let mut offsets = HashMap::with_capacity(slice_count);
    for (span, loaded) in spans.into_iter().zip(loaded_spans) {
        match loaded {
            LoadedUmaSpan::Coalesced(span_bytes) => {
                let base_offset = append_uma_slice_for_alignment(
                    bytes,
                    span.alignment,
                    entry_align,
                    span.start,
                    &span_bytes,
                )?;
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
                    let offset_u64 = append_uma_slice_for_alignment(
                        bytes,
                        span.alignment,
                        entry_align,
                        gpu_va,
                        &slice_bytes,
                    )?;
                    offsets.extend([((gpu_va, size), offset_u64)]);
                }
            }
        }
    }
    Ok(offsets)
}

pub(crate) struct PackedBoundedUmaVas {
    pub offsets: HashMap<u64, (u64, u64)>,
    pub unreadable_vas: Vec<u64>,
}

struct BoundedVaGroup {
    vas: Vec<u64>,
    end: u64,
}

struct LoadedBoundedChunk {
    span_bytes: Vec<u8>,
    entries: Vec<(u64, u64, u64)>,
}

struct LoadedBoundedVaGroup {
    chunks: Vec<LoadedBoundedChunk>,
    unreadable_vas: Vec<u64>,
}

fn group_bounded_uma_vas(
    vas: &BTreeSet<u64>,
    max_view_u64: u64,
    entry_align_u64: u64,
    max_span_len: u64,
) -> Vec<BoundedVaGroup> {
    let mut by_phase: BTreeMap<u64, Vec<BoundedVaGroup>> = BTreeMap::new();
    for &va in vas {
        let end = va.saturating_add(max_view_u64);
        let phase = va % entry_align_u64;
        let phase_groups = by_phase.entry(phase).or_default();
        if let Some(last) = phase_groups.last_mut()
            && let Some(&span_start) = last.vas.first()
            && va < last.end
            && (va - span_start).is_multiple_of(entry_align_u64)
            && end.saturating_sub(span_start) <= max_span_len
        {
            last.end = last.end.max(end);
            last.vas.push(va);
        } else {
            phase_groups.push(BoundedVaGroup { vas: vec![va], end });
        }
    }
    let mut groups: Vec<BoundedVaGroup> = by_phase.into_values().flatten().collect();
    groups.sort_unstable_by_key(|group| group.vas.first().copied().unwrap_or(0));
    groups
}

fn load_bounded_va_group(
    vas: &[u64],
    max_view_u64: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<LoadedBoundedVaGroup, D3D12XError> {
    let mut chunks = Vec::new();
    let mut unreadable_vas = Vec::new();
    let mut remaining = vas;
    while let Some((&span_start, rest)) = remaining.split_first() {
        let last_va = remaining[remaining.len() - 1];
        let span_end = last_va.saturating_add(max_view_u64);
        let span_len =
            usize::try_from(span_end - span_start).map_err(|_| D3D12XError::OutOfMemory)?;
        let Some(span_bytes) = readability.read_bounded(span_start, span_len)? else {
            unreadable_vas.push(span_start);
            remaining = rest;
            continue;
        };
        let len_u64 = u64::try_from(span_bytes.len()).map_err(|_| D3D12XError::OutOfMemory)?;
        let mut consumed = 0usize;
        let mut entries = Vec::new();
        for &va in remaining {
            let rel = va - span_start;
            if rel >= len_u64 {
                break;
            }
            let view_len = (len_u64 - rel).min(max_view_u64);
            entries.push((va, rel, view_len));
            consumed += 1;
        }
        debug_assert!(consumed >= 1);
        chunks.push(LoadedBoundedChunk {
            span_bytes,
            entries,
        });
        remaining = &remaining[consumed..];
    }
    Ok(LoadedBoundedVaGroup {
        chunks,
        unreadable_vas,
    })
}

pub(crate) fn pack_bounded_uma_vas(
    vas: &BTreeSet<u64>,
    max_view_bytes: usize,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    readability: &LiveUmaReadabilityMap<'_>,
    bytes: &mut Vec<u8>,
) -> Result<PackedBoundedUmaVas, D3D12XError> {
    debug_assert!(entry_align.is_power_of_two());
    if vas.is_empty() {
        return Ok(PackedBoundedUmaVas {
            offsets: HashMap::new(),
            unreadable_vas: Vec::new(),
        });
    }
    if max_view_bytes == 0 {
        return Ok(PackedBoundedUmaVas {
            offsets: HashMap::new(),
            unreadable_vas: vas.iter().copied().collect(),
        });
    }
    let max_view_u64 = u64::try_from(max_view_bytes).map_err(|_| D3D12XError::OutOfMemory)?;
    let entry_align_u64 = u64::try_from(entry_align).map_err(|_| D3D12XError::OutOfMemory)?;
    let max_isize_u64 = u64::try_from(isize::MAX).map_err(|_| D3D12XError::OutOfMemory)?;
    let max_span_len = max_buffer_size.map_or(max_isize_u64, |max| max.min(max_isize_u64));
    let groups = group_bounded_uma_vas(vas, max_view_u64, entry_align_u64, max_span_len);
    let loaded_groups = run_indexed_parallel(&groups, |group| {
        load_bounded_va_group(&group.vas, max_view_u64, readability)
    })?;
    let mut offsets = HashMap::with_capacity(vas.len());
    let mut unreadable_vas = Vec::new();
    for loaded in loaded_groups {
        unreadable_vas.extend(loaded.unreadable_vas);
        for chunk in loaded.chunks {
            let base_offset = append_aligned_uma_slice(bytes, entry_align, &chunk.span_bytes)?;
            for (gpu_va, rel, view_len) in chunk.entries {
                let offset = base_offset
                    .checked_add(rel)
                    .ok_or(D3D12XError::OutOfMemory)?;
                offsets.extend([(gpu_va, (offset, view_len))]);
            }
        }
    }
    Ok(PackedBoundedUmaVas {
        offsets,
        unreadable_vas,
    })
}

#[cfg(test)]
#[path = "tests_uma_raw_pack.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_uma_raw_pack_e2e.rs"]
mod e2e_tests;

#[cfg(test)]
#[path = "tests_uma_root_pack.rs"]
mod root_pack_tests;
