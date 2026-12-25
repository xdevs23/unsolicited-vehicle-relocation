// SPDX-License-Identifier: MIT

#[path = "raw_uma_draw_streams.rs"]
mod draw_streams;
#[path = "raw_uma_pooled_bindings.rs"]
mod pooled;
#[path = "raw_uma_root_extent.rs"]
mod root_extent;

use std::collections::{BTreeSet, HashSet};

use uvr_gfx_core::GpuCapabilities;
use uvr_guest_mem::ReadableVmaMap;

pub(crate) use self::draw_streams::raw_draw_streams;
pub(crate) use self::pooled::PooledRawUmaBindings;
pub(crate) use self::root_extent::{
    MAX_ROOT_VIEW_EXTENT_BYTES, ROOT_VIEW_MIN_HEADROOM_BYTES, desired_root_view_bytes,
    root_view_alloc_range, root_view_min_headroom_bytes,
};
use crate::abi::D3D12_REQ_CONSTANT_BUFFER_BYTES;
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::raw_uma_heap_buffers::{RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages};
use crate::state::{
    CbvSrvUavDescriptor, RecordedDrawState, RootBindingView, RootViewKind, RootViewSource,
};
use crate::uma_readability::{LiveUmaReadabilityMap, probe_live_uma_ranges};
use crate::va_map::GpuVaMap;

pub(crate) const ROOT_VIEW_WINDOW_BYTES: u64 = D3D12_REQ_CONSTANT_BUFFER_BYTES;
const TILE_BYTES: u64 = ROOT_VIEW_WINDOW_BYTES * 16;
const MIN_DESCRIPTOR_OFFSET_ALIGN: u64 = 16;

#[must_use]
pub(crate) fn raw_descriptor_offset_align(caps: &GpuCapabilities) -> u64 {
    caps.limits
        .min_uniform_buffer_offset_alignment
        .get()
        .max(caps.limits.min_storage_buffer_offset_alignment.get())
        .max(MIN_DESCRIPTOR_OFFSET_ALIGN)
}

struct BoundSliceEntry {
    gpu_va: u64,
    size: u64,
    needs_descriptor_align: bool,
}

struct SliceCluster {
    start: u64,
    end: u64,
    descriptor_vas: Vec<u64>,
}

fn build_slice_clusters(entries: &[BoundSliceEntry]) -> Vec<SliceCluster> {
    let mut intervals: Vec<(u64, u64, bool)> = entries
        .iter()
        .filter_map(|entry| {
            (entry.gpu_va != 0 && entry.size > 0)
                .then(|| {
                    entry
                        .gpu_va
                        .checked_add(entry.size)
                        .map(|end| (entry.gpu_va, end, entry.needs_descriptor_align))
                })
                .flatten()
        })
        .collect();
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
    let mut clusters: Vec<SliceCluster> = Vec::with_capacity(intervals.len());
    for (start, end, needs_align) in intervals {
        if let Some(last) = clusters.last_mut()
            && start < last.end
        {
            last.end = last.end.max(end);
            if needs_align {
                last.descriptor_vas.push(start);
            }
        } else {
            let mut descriptor_vas = Vec::new();
            if needs_align {
                descriptor_vas.push(start);
            }
            clusters.push(SliceCluster {
                start,
                end,
                descriptor_vas,
            });
        }
    }
    clusters
}

fn span_satisfies_cluster_align(
    span: &RawUmaHeapSpan,
    cluster: &SliceCluster,
    descriptor_align: u64,
) -> bool {
    cluster
        .descriptor_vas
        .iter()
        .all(|&va| (va - span.base_va).is_multiple_of(descriptor_align))
}

pub(crate) struct BoundRawUmaSlices {
    descriptor_align: u64,
    slices: Vec<BoundSliceEntry>,
    unsized_root_vas: Vec<u64>,
}

impl BoundRawUmaSlices {
    #[must_use]
    pub(crate) const fn new(descriptor_align: u64) -> Self {
        Self {
            descriptor_align,
            slices: Vec::new(),
            unsized_root_vas: Vec::new(),
        }
    }

    fn push(&mut self, gpu_va: u64, size: u64, needs_descriptor_align: bool) {
        if gpu_va != 0 && size > 0 {
            self.slices.push(BoundSliceEntry {
                gpu_va,
                size,
                needs_descriptor_align,
            });
        }
    }

    pub(crate) fn push_descriptor(&mut self, desc: CbvSrvUavDescriptor) {
        if let CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. } = desc
            && gpu_va.is_multiple_of(self.descriptor_align)
        {
            self.push(gpu_va, size, true);
        }
    }

    pub(crate) fn push_root_views(&mut self, bindings: RootBindingView<'_>) {
        for view in bindings.root_views {
            if let RootViewSource::RawUma { gpu_va } = view.source
                && gpu_va.is_multiple_of(self.descriptor_align)
            {
                self.push(gpu_va, ROOT_VIEW_WINDOW_BYTES, true);
                if view.kind != RootViewKind::Cbv {
                    self.unsized_root_vas.push(gpu_va);
                }
            }
        }
    }

    pub(crate) fn push_draw_streams(&mut self, state: &RecordedDrawState) {
        for (gpu_va, size) in raw_draw_streams(state) {
            self.push(gpu_va, size, false);
        }
    }

    #[must_use]
    pub(crate) fn into_uncovered(
        mut self,
        pool: &mut RawUmaHeapBufferPool,
        mapped: Option<&ReadableVmaMap>,
        va_map: Option<&GpuVaMap>,
    ) -> Vec<(u64, u64)> {
        pool.advance_submit_gen();
        for gpu_va in std::mem::take(&mut self.unsized_root_vas) {
            let min_headroom = root_view_min_headroom_bytes(gpu_va, mapped, va_map);
            let reused = pool
                .resolve_and_touch_span(gpu_va, min_headroom)
                .is_some_and(|span| (gpu_va - span.base_va).is_multiple_of(self.descriptor_align));
            if !reused {
                let (span_start, span_len) = root_view_alloc_range(gpu_va, mapped, va_map);
                if span_len > ROOT_VIEW_WINDOW_BYTES {
                    self.push(span_start, span_len, true);
                }
            }
        }
        if self.slices.is_empty() {
            return Vec::new();
        }
        let clusters = build_slice_clusters(&self.slices);
        let mut uncovered = Vec::new();
        for cluster in clusters {
            let len = cluster.end - cluster.start;
            let covered = pool
                .resolve_and_touch_span(cluster.start, len)
                .is_some_and(|span| {
                    span_satisfies_cluster_align(&span, &cluster, self.descriptor_align)
                });
            if !covered {
                uncovered.push((cluster.start, len));
            }
        }
        uncovered
    }
}

fn shared_tile_for_slice(gpu_va: u64, size: u64) -> Option<(u64, u64)> {
    if size == 0 || size > ROOT_VIEW_WINDOW_BYTES {
        return None;
    }
    let tile_start = gpu_va - gpu_va % TILE_BYTES;
    let tile_end = tile_start.checked_add(TILE_BYTES)?;
    let slice_end = gpu_va.checked_add(size)?;
    (tile_start > 0 && slice_end <= tile_end).then_some((tile_start, tile_end))
}

fn readable_page_ranges(
    ranges: BTreeSet<(u64, u64)>,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<HashSet<(u64, u64)>, D3D12XError> {
    let ranges: Vec<(u64, u64)> = ranges.into_iter().collect();
    let readable = probe_live_uma_ranges(&ranges, readability, |&(start, end)| {
        (start, usize::try_from(end - start).unwrap_or(0))
    })?;
    Ok(ranges
        .into_iter()
        .zip(readable)
        .filter_map(|(range, is_readable)| is_readable.then_some(range))
        .collect())
}

pub(crate) fn plan_bound_slice_page_ranges(
    slices: &[(u64, u64)],
    max_buffer_size: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<(u64, u64)>, D3D12XError> {
    let fits = |&(start, end): &(u64, u64)| end - start <= max_buffer_size;
    let tile_of = |&(gpu_va, size): &(u64, u64)| shared_tile_for_slice(gpu_va, size).filter(fits);
    let readable_tiles =
        readable_page_ranges(slices.iter().filter_map(tile_of).collect(), readability)?;
    let exact: BTreeSet<(u64, u64)> = slices
        .iter()
        .filter(|slice| tile_of(slice).is_none_or(|tile| !readable_tiles.contains(&tile)))
        .filter_map(|&(gpu_va, size)| align_slice_to_pages(gpu_va, size))
        .filter(fits)
        .collect();
    let readable_exact = readable_page_ranges(exact, readability)?;
    Ok(readable_tiles.into_iter().chain(readable_exact).collect())
}

const _: () = assert!(TILE_BYTES.is_multiple_of(BUFFER_SYNC_PAGE_SIZE));
const _: () = assert!(ROOT_VIEW_WINDOW_BYTES.is_multiple_of(BUFFER_SYNC_PAGE_SIZE));

#[cfg(test)]
#[path = "tests_raw_uma_bindings.rs"]
mod tests;
