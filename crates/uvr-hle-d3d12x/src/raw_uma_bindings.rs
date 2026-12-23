// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap, HashSet};

use uvr_gfx_core::{BufferHandle, GpuCapabilities};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::queue_ops_draw::DrawTranslateCtx;
use crate::raw_uma_heap_buffers::{RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages};
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, RecordedDrawState, RootBindingView,
    RootViewSource, evict_map_key,
};
use crate::uma_read::probe_live_uma_ranges;

pub(crate) const ROOT_VIEW_WINDOW_BYTES: u64 = 64 * 1024;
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
}

impl BoundRawUmaSlices {
    #[must_use]
    pub(crate) const fn new(descriptor_align: u64) -> Self {
        Self {
            descriptor_align,
            slices: Vec::new(),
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
            }
        }
    }

    pub(crate) fn push_draw_streams(&mut self, state: &RecordedDrawState) {
        for vb in state.vertex_buffers.iter().flatten() {
            if let BufferSource::RawUma { gpu_va, size } = vb.source {
                self.push(gpu_va, size, false);
            }
        }
        if let Some(BoundIndexBuffer {
            source: BufferSource::RawUma { gpu_va, size },
            ..
        }) = state.index_buffer
        {
            self.push(gpu_va, size, false);
        }
    }

    #[must_use]
    pub(crate) fn into_uncovered(self, pool: &mut RawUmaHeapBufferPool) -> Vec<(u64, u64)> {
        if self.slices.is_empty() {
            return Vec::new();
        }
        pool.advance_submit_gen();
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
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<HashSet<(u64, u64)>, D3D12XError> {
    let ranges: Vec<(u64, u64)> = ranges.into_iter().collect();
    let readable = probe_live_uma_ranges(&ranges, page_store, |&(start, end)| {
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
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Vec<(u64, u64)>, D3D12XError> {
    let fits = |&(start, end): &(u64, u64)| end - start <= max_buffer_size;
    let tile_of = |&(gpu_va, size): &(u64, u64)| shared_tile_for_slice(gpu_va, size).filter(fits);
    let readable_tiles =
        readable_page_ranges(slices.iter().filter_map(tile_of).collect(), page_store)?;
    let exact: BTreeSet<(u64, u64)> = slices
        .iter()
        .filter(|slice| tile_of(slice).is_none_or(|tile| !readable_tiles.contains(&tile)))
        .filter_map(|&(gpu_va, size)| align_slice_to_pages(gpu_va, size))
        .filter(fits)
        .collect();
    let readable_exact = readable_page_ranges(exact, page_store)?;
    Ok(readable_tiles.into_iter().chain(readable_exact).collect())
}

#[derive(Default)]
pub(crate) struct PooledRawUmaBindings {
    descriptors: HashMap<(u64, u64), RawUmaHeapSpan>,
    streams: HashMap<(u64, u64), RawUmaHeapSpan>,
    root_views: HashMap<u64, RawUmaHeapSpan>,
}

fn take_clustered<K>(
    clusters: &[SliceCluster],
    cluster_spans: &[Option<RawUmaHeapSpan>],
    unresolved: &mut BTreeSet<K>,
    slice_of: impl Fn(&K) -> Option<(u64, u64)>,
) -> HashMap<K, RawUmaHeapSpan>
where
    K: Copy + Ord + std::hash::Hash,
{
    let mut covered = HashMap::new();
    unresolved.retain(|key| {
        let span = slice_of(key).and_then(|(gpu_va, _)| {
            let idx = clusters
                .partition_point(|c| c.start <= gpu_va)
                .checked_sub(1)?;
            cluster_spans.get(idx).copied().flatten()
        });
        covered.extend(span.map(|span| (*key, span)));
        span.is_none()
    });
    covered
}

impl PooledRawUmaBindings {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.descriptors.is_empty() && self.streams.is_empty() && self.root_views.is_empty()
    }

    pub(crate) fn take_from(
        pool: &RawUmaHeapBufferPool,
        descriptor_align: u64,
        descriptor_slices: &mut BTreeSet<(u64, u64)>,
        stream_slices: &mut BTreeSet<(u64, u64)>,
        root_view_vas: &mut BTreeSet<u64>,
    ) -> Self {
        if pool.is_empty() {
            return Self::default();
        }
        let mut eligible =
            Vec::with_capacity(descriptor_slices.len() + stream_slices.len() + root_view_vas.len());
        for &(gpu_va, size) in descriptor_slices.iter() {
            if gpu_va != 0 && size > 0 && gpu_va.is_multiple_of(descriptor_align) {
                eligible.push(BoundSliceEntry {
                    gpu_va,
                    size,
                    needs_descriptor_align: true,
                });
            }
        }
        for &(gpu_va, size) in stream_slices.iter() {
            if gpu_va != 0 && size > 0 {
                eligible.push(BoundSliceEntry {
                    gpu_va,
                    size,
                    needs_descriptor_align: false,
                });
            }
        }
        for &gpu_va in root_view_vas.iter() {
            if gpu_va != 0 && gpu_va.is_multiple_of(descriptor_align) {
                eligible.push(BoundSliceEntry {
                    gpu_va,
                    size: ROOT_VIEW_WINDOW_BYTES,
                    needs_descriptor_align: true,
                });
            }
        }
        let clusters = build_slice_clusters(&eligible);
        if clusters.is_empty() {
            return Self::default();
        }
        let cluster_spans: Vec<Option<RawUmaHeapSpan>> = clusters
            .iter()
            .map(|cluster| {
                pool.resolve_span(cluster.start, cluster.end - cluster.start)
                    .filter(|span| span_satisfies_cluster_align(span, cluster, descriptor_align))
            })
            .collect();
        Self {
            descriptors: take_clustered(
                &clusters,
                &cluster_spans,
                descriptor_slices,
                |&(gpu_va, size)| {
                    (gpu_va != 0 && size > 0 && gpu_va.is_multiple_of(descriptor_align))
                        .then_some((gpu_va, size))
                },
            ),
            streams: take_clustered(
                &clusters,
                &cluster_spans,
                stream_slices,
                |&(gpu_va, size)| (gpu_va != 0 && size > 0).then_some((gpu_va, size)),
            ),
            root_views: take_clustered(&clusters, &cluster_spans, root_view_vas, |&gpu_va| {
                (gpu_va != 0 && gpu_va.is_multiple_of(descriptor_align))
                    .then_some((gpu_va, ROOT_VIEW_WINDOW_BYTES))
            }),
        }
    }

    pub(crate) fn retain_live_buffers(&mut self, is_live: impl Fn(BufferHandle) -> bool) {
        self.descriptors.retain(|_, span| is_live(span.buffer));
        self.streams.retain(|_, span| is_live(span.buffer));
        self.root_views.retain(|_, span| is_live(span.buffer));
    }

    pub(crate) fn retain_readable(
        &mut self,
        page_store: Option<&dyn PhysicalPageStore>,
    ) -> Result<(), D3D12XError> {
        if self.is_empty() {
            return Ok(());
        }
        let desc_keys: Vec<(u64, u64)> = self.descriptors.keys().copied().collect();
        let stream_keys: Vec<(u64, u64)> = self.streams.keys().copied().collect();
        let root_keys: Vec<u64> = self.root_views.keys().copied().collect();
        let mut ranges = Vec::with_capacity(desc_keys.len() + stream_keys.len() + root_keys.len());
        let to_len = |size: u64| usize::try_from(size).unwrap_or(0);
        for &(va, size) in &desc_keys {
            ranges.push((va, to_len(size)));
        }
        for &(va, size) in &stream_keys {
            ranges.push((va, to_len(size)));
        }
        for &va in &root_keys {
            ranges.push((va, to_len(ROOT_VIEW_WINDOW_BYTES)));
        }
        let readable = probe_live_uma_ranges(&ranges, page_store, |&range| range)?;
        let mut flags = readable.into_iter();
        for key in desc_keys {
            if !flags.next().unwrap_or(false) {
                evict_map_key(&mut self.descriptors, &key);
            }
        }
        for key in stream_keys {
            if !flags.next().unwrap_or(false) {
                evict_map_key(&mut self.streams, &key);
            }
        }
        for key in root_keys {
            if !flags.next().unwrap_or(false) {
                evict_map_key(&mut self.root_views, &key);
            }
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn resolve_descriptor(&self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        self.descriptors
            .get(&(gpu_va, size))
            .map(|span| offset_in_span(span, gpu_va))
    }

    #[must_use]
    pub(crate) fn resolve_root_view(&self, gpu_va: u64) -> Option<(BufferHandle, u64, u64)> {
        self.root_views.get(&gpu_va).map(|span| {
            let (buffer, offset) = offset_in_span(span, gpu_va);
            (buffer, offset, ROOT_VIEW_WINDOW_BYTES)
        })
    }

    pub(crate) fn buffer_slices(&self) -> impl Iterator<Item = (RawUmaHeapSpan, u64, u64)> {
        self.descriptors
            .iter()
            .chain(&self.streams)
            .map(|(&(gpu_va, size), &span)| (span, gpu_va, size))
    }

    pub(crate) fn root_view_slices(&self) -> impl Iterator<Item = (RawUmaHeapSpan, u64, u64)> {
        self.root_views
            .iter()
            .map(|(&gpu_va, &span)| (span, gpu_va, ROOT_VIEW_WINDOW_BYTES))
    }
}

fn offset_in_span(span: &RawUmaHeapSpan, gpu_va: u64) -> (BufferHandle, u64) {
    (span.buffer, gpu_va - span.base_va)
}

impl DrawTranslateCtx<'_> {
    #[must_use]
    pub(crate) fn resolve_raw_descriptor(
        &self,
        gpu_va: u64,
        size: u64,
    ) -> Option<(BufferHandle, u64)> {
        self.pooled_raw_uma
            .descriptors
            .get(&(gpu_va, size))
            .map(|span| offset_in_span(span, gpu_va))
            .or_else(|| self.uma_staging?.resolve(gpu_va, size))
    }

    #[must_use]
    pub(crate) fn resolve_raw_stream(&self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        self.pooled_raw_uma
            .streams
            .get(&(gpu_va, size))
            .map(|span| offset_in_span(span, gpu_va))
            .or_else(|| self.uma_staging?.resolve(gpu_va, size))
    }

    #[must_use]
    pub(crate) fn resolve_raw_root_view(&self, gpu_va: u64) -> Option<(BufferHandle, u64, u64)> {
        self.pooled_raw_uma
            .root_views
            .get(&gpu_va)
            .map(|span| {
                let (buffer, offset) = offset_in_span(span, gpu_va);
                (buffer, offset, ROOT_VIEW_WINDOW_BYTES)
            })
            .or_else(|| self.uma_staging?.resolve_root_view(gpu_va))
    }
}

const _: () = assert!(TILE_BYTES.is_multiple_of(BUFFER_SYNC_PAGE_SIZE));
const _: () = assert!(ROOT_VIEW_WINDOW_BYTES.is_multiple_of(BUFFER_SYNC_PAGE_SIZE));

#[cfg(test)]
#[path = "tests_raw_uma_bindings.rs"]
mod tests;
