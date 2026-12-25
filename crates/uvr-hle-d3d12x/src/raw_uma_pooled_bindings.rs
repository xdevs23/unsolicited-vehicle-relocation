// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::ReadableVmaMap;

use super::{
    BoundSliceEntry, MAX_ROOT_VIEW_EXTENT_BYTES, ROOT_VIEW_MIN_HEADROOM_BYTES,
    ROOT_VIEW_WINDOW_BYTES, SliceCluster, build_slice_clusters, desired_root_view_bytes,
    span_satisfies_cluster_align,
};
use crate::error::D3D12XError;
use crate::queue_ops_draw::DrawTranslateCtx;
use crate::raw_uma_heap_buffers::{RawUmaHeapBufferPool, RawUmaHeapSpan};
use crate::state::evict_map_key;
use crate::uma_readability::{LiveUmaReadabilityMap, probe_live_uma_ranges};
use crate::va_map::GpuVaMap;

#[derive(Default)]
pub(crate) struct PooledRawUmaBindings {
    pub(super) descriptors: HashMap<(u64, u64), RawUmaHeapSpan>,
    pub(super) streams: HashMap<(u64, u64), RawUmaHeapSpan>,
    pub(super) root_views: HashMap<u64, PooledRootView>,
}

#[derive(Clone, Copy)]
pub(super) struct PooledRootView {
    span: RawUmaHeapSpan,
    byte_len: u64,
}

impl PooledRootView {
    const fn windowed(span: RawUmaHeapSpan) -> Self {
        Self {
            span,
            byte_len: ROOT_VIEW_WINDOW_BYTES,
        }
    }

    fn resolve(&self, gpu_va: u64) -> (BufferHandle, u64, u64) {
        let (buffer, offset) = offset_in_span(&self.span, gpu_va);
        (buffer, offset, self.byte_len)
    }
}

pub(crate) struct PooledRootWrite {
    pub(crate) buffer: BufferHandle,
    pub(crate) offset: u64,
    pub(crate) window_bytes: u64,
    pub(crate) reachable_bytes: u64,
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
            })
            .into_iter()
            .map(|(gpu_va, span)| (gpu_va, PooledRootView::windowed(span)))
            .collect(),
        }
    }

    pub(crate) fn extend_unsized_root_views(
        &mut self,
        unsized_views: &BTreeSet<u64>,
        title_memory: &ReadableVmaMap,
        va_map: Option<&GpuVaMap>,
        pool_upgrade: Option<(&RawUmaHeapBufferPool, u64)>,
    ) {
        for (&gpu_va, view) in &mut self.root_views {
            if !unsized_views.contains(&gpu_va) {
                continue;
            }
            let desired = desired_root_view_bytes(gpu_va, Some(title_memory), va_map);
            let min_headroom = desired.min(ROOT_VIEW_MIN_HEADROOM_BYTES);
            if let Some((pool, descriptor_align)) = pool_upgrade {
                let cur_remaining = view.span.byte_size - (gpu_va - view.span.base_va);
                if cur_remaining < min_headroom
                    && let Some(wider) = pool
                        .resolve_span(gpu_va, desired)
                        .or_else(|| pool.resolve_span(gpu_va, min_headroom))
                        .filter(|span| (gpu_va - span.base_va).is_multiple_of(descriptor_align))
                {
                    view.span = wider;
                }
            }
            let span_remaining = (view.span.byte_size - (gpu_va - view.span.base_va))
                .min(MAX_ROOT_VIEW_EXTENT_BYTES);
            let mapped_bytes = title_memory
                .readable_subranges(gpu_va, span_remaining)
                .first()
                .filter(|&&(start, _)| start == gpu_va)
                .map_or(0, |&(_, end)| end - gpu_va);
            let capped = mapped_bytes.min(desired);
            view.byte_len = view.byte_len.max(capped).min(MAX_ROOT_VIEW_EXTENT_BYTES);
        }
    }

    pub(crate) fn retain_live_buffers(&mut self, is_live: impl Fn(BufferHandle) -> bool) {
        self.descriptors.retain(|_, span| is_live(span.buffer));
        self.streams.retain(|_, span| is_live(span.buffer));
        self.root_views.retain(|_, view| is_live(view.span.buffer));
    }

    pub(crate) fn retain_readable(
        &mut self,
        readability: &LiveUmaReadabilityMap<'_>,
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
        let readable = probe_live_uma_ranges(&ranges, readability, |&range| range)?;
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
    pub(crate) fn resolve_root_write(&self, gpu_va: u64) -> Option<PooledRootWrite> {
        let (buffer, offset, reachable_bytes) = self.root_views.get(&gpu_va)?.resolve(gpu_va);
        Some(PooledRootWrite {
            buffer,
            offset,
            window_bytes: ROOT_VIEW_WINDOW_BYTES.min(reachable_bytes),
            reachable_bytes,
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
            .map(|(&gpu_va, view)| (view.span, gpu_va, view.byte_len))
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
            .map(|view| view.resolve(gpu_va))
            .or_else(|| self.uma_staging?.resolve_root_view(gpu_va))
    }
}
