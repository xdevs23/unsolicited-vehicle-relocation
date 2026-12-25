// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::OnceInit;
use uvr_guest_mem::{GuestMemError, ReadableVmaMap, validate_range};
use uvr_runtime_core::{PhysicalPageStore, SubmitStage};

use crate::buffer_page_sync::subtract_page_ranges;
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel_with_workers, worker_count};
use crate::state::D3D12XInner;
use crate::submit_profile::SubmitProfile;
use crate::uma_read::{
    LiveUmaSource, map_page_store_read_err, probe_live_uma_region, read_host_uma_bounded,
    read_live_uma_bounded, read_live_uma_bounded_from_page_store,
};
use crate::uma_readable_run::probe_page_store_range;

const MIN_PARALLEL_PROBE_RANGES: usize = 64;

struct PageStoreSnapshot {
    map_version: u64,
    mapped: ReadableVmaMap,
    reserved: ReadableVmaMap,
    pinned_store: Option<Arc<dyn PhysicalPageStore>>,
}

#[derive(Clone)]
pub(crate) struct TitleMemorySnapshot {
    pub(crate) map_version: u64,
    pub(crate) mapped: ReadableVmaMap,
}

pub(crate) struct LiveUmaReadabilityMap<'a> {
    page_store: Option<&'a dyn PhysicalPageStore>,
    profile: &'a SubmitProfile,
    page_store_snapshot: Option<PageStoreSnapshot>,
    host_vma_map: OnceInit<Option<ReadableVmaMap>>,
    max_host_view_bytes: OnceInit<u64>,
}

impl<'a> LiveUmaReadabilityMap<'a> {
    pub(crate) fn snapshot(
        page_store: Option<&'a dyn PhysicalPageStore>,
        profile: &'a SubmitProfile,
    ) -> Result<Self, D3D12XError> {
        let mapped_ranges = match page_store {
            Some(store) => profile
                .time(SubmitStage::ReadabilitySnapshot, || {
                    store.snapshot_mapped_virtual_ranges()
                })
                .map_err(|err| map_page_store_read_err(0, &err))?,
            None => None,
        };
        let page_store_snapshot = mapped_ranges.map(|snapshot| {
            profile.count_xmem_snapshot();
            PageStoreSnapshot {
                map_version: snapshot.map_version,
                mapped: ReadableVmaMap::from_coalesced(snapshot.ranges),
                reserved: ReadableVmaMap::from_coalesced(snapshot.reserved_ranges),
                pinned_store: snapshot.pinned_store,
            }
        });
        Ok(Self {
            page_store,
            profile,
            page_store_snapshot,
            host_vma_map: OnceInit::new(),
            max_host_view_bytes: OnceInit::new(),
        })
    }

    pub(crate) fn limit_host_views(&self, max_bytes: u64) {
        let limit = self.max_host_view_bytes.get_or_init(|| max_bytes);
        debug_assert_eq!(*limit, max_bytes);
    }

    #[must_use]
    fn pinned_page_store(&self) -> Option<&Arc<dyn PhysicalPageStore>> {
        self.page_store_snapshot.as_ref()?.pinned_store.as_ref()
    }

    #[must_use]
    pub(crate) fn shared_page_store(
        &self,
        inner: &D3D12XInner,
    ) -> Option<Arc<dyn PhysicalPageStore>> {
        self.pinned_page_store()
            .map(Arc::clone)
            .or_else(|| inner.physical_page_store())
    }

    #[must_use]
    pub(crate) fn page_store(&self) -> Option<&dyn PhysicalPageStore> {
        self.pinned_page_store()
            .map(AsRef::as_ref)
            .or(self.page_store)
    }

    #[must_use]
    pub(crate) const fn profile(&self) -> &'a SubmitProfile {
        self.profile
    }

    #[must_use]
    pub(crate) fn map_version(&self) -> Option<u64> {
        self.page_store_snapshot
            .as_ref()
            .map(|snapshot| snapshot.map_version)
    }

    #[must_use]
    pub(crate) fn title_memory(&self) -> Option<TitleMemorySnapshot> {
        self.page_store_snapshot
            .as_ref()
            .map(|snapshot| TitleMemorySnapshot {
                map_version: snapshot.map_version,
                mapped: snapshot.mapped.clone(),
            })
    }

    #[must_use]
    pub(crate) fn page_store_map(&self) -> Option<&ReadableVmaMap> {
        self.page_store_snapshot
            .as_ref()
            .map(|snapshot| &snapshot.mapped)
    }

    #[must_use]
    pub(crate) fn page_store_reserved_map(&self) -> Option<&ReadableVmaMap> {
        self.page_store_snapshot
            .as_ref()
            .map(|snapshot| &snapshot.reserved)
    }

    #[must_use]
    pub(crate) fn host_vma_map(&self) -> Option<&ReadableVmaMap> {
        self.host_vma_map
            .get_or_init(|| {
                self.profile.count_proc_maps_snapshot();
                self.profile.time(
                    SubmitStage::ReadabilitySnapshot,
                    ReadableVmaMap::snapshot_current_process,
                )
            })
            .as_ref()
    }

    pub(crate) fn host_candidate_subranges(
        &self,
        start: u64,
        end: u64,
    ) -> Result<Vec<(u64, u64)>, D3D12XError> {
        let Some(snapshot) = &self.page_store_snapshot else {
            return Ok(vec![(start, end)]);
        };
        let len = end.saturating_sub(start);
        let mapped = snapshot.mapped.readable_subranges(start, len);
        let reserved = snapshot.reserved.readable_subranges(start, len);
        let holes = subtract_page_ranges(&reserved, &mapped);
        let mut unreadable_holes = Vec::new();
        for (hole_start, hole_end) in holes {
            if self.is_first_byte_unreadable(hole_start)? {
                unreadable_holes.push((hole_start, hole_end));
            }
        }
        let mut candidates = subtract_page_ranges(&[(start, end)], &unreadable_holes);
        candidates.retain(|&(s, e)| !snapshot.mapped.contains_range(s, e - s));
        Ok(candidates)
    }

    fn is_first_byte_unreadable(&self, start: u64) -> Result<bool, D3D12XError> {
        Ok(self.host_vma_map.get().is_none() && probe_live_uma_region(start, 1, None)?.is_none())
    }

    fn is_host_readable(&self, start: u64, end: u64) -> Result<bool, D3D12XError> {
        if self.is_first_byte_unreadable(start)? {
            return Ok(false);
        }
        if let Some(map) = self.host_vma_map() {
            return Ok(map.contains_range(start, end - start));
        }
        let len = usize::try_from(end - start).map_err(|_| D3D12XError::OutOfMemory)?;
        Ok(probe_live_uma_region(start, len, None)?.is_some())
    }

    fn exceeds_host_view_limit(&self, len_u64: u64) -> bool {
        self.max_host_view_bytes
            .get()
            .is_some_and(|&max| len_u64 > max)
    }

    pub(crate) fn classify_range(
        &self,
        addr: u64,
        len: usize,
    ) -> Result<Option<LiveUmaSource>, D3D12XError> {
        if len == 0 {
            return Ok(None);
        }
        match validate_range(addr, len) {
            Ok(_) => {}
            Err(GuestMemError::UnreadableMemory) => return Ok(None),
            Err(err) => return Err(D3D12XError::from(err)),
        }
        let len_u64 = u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory)?;
        let Some(end) = addr.checked_add(len_u64) else {
            return Ok(None);
        };
        let Some(mapped) = self.page_store_map() else {
            if let Some(store) = self.page_store
                && matches!(probe_page_store_range(store, addr, len)?, Some(true))
            {
                return Ok(Some(LiveUmaSource::PageStore));
            }
            if self.exceeds_host_view_limit(len_u64) {
                return Ok(None);
            }
            return Ok(self
                .is_host_readable(addr, end)?
                .then_some(LiveUmaSource::HostProcess));
        };
        if mapped.contains_range(addr, len_u64) {
            return Ok(Some(LiveUmaSource::PageStore));
        }
        if self.exceeds_host_view_limit(len_u64) {
            return Ok(None);
        }
        Ok(self
            .is_host_readable(addr, end)?
            .then_some(LiveUmaSource::HostProcess))
    }

    pub(crate) fn read_bounded(
        &self,
        addr: u64,
        max_len: usize,
    ) -> Result<Option<Vec<u8>>, D3D12XError> {
        let Some(mapped) = self.page_store_map() else {
            return read_live_uma_bounded(addr, max_len, self.page_store());
        };
        if addr == 0 || max_len == 0 {
            return Ok(None);
        }
        let max_len_u64 = u64::try_from(max_len).map_err(|_| D3D12XError::OutOfMemory)?;
        if mapped.contains_range(addr, 1) {
            let Some(store) = self.page_store() else {
                return Ok(None);
            };
            let len = mapped
                .readable_subranges(addr, max_len_u64)
                .first()
                .filter(|&&(s, e)| s == addr && e > addr)
                .and_then(|&(s, e)| usize::try_from(e - s).ok())
                .unwrap_or(0)
                .min(max_len);
            return if len == 0 {
                Ok(None)
            } else {
                read_live_uma_bounded_from_page_store(store, addr, len)
            };
        }
        read_host_uma_bounded(addr, max_len)
    }
}

pub(crate) fn classify_live_uma_ranges<T, F>(
    items: &[T],
    readability: &LiveUmaReadabilityMap<'_>,
    range_of: F,
) -> Result<Vec<Option<LiveUmaSource>>, D3D12XError>
where
    T: Sync,
    F: Fn(&T) -> (u64, usize) + Sync,
{
    let classify_chunk = |chunk: &&[T]| {
        chunk
            .iter()
            .map(|item| {
                let (addr, len) = range_of(item);
                readability.classify_range(addr, len)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    readability.profile.time_excluding(
        SubmitStage::Probe,
        &[SubmitStage::ReadabilitySnapshot],
        || {
            if items.len() < MIN_PARALLEL_PROBE_RANGES {
                return classify_chunk(&items);
            }
            let workers = worker_count();
            let chunks: Vec<&[T]> = items.chunks(items.len().div_ceil(workers.get())).collect();
            let chunk_results = run_indexed_parallel_with_workers(&chunks, workers, |chunk| {
                let snap_before =
                    SubmitProfile::local_stage_nanos(SubmitStage::ReadabilitySnapshot);
                let out = classify_chunk(chunk)?;
                let snap_delta = SubmitProfile::local_stage_nanos(SubmitStage::ReadabilitySnapshot)
                    .saturating_sub(snap_before);
                Ok((out, snap_delta))
            })?;
            let mut out = Vec::with_capacity(items.len());
            let mut worker_snap_nanos = 0u64;
            for (chunk_out, snap_delta) in chunk_results {
                out.extend(chunk_out);
                worker_snap_nanos = worker_snap_nanos.saturating_add(snap_delta);
            }
            SubmitProfile::add_local_excluded_nanos(
                SubmitStage::ReadabilitySnapshot,
                worker_snap_nanos,
            );
            Ok(out)
        },
    )
}

pub(crate) fn probe_live_uma_ranges<T, F>(
    items: &[T],
    readability: &LiveUmaReadabilityMap<'_>,
    range_of: F,
) -> Result<Vec<bool>, D3D12XError>
where
    T: Sync,
    F: Fn(&T) -> (u64, usize) + Sync,
{
    Ok(classify_live_uma_ranges(items, readability, range_of)?
        .into_iter()
        .map(|source| source.is_some())
        .collect())
}

#[cfg(test)]
#[path = "tests_uma_readability.rs"]
mod tests;
