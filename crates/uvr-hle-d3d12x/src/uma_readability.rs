// SPDX-License-Identifier: MIT

use uvr_actor::OnceInit;
use uvr_guest_mem::{GuestMemError, ReadableVmaMap, validate_range};
use uvr_runtime_core::{PhysicalPageStore, SubmitStage};

use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel_with_workers, worker_count};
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
}

pub(crate) struct LiveUmaReadabilityMap<'a> {
    page_store: Option<&'a dyn PhysicalPageStore>,
    profile: &'a SubmitProfile,
    page_store_snapshot: Option<PageStoreSnapshot>,
    host_vma_map: OnceInit<Option<ReadableVmaMap>>,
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
            }
        });
        Ok(Self {
            page_store,
            profile,
            page_store_snapshot,
            host_vma_map: OnceInit::new(),
        })
    }

    #[must_use]
    pub(crate) const fn page_store(&self) -> Option<&'a dyn PhysicalPageStore> {
        self.page_store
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

    fn is_host_readable(&self, start: u64, end: u64) -> Result<bool, D3D12XError> {
        if let Some(map) = self.host_vma_map() {
            return Ok(map.contains_range(start, end - start));
        }
        let len = usize::try_from(end - start).map_err(|_| D3D12XError::OutOfMemory)?;
        Ok(probe_live_uma_region(start, len, None)?.is_some())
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
            return Ok(self
                .is_host_readable(addr, end)?
                .then_some(LiveUmaSource::HostProcess));
        };
        if mapped.contains_range(addr, len_u64) {
            return Ok(Some(LiveUmaSource::PageStore));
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
        let prefix_len = |map: &ReadableVmaMap| {
            map.readable_subranges(addr, max_len_u64)
                .first()
                .filter(|&&(s, e)| s == addr && e > addr)
                .and_then(|&(s, e)| usize::try_from(e - s).ok())
                .unwrap_or(0)
                .min(max_len)
        };
        if mapped.contains_range(addr, 1) {
            let Some(store) = self.page_store() else {
                return Ok(None);
            };
            let len = prefix_len(mapped);
            return if len == 0 {
                Ok(None)
            } else {
                read_live_uma_bounded_from_page_store(store, addr, len)
            };
        }
        if let Some(host_map) = self.host_vma_map() {
            let len = prefix_len(host_map);
            return if len == 0 {
                Ok(None)
            } else {
                read_host_uma_bounded(addr, len)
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
