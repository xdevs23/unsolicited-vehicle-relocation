// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use uvr_runtime_core::MemoryProtect;

use crate::abi::{align_down, align_up, memory_protect_to_linux_prot};
use crate::arena_protect::protect_non_reserved_range;
pub(crate) use crate::arena_region::{
    HeapAllocation, PageState, PlaceholderRegion, VirtualAllocParams, VirtualRegion,
    release_reservation_or_log,
};
use crate::error::XmemError;
use crate::mapped_intervals::MappedIntervalMap;
use crate::phys_read_plan::FileBackedPages;
use crate::slab::{PageIoTarget, PhysicalSlabPool};
use crate::sys::{VaBacking, VaReservation, map_anonymous_fixed};
use crate::write_log::{ExternalWriteLog, MappedPfnIndex};

pub struct XMemArena {
    pub(crate) slabs: PhysicalSlabPool,
    pub(crate) regions: BTreeMap<u64, VirtualRegion>,
    pub(crate) heap_allocs: BTreeMap<u64, HeapAllocation>,
    pub(crate) placeholders: BTreeMap<u64, PlaceholderRegion>,
    pub(crate) mapped_pfn_index: MappedPfnIndex,
    pub(crate) mapped_intervals: MappedIntervalMap,
    pub(crate) file_pages: FileBackedPages,
    pub(crate) external_write_log: ExternalWriteLog,
    pub(crate) reserved_virtual_bytes: u64,
    pub(crate) committed_virtual_bytes: u64,
    pub(crate) active_mappings: u64,
    pub(crate) same_pfn_skipped_pages: u64,
}

impl XMemArena {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slabs: PhysicalSlabPool::new(),
            regions: BTreeMap::new(),
            heap_allocs: BTreeMap::new(),
            placeholders: BTreeMap::new(),
            mapped_pfn_index: MappedPfnIndex::new(),
            mapped_intervals: MappedIntervalMap::new(),
            file_pages: FileBackedPages::new(),
            external_write_log: ExternalWriteLog::new(),
            reserved_virtual_bytes: 0,
            committed_virtual_bytes: 0,
            active_mappings: 0,
            same_pfn_skipped_pages: 0,
        }
    }

    pub fn resolve_page_io_targets(&self, pfns: &[u64]) -> Result<Vec<PageIoTarget>, XmemError> {
        self.slabs.resolve_page_io_targets(pfns)
    }

    pub(crate) fn region_base_containing(&self, address: u64) -> Option<u64> {
        let (&base, region) = self.regions.range(..=address).next_back()?;
        region.contains(address).then_some(base)
    }

    pub(crate) fn page_range_for(
        region: &VirtualRegion,
        address: u64,
        size: u64,
    ) -> Option<(usize, usize)> {
        if size == 0 || !region.contains(address) {
            return None;
        }
        let end_addr = address.checked_add(size)?;
        if end_addr > region.end() {
            return None;
        }
        let rel_start = align_down(address - region.base(), region.step_bytes);
        let rel_end = align_up(end_addr - region.base(), region.step_bytes)?;
        let start_idx = usize::try_from(rel_start / region.step_bytes).ok()?;
        let end_idx = usize::try_from(rel_end / region.step_bytes).ok()?;
        if end_idx > region.pages.len() || start_idx >= end_idx {
            return None;
        }
        Some((start_idx, end_idx))
    }

    pub(crate) fn allocate_reserved_pages(
        aligned_size: u64,
        step_bytes: u64,
    ) -> Result<Vec<PageState>, XmemError> {
        let page_count =
            usize::try_from(aligned_size / step_bytes).map_err(|_| XmemError::OutOfMemory)?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(page_count)
            .map_err(XmemError::AllocationCapacity)?;
        pages.resize(page_count, PageState::Reserved);
        Ok(pages)
    }

    pub(crate) fn range_overlaps_regions_or_heaps(&self, start: u64, end: u64) -> bool {
        self.region_base_containing(start).is_some()
            || self.heap_base_containing(start).is_some()
            || self.regions.range(start..end).next().is_some()
            || self.heap_allocs.range(start..end).next().is_some()
    }

    pub(crate) fn range_overlaps_any(&self, start: u64, end: u64) -> bool {
        self.range_overlaps_regions_or_heaps(start, end)
            || self.range_overlaps_placeholders(start, end)
    }

    pub(crate) fn insert_region(
        &mut self,
        reservation: VaReservation,
        step_bytes: u64,
        params: VirtualAllocParams,
        pages: Vec<PageState>,
    ) -> Result<u64, XmemError> {
        let base = reservation.aligned_base;
        let usable_size = reservation.usable_size;
        let end = base
            .checked_add(usable_size)
            .ok_or(XmemError::OutOfMemory)?;
        if self.range_overlaps_any(base, end) {
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let Entry::Vacant(slot) = self.regions.entry(base) else {
            return Err(XmemError::DuplicateAddress { address: base });
        };
        let region = VirtualRegion {
            reservation,
            granule: params.granule,
            step_bytes,
            allocation_protect: params.raw_protect,
            allocation_memory_protect: params.protect,
            is_physical: params.is_physical,
            pages,
        };
        let inserted_base = slot.insert(region).base();
        self.mapped_intervals.insert_reserved(base, end);
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(usable_size);
        Ok(inserted_base)
    }

    pub(crate) fn record_region_and_maybe_commit(
        &mut self,
        reservation: VaReservation,
        step_bytes: u64,
        size: u64,
        params: VirtualAllocParams,
        pages: Vec<PageState>,
        do_commit: bool,
    ) -> Result<u64, XmemError> {
        let base = self.insert_region(reservation, step_bytes, params, pages)?;
        if do_commit
            && let Err(err) = self.commit_range(base, size, params.protect, params.raw_protect)
        {
            if let Err(take_err) = self.take_region(base, 0) {
                eprintln!("uvr-hle-xmem: commit rollback metadata removal failed: {take_err}");
            }
            return Err(err);
        }
        Ok(base)
    }

    pub fn commit_range(
        &mut self,
        address: u64,
        size: u64,
        protect: MemoryProtect,
        raw_protect: u32,
    ) -> Result<(), XmemError> {
        let base = self
            .region_base_containing(address)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let linux_prot = memory_protect_to_linux_prot(protect, raw_protect);
        let region = self
            .regions
            .get_mut(&base)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let (start_idx, end_idx) = Self::page_range_for(region, address, size)
            .ok_or(XmemError::InvalidAddress { address })?;

        let mut idx = start_idx;
        while idx < end_idx {
            let is_reserved = matches!(region.pages[idx], PageState::Reserved);
            let mut run_end = idx + 1;
            while run_end < end_idx
                && matches!(region.pages[run_end], PageState::Reserved) == is_reserved
            {
                run_end += 1;
            }
            if is_reserved {
                let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                map_anonymous_fixed(run_va, run_len, linux_prot)?;
                for page in &mut region.pages[idx..run_end] {
                    *page = PageState::Committed {
                        protect,
                        raw_protect,
                        reset: false,
                    };
                }
                self.mapped_intervals
                    .refresh_region_pages(region, idx, run_end);
                self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(run_len);
            } else {
                protect_non_reserved_range(
                    &self.slabs,
                    region,
                    idx,
                    run_end,
                    protect,
                    raw_protect,
                    linux_prot,
                )?;
                self.mapped_intervals
                    .refresh_region_pages(region, idx, run_end);
            }
            idx = run_end;
        }
        Ok(())
    }

    pub fn protect_range(
        &mut self,
        address: u64,
        size: u64,
        protect: MemoryProtect,
        raw_protect: u32,
    ) -> Result<MemoryProtect, XmemError> {
        let base = self
            .region_base_containing(address)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let linux_prot = memory_protect_to_linux_prot(protect, raw_protect);
        let region = self
            .regions
            .get_mut(&base)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let (start_idx, end_idx) = Self::page_range_for(region, address, size)
            .ok_or(XmemError::InvalidAddress { address })?;

        for idx in start_idx..end_idx {
            if matches!(region.pages[idx], PageState::Reserved) {
                let page_va = region
                    .page_va(idx)
                    .ok_or(XmemError::InvalidAddress { address })?;
                return Err(XmemError::InvalidAddress { address: page_va });
            }
        }

        let previous = region.pages[start_idx].query_fields().3;
        protect_non_reserved_range(
            &self.slabs,
            region,
            start_idx,
            end_idx,
            protect,
            raw_protect,
            linux_prot,
        )?;
        self.mapped_intervals
            .refresh_region_pages(region, start_idx, end_idx);
        Ok(previous)
    }

    pub fn commit_or_protect(
        &mut self,
        address: u64,
        size: u64,
        protect: MemoryProtect,
        raw_protect: u32,
    ) -> Result<(), XmemError> {
        if self.is_range_committed(address, size) {
            self.protect_range(address, size, protect, raw_protect)
                .map(|_| ())
        } else {
            self.commit_range(address, size, protect, raw_protect)
        }
    }

    pub(crate) fn take_region(
        &mut self,
        address: u64,
        expected_size: u64,
    ) -> Result<VirtualRegion, XmemError> {
        let valid_size = {
            let region = self
                .regions
                .get(&address)
                .ok_or(XmemError::UnmappedRegion {
                    address,
                    size: expected_size,
                })?;
            expected_size == 0 || expected_size == region.reservation.usable_size
        };
        if !valid_size {
            return Err(XmemError::InvalidArgument);
        }
        let region = self
            .regions
            .remove(&address)
            .ok_or(XmemError::UnmappedRegion {
                address,
                size: expected_size,
            })?;
        let step = region.step_bytes;
        self.mapped_intervals.remove(region.base(), region.end());
        self.mapped_intervals
            .remove_reserved(region.base(), region.end());
        self.external_write_log.begin_batch();
        for (idx, &page) in region.pages.iter().enumerate() {
            match page {
                PageState::Reserved => {}
                PageState::Committed { .. } => {
                    self.committed_virtual_bytes =
                        self.committed_virtual_bytes.saturating_sub(step);
                }
                PageState::MappedPhysical { pfn, .. } => {
                    self.committed_virtual_bytes =
                        self.committed_virtual_bytes.saturating_sub(step);
                    self.active_mappings = self.active_mappings.saturating_sub(1);
                    if let Some(page_va) = region.page_va(idx) {
                        self.untrack_mapped_pfn(pfn, page_va);
                    }
                }
            }
        }
        self.external_write_log.finish_batch();
        self.reserved_virtual_bytes = self
            .reserved_virtual_bytes
            .saturating_sub(region.reservation.usable_size);
        Ok(region)
    }

    pub(crate) fn replace_page_state(
        &mut self,
        base: u64,
        idx: usize,
        step: u64,
        previous: PageState,
        next: PageState,
    ) -> Result<(), XmemError> {
        let region = self
            .regions
            .get_mut(&base)
            .ok_or(XmemError::InvalidAddress { address: base })?;
        let page_va = region
            .page_va(idx)
            .ok_or(XmemError::InvalidAddress { address: base })?;
        let slot = region
            .pages
            .get_mut(idx)
            .ok_or(XmemError::InvalidAddress { address: base })?;
        *slot = next;
        self.mapped_intervals
            .refresh_region_pages(region, idx, idx + 1);
        self.update_mapped_pfn_index(page_va, step, previous, next);
        match previous {
            PageState::Reserved => {}
            PageState::Committed { .. } => {
                self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_sub(step);
            }
            PageState::MappedPhysical { pfn: old_pfn, .. } => {
                self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_sub(step);
                self.active_mappings = self.active_mappings.saturating_sub(1);
                self.slabs.release_mapping(old_pfn);
            }
        }
        match next {
            PageState::Reserved => {}
            PageState::Committed { .. } => {
                self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(step);
            }
            PageState::MappedPhysical { .. } => {
                self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(step);
                self.active_mappings = self.active_mappings.saturating_add(1);
            }
        }
        Ok(())
    }

    pub(crate) fn finish_release_mappings(&mut self, pfns: &[u64]) {
        for &pfn in pfns {
            self.slabs.release_mapping(pfn);
        }
    }

    pub(crate) fn restore_region(&mut self, region: VirtualRegion) {
        let base = region.base();
        let usable_size = region.reservation.usable_size;
        let step = region.step_bytes;
        self.mapped_intervals.insert_reserved(base, region.end());
        self.mapped_intervals
            .refresh_region_pages(&region, 0, region.pages.len());
        self.external_write_log.begin_batch();
        for (idx, &page) in region.pages.iter().enumerate() {
            match page {
                PageState::Reserved => {}
                PageState::Committed { .. } => {
                    self.committed_virtual_bytes =
                        self.committed_virtual_bytes.saturating_add(step);
                }
                PageState::MappedPhysical { pfn, .. } => {
                    self.committed_virtual_bytes =
                        self.committed_virtual_bytes.saturating_add(step);
                    self.active_mappings = self.active_mappings.saturating_add(1);
                    if let Some(page_va) = region.page_va(idx) {
                        self.track_mapped_pfn(pfn, page_va, step);
                    }
                }
            }
        }
        self.external_write_log.finish_batch();
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(usable_size);
        if self.regions.insert(base, region).is_some() {
            eprintln!("uvr-hle-xmem: region rollback overwrote entry at 0x{base:016x}");
        }
    }

    pub(crate) fn drain_all_reservations(&mut self) -> Vec<VaReservation> {
        let mut reservations = Vec::with_capacity(
            self.regions.len() + self.heap_allocs.len() + self.placeholders.len(),
        );
        let regions = std::mem::take(&mut self.regions);
        for (_, region) in regions {
            for page in region.pages {
                if let PageState::MappedPhysical { pfn, .. } = page {
                    self.slabs.release_mapping(pfn);
                }
            }
            reservations.push(region.reservation);
        }
        let heaps = std::mem::take(&mut self.heap_allocs);
        for (_, alloc) in heaps {
            reservations.push(alloc.reservation);
        }
        let placeholders = std::mem::take(&mut self.placeholders);
        for (_, placeholder) in placeholders {
            reservations.push(VaReservation {
                raw_base: placeholder.base,
                raw_size: placeholder.size,
                aligned_base: placeholder.base,
                usable_size: placeholder.size,
                backing: placeholder.backing,
            });
        }
        self.mapped_pfn_index.clear();
        self.mapped_intervals.clear();
        self.file_pages.clear();
        self.reserved_virtual_bytes = 0;
        self.committed_virtual_bytes = 0;
        self.active_mappings = 0;
        reservations
    }

    #[must_use]
    pub fn is_range_committed(&self, address: u64, size: u64) -> bool {
        let Some(base) = self.region_base_containing(address) else {
            return false;
        };
        let Some(region) = self.regions.get(&base) else {
            return false;
        };
        let Some((start_idx, end_idx)) = Self::page_range_for(region, address, size) else {
            return false;
        };
        region.pages[start_idx..end_idx]
            .iter()
            .all(|page| !matches!(page, PageState::Reserved))
    }
}

impl Drop for XMemArena {
    fn drop(&mut self) {
        for reservation in self.drain_all_reservations() {
            if reservation.backing == VaBacking::Mmap {
                release_reservation_or_log(None, reservation, "arena drop cleanup");
            } else {
                eprintln!(
                    "uvr-hle-xmem: carrier reservation at 0x{:016x} dropped without calling-thread drain",
                    reservation.raw_base
                );
            }
        }
    }
}
