// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use uvr_runtime_core::{CarrierHost, MemoryProtect};

use crate::abi::{
    PageGranule, align_down, align_up, memory_protect_to_linux_prot, memory_protect_to_win32,
};
use crate::arena_protect::protect_non_reserved_range;
pub(crate) use crate::arena_region::{
    HeapAllocation, PageState, PlaceholderRegion, VirtualAllocParams, VirtualRegion,
    release_reservation_or_log,
};
use crate::error::XmemError;
use crate::slab::{PageIoTarget, PhysicalSlabPool};
use crate::sys::{
    VaReservation, discard_va, host_page_size, map_anonymous_fixed, release_va, reserve_va_aligned,
};

pub struct XMemArena {
    pub(crate) slabs: PhysicalSlabPool,
    pub(crate) regions: BTreeMap<u64, VirtualRegion>,
    pub(crate) heap_allocs: BTreeMap<u64, HeapAllocation>,
    pub(crate) placeholders: BTreeMap<u64, PlaceholderRegion>,
    pub(crate) carrier_host: Option<Arc<dyn CarrierHost>>,
    pub(crate) reserved_virtual_bytes: u64,
    pub(crate) committed_virtual_bytes: u64,
    pub(crate) active_mappings: u64,
}

impl XMemArena {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slabs: PhysicalSlabPool::new(),
            regions: BTreeMap::new(),
            heap_allocs: BTreeMap::new(),
            placeholders: BTreeMap::new(),
            carrier_host: None,
            reserved_virtual_bytes: 0,
            committed_virtual_bytes: 0,
            active_mappings: 0,
        }
    }

    pub fn set_carrier_host(&mut self, host: Arc<dyn CarrierHost>) {
        self.carrier_host = Some(host);
    }

    pub fn resolve_page_io_targets(&self, pfns: &[u64]) -> Result<Vec<PageIoTarget>, XmemError> {
        self.slabs.resolve_page_io_targets(pfns)
    }

    pub(crate) fn region_base_containing(&self, address: u64) -> Option<u64> {
        let (&base, region) = self.regions.range(..=address).next_back()?;
        region.contains(address).then_some(base)
    }

    fn page_range_for(region: &VirtualRegion, address: u64, size: u64) -> Option<(usize, usize)> {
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
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(usable_size);
        Ok(inserted_base)
    }

    pub fn reserve_with_granule(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
        params: VirtualAllocParams,
    ) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let step_bytes = params.granule.bytes().max(host_page_size()?);
        let aligned_size = align_up(size, step_bytes).ok_or(XmemError::OutOfMemory)?;
        let pages = Self::allocate_reserved_pages(aligned_size, step_bytes)?;
        let reservation = reserve_va_aligned(
            self.carrier_host.as_deref(),
            preferred_base,
            aligned_size,
            step_bytes,
        )?;
        match self.insert_region(reservation, step_bytes, params, pages) {
            Ok(base) => Ok(base),
            Err(err) => {
                release_reservation_or_log(
                    self.carrier_host.as_deref(),
                    reservation,
                    "duplicate reservation cleanup",
                );
                Err(err)
            }
        }
    }

    pub fn reserve_default(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<u64, XmemError> {
        self.reserve_with_granule(
            preferred_base,
            size,
            VirtualAllocParams {
                granule: PageGranule::Size64KiB,
                protect: protection,
                raw_protect: memory_protect_to_win32(protection),
                is_physical: false,
            },
        )
    }

    pub fn reserve_and_commit(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
        params: VirtualAllocParams,
        commit: bool,
    ) -> Result<u64, XmemError> {
        let base = self.reserve_with_granule(preferred_base, size, params)?;
        if commit
            && let Err(err) = self.commit_range(base, size, params.protect, params.raw_protect)
        {
            if let Err(rel_err) = self.release_region(base, 0) {
                eprintln!("uvr-hle-xmem: rollback release failed: {rel_err}");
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
                    };
                }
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

    pub fn reset_range(&mut self, address: u64, size: u64) -> Result<(), XmemError> {
        let base = self
            .region_base_containing(address)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let region = self
            .regions
            .get(&base)
            .ok_or(XmemError::UnmappedRegion { address, size })?;
        let (start_idx, end_idx) = Self::page_range_for(region, address, size)
            .ok_or(XmemError::InvalidAddress { address })?;
        let mut idx = start_idx;
        while idx < end_idx {
            if !matches!(region.pages[idx], PageState::Committed { .. }) {
                idx += 1;
                continue;
            }
            let mut run_end = idx + 1;
            while run_end < end_idx && matches!(region.pages[run_end], PageState::Committed { .. })
            {
                run_end += 1;
            }
            let (run_va, run_len) = region.run_bounds(idx, run_end)?;
            discard_va(run_va, run_len)?;
            idx = run_end;
        }
        Ok(())
    }

    pub fn release_region(&mut self, address: u64, expected_size: u64) -> Result<(), XmemError> {
        let reservation = {
            let region = self
                .regions
                .get(&address)
                .ok_or(XmemError::UnmappedRegion {
                    address,
                    size: expected_size,
                })?;
            if expected_size != 0 && expected_size != region.reservation.usable_size {
                return Err(XmemError::InvalidArgument);
            }
            region.reservation
        };
        release_va(
            self.carrier_host.as_deref(),
            reservation.raw_base,
            reservation.raw_size,
            reservation.backing,
        )?;
        let region = self
            .regions
            .remove(&address)
            .ok_or(XmemError::UnmappedRegion {
                address,
                size: expected_size,
            })?;
        let step = region.step_bytes;
        for page in region.pages {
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
                    self.slabs.release_mapping(pfn);
                }
            }
        }
        self.reserved_virtual_bytes = self
            .reserved_virtual_bytes
            .saturating_sub(region.reservation.usable_size);
        Ok(())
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
        let region_bases: Vec<u64> = self.regions.keys().copied().collect();
        for base in region_bases {
            if let Err(err) = self.release_region(base, 0) {
                eprintln!("uvr-hle-xmem: drop failed to release region 0x{base:016x}: {err}");
            }
        }
        let heap_bases: Vec<u64> = self.heap_allocs.keys().copied().collect();
        for base in heap_bases {
            if let Err(err) = self.free_heap(base) {
                eprintln!("uvr-hle-xmem: drop failed to free heap block 0x{base:016x}: {err}");
            }
        }
        let placeholder_bases: Vec<u64> = self.placeholders.keys().copied().collect();
        for base in placeholder_bases {
            if let Err(err) = self.release_placeholder(base) {
                eprintln!("uvr-hle-xmem: drop failed to release placeholder 0x{base:016x}: {err}");
            }
        }
    }
}
