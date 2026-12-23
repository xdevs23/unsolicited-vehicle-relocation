// SPDX-License-Identifier: MIT

use std::collections::btree_map::Entry;

use crate::arena::{HeapAllocation, PageState, PlaceholderRegion, VirtualRegion, XMemArena};
use crate::error::XmemError;
use crate::sys::VaReservation;

pub(crate) enum TakenRelease {
    Heap(HeapAllocation),
    Placeholder(PlaceholderRegion),
    Region(VirtualRegion),
}

impl TakenRelease {
    pub(crate) const fn reservation(&self) -> VaReservation {
        match self {
            Self::Heap(alloc) => alloc.reservation,
            Self::Placeholder(ph) => VaReservation {
                raw_base: ph.base,
                raw_size: ph.size,
                aligned_base: ph.base,
                usable_size: ph.size,
                backing: ph.backing,
            },
            Self::Region(region) => region.reservation,
        }
    }

    pub(crate) fn mapped_pfns(&self) -> Vec<u64> {
        let Self::Region(region) = self else {
            return Vec::new();
        };
        region
            .pages
            .iter()
            .filter_map(|page| match page {
                PageState::MappedPhysical { pfn, .. } => Some(*pfn),
                PageState::Reserved | PageState::Committed { .. } => None,
            })
            .collect()
    }
}

impl XMemArena {
    pub(crate) fn heap_base_containing(&self, address: u64) -> Option<u64> {
        let (&base, alloc) = self.heap_allocs.range(..=address).next_back()?;
        let end = base.saturating_add(alloc.reservation.usable_size);
        (address >= base && address < end).then_some(base)
    }

    pub(crate) fn record_heap(&mut self, reservation: VaReservation) -> Result<u64, XmemError> {
        let base = reservation.aligned_base;
        let alloc_size = reservation.usable_size;
        let end = base.checked_add(alloc_size).ok_or(XmemError::OutOfMemory)?;
        if self.range_overlaps_any(base, end) {
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let Entry::Vacant(slot) = self.heap_allocs.entry(base) else {
            return Err(XmemError::DuplicateAddress { address: base });
        };
        let inserted_base = slot
            .insert(HeapAllocation {
                reservation,
                reset: false,
            })
            .reservation
            .aligned_base;
        self.mapped_intervals.insert(base, end);
        self.mapped_intervals.insert_reserved(base, end);
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(alloc_size);
        self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(alloc_size);
        Ok(inserted_base)
    }

    pub(crate) fn take_heap(&mut self, address: u64) -> Option<HeapAllocation> {
        let alloc = self.heap_allocs.remove(&address)?;
        let size = alloc.reservation.usable_size;
        self.mapped_intervals
            .remove(address, address.saturating_add(size));
        self.mapped_intervals
            .remove_reserved(address, address.saturating_add(size));
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(size);
        self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_sub(size);
        Some(alloc)
    }

    pub(crate) fn restore_heap(&mut self, alloc: HeapAllocation) {
        let base = alloc.reservation.aligned_base;
        let size = alloc.reservation.usable_size;
        self.mapped_intervals
            .insert(base, base.saturating_add(size));
        self.mapped_intervals
            .insert_reserved(base, base.saturating_add(size));
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(size);
        self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(size);
        if self.heap_allocs.insert(base, alloc).is_some() {
            eprintln!("uvr-hle-xmem: heap rollback overwrote entry at 0x{base:016x}");
        }
    }

    pub(crate) fn take_heap_or_region(&mut self, address: u64) -> Result<TakenRelease, XmemError> {
        if let Some(alloc) = self.take_heap(address) {
            return Ok(TakenRelease::Heap(alloc));
        }
        if let Some(placeholder) = self.take_placeholder(address) {
            return Ok(TakenRelease::Placeholder(placeholder));
        }
        self.take_region(address, 0).map(TakenRelease::Region)
    }

    pub(crate) fn restore_taken_release(&mut self, taken: TakenRelease) {
        match taken {
            TakenRelease::Heap(alloc) => self.restore_heap(alloc),
            TakenRelease::Placeholder(placeholder) => self.restore_placeholder(placeholder),
            TakenRelease::Region(region) => self.restore_region(region),
        }
    }
}
