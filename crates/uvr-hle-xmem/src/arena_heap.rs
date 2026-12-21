// SPDX-License-Identifier: MIT

use std::collections::btree_map::Entry;

use crate::abi::{XAllocAttributes, align_up};
use crate::arena::{HeapAllocation, XMemArena, release_reservation_or_log};
use crate::error::XmemError;
use crate::sys::{allocate_heap_va, host_page_size, release_va};

impl XMemArena {
    pub(crate) fn heap_base_containing(&self, address: u64) -> Option<u64> {
        let (&base, alloc) = self.heap_allocs.range(..=address).next_back()?;
        let end = base.saturating_add(alloc.reservation.usable_size);
        (address >= base && address < end).then_some(base)
    }

    pub fn alloc_heap(&mut self, size: u64, attributes: u64) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let page_size = host_page_size()?;
        let attrs = XAllocAttributes::decode(attributes);
        let align = attrs.alignment.max(page_size);
        let alloc_size = align_up(size, page_size).ok_or(XmemError::OutOfMemory)?;
        let reservation = allocate_heap_va(
            self.carrier_host.as_deref(),
            alloc_size,
            align,
            attrs.zero_init,
        )?;
        let base = reservation.aligned_base;
        let Some(end) = base.checked_add(reservation.usable_size) else {
            release_reservation_or_log(
                self.carrier_host.as_deref(),
                reservation,
                "overflow heap cleanup",
            );
            return Err(XmemError::OutOfMemory);
        };
        if self.range_overlaps_any(base, end) {
            release_reservation_or_log(
                self.carrier_host.as_deref(),
                reservation,
                "duplicate heap cleanup",
            );
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let carrier = self.carrier_host.clone();
        let Entry::Vacant(slot) = self.heap_allocs.entry(base) else {
            release_reservation_or_log(carrier.as_deref(), reservation, "duplicate heap cleanup");
            return Err(XmemError::DuplicateAddress { address: base });
        };
        let inserted_base = slot
            .insert(HeapAllocation {
                reservation,
                reset: false,
            })
            .reservation
            .aligned_base;
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(alloc_size);
        self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_add(alloc_size);
        Ok(inserted_base)
    }

    pub fn free_heap(&mut self, address: u64) -> Result<bool, XmemError> {
        let Some(reservation) = self
            .heap_allocs
            .get(&address)
            .map(|alloc| alloc.reservation)
        else {
            return Ok(false);
        };
        release_va(
            self.carrier_host.as_deref(),
            reservation.raw_base,
            reservation.raw_size,
            reservation.backing,
        )?;
        if self.heap_allocs.remove(&address).is_none() {
            return Ok(false);
        }
        let size = reservation.usable_size;
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(size);
        self.committed_virtual_bytes = self.committed_virtual_bytes.saturating_sub(size);
        Ok(true)
    }

    pub fn free_heap_or_region(&mut self, address: u64) -> Result<(), XmemError> {
        if self.free_heap(address)? {
            return Ok(());
        }
        if self.release_placeholder(address)? {
            return Ok(());
        }
        self.release_region(address, 0)
    }
}
