// SPDX-License-Identifier: MIT

use std::collections::btree_map::Entry;

use crate::abi::{PageGranule, align_up};
use crate::arena::{PlaceholderRegion, VirtualAllocParams, XMemArena, release_reservation_or_log};
use crate::error::XmemError;
use crate::sys::{
    VaBacking, host_page_size, release_va, replace_va_placeholder, reserve_va_placeholder,
};

impl XMemArena {
    pub(crate) fn placeholder_base_containing(&self, address: u64) -> Option<u64> {
        let (&base, placeholder) = self.placeholders.range(..=address).next_back()?;
        placeholder.contains(address).then_some(base)
    }

    pub(crate) fn range_overlaps_placeholders(&self, start: u64, end: u64) -> bool {
        self.placeholder_base_containing(start).is_some()
            || self.placeholders.range(start..end).next().is_some()
    }

    fn apply_placeholder_split(
        &mut self,
        placeholder: PlaceholderRegion,
        start: u64,
        end: u64,
    ) -> Result<(Option<PlaceholderRegion>, Option<PlaceholderRegion>), XmemError> {
        let removed = self.placeholders.remove(&placeholder.base);
        if removed.is_none() {
            return Err(XmemError::InvalidArgument);
        }
        let (left, right) = placeholder.split_excluding(start, end);
        if let Some(sub) = left
            && self.placeholders.insert(sub.base, sub).is_some()
        {
            return Err(XmemError::DuplicateAddress { address: sub.base });
        }
        if let Some(sub) = right
            && self.placeholders.insert(sub.base, sub).is_some()
        {
            return Err(XmemError::DuplicateAddress { address: sub.base });
        }
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(end - start);
        Ok((left, right))
    }

    fn restore_placeholder_split(
        &mut self,
        original: PlaceholderRegion,
        left: Option<PlaceholderRegion>,
        right: Option<PlaceholderRegion>,
        replaced_size: u64,
    ) {
        if let Some(sub) = left
            && self.placeholders.remove(&sub.base).is_none()
        {
            eprintln!(
                "uvr-hle-xmem: rollback missing left placeholder 0x{:016x}",
                sub.base
            );
        }
        if let Some(sub) = right
            && self.placeholders.remove(&sub.base).is_none()
        {
            eprintln!(
                "uvr-hle-xmem: rollback missing right placeholder 0x{:016x}",
                sub.base
            );
        }
        if self.placeholders.insert(original.base, original).is_some() {
            eprintln!(
                "uvr-hle-xmem: rollback overwritten placeholder 0x{:016x}",
                original.base
            );
        }
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(replaced_size);
    }

    pub fn reserve_placeholder(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
    ) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let align = PageGranule::Size64KiB.bytes().max(host_page_size()?);
        let aligned_size = align_up(size, align).ok_or(XmemError::OutOfMemory)?;
        if let Some(addr) = preferred_base {
            if !addr.is_multiple_of(align) {
                return Err(XmemError::InvalidArgument);
            }
            let end = addr
                .checked_add(aligned_size)
                .ok_or(XmemError::OutOfMemory)?;
            if self.range_overlaps_any(addr, end) {
                return Err(XmemError::PreferredAddressUnavailable { address: addr });
            }
        }
        let reservation =
            reserve_va_placeholder(self.carrier_host.as_deref(), preferred_base, aligned_size)?;
        let base = reservation.aligned_base;
        let usable_size = reservation.usable_size;
        if reservation.raw_base != base || reservation.raw_size != usable_size {
            release_reservation_or_log(
                self.carrier_host.as_deref(),
                reservation,
                "untrimmed placeholder cleanup",
            );
            return Err(XmemError::OutOfMemory);
        }
        let Some(end) = base.checked_add(usable_size) else {
            release_reservation_or_log(
                self.carrier_host.as_deref(),
                reservation,
                "overflow placeholder cleanup",
            );
            return Err(XmemError::OutOfMemory);
        };
        if self.range_overlaps_any(base, end) {
            release_reservation_or_log(
                self.carrier_host.as_deref(),
                reservation,
                "overlapping placeholder cleanup",
            );
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let carrier = self.carrier_host.clone();
        let Entry::Vacant(slot) = self.placeholders.entry(base) else {
            release_reservation_or_log(
                carrier.as_deref(),
                reservation,
                "duplicate placeholder cleanup",
            );
            return Err(XmemError::DuplicateAddress { address: base });
        };
        let inserted_base = slot
            .insert(PlaceholderRegion {
                base,
                size: usable_size,
                backing: reservation.backing,
            })
            .base;
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(usable_size);
        Ok(inserted_base)
    }

    pub fn replace_placeholder(
        &mut self,
        base: u64,
        size: u64,
        params: VirtualAllocParams,
        commit: bool,
    ) -> Result<u64, XmemError> {
        if base == 0 || size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let step_bytes = params.granule.bytes().max(host_page_size()?);
        if !base.is_multiple_of(step_bytes) {
            return Err(XmemError::InvalidArgument);
        }
        let aligned_size = align_up(size, step_bytes).ok_or(XmemError::OutOfMemory)?;
        let end = base
            .checked_add(aligned_size)
            .ok_or(XmemError::OutOfMemory)?;
        let Some(placeholder_base) = self.placeholder_base_containing(base) else {
            return Err(XmemError::InvalidArgument);
        };
        let Some(&placeholder) = self.placeholders.get(&placeholder_base) else {
            return Err(XmemError::InvalidArgument);
        };
        if !placeholder.contains_range(base, end) {
            return Err(XmemError::InvalidArgument);
        }
        if self.range_overlaps_regions_or_heaps(base, end) {
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let pages = Self::allocate_reserved_pages(aligned_size, step_bytes)?;
        let carrier = (placeholder.backing == VaBacking::Carrier)
            .then_some(self.carrier_host.as_deref())
            .flatten();
        let reservation = replace_va_placeholder(carrier, base, aligned_size)?;
        let (left, right) = self.apply_placeholder_split(placeholder, base, end)?;
        let inserted_base = match self.insert_region(reservation, step_bytes, params, pages) {
            Ok(inserted_base) => inserted_base,
            Err(err) => {
                self.restore_placeholder_split(placeholder, left, right, aligned_size);
                return Err(err);
            }
        };
        if commit
            && let Err(err) =
                self.commit_range(inserted_base, size, params.protect, params.raw_protect)
        {
            if let Err(rel_err) = self.release_region(inserted_base, 0) {
                eprintln!("uvr-hle-xmem: rollback release failed: {rel_err}");
            }
            return Err(err);
        }
        Ok(inserted_base)
    }

    pub fn release_placeholder(&mut self, address: u64) -> Result<bool, XmemError> {
        let Some(&placeholder) = self.placeholders.get(&address) else {
            return Ok(false);
        };
        release_va(
            self.carrier_host.as_deref(),
            placeholder.base,
            placeholder.size,
            placeholder.backing,
        )?;
        if self.placeholders.remove(&address).is_none() {
            return Ok(false);
        }
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(placeholder.size);
        Ok(true)
    }
}
