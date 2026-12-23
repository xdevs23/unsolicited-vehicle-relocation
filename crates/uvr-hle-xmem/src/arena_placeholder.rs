// SPDX-License-Identifier: MIT

use std::collections::btree_map::Entry;

use crate::arena::{PlaceholderRegion, XMemArena};
use crate::error::XmemError;
use crate::sys::VaReservation;

#[derive(Clone, Copy)]
pub(crate) struct ClaimedPlaceholderSplit {
    pub(crate) original: PlaceholderRegion,
    pub(crate) left: Option<PlaceholderRegion>,
    pub(crate) right: Option<PlaceholderRegion>,
    pub(crate) replaced_size: u64,
}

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
        self.mapped_intervals.remove_reserved(start, end);
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(end - start);
        Ok((left, right))
    }

    pub(crate) fn restore_placeholder_split(&mut self, split: ClaimedPlaceholderSplit) {
        if let Some(sub) = split.left
            && self.placeholders.remove(&sub.base).is_none()
        {
            eprintln!(
                "uvr-hle-xmem: rollback missing left placeholder 0x{:016x}",
                sub.base
            );
        }
        if let Some(sub) = split.right
            && self.placeholders.remove(&sub.base).is_none()
        {
            eprintln!(
                "uvr-hle-xmem: rollback missing right placeholder 0x{:016x}",
                sub.base
            );
        }
        if self
            .placeholders
            .insert(split.original.base, split.original)
            .is_some()
        {
            eprintln!(
                "uvr-hle-xmem: rollback overwritten placeholder 0x{:016x}",
                split.original.base
            );
        }
        self.mapped_intervals
            .insert_reserved(split.original.base, split.original.end());
        self.reserved_virtual_bytes = self
            .reserved_virtual_bytes
            .saturating_add(split.replaced_size);
    }

    pub(crate) fn check_preferred_available(
        &self,
        address: u64,
        end: u64,
    ) -> Result<(), XmemError> {
        if self.range_overlaps_any(address, end) {
            return Err(XmemError::PreferredAddressUnavailable { address });
        }
        Ok(())
    }

    pub(crate) fn record_placeholder(
        &mut self,
        reservation: VaReservation,
    ) -> Result<u64, XmemError> {
        let base = reservation.aligned_base;
        let usable_size = reservation.usable_size;
        if reservation.raw_base != base || reservation.raw_size != usable_size {
            return Err(XmemError::OutOfMemory);
        }
        let end = base
            .checked_add(usable_size)
            .ok_or(XmemError::OutOfMemory)?;
        if self.range_overlaps_any(base, end) {
            return Err(XmemError::DuplicateAddress { address: base });
        }
        let Entry::Vacant(slot) = self.placeholders.entry(base) else {
            return Err(XmemError::DuplicateAddress { address: base });
        };
        let inserted_base = slot
            .insert(PlaceholderRegion {
                base,
                size: usable_size,
                backing: reservation.backing,
            })
            .base;
        self.mapped_intervals.insert_reserved(base, end);
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(usable_size);
        Ok(inserted_base)
    }

    pub(crate) fn claim_placeholder_split(
        &mut self,
        base: u64,
        end: u64,
    ) -> Result<ClaimedPlaceholderSplit, XmemError> {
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
        let (left, right) = self.apply_placeholder_split(placeholder, base, end)?;
        Ok(ClaimedPlaceholderSplit {
            original: placeholder,
            left,
            right,
            replaced_size: end - base,
        })
    }

    pub(crate) fn take_placeholder(&mut self, address: u64) -> Option<PlaceholderRegion> {
        let placeholder = self.placeholders.remove(&address)?;
        self.mapped_intervals
            .remove_reserved(placeholder.base, placeholder.end());
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_sub(placeholder.size);
        Some(placeholder)
    }

    pub(crate) fn restore_placeholder(&mut self, placeholder: PlaceholderRegion) {
        let base = placeholder.base;
        self.mapped_intervals
            .insert_reserved(placeholder.base, placeholder.end());
        self.reserved_virtual_bytes = self.reserved_virtual_bytes.saturating_add(placeholder.size);
        if self.placeholders.insert(base, placeholder).is_some() {
            eprintln!("uvr-hle-xmem: placeholder rollback overwrote entry at 0x{base:016x}");
        }
    }
}
