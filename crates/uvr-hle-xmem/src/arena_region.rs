// SPDX-License-Identifier: MIT

use uvr_runtime_core::{CarrierHost, MemoryProtect};

use crate::abi::{
    MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PageGranule, memory_protect_to_linux_prot,
};
use crate::error::XmemError;
use crate::sys::{PROT_NONE, PROT_READ, VaBacking, VaReservation, release_va};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageState {
    Reserved,
    Committed {
        protect: MemoryProtect,
        raw_protect: u32,
        reset: bool,
    },
    MappedPhysical {
        pfn: u64,
        protect: MemoryProtect,
        raw_protect: u32,
    },
}

impl PageState {
    pub(crate) const fn query_fields(self) -> (u32, u32, u32, MemoryProtect) {
        match self {
            Self::Reserved => (MEM_RESERVE, 0, MEM_PRIVATE, MemoryProtect::NoAccess),
            Self::Committed {
                protect,
                raw_protect,
                ..
            } => (MEM_COMMIT, raw_protect, MEM_PRIVATE, protect),
            Self::MappedPhysical {
                protect,
                raw_protect,
                ..
            } => (MEM_COMMIT, raw_protect, MEM_MAPPED, protect),
        }
    }

    pub(crate) const fn linux_prot(self) -> i32 {
        match self {
            Self::Reserved => PROT_NONE,
            Self::Committed {
                protect,
                raw_protect,
                ..
            }
            | Self::MappedPhysical {
                protect,
                raw_protect,
                ..
            } => memory_protect_to_linux_prot(protect, raw_protect),
        }
    }

    pub(crate) const fn is_page_store_readable(self) -> bool {
        match self {
            Self::Reserved => false,
            Self::Committed { .. } => (self.linux_prot() & PROT_READ) != 0,
            Self::MappedPhysical { .. } => true,
        }
    }

    pub(crate) fn set_protection(&mut self, protect: MemoryProtect, raw_protect: u32) {
        match self {
            Self::Committed {
                protect: page_prot,
                raw_protect: page_raw,
                ..
            }
            | Self::MappedPhysical {
                protect: page_prot,
                raw_protect: page_raw,
                ..
            } => {
                *page_prot = protect;
                *page_raw = raw_protect;
            }
            Self::Reserved => {}
        }
    }
}

pub(crate) fn release_reservation_or_log(
    carrier: Option<&dyn CarrierHost>,
    reservation: VaReservation,
    context: &str,
) {
    if let Err(err) = release_va(
        carrier,
        reservation.raw_base,
        reservation.raw_size,
        reservation.backing,
    ) {
        eprintln!("uvr-hle-xmem: {context} failed: {err}");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualAllocParams {
    pub granule: PageGranule,
    pub protect: MemoryProtect,
    pub raw_protect: u32,
    pub is_physical: bool,
}

pub(crate) struct VirtualRegion {
    pub(crate) reservation: VaReservation,
    pub(crate) granule: PageGranule,
    pub(crate) step_bytes: u64,
    pub(crate) allocation_protect: u32,
    pub(crate) allocation_memory_protect: MemoryProtect,
    pub(crate) is_physical: bool,
    pub(crate) pages: Vec<PageState>,
}

impl VirtualRegion {
    pub(crate) const fn base(&self) -> u64 {
        self.reservation.aligned_base
    }

    pub(crate) const fn end(&self) -> u64 {
        self.reservation
            .aligned_base
            .saturating_add(self.reservation.usable_size)
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        address >= self.base() && address < self.end()
    }

    pub(crate) fn page_va(&self, index: usize) -> Option<u64> {
        u64::try_from(index)
            .ok()?
            .checked_mul(self.step_bytes)?
            .checked_add(self.base())
    }

    pub(crate) fn run_bounds(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<(u64, u64), XmemError> {
        let va = self.page_va(start_idx).ok_or(XmemError::InvalidAddress {
            address: self.base(),
        })?;
        let count = u64::try_from(end_idx - start_idx).map_err(|_| XmemError::OutOfMemory)?;
        let len = count
            .checked_mul(self.step_bytes)
            .ok_or(XmemError::OutOfMemory)?;
        Ok((va, len))
    }

    pub(crate) fn has_mapped_physical(&self) -> bool {
        self.pages
            .iter()
            .any(|page| matches!(page, PageState::MappedPhysical { .. }))
    }

    pub(crate) fn build_subdivided_pages(
        &self,
        new_step: u64,
    ) -> Result<Vec<PageState>, XmemError> {
        if new_step == 0
            || new_step >= self.step_bytes
            || !self.step_bytes.is_multiple_of(new_step)
            || self.has_mapped_physical()
        {
            return Err(XmemError::InvalidArgument);
        }
        let factor =
            usize::try_from(self.step_bytes / new_step).map_err(|_| XmemError::OutOfMemory)?;
        let new_len = self
            .pages
            .len()
            .checked_mul(factor)
            .ok_or(XmemError::OutOfMemory)?;
        let mut expanded = Vec::new();
        expanded
            .try_reserve_exact(new_len)
            .map_err(XmemError::AllocationCapacity)?;
        for &page in &self.pages {
            for _ in 0..factor {
                expanded.push(page);
            }
        }
        Ok(expanded)
    }
}

pub(crate) struct HeapAllocation {
    pub(crate) reservation: VaReservation,
    pub(crate) reset: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaceholderRegion {
    pub(crate) base: u64,
    pub(crate) size: u64,
    pub(crate) backing: VaBacking,
}

impl PlaceholderRegion {
    pub(crate) const fn end(self) -> u64 {
        self.base.saturating_add(self.size)
    }

    pub(crate) const fn contains(self, address: u64) -> bool {
        address >= self.base && address < self.end()
    }

    pub(crate) const fn contains_range(self, start: u64, end: u64) -> bool {
        start >= self.base && end <= self.end()
    }

    pub(crate) const fn split_excluding(
        self,
        start: u64,
        end: u64,
    ) -> (Option<Self>, Option<Self>) {
        let left = if start > self.base {
            Some(Self {
                base: self.base,
                size: start - self.base,
                backing: self.backing,
            })
        } else {
            None
        };
        let right = if end < self.end() {
            Some(Self {
                base: end,
                size: self.end() - end,
                backing: self.backing,
            })
        } else {
            None
        };
        (left, right)
    }
}
