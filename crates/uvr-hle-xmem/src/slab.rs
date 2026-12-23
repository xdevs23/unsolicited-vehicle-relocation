// SPDX-License-Identifier: MIT

#[path = "slab_pins.rs"]
mod pins;

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;

use self::pins::SlabEpochTracker;
use crate::abi::{PageGranule, align_up};
use crate::error::XmemError;
use crate::pressure::{HostMemorySnapshot, compute_slab_bytes};
use crate::sys::create_memfd;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabPageBacking {
    pub fd: RawFd,
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub struct SlabPageIoTarget {
    pub fd: Arc<OwnedFd>,
    pub offset: u64,
    pub page_bytes: u64,
}

#[derive(Debug, Clone)]
pub enum PageIoTarget {
    Backed(SlabPageIoTarget),
    NullTile { page_bytes: u64 },
}

impl PageIoTarget {
    #[must_use]
    pub const fn page_bytes(&self) -> u64 {
        match self {
            Self::Backed(target) => target.page_bytes,
            Self::NullTile { page_bytes } => *page_bytes,
        }
    }
}

struct Slab {
    base_pfn: u64,
    span_pfns: u64,
    fd: Arc<OwnedFd>,
    granule: PageGranule,
    allocated: Vec<bool>,
    map_refs: Vec<u32>,
    deferred_free: Vec<bool>,
    allocated_count: usize,
    mapped_count: usize,
    deferred_free_count: usize,
}

impl Slab {
    const fn end_pfn(&self) -> u64 {
        self.base_pfn + self.span_pfns
    }

    fn page_pfn(&self, index: usize) -> Option<u64> {
        u64::try_from(index)
            .ok()?
            .checked_mul(self.granule.pfn_4k_stride())?
            .checked_add(self.base_pfn)
    }

    fn page_offset(&self, index: usize) -> Option<u64> {
        u64::try_from(index).ok()?.checked_mul(self.granule.bytes())
    }

    const fn is_reclaimable(&self) -> bool {
        self.allocated_count == 0 && self.mapped_count == 0 && self.deferred_free_count == 0
    }
}

pub struct PhysicalSlabPool {
    slabs: BTreeMap<u64, Slab>,
    allocated_bytes: u64,
    epoch_pins: SlabEpochTracker,
}

impl PhysicalSlabPool {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slabs: BTreeMap::new(),
            allocated_bytes: 0,
            epoch_pins: SlabEpochTracker::new(),
        }
    }

    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn allocate_pfn_base(&self, span_pfns: u64, align: u64) -> Option<u64> {
        let mut cursor = align;
        for (&slab_base, slab) in &self.slabs {
            let candidate_end = cursor.checked_add(span_pfns)?;
            if candidate_end <= slab_base {
                return Some(cursor);
            }
            if cursor < slab.end_pfn() {
                cursor = align_up(slab.end_pfn(), align)?;
            }
        }
        cursor.checked_add(span_pfns).and(Some(cursor))
    }

    fn locate_pfn(&self, pfn: u64) -> Option<(u64, usize)> {
        let (&base_pfn, slab) = self.slabs.range(..=pfn).next_back()?;
        let rel = pfn.checked_sub(base_pfn)?;
        let stride = slab.granule.pfn_4k_stride();
        if !rel.is_multiple_of(stride) {
            return None;
        }
        let idx = usize::try_from(rel / stride).ok()?;
        (idx < slab.allocated.len()).then_some((base_pfn, idx))
    }

    #[must_use]
    pub fn slab_granule_for_pfn(&self, pfn: u64) -> Option<PageGranule> {
        let (base_pfn, idx) = self.locate_pfn(pfn)?;
        let slab = self.slabs.get(&base_pfn)?;
        slab.allocated[idx].then_some(slab.granule)
    }

    fn reclaim_slab(&mut self, base_pfn: u64) {
        if !self.slabs.get(&base_pfn).is_some_and(Slab::is_reclaimable) {
            return;
        }
        if self.slabs.remove(&base_pfn).is_none() {
            eprintln!("uvr-hle-xmem: slab at pfn 0x{base_pfn:x} vanished during reclaim");
        }
    }

    fn create_slab(
        &mut self,
        granule: PageGranule,
        needed_pages: usize,
        snapshot: Option<&HostMemorySnapshot>,
    ) -> Result<u64, XmemError> {
        let granule_bytes = granule.bytes();
        let slab_bytes = match snapshot {
            Some(snap) => compute_slab_bytes(snap, granule_bytes, needed_pages)?,
            None => u64::try_from(needed_pages)
                .map_err(|_| XmemError::OutOfMemory)?
                .checked_mul(granule_bytes)
                .ok_or(XmemError::OutOfMemory)?
                .max(granule_bytes),
        };
        let page_count = usize::try_from(slab_bytes / granule_bytes)
            .map_err(|_| XmemError::OutOfMemory)?
            .max(1);
        let page_count_u64 = u64::try_from(page_count).map_err(|_| XmemError::OutOfMemory)?;
        let actual_bytes = page_count_u64
            .checked_mul(granule_bytes)
            .ok_or(XmemError::OutOfMemory)?;
        let stride = granule.pfn_4k_stride();
        let span_pfns = page_count_u64
            .checked_mul(stride)
            .ok_or(XmemError::OutOfMemory)?;
        let base_pfn = self
            .allocate_pfn_base(span_pfns, stride)
            .ok_or(XmemError::OutOfMemory)?;

        let mut allocated = Vec::new();
        allocated
            .try_reserve_exact(page_count)
            .map_err(XmemError::AllocationCapacity)?;
        allocated.resize(page_count, false);

        let mut map_refs = Vec::new();
        map_refs
            .try_reserve_exact(page_count)
            .map_err(XmemError::AllocationCapacity)?;
        map_refs.resize(page_count, 0);

        let mut deferred_free = Vec::new();
        deferred_free
            .try_reserve_exact(page_count)
            .map_err(XmemError::AllocationCapacity)?;
        deferred_free.resize(page_count, false);

        let fd = Arc::new(create_memfd(c"uvr-xmem-slab", actual_bytes)?);
        let slab = Slab {
            base_pfn,
            span_pfns,
            fd,
            granule,
            allocated,
            map_refs,
            deferred_free,
            allocated_count: 0,
            mapped_count: 0,
            deferred_free_count: 0,
        };
        let inserted_base = match self.slabs.entry(base_pfn) {
            Entry::Occupied(_) => return Err(XmemError::OutOfMemory),
            Entry::Vacant(entry) => entry.insert(slab).base_pfn,
        };
        Ok(inserted_base)
    }

    fn allocate_from_slab(&mut self, base_pfn: u64, needed: usize, out: &mut Vec<u64>) {
        let Some(slab) = self.slabs.get_mut(&base_pfn) else {
            return;
        };
        let granule_bytes = slab.granule.bytes();
        for idx in 0..slab.allocated.len() {
            if out.len() >= needed {
                break;
            }
            if slab.allocated[idx] || slab.map_refs[idx] != 0 || slab.deferred_free[idx] {
                continue;
            }
            let Some(pfn) = slab.page_pfn(idx) else {
                break;
            };
            slab.allocated[idx] = true;
            slab.allocated_count += 1;
            self.allocated_bytes = self.allocated_bytes.saturating_add(granule_bytes);
            out.push(pfn);
        }
    }

    pub fn allocate_pages(
        &mut self,
        granule: PageGranule,
        count: usize,
        snapshot: Option<&HostMemorySnapshot>,
    ) -> Result<Vec<u64>, XmemError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(XmemError::AllocationCapacity)?;

        let existing_bases: Vec<u64> = self
            .slabs
            .iter()
            .filter_map(|(&base_pfn, slab)| (slab.granule == granule).then_some(base_pfn))
            .collect();

        for base_pfn in existing_bases {
            self.allocate_from_slab(base_pfn, count, &mut result);
            if result.len() == count {
                return Ok(result);
            }
        }

        while result.len() < count {
            let remaining = count - result.len();
            let base_pfn = match self.create_slab(granule, remaining, snapshot) {
                Ok(base) => base,
                Err(err) => {
                    self.rollback_allocated(&result);
                    return Err(err);
                }
            };
            let before = result.len();
            self.allocate_from_slab(base_pfn, count, &mut result);
            if result.len() == before {
                self.reclaim_slab(base_pfn);
                self.rollback_allocated(&result);
                return Err(XmemError::OutOfMemory);
            }
        }

        Ok(result)
    }

    fn rollback_allocated(&mut self, pfns: &[u64]) {
        let mut empty_slabs = Vec::new();
        for &pfn in pfns {
            let Some((base_pfn, idx)) = self.locate_pfn(pfn) else {
                continue;
            };
            let Some(slab) = self.slabs.get_mut(&base_pfn) else {
                continue;
            };
            if slab.allocated[idx] {
                slab.allocated[idx] = false;
                slab.allocated_count = slab.allocated_count.saturating_sub(1);
                self.allocated_bytes = self.allocated_bytes.saturating_sub(slab.granule.bytes());
                if slab.is_reclaimable() {
                    empty_slabs.push(base_pfn);
                }
            }
        }
        for base_pfn in empty_slabs {
            self.reclaim_slab(base_pfn);
        }
    }

    pub fn validate_pfn(&self, pfn: u64) -> Result<PageGranule, XmemError> {
        self.slab_granule_for_pfn(pfn)
            .ok_or(XmemError::InvalidArgument)
    }

    fn locate_pfn_tile_in_slab(&self, pfn: u64) -> Option<(&Slab, usize, u64)> {
        if pfn == 0 {
            return None;
        }
        let (&base_pfn, slab) = self.slabs.range(..=pfn).next_back()?;
        let rel = pfn.checked_sub(base_pfn)?;
        let stride = slab.granule.pfn_4k_stride();
        let idx = usize::try_from(rel / stride).ok()?;
        if idx >= slab.allocated.len() || (!slab.allocated[idx] && slab.map_refs[idx] == 0) {
            return None;
        }
        let stride_64k = PageGranule::Size64KiB.pfn_4k_stride();
        let granule_64k_bytes = PageGranule::Size64KiB.bytes();
        let host_page_bytes = granule_64k_bytes / stride_64k;
        let sub_4k = rel % stride;
        let sub_offset = if slab.granule == PageGranule::Size64KiB {
            if sub_4k != 0 {
                return None;
            }
            0
        } else {
            if !sub_4k.is_multiple_of(stride_64k) {
                return None;
            }
            sub_4k.checked_mul(host_page_bytes)?
        };
        Some((slab, idx, sub_offset))
    }

    #[must_use]
    pub fn locate_pfn_tile(&self, pfn: u64) -> Option<(u64, u64)> {
        let (slab, idx, sub_offset) = self.locate_pfn_tile_in_slab(pfn)?;
        let mapped_pfn = slab.page_pfn(idx)?;
        Some((mapped_pfn, sub_offset))
    }

    pub fn resolve_page_io_targets(&self, pfns: &[u64]) -> Result<Vec<PageIoTarget>, XmemError> {
        let mut targets = Vec::new();
        targets
            .try_reserve_exact(pfns.len())
            .map_err(XmemError::AllocationCapacity)?;
        let granule_64k_bytes = PageGranule::Size64KiB.bytes();
        for &pfn in pfns {
            if pfn == 0 {
                targets.push(PageIoTarget::NullTile {
                    page_bytes: granule_64k_bytes,
                });
                continue;
            }
            let (slab, idx, sub_offset) = self
                .locate_pfn_tile_in_slab(pfn)
                .ok_or(XmemError::InvalidArgument)?;
            let base_offset = slab.page_offset(idx).ok_or(XmemError::InvalidArgument)?;
            let offset = base_offset
                .checked_add(sub_offset)
                .ok_or(XmemError::InvalidArgument)?;
            targets.push(PageIoTarget::Backed(SlabPageIoTarget {
                fd: Arc::clone(&slab.fd),
                offset,
                page_bytes: granule_64k_bytes,
            }));
        }
        Ok(targets)
    }

    pub fn free_pages(&mut self, pfns: &[u64]) -> Result<(), XmemError> {
        let mut seen = BTreeSet::new();
        for &pfn in pfns {
            if self.slab_granule_for_pfn(pfn).is_none() {
                return Err(XmemError::InvalidArgument);
            }
            if !seen.insert(pfn) {
                return Err(XmemError::InvalidArgument);
            }
        }

        let mut reclaim_candidates = BTreeSet::new();
        for &pfn in pfns {
            let Some((base_pfn, idx)) = self.locate_pfn(pfn) else {
                continue;
            };
            let unmapped = {
                let Some(slab) = self.slabs.get_mut(&base_pfn) else {
                    continue;
                };
                slab.allocated[idx] = false;
                slab.allocated_count = slab.allocated_count.saturating_sub(1);
                self.allocated_bytes = self.allocated_bytes.saturating_sub(slab.granule.bytes());
                slab.map_refs[idx] == 0
            };
            let reclaimable = if unmapped {
                self.retire_unmapped_page(base_pfn, idx, pfn)
            } else {
                false
            };
            if reclaimable && !reclaim_candidates.insert(base_pfn) {
                eprintln!("uvr-hle-xmem: duplicate reclaim candidate 0x{base_pfn:x}");
            }
        }

        for base_pfn in reclaim_candidates {
            self.reclaim_slab(base_pfn);
        }
        Ok(())
    }

    pub fn backing_for_mapped(&self, pfn: u64) -> Option<SlabPageBacking> {
        let (base_pfn, idx) = self.locate_pfn(pfn)?;
        let slab = self.slabs.get(&base_pfn)?;
        if slab.map_refs[idx] == 0 {
            return None;
        }
        Some(SlabPageBacking {
            fd: slab.fd.as_raw_fd(),
            offset: slab.page_offset(idx)?,
        })
    }

    pub fn io_target_for_mapped(&self, pfn: u64) -> Option<SlabPageIoTarget> {
        let (base_pfn, idx) = self.locate_pfn(pfn)?;
        let slab = self.slabs.get(&base_pfn)?;
        if slab.map_refs[idx] == 0 {
            return None;
        }
        Some(SlabPageIoTarget {
            fd: Arc::clone(&slab.fd),
            offset: slab.page_offset(idx)?,
            page_bytes: slab.granule.bytes(),
        })
    }

    pub fn acquire_mapping(&mut self, pfn: u64) -> Result<SlabPageBacking, XmemError> {
        let (base_pfn, idx) = self.locate_pfn(pfn).ok_or(XmemError::InvalidArgument)?;
        let slab = self
            .slabs
            .get_mut(&base_pfn)
            .ok_or(XmemError::InvalidArgument)?;
        if !slab.allocated[idx] {
            return Err(XmemError::InvalidArgument);
        }
        let next_refs = slab.map_refs[idx]
            .checked_add(1)
            .ok_or(XmemError::OutOfMemory)?;
        let offset = slab.page_offset(idx).ok_or(XmemError::InvalidArgument)?;
        slab.map_refs[idx] = next_refs;
        slab.mapped_count += 1;
        Ok(SlabPageBacking {
            fd: slab.fd.as_raw_fd(),
            offset,
        })
    }

    pub fn release_mapping(&mut self, pfn: u64) {
        let Some((base_pfn, idx)) = self.locate_pfn(pfn) else {
            return;
        };
        let needs_retire = {
            let Some(slab) = self.slabs.get_mut(&base_pfn) else {
                return;
            };
            if slab.map_refs[idx] == 0 {
                return;
            }
            slab.map_refs[idx] -= 1;
            slab.mapped_count = slab.mapped_count.saturating_sub(1);
            !slab.allocated[idx] && slab.map_refs[idx] == 0
        };
        if needs_retire && self.retire_unmapped_page(base_pfn, idx, pfn) {
            self.reclaim_slab(base_pfn);
        }
    }
}
