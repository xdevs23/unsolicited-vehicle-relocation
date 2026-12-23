// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, VecDeque};
use std::os::fd::AsRawFd;

use super::{PageIoTarget, PhysicalSlabPool};
use crate::error::XmemError;
use crate::sys::punch_hole;

pub(super) struct SlabEpochTracker {
    last_snapshot_id: u64,
    active_snapshots: BTreeSet<u64>,
    deferred_frees: VecDeque<(u64, u64)>,
}

impl SlabEpochTracker {
    pub(super) const fn new() -> Self {
        Self {
            last_snapshot_id: 0,
            active_snapshots: BTreeSet::new(),
            deferred_frees: VecDeque::new(),
        }
    }

    pub(super) fn acquire_snapshot(&mut self) -> u64 {
        let next_id = self.last_snapshot_id.wrapping_add(1).max(1);
        self.last_snapshot_id = next_id;
        let inserted = self.active_snapshots.insert(next_id);
        debug_assert!(inserted);
        next_id
    }

    pub(super) fn has_active_snapshots(&self) -> bool {
        !self.active_snapshots.is_empty()
    }

    pub(super) fn defer_free(&mut self, pfn: u64) {
        self.deferred_frees.push_back((self.last_snapshot_id, pfn));
    }

    pub(super) fn release_snapshot(&mut self, snapshot_id: u64, ready_pfns: &mut Vec<u64>) {
        if !self.active_snapshots.remove(&snapshot_id) {
            return;
        }
        let oldest_active = self.active_snapshots.first().copied();
        while let Some(&(retire_epoch, pfn)) = self.deferred_frees.front() {
            if oldest_active.is_some_and(|oldest| oldest <= retire_epoch) {
                break;
            }
            if self.deferred_frees.pop_front().is_some() {
                ready_pfns.push(pfn);
            }
        }
    }
}

impl PhysicalSlabPool {
    pub fn acquire_read_snapshot(&mut self) -> u64 {
        self.epoch_pins.acquire_snapshot()
    }

    pub(super) fn retire_unmapped_page(&mut self, base_pfn: u64, idx: usize, pfn: u64) -> bool {
        if self.epoch_pins.has_active_snapshots() {
            if let Some(slab) = self.slabs.get_mut(&base_pfn)
                && !slab.deferred_free[idx]
            {
                slab.deferred_free[idx] = true;
                slab.deferred_free_count += 1;
                self.epoch_pins.defer_free(pfn);
            }
            return false;
        }
        let Some(slab) = self.slabs.get(&base_pfn) else {
            return false;
        };
        if let Some(offset) = slab.page_offset(idx)
            && let Err(err) = punch_hole(slab.fd.as_raw_fd(), offset, slab.granule.bytes())
        {
            eprintln!("uvr-hle-xmem: punch_hole failed on slab 0x{base_pfn:x}: {err}");
        }
        slab.is_reclaimable()
    }

    pub fn release_read_snapshot(&mut self, snapshot_id: u64) {
        let mut ready_pfns = Vec::new();
        self.epoch_pins
            .release_snapshot(snapshot_id, &mut ready_pfns);
        if ready_pfns.is_empty() {
            return;
        }
        let mut reclaim_candidates = BTreeSet::new();
        for pfn in ready_pfns {
            let Some((base_pfn, idx)) = self.locate_pfn(pfn) else {
                continue;
            };
            let Some(slab) = self.slabs.get_mut(&base_pfn) else {
                continue;
            };
            if !slab.deferred_free[idx] {
                continue;
            }
            slab.deferred_free[idx] = false;
            slab.deferred_free_count = slab.deferred_free_count.saturating_sub(1);
            if !slab.allocated[idx]
                && slab.map_refs[idx] == 0
                && let Some(offset) = slab.page_offset(idx)
                && let Err(err) = punch_hole(slab.fd.as_raw_fd(), offset, slab.granule.bytes())
            {
                eprintln!("uvr-hle-xmem: deferred punch_hole failed on slab 0x{base_pfn:x}: {err}");
            }
            if slab.is_reclaimable() {
                reclaim_candidates.extend([base_pfn]);
            }
        }
        for base_pfn in reclaim_candidates {
            self.reclaim_slab(base_pfn);
        }
    }

    fn pin_tile(&mut self, pfn: u64) -> Result<(), XmemError> {
        let (page_pfn, _) = self
            .locate_pfn_tile(pfn)
            .ok_or(XmemError::InvalidArgument)?;
        let (base_pfn, idx) = self
            .locate_pfn(page_pfn)
            .ok_or(XmemError::InvalidArgument)?;
        let slab = self
            .slabs
            .get_mut(&base_pfn)
            .ok_or(XmemError::InvalidArgument)?;
        slab.map_refs[idx] = slab.map_refs[idx]
            .checked_add(1)
            .ok_or(XmemError::OutOfMemory)?;
        slab.mapped_count += 1;
        Ok(())
    }

    pub fn pin_page_io_targets(&mut self, pfns: &[u64]) -> Result<Vec<PageIoTarget>, XmemError> {
        let targets = self.resolve_page_io_targets(pfns)?;
        for (pinned, &pfn) in pfns.iter().enumerate() {
            if pfn != 0
                && let Err(err) = self.pin_tile(pfn)
            {
                self.unpin_page_io_targets(&pfns[..pinned]);
                return Err(err);
            }
        }
        Ok(targets)
    }

    pub fn unpin_page_io_targets(&mut self, pfns: &[u64]) {
        for &pfn in pfns {
            if let Some((page_pfn, _)) = self.locate_pfn_tile(pfn) {
                self.release_mapping(page_pfn);
            }
        }
    }
}
