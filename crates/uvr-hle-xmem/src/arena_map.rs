// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_runtime_core::MemoryProtect;

use crate::abi::{PageGranule, memory_protect_to_linux_prot};
use crate::arena::{PageState, XMemArena};
use crate::error::XmemError;
use crate::pressure::HostMemorySnapshot;
use crate::sys::{PROT_NONE, host_page_size, map_anonymous_fixed, map_shared_fixed};

struct ValidatedPhysicalEntries {
    entries: Vec<(u64, u64)>,
    region_steps: BTreeMap<u64, u64>,
}

struct ResolvedPhysicalSlot {
    va: u64,
    base: u64,
    page_idx: usize,
    step: u64,
    protect: MemoryProtect,
    raw_protect: u32,
}

struct AppliedPhysicalSlot {
    va: u64,
    base: u64,
    page_idx: usize,
    step: u64,
    protect: MemoryProtect,
    raw_protect: u32,
    previous: PageState,
    new_pfn: Option<u64>,
}

struct SavedSubdivision {
    base: u64,
    step_bytes: u64,
    pages: Vec<PageState>,
}

struct PreparedPhysicalSlots {
    slots: Vec<ResolvedPhysicalSlot>,
    previous_subdivisions: Vec<SavedSubdivision>,
}

impl XMemArena {
    pub fn allocate_physical_pages(
        &mut self,
        granule: PageGranule,
        count: usize,
        snapshot: Option<&HostMemorySnapshot>,
    ) -> Result<Vec<u64>, XmemError> {
        self.slabs.allocate_pages(granule, count, snapshot)
    }

    pub fn free_physical_pages(&mut self, pfns: &[u64]) -> Result<(), XmemError> {
        self.slabs.free_pages(pfns)
    }

    fn validate_physical_entries(
        &self,
        vas: &[u64],
        pfns: Option<&[u64]>,
    ) -> Result<ValidatedPhysicalEntries, XmemError> {
        let page_size = host_page_size()?;
        let mut seen_vas = BTreeSet::new();
        let mut region_steps = BTreeMap::new();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(vas.len())
            .map_err(XmemError::AllocationCapacity)?;

        for (idx, &va) in vas.iter().enumerate() {
            if !seen_vas.insert(va) {
                return Err(XmemError::InvalidArgument);
            }
            let base = self
                .region_base_containing(va)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            let region = self
                .regions
                .get(&base)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            if let Some(target_pfn) = pfns.and_then(|slice| (slice[idx] != 0).then_some(slice[idx]))
            {
                let pfn_granule = self.slabs.validate_pfn(target_pfn)?;
                if pfn_granule.bytes() > region.granule.bytes() {
                    return Err(XmemError::InvalidArgument);
                }
                let step = pfn_granule.bytes().max(page_size);
                if step > region.step_bytes || !region.step_bytes.is_multiple_of(step) {
                    return Err(XmemError::InvalidArgument);
                }
                if step < region.step_bytes && region.has_mapped_physical() {
                    return Err(XmemError::InvalidArgument);
                }
                if let Some(&prev_step) = region_steps.get(&base) {
                    if prev_step != step {
                        return Err(XmemError::InvalidArgument);
                    }
                } else if region_steps.insert(base, step).is_some() {
                    return Err(XmemError::InvalidArgument);
                }
            }
            entries.push((va, base));
        }
        Ok(ValidatedPhysicalEntries {
            entries,
            region_steps,
        })
    }

    fn validate_and_prepare_slots(
        &mut self,
        vas: &[u64],
        pfns: Option<&[u64]>,
    ) -> Result<PreparedPhysicalSlots, XmemError> {
        let ValidatedPhysicalEntries {
            entries,
            region_steps,
        } = self.validate_physical_entries(vas, pfns)?;
        let mut targets = Vec::new();
        targets
            .try_reserve_exact(entries.len())
            .map_err(XmemError::AllocationCapacity)?;
        for (va, base) in entries {
            let region = self
                .regions
                .get(&base)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            let target_step = region_steps
                .get(&base)
                .copied()
                .unwrap_or(region.step_bytes);
            if !va.is_multiple_of(target_step)
                || va
                    .checked_add(target_step)
                    .is_none_or(|end| end > region.end())
            {
                return Err(XmemError::InvalidArgument);
            }
            let parent_idx = usize::try_from((va - base) / region.step_bytes)
                .map_err(|_| XmemError::InvalidAddress { address: va })?;
            let page_state = *region
                .pages
                .get(parent_idx)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            if !region.is_physical && matches!(page_state, PageState::Committed { .. }) {
                return Err(XmemError::InvalidArgument);
            }
            targets.push((va, base, target_step));
        }

        let mut pending_subdivisions = Vec::new();
        for (base, target_step) in region_steps {
            if let Some(region) = self.regions.get(&base)
                && target_step < region.step_bytes
            {
                let expanded = region.build_subdivided_pages(target_step)?;
                pending_subdivisions.push((base, target_step, expanded));
            }
        }
        let mut previous_subdivisions = Vec::new();
        previous_subdivisions
            .try_reserve_exact(pending_subdivisions.len())
            .map_err(XmemError::AllocationCapacity)?;
        for (base, target_step, expanded) in pending_subdivisions {
            if let Some(region) = self.regions.get_mut(&base) {
                let prev_pages = std::mem::replace(&mut region.pages, expanded);
                let prev_step = std::mem::replace(&mut region.step_bytes, target_step);
                previous_subdivisions.push(SavedSubdivision {
                    base,
                    step_bytes: prev_step,
                    pages: prev_pages,
                });
            }
        }

        let mut slots = Vec::new();
        if let Err(err) = slots.try_reserve_exact(targets.len()) {
            self.restore_subdivisions(previous_subdivisions);
            return Err(XmemError::AllocationCapacity(err));
        }
        for (va, base, target_step) in targets {
            let Some(region) = self.regions.get(&base) else {
                self.restore_subdivisions(previous_subdivisions);
                return Err(XmemError::InvalidAddress { address: va });
            };
            if region.step_bytes != target_step {
                self.restore_subdivisions(previous_subdivisions);
                return Err(XmemError::InvalidArgument);
            }
            let Ok(page_idx) = usize::try_from((va - base) / target_step) else {
                self.restore_subdivisions(previous_subdivisions);
                return Err(XmemError::InvalidAddress { address: va });
            };
            if page_idx >= region.pages.len() {
                self.restore_subdivisions(previous_subdivisions);
                return Err(XmemError::InvalidAddress { address: va });
            }
            slots.push(ResolvedPhysicalSlot {
                va,
                base,
                page_idx,
                step: target_step,
                protect: region.allocation_memory_protect,
                raw_protect: region.allocation_protect,
            });
        }
        Ok(PreparedPhysicalSlots {
            slots,
            previous_subdivisions,
        })
    }

    fn restore_subdivisions(&mut self, previous_subdivisions: Vec<SavedSubdivision>) {
        for saved in previous_subdivisions {
            if let Some(region) = self.regions.get_mut(&saved.base) {
                region.step_bytes = saved.step_bytes;
                region.pages = saved.pages;
            }
        }
    }

    fn replace_page_state(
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
        let slot = region
            .pages
            .get_mut(idx)
            .ok_or(XmemError::InvalidAddress { address: base })?;
        *slot = next;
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

    fn rollback_physical_slots(&mut self, applied: Vec<AppliedPhysicalSlot>) {
        for slot in applied.into_iter().rev() {
            let applied_linux_prot = if slot.new_pfn.is_some() {
                memory_protect_to_linux_prot(slot.protect, slot.raw_protect)
            } else {
                PROT_NONE
            };
            let restore_res = match slot.previous {
                PageState::Reserved => {
                    if applied_linux_prot == PROT_NONE {
                        Ok(())
                    } else {
                        map_anonymous_fixed(slot.va, slot.step, PROT_NONE)
                    }
                }
                PageState::Committed {
                    protect,
                    raw_protect,
                    ..
                } => {
                    let prev_prot = memory_protect_to_linux_prot(protect, raw_protect);
                    if prev_prot == PROT_NONE && applied_linux_prot == PROT_NONE {
                        Ok(())
                    } else {
                        map_anonymous_fixed(slot.va, slot.step, prev_prot)
                    }
                }
                PageState::MappedPhysical {
                    pfn: old_pfn,
                    protect,
                    raw_protect,
                } => {
                    let prev_prot = memory_protect_to_linux_prot(protect, raw_protect);
                    if prev_prot == PROT_NONE {
                        if applied_linux_prot == PROT_NONE {
                            Ok(())
                        } else {
                            map_anonymous_fixed(slot.va, slot.step, PROT_NONE)
                        }
                    } else if let Some(backing) = self.slabs.backing_for_mapped(old_pfn) {
                        map_shared_fixed(slot.va, slot.step, prev_prot, backing.fd, backing.offset)
                    } else {
                        map_anonymous_fixed(slot.va, slot.step, PROT_NONE)
                    }
                }
            };
            if let Err(err) = restore_res {
                eprintln!(
                    "uvr-hle-xmem: rollback restore failed at 0x{:016x}: {err}",
                    slot.va
                );
            }
            if let Some(new_pfn) = slot.new_pfn {
                self.slabs.release_mapping(new_pfn);
            }
        }
    }

    pub fn map_physical_pages(
        &mut self,
        va: u64,
        page_count: usize,
        pfns: Option<&[u64]>,
    ) -> Result<(), XmemError> {
        if page_count == 0 {
            if va == 0 || self.region_base_containing(va).is_none() {
                return Err(XmemError::InvalidAddress { address: va });
            }
            return Ok(());
        }
        if let Some(pfn_slice) = pfns
            && pfn_slice.len() != page_count
        {
            return Err(XmemError::InvalidArgument);
        }
        let mut vas = Vec::new();
        vas.try_reserve_exact(page_count)
            .map_err(XmemError::AllocationCapacity)?;
        if let Some(pfn_slice) = pfns {
            let page_size = host_page_size()?;
            let fallback_step = self
                .region_base_containing(va)
                .and_then(|base| self.regions.get(&base))
                .map(|region| region.step_bytes);
            let mut explicit_step = None;
            for &pfn in pfn_slice {
                if pfn != 0 {
                    let granule = self.slabs.validate_pfn(pfn)?;
                    explicit_step = Some(granule.bytes().max(page_size));
                    break;
                }
            }
            let unmap_step = explicit_step
                .or(fallback_step)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            let mut cursor = va;
            for &pfn in pfn_slice {
                let step = if pfn == 0 {
                    unmap_step
                } else {
                    let granule = self.slabs.validate_pfn(pfn)?;
                    granule.bytes().max(page_size)
                };
                vas.push(cursor);
                cursor = cursor.checked_add(step).ok_or(XmemError::InvalidArgument)?;
            }
        } else {
            let base = self
                .region_base_containing(va)
                .ok_or(XmemError::InvalidAddress { address: va })?;
            let step = self
                .regions
                .get(&base)
                .ok_or(XmemError::InvalidAddress { address: va })?
                .step_bytes;
            for idx in 0..page_count {
                let offset = u64::try_from(idx)
                    .ok()
                    .and_then(|n| n.checked_mul(step))
                    .ok_or(XmemError::InvalidArgument)?;
                vas.push(va.checked_add(offset).ok_or(XmemError::InvalidArgument)?);
            }
        }
        self.map_physical_pages_scatter(&vas, pfns)
    }

    pub fn map_physical_pages_scatter(
        &mut self,
        vas: &[u64],
        pfns: Option<&[u64]>,
    ) -> Result<(), XmemError> {
        if let Some(pfn_slice) = pfns
            && pfn_slice.len() != vas.len()
        {
            return Err(XmemError::InvalidArgument);
        }
        let PreparedPhysicalSlots {
            slots,
            previous_subdivisions,
        } = self.validate_and_prepare_slots(vas, pfns)?;
        let mut applied = Vec::new();
        if let Err(err) = applied.try_reserve_exact(slots.len()) {
            self.restore_subdivisions(previous_subdivisions);
            return Err(XmemError::AllocationCapacity(err));
        }

        for (slot_idx, slot) in slots.into_iter().enumerate() {
            let Some(previous) = self
                .regions
                .get(&slot.base)
                .and_then(|r| r.pages.get(slot.page_idx).copied())
            else {
                self.rollback_physical_slots(applied);
                self.restore_subdivisions(previous_subdivisions);
                return Err(XmemError::InvalidAddress { address: slot.va });
            };
            let prev_linux_prot = previous.linux_prot();
            if let Some(target_pfn) =
                pfns.and_then(|slice| (slice[slot_idx] != 0).then_some(slice[slot_idx]))
            {
                let backing = match self.slabs.acquire_mapping(target_pfn) {
                    Ok(backing) => backing,
                    Err(err) => {
                        self.rollback_physical_slots(applied);
                        self.restore_subdivisions(previous_subdivisions);
                        return Err(err);
                    }
                };
                let linux_prot = memory_protect_to_linux_prot(slot.protect, slot.raw_protect);
                let map_res = if linux_prot != PROT_NONE {
                    map_shared_fixed(slot.va, slot.step, linux_prot, backing.fd, backing.offset)
                } else if prev_linux_prot != PROT_NONE {
                    map_anonymous_fixed(slot.va, slot.step, PROT_NONE)
                } else {
                    Ok(())
                };
                if let Err(err) = map_res {
                    self.slabs.release_mapping(target_pfn);
                    self.rollback_physical_slots(applied);
                    self.restore_subdivisions(previous_subdivisions);
                    return Err(err);
                }
                applied.push(AppliedPhysicalSlot {
                    va: slot.va,
                    base: slot.base,
                    page_idx: slot.page_idx,
                    step: slot.step,
                    protect: slot.protect,
                    raw_protect: slot.raw_protect,
                    previous,
                    new_pfn: Some(target_pfn),
                });
            } else {
                if prev_linux_prot != PROT_NONE
                    && let Err(err) = map_anonymous_fixed(slot.va, slot.step, PROT_NONE)
                {
                    self.rollback_physical_slots(applied);
                    self.restore_subdivisions(previous_subdivisions);
                    return Err(err);
                }
                applied.push(AppliedPhysicalSlot {
                    va: slot.va,
                    base: slot.base,
                    page_idx: slot.page_idx,
                    step: slot.step,
                    protect: slot.protect,
                    raw_protect: slot.raw_protect,
                    previous,
                    new_pfn: None,
                });
            }
        }

        for slot in applied {
            let next = match slot.new_pfn {
                Some(pfn) => PageState::MappedPhysical {
                    pfn,
                    protect: slot.protect,
                    raw_protect: slot.raw_protect,
                },
                None => PageState::Reserved,
            };
            self.replace_page_state(slot.base, slot.page_idx, slot.step, slot.previous, next)?;
        }
        Ok(())
    }
}
