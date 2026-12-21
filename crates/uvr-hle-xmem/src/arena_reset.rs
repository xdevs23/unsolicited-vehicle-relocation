// SPDX-License-Identifier: MIT

use crate::arena::{PageState, VirtualRegion, XMemArena};
use crate::error::XmemError;
use crate::sys::{PROT_WRITE, host_page_size};
use crate::sys_read::{advise_free_va, verify_and_cancel_reset_va};

enum ResetTarget {
    Region {
        base: u64,
        start_idx: usize,
        end_idx: usize,
    },
    Heap {
        base: u64,
    },
}

fn clamp_inward_host_pages(start: u64, end: u64, page_size: u64) -> Option<(u64, u64)> {
    let rem = start % page_size;
    let clamped_start = if rem == 0 {
        start
    } else {
        start.checked_add(page_size - rem)?
    };
    let clamped_end = end - (end % page_size);
    if clamped_end <= clamped_start {
        return None;
    }
    Some((clamped_start, clamped_end - clamped_start))
}

fn ensure_range_non_reserved(
    region: &VirtualRegion,
    address: u64,
    size: u64,
) -> Result<(usize, usize), XmemError> {
    let (start_idx, end_idx) = XMemArena::page_range_for(region, address, size)
        .ok_or(XmemError::InvalidAddress { address })?;
    for idx in start_idx..end_idx {
        if matches!(region.pages[idx], PageState::Reserved) {
            let page_va = region
                .page_va(idx)
                .ok_or(XmemError::InvalidAddress { address })?;
            return Err(XmemError::InvalidAddress { address: page_va });
        }
    }
    Ok((start_idx, end_idx))
}

impl XMemArena {
    fn validate_committed_reset_range(
        &self,
        address: u64,
        size: u64,
    ) -> Result<ResetTarget, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        if let Some(base) = self.region_base_containing(address) {
            let region = self
                .regions
                .get(&base)
                .ok_or(XmemError::UnmappedRegion { address, size })?;
            let (start_idx, end_idx) = ensure_range_non_reserved(region, address, size)?;
            return Ok(ResetTarget::Region {
                base,
                start_idx,
                end_idx,
            });
        }
        if let Some(heap_base) = self.heap_base_containing(address) {
            let alloc = self
                .heap_allocs
                .get(&heap_base)
                .ok_or(XmemError::UnmappedRegion { address, size })?;
            let heap_end = heap_base
                .checked_add(alloc.reservation.usable_size)
                .ok_or(XmemError::InvalidAddress { address })?;
            let end = address
                .checked_add(size)
                .ok_or(XmemError::InvalidAddress { address })?;
            if end > heap_end {
                return Err(XmemError::InvalidAddress { address });
            }
            return Ok(ResetTarget::Heap { base: heap_base });
        }
        Err(XmemError::UnmappedRegion { address, size })
    }

    pub fn reset_range(&mut self, address: u64, size: u64) -> Result<u64, XmemError> {
        let target = self.validate_committed_reset_range(address, size)?;
        let page_size = host_page_size()?;
        let aligned_base = address - (address % page_size);
        let req_end = address
            .checked_add(size)
            .ok_or(XmemError::InvalidAddress { address })?;
        match target {
            ResetTarget::Heap { base } => {
                let alloc = self
                    .heap_allocs
                    .get_mut(&base)
                    .ok_or(XmemError::UnmappedRegion { address, size })?;
                if let Some((clamped_va, clamped_len)) =
                    clamp_inward_host_pages(address, req_end, page_size)
                {
                    advise_free_va(&alloc.reservation, clamped_va, clamped_len)?;
                    alloc.reset = true;
                }
            }
            ResetTarget::Region {
                base,
                start_idx,
                end_idx,
            } => {
                let region = self
                    .regions
                    .get_mut(&base)
                    .ok_or(XmemError::UnmappedRegion { address, size })?;
                let mut idx = start_idx;
                while idx < end_idx {
                    if !matches!(region.pages[idx], PageState::Committed { .. }) {
                        idx += 1;
                        continue;
                    }
                    let mut run_end = idx + 1;
                    while run_end < end_idx
                        && matches!(region.pages[run_end], PageState::Committed { .. })
                    {
                        run_end += 1;
                    }
                    let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                    let run_end_va = run_va
                        .checked_add(run_len)
                        .ok_or(XmemError::InvalidAddress { address: run_va })?;
                    let span_start = run_va.max(address);
                    let span_end = run_end_va.min(req_end);
                    if let Some((clamped_va, clamped_len)) =
                        clamp_inward_host_pages(span_start, span_end, page_size)
                    {
                        advise_free_va(&region.reservation, clamped_va, clamped_len)?;
                        for page in &mut region.pages[idx..run_end] {
                            if let PageState::Committed { reset, .. } = page {
                                *reset = true;
                            }
                        }
                    }
                    idx = run_end;
                }
            }
        }
        Ok(aligned_base)
    }

    pub fn reset_undo_range(&mut self, address: u64, size: u64) -> Result<u64, XmemError> {
        let target = self.validate_committed_reset_range(address, size)?;
        let page_size = host_page_size()?;
        let aligned_base = address - (address % page_size);
        let req_end = address
            .checked_add(size)
            .ok_or(XmemError::InvalidAddress { address })?;
        let mut all_intact = true;
        match target {
            ResetTarget::Heap { base } => {
                let alloc = self
                    .heap_allocs
                    .get_mut(&base)
                    .ok_or(XmemError::UnmappedRegion { address, size })?;
                if alloc.reset
                    && let Some((clamped_va, clamped_len)) =
                        clamp_inward_host_pages(address, req_end, page_size)
                {
                    all_intact = verify_and_cancel_reset_va(
                        &alloc.reservation,
                        clamped_va,
                        clamped_len,
                        true,
                        page_size,
                    )?
                    .is_some();
                }
                alloc.reset = false;
            }
            ResetTarget::Region {
                base,
                start_idx,
                end_idx,
            } => {
                let region = self
                    .regions
                    .get_mut(&base)
                    .ok_or(XmemError::UnmappedRegion { address, size })?;
                let mut idx = start_idx;
                while idx < end_idx {
                    let PageState::Committed { reset, .. } = region.pages[idx] else {
                        idx += 1;
                        continue;
                    };
                    if !reset {
                        idx += 1;
                        continue;
                    }
                    let writable = (region.pages[idx].linux_prot() & PROT_WRITE) != 0;
                    let mut run_end = idx + 1;
                    while run_end < end_idx
                        && matches!(
                            region.pages[run_end],
                            PageState::Committed { reset: true, .. }
                        )
                        && ((region.pages[run_end].linux_prot() & PROT_WRITE) != 0) == writable
                    {
                        run_end += 1;
                    }
                    let (run_va, run_len) = region.run_bounds(idx, run_end)?;
                    let run_end_va = run_va
                        .checked_add(run_len)
                        .ok_or(XmemError::InvalidAddress { address: run_va })?;
                    let span_start = run_va.max(address);
                    let span_end = run_end_va.min(req_end);
                    if let Some((clamped_va, clamped_len)) =
                        clamp_inward_host_pages(span_start, span_end, page_size)
                        && verify_and_cancel_reset_va(
                            &region.reservation,
                            clamped_va,
                            clamped_len,
                            writable,
                            page_size,
                        )?
                        .is_none()
                    {
                        all_intact = false;
                    }
                    for page in &mut region.pages[idx..run_end] {
                        if let PageState::Committed {
                            reset: page_reset, ..
                        } = page
                        {
                            *page_reset = false;
                        }
                    }
                    idx = run_end;
                }
            }
        }
        if !all_intact {
            return Err(XmemError::ResetUndoDataLost);
        }
        Ok(aligned_base)
    }
}
