// SPDX-License-Identifier: MIT

use uvr_runtime_core::{PageMappingBatch, PageMappingRange};

use crate::abi::PageGranule;
use crate::arena::{PageState, XMemArena};
use crate::arena_map::ScatterOutcome;
use crate::error::XmemError;
use crate::write_log::coalesce_va_ranges;

const PAGE_64K_BYTES: u64 = PageGranule::Size64KiB.bytes();

fn push_repeated_pfn(
    vas: &mut Vec<u64>,
    pfns: &mut Vec<u64>,
    dst_cursor: &mut u64,
    pfn: u64,
    page_count: u32,
) -> Result<(), XmemError> {
    if page_count == 0 {
        return Ok(());
    }
    let count = usize::try_from(page_count).map_err(|_| XmemError::OutOfMemory)?;
    let delta = u64::from(page_count)
        .checked_mul(PAGE_64K_BYTES)
        .ok_or(XmemError::InvalidArgument)?;
    if dst_cursor.checked_add(delta).is_none() {
        return Err(XmemError::InvalidArgument);
    }
    vas.try_reserve(count)
        .map_err(XmemError::AllocationCapacity)?;
    pfns.try_reserve(count)
        .map_err(XmemError::AllocationCapacity)?;
    for _ in 0..page_count {
        vas.push(*dst_cursor);
        pfns.push(pfn);
        *dst_cursor = dst_cursor
            .checked_add(PAGE_64K_BYTES)
            .ok_or(XmemError::InvalidArgument)?;
    }
    Ok(())
}

impl XMemArena {
    fn resolve_pool_pfn(&self, pool_va: u64, pool_page: u32) -> Result<u64, XmemError> {
        let offset = u64::from(pool_page)
            .checked_mul(PAGE_64K_BYTES)
            .ok_or(XmemError::InvalidArgument)?;
        let src_va = pool_va
            .checked_add(offset)
            .ok_or(XmemError::InvalidArgument)?;
        if !src_va.is_multiple_of(PAGE_64K_BYTES) {
            return Err(XmemError::InvalidArgument);
        }
        let base = self
            .region_base_containing(src_va)
            .ok_or(XmemError::InvalidAddress { address: src_va })?;
        let region = self
            .regions
            .get(&base)
            .ok_or(XmemError::InvalidAddress { address: src_va })?;
        if region.step_bytes != PAGE_64K_BYTES {
            return Err(XmemError::InvalidArgument);
        }
        let idx = usize::try_from((src_va - base) / PAGE_64K_BYTES)
            .map_err(|_| XmemError::InvalidAddress { address: src_va })?;
        match *region
            .pages
            .get(idx)
            .ok_or(XmemError::InvalidAddress { address: src_va })?
        {
            PageState::MappedPhysical { pfn, .. } => Ok(pfn),
            PageState::Reserved => Ok(0),
            PageState::Committed { .. } => Err(XmemError::InvalidArgument),
        }
    }

    pub fn copy_page_mappings(
        &mut self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<ScatterOutcome, XmemError> {
        self.with_write_log_batch(|arena| {
            arena.apply_page_mapping_batches(pool_va, pool_page_count, batches)
        })
    }

    fn apply_page_mapping_batches(
        &mut self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<ScatterOutcome, XmemError> {
        let mut outcome = ScatterOutcome::default();
        for batch in batches {
            if batch.destination_va == 0 || !batch.destination_va.is_multiple_of(PAGE_64K_BYTES) {
                return Err(XmemError::InvalidArgument);
            }
            let mut dst_cursor = batch.destination_va;
            let mut vas = Vec::new();
            let mut pfns = Vec::new();

            for &range in batch.ranges {
                match range {
                    PageMappingRange::CopyFromPool {
                        pool_page_start,
                        page_count,
                    } => {
                        if page_count == 0 {
                            continue;
                        }
                        if pool_va == 0
                            || pool_page_start
                                .checked_add(page_count)
                                .is_none_or(|end| end > pool_page_count)
                        {
                            return Err(XmemError::InvalidArgument);
                        }
                        let count =
                            usize::try_from(page_count).map_err(|_| XmemError::OutOfMemory)?;
                        let delta = u64::from(page_count)
                            .checked_mul(PAGE_64K_BYTES)
                            .ok_or(XmemError::InvalidArgument)?;
                        if dst_cursor.checked_add(delta).is_none() {
                            return Err(XmemError::InvalidArgument);
                        }
                        vas.try_reserve(count)
                            .map_err(XmemError::AllocationCapacity)?;
                        pfns.try_reserve(count)
                            .map_err(XmemError::AllocationCapacity)?;
                        for k in 0..page_count {
                            let pfn = self.resolve_pool_pfn(pool_va, pool_page_start + k)?;
                            vas.push(dst_cursor);
                            pfns.push(pfn);
                            dst_cursor = dst_cursor
                                .checked_add(PAGE_64K_BYTES)
                                .ok_or(XmemError::InvalidArgument)?;
                        }
                    }
                    PageMappingRange::RepeatPoolPage {
                        pool_page,
                        page_count,
                    } => {
                        if page_count == 0 {
                            continue;
                        }
                        if pool_va == 0 || pool_page >= pool_page_count {
                            return Err(XmemError::InvalidArgument);
                        }
                        let pfn = self.resolve_pool_pfn(pool_va, pool_page)?;
                        push_repeated_pfn(&mut vas, &mut pfns, &mut dst_cursor, pfn, page_count)?;
                    }
                    PageMappingRange::Unmap { page_count } => {
                        push_repeated_pfn(&mut vas, &mut pfns, &mut dst_cursor, 0, page_count)?;
                    }
                    PageMappingRange::LeaveUnchanged { page_count } => {
                        let delta = u64::from(page_count)
                            .checked_mul(PAGE_64K_BYTES)
                            .ok_or(XmemError::InvalidArgument)?;
                        dst_cursor = dst_cursor
                            .checked_add(delta)
                            .ok_or(XmemError::InvalidArgument)?;
                    }
                }
            }

            if !vas.is_empty() {
                let scattered = self.map_physical_pages_scatter(&vas, Some(&pfns))?;
                outcome.remapped_ranges.extend(scattered.remapped_ranges);
                outcome.same_pfn_skipped_pages += scattered.same_pfn_skipped_pages;
            }
        }
        coalesce_va_ranges(&mut outcome.remapped_ranges);
        Ok(outcome)
    }
}
