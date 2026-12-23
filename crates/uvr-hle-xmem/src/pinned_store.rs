// SPDX-License-Identifier: MIT

use uvr_runtime_core::{
    AliasedVirtualRangesVersioned, MappedVirtualRanges, PageMappingBatch, PhysicalPageStore,
    RuntimeError, WrittenVirtualRanges,
};

use crate::XMemAddressSpace;
use crate::error::XmemError;
use crate::phys_io::read_planned_range;
use crate::phys_read_plan::VirtualReadPlan;

pub(crate) struct PinnedPageStore {
    plan: VirtualReadPlan,
    write_log_cursor: u64,
    space: XMemAddressSpace,
}

impl PinnedPageStore {
    pub(crate) const fn new(
        space: XMemAddressSpace,
        plan: VirtualReadPlan,
        write_log_cursor: u64,
    ) -> Self {
        Self {
            plan,
            write_log_cursor,
            space,
        }
    }
}

impl PhysicalPageStore for PinnedPageStore {
    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        read_planned_range(&self.plan, va, out).map_err(XmemError::into_runtime_error)
    }

    fn write_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        self.space.write_pages(pfns, first_page_offset, data)
    }

    fn read_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        self.space.read_pages(pfns, first_page_offset, out)
    }

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
        self.space.snapshot_mapped_virtual_ranges()
    }

    fn written_virtual_ranges_since(
        &self,
        cursor: u64,
    ) -> Result<WrittenVirtualRanges, RuntimeError> {
        if cursor == self.write_log_cursor {
            return Ok((self.write_log_cursor, Some(Vec::new())));
        }
        self.space
            .written_virtual_ranges_between(cursor, self.write_log_cursor)
    }

    fn aliased_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        self.space.aliased_virtual_ranges()
    }

    fn aliased_virtual_ranges_versioned(
        &self,
        since_gen: u64,
    ) -> Result<Option<AliasedVirtualRangesVersioned>, RuntimeError> {
        self.space.aliased_virtual_ranges_versioned(since_gen)
    }

    fn expand_aliased_dirty_ranges(
        &self,
        dirty_va_ranges: &[(u64, u64)],
    ) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        self.space.expand_aliased_dirty_ranges(dirty_va_ranges)
    }

    fn take_same_pfn_skipped_pages(&self) -> u64 {
        self.space.take_same_pfn_skipped_pages()
    }

    fn take_read_actor_calls(&self) -> u64 {
        self.space.take_read_actor_calls()
    }

    fn copy_page_mappings(
        &self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        self.space
            .copy_page_mappings(pool_va, pool_page_count, batches)
    }
}
