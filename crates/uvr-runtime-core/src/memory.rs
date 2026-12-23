// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_registry_core::Capability;

use crate::error::RuntimeError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryProtect {
    NoAccess,
    ReadOnly,
    ReadWrite,
    Execute,
    ExecuteRead,
    ExecuteReadWrite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryRegionInfo {
    pub base_address: u64,
    pub size: u64,
    pub protection: MemoryProtect,
}

pub trait AddressSpace: Send + Sync {
    fn reserve(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<u64, RuntimeError>;

    fn commit(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<(), RuntimeError>;

    fn protect(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<MemoryProtect, RuntimeError>;

    fn release(&mut self, address: u64, size: u64) -> Result<(), RuntimeError>;

    fn query(&self, address: u64) -> Result<MemoryRegionInfo, RuntimeError>;
}

pub struct AddressSpaceSlot;

impl Capability for AddressSpaceSlot {
    type Object = Box<dyn AddressSpace>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageMappingRange {
    CopyFromPool {
        pool_page_start: u32,
        page_count: u32,
    },
    RepeatPoolPage {
        pool_page: u32,
        page_count: u32,
    },
    Unmap {
        page_count: u32,
    },
    LeaveUnchanged {
        page_count: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMappingBatch<'a> {
    pub destination_va: u64,
    pub ranges: &'a [PageMappingRange],
}

#[derive(Clone)]
pub struct MappedVirtualRanges {
    pub map_version: u64,
    pub ranges: Arc<[(u64, u64)]>,
    pub reserved_ranges: Arc<[(u64, u64)]>,
    pub pinned_store: Option<Arc<dyn PhysicalPageStore>>,
}

pub type WrittenVirtualRanges = (u64, Option<Vec<(u64, u64)>>);
pub type AliasedVirtualRangesVersioned = (u64, Option<Vec<(u64, u64)>>);

pub trait PhysicalPageStore: Send + Sync {
    fn write_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError>;

    fn read_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError>;

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError>;

    fn snapshot_mapped_virtual_ranges(&self) -> Result<Option<MappedVirtualRanges>, RuntimeError> {
        Ok(None)
    }

    fn written_virtual_ranges_since(
        &self,
        cursor: u64,
    ) -> Result<WrittenVirtualRanges, RuntimeError> {
        Ok((cursor, None))
    }

    fn aliased_virtual_ranges(&self) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        Ok(None)
    }

    fn aliased_virtual_ranges_versioned(
        &self,
        _since_gen: u64,
    ) -> Result<Option<AliasedVirtualRangesVersioned>, RuntimeError> {
        Ok(None)
    }

    fn expand_aliased_dirty_ranges(
        &self,
        _dirty_va_ranges: &[(u64, u64)],
    ) -> Result<Option<Vec<(u64, u64)>>, RuntimeError> {
        Ok(None)
    }

    fn take_same_pfn_skipped_pages(&self) -> u64 {
        0
    }

    fn take_read_actor_calls(&self) -> u64 {
        0
    }

    fn copy_page_mappings(
        &self,
        pool_va: u64,
        pool_page_count: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError>;
}

pub struct PhysicalPageStoreSlot;

impl Capability for PhysicalPageStoreSlot {
    type Object = Arc<dyn PhysicalPageStore>;
}

pub trait PhysicalPageStoreConsumer: Send + Sync {
    fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>);
}

pub struct PhysicalPageStoreConsumerSlot;

impl Capability for PhysicalPageStoreConsumerSlot {
    type Object = Box<dyn PhysicalPageStoreConsumer>;
}
