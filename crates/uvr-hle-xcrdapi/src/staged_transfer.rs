// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_guest_mem::{GuestMemError, try_read_slice, validate_ptr_alignment};
use uvr_runtime_core::PhysicalPageStore;

use crate::error::{PageTableSide, XcrdError};
use crate::status::LateSlot;
use crate::uring_actor::{JobDestination, JobSource};
use crate::uring_ring::allocate_read_buffer;

const PHYSICAL_PAGE_BYTES: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestPageTable {
    side: PageTableSide,
    pfn_array_ptr: u64,
    page_count: usize,
    first_page_offset: usize,
}

impl GuestPageTable {
    pub(crate) fn covering(
        side: PageTableSide,
        pfn_array_ptr: u64,
        first_page_offset: usize,
        len: usize,
    ) -> Result<Self, XcrdError> {
        if first_page_offset >= PHYSICAL_PAGE_BYTES {
            return Err(XcrdError::PageOffsetOutOfRange {
                side,
                first_page_offset,
            });
        }
        let page_count = if len == 0 {
            0
        } else {
            let page_count = first_page_offset
                .checked_add(len)
                .ok_or(XcrdError::PageTableRead {
                    side,
                    pfn_array_ptr,
                    page_count: 0,
                    source: GuestMemError::SizeOverflow,
                })?
                .div_ceil(PHYSICAL_PAGE_BYTES);
            if let Err(source) = validate_ptr_alignment::<u64>(pfn_array_ptr) {
                return Err(XcrdError::PageTableRead {
                    side,
                    pfn_array_ptr,
                    page_count,
                    source,
                });
            }
            page_count
        };
        Ok(Self {
            side,
            pfn_array_ptr,
            page_count,
            first_page_offset,
        })
    }

    fn read_pfns(self) -> Result<Box<[u64]>, XcrdError> {
        let byte_len =
            self.page_count
                .checked_mul(size_of::<u64>())
                .ok_or(XcrdError::PageTableRead {
                    side: self.side,
                    pfn_array_ptr: self.pfn_array_ptr,
                    page_count: self.page_count,
                    source: GuestMemError::SizeOverflow,
                })?;
        // SAFETY: Unavoidable guest memory access; the caller passed a `const UINT64 *` page-number array completed before the call that submits this batch (`Submit`, or the `EnqueueRequest` that reaches queue capacity), and that call blocks until this read returns. Unmapped pages are reported as an error.
        let bytes = unsafe { try_read_slice(self.pfn_array_ptr, byte_len) }.map_err(|source| {
            XcrdError::PageTableRead {
                side: self.side,
                pfn_array_ptr: self.pfn_array_ptr,
                page_count: self.page_count,
                source,
            }
        })?;
        let mut pfns = Vec::new();
        pfns.try_reserve_exact(self.page_count)
            .map_err(|source| XcrdError::AllocationCapacity { source })?;
        pfns.extend(
            bytes
                .as_chunks::<{ size_of::<u64>() }>()
                .0
                .iter()
                .map(|&entry| u64::from_ne_bytes(entry)),
        );
        Ok(pfns.into_boxed_slice())
    }
}

pub enum StagedSource {
    Ready(JobSource),
    PhysicalPages { table: GuestPageTable, len: usize },
}

impl StagedSource {
    pub(crate) fn resolve(
        self,
        page_store: &LateSlot<dyn PhysicalPageStore>,
    ) -> Result<JobSource, XcrdError> {
        let (table, len) = match self {
            Self::Ready(source) => return Ok(source),
            Self::PhysicalPages { table, len } => (table, len),
        };
        let pfns = table.read_pfns()?;
        let mut bytes = allocate_read_buffer(len)?;
        if len > 0 {
            page_store
                .get()
                .ok_or(XcrdError::PhysicalPageStoreUnavailable)?
                .read_pages(&pfns, table.first_page_offset, &mut bytes)
                .map_err(|source| XcrdError::PhysicalPageIo {
                    operation: "physical page source read",
                    source,
                })?;
        }
        Ok(JobSource::Memory { bytes })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedDestination {
    VirtualAddress(u64),
    PhysicalPages(GuestPageTable),
}

impl StagedDestination {
    pub(crate) fn resolve(self) -> Result<JobDestination, XcrdError> {
        match self {
            Self::VirtualAddress(addr) => Ok(JobDestination::VirtualAddress(addr)),
            Self::PhysicalPages(table) => Ok(JobDestination::PhysicalPages {
                pfns: table.read_pfns()?,
                first_page_offset: table.first_page_offset,
            }),
        }
    }
}
