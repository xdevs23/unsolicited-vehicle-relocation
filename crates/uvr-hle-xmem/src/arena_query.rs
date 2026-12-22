// SPDX-License-Identifier: MIT

use uvr_runtime_core::{MemoryProtect, MemoryRegionInfo};

use crate::abi::{
    MEM_COMMIT, MEM_FREE, MEM_PRIVATE, MEM_RESERVE, MemoryBasicInformation, PAGE_NOACCESS,
    PAGE_READWRITE, WorkingSetStatistics, align_down, memory_protect_to_linux_prot,
};
use crate::arena::{PageState, VirtualRegion, XMemArena};
use crate::error::XmemError;
use crate::pressure::HostMemorySnapshot;
use crate::sys::{PROT_READ, host_page_size};

impl XMemArena {
    fn build_virtual_mbi(
        region: &VirtualRegion,
        address: u64,
        page_size: u64,
    ) -> Result<(MemoryBasicInformation, MemoryProtect), XmemError> {
        let base = region.base();
        let rel = address
            .checked_sub(base)
            .ok_or(XmemError::InvalidAddress { address })?;
        let idx = usize::try_from(rel / region.step_bytes)
            .map_err(|_| XmemError::InvalidAddress { address })?;
        let (state, protect, mem_type, memory_protect) = region
            .pages
            .get(idx)
            .ok_or(XmemError::InvalidAddress { address })?
            .query_fields();

        let mut end_idx = idx + 1;
        while end_idx < region.pages.len() {
            let (next_state, next_protect, next_type, _) = region.pages[end_idx].query_fields();
            if next_state != state || next_protect != protect || next_type != mem_type {
                break;
            }
            end_idx += 1;
        }
        let query_base = align_down(address, page_size);
        let end_u64 = u64::try_from(end_idx).map_err(|_| XmemError::InvalidAddress { address })?;
        let run_bytes = end_u64
            .checked_mul(region.step_bytes)
            .ok_or(XmemError::InvalidAddress { address })?;
        let run_end = base
            .checked_add(run_bytes)
            .ok_or(XmemError::InvalidAddress { address })?;
        let region_size = run_end
            .checked_sub(query_base)
            .ok_or(XmemError::InvalidAddress { address })?;
        Ok((
            MemoryBasicInformation {
                base_address: query_base,
                allocation_base: base,
                allocation_protect: region.allocation_protect,
                partition_id: 0,
                reserved_pad: 0,
                region_size,
                state,
                protect,
                mem_type,
                tail_pad: 0,
            },
            memory_protect,
        ))
    }

    pub fn query_region_info(&self, address: u64) -> Result<MemoryRegionInfo, XmemError> {
        let page_size = host_page_size()?;
        if let Some(base) = self.region_base_containing(address)
            && let Some(region) = self.regions.get(&base)
        {
            let (info, protection) = Self::build_virtual_mbi(region, address, page_size)?;
            return Ok(MemoryRegionInfo {
                base_address: info.base_address,
                size: info.region_size,
                protection,
            });
        }
        if let Some(base) = self.heap_base_containing(address)
            && let Some(alloc) = self.heap_allocs.get(&base)
        {
            let query_base = align_down(address, page_size);
            let end = base.saturating_add(alloc.reservation.usable_size);
            return Ok(MemoryRegionInfo {
                base_address: query_base,
                size: end.saturating_sub(query_base),
                protection: MemoryProtect::ReadWrite,
            });
        }
        if let Some(base) = self.placeholder_base_containing(address)
            && let Some(&placeholder) = self.placeholders.get(&base)
        {
            let query_base = align_down(address, page_size);
            return Ok(MemoryRegionInfo {
                base_address: query_base,
                size: placeholder.end().saturating_sub(query_base),
                protection: MemoryProtect::NoAccess,
            });
        }
        Err(XmemError::UnmappedRegion {
            address,
            size: page_size,
        })
    }

    pub fn query_basic_info(&self, address: u64) -> Result<MemoryBasicInformation, XmemError> {
        let page_size = host_page_size()?;
        if let Some(base) = self.region_base_containing(address)
            && let Some(region) = self.regions.get(&base)
        {
            let (info, _) = Self::build_virtual_mbi(region, address, page_size)?;
            return Ok(info);
        }
        if let Some(base) = self.heap_base_containing(address)
            && let Some(alloc) = self.heap_allocs.get(&base)
        {
            let query_base = align_down(address, page_size);
            let end = base.saturating_add(alloc.reservation.usable_size);
            return Ok(MemoryBasicInformation {
                base_address: query_base,
                allocation_base: base,
                allocation_protect: PAGE_READWRITE,
                partition_id: 0,
                reserved_pad: 0,
                region_size: end.saturating_sub(query_base),
                state: MEM_COMMIT,
                protect: PAGE_READWRITE,
                mem_type: MEM_PRIVATE,
                tail_pad: 0,
            });
        }
        if let Some(base) = self.placeholder_base_containing(address)
            && let Some(&placeholder) = self.placeholders.get(&base)
        {
            let query_base = align_down(address, page_size);
            return Ok(MemoryBasicInformation {
                base_address: query_base,
                allocation_base: placeholder.base,
                allocation_protect: PAGE_NOACCESS,
                partition_id: 0,
                reserved_pad: 0,
                region_size: placeholder.end().saturating_sub(query_base),
                state: MEM_RESERVE,
                protect: PAGE_NOACCESS,
                mem_type: MEM_PRIVATE,
                tail_pad: 0,
            });
        }
        let query_base = align_down(address, page_size);
        let next_region = self.regions.range(query_base..).next().map(|(&b, _)| b);
        let next_heap = self.heap_allocs.range(query_base..).next().map(|(&b, _)| b);
        let next_placeholder = self
            .placeholders
            .range(query_base..)
            .next()
            .map(|(&b, _)| b);
        let next_base = [next_region, next_heap, next_placeholder]
            .into_iter()
            .flatten()
            .min();
        let region_size = match next_base {
            Some(next) if next > query_base => next - query_base,
            _ => page_size,
        };
        Ok(MemoryBasicInformation {
            base_address: query_base,
            allocation_base: 0,
            allocation_protect: 0,
            partition_id: 0,
            reserved_pad: 0,
            region_size,
            state: MEM_FREE,
            protect: PAGE_NOACCESS,
            mem_type: 0,
            tail_pad: 0,
        })
    }

    #[must_use]
    pub fn working_set_statistics(
        &self,
        flags: u64,
        snapshot: &HostMemorySnapshot,
    ) -> WorkingSetStatistics {
        let total_physical_bytes = snapshot.total_bytes;
        let available_physical_bytes = snapshot.available_bytes.min(snapshot.total_bytes);
        let allocated_physical_bytes = self.slabs.allocated_bytes();
        let host_used = total_physical_bytes.saturating_sub(available_physical_bytes);
        let committed_physical_bytes = host_used
            .max(allocated_physical_bytes)
            .min(total_physical_bytes);
        WorkingSetStatistics {
            flags,
            reserved_virtual_bytes: self.reserved_virtual_bytes,
            total_physical_bytes,
            committed_physical_bytes,
            available_physical_bytes,
            allocated_physical_bytes,
            committed_virtual_bytes: self.committed_virtual_bytes,
            active_mappings: self.active_mappings,
            reserved_pool_bytes: 0,
            reserved0: 0,
            reserved1: 0,
            reserved_tail: [0; 5],
        }
    }

    #[must_use]
    pub fn mapped_virtual_ranges(&self) -> Vec<(u64, u64)> {
        let mut ranges = Vec::with_capacity(self.heap_allocs.len() + self.regions.len());
        for (&base, alloc) in &self.heap_allocs {
            if let Some(end) = base.checked_add(alloc.reservation.usable_size)
                && end > base
            {
                ranges.push((base, end));
            }
        }
        for region in self.regions.values() {
            let step = region.step_bytes;
            if step == 0 {
                continue;
            }
            let mut run_start: Option<u64> = None;
            let mut run_end: u64 = 0;
            for (idx, &page_state) in region.pages.iter().enumerate() {
                let backed = match page_state {
                    PageState::MappedPhysical { pfn, .. } => {
                        self.slabs.io_target_for_mapped(pfn).is_some()
                    }
                    PageState::Committed {
                        protect,
                        raw_protect,
                        ..
                    } => (memory_protect_to_linux_prot(protect, raw_protect) & PROT_READ) != 0,
                    PageState::Reserved => false,
                };
                if backed
                    && let Some(page_va) = region.page_va(idx)
                    && let Some(page_end) = page_va.checked_add(step)
                {
                    if run_start.is_some() && page_va == run_end {
                        run_end = page_end;
                    } else {
                        if let Some(start) = run_start {
                            ranges.push((start, run_end));
                        }
                        run_start = Some(page_va);
                        run_end = page_end;
                    }
                } else if let Some(start) = run_start.take() {
                    ranges.push((start, run_end));
                }
            }
            if let Some(start) = run_start {
                ranges.push((start, run_end));
            }
        }
        ranges
    }
}
