// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    descriptor_increment_size,
};
use crate::descriptor_mem::{DescriptorSlotState, DescriptorVaResolver, read_heap_slot_descriptor};
use crate::state::{
    CbvSrvUavDescriptor, DescriptorHeapState, ObjectTables, RootBindingView, TableScanLimit,
};

type TableCacheKey = (u64, Option<u32>);
type CachedTableEntries = Arc<[(u32, CbvSrvUavDescriptor)]>;

struct IndexedHeap {
    heap_handle: u64,
    gpu_start: u64,
    heap_span: u64,
}

struct HeapGpuIndex {
    inc: u64,
    heaps: Vec<IndexedHeap>,
    prefix_max_end: Vec<u64>,
}

impl HeapGpuIndex {
    fn new(tables: &ObjectTables, dev_handle: u64, heap_type: u32) -> Self {
        let inc = u64::from(descriptor_increment_size(heap_type));
        let mut heaps = Vec::new();
        if inc > 0 {
            for (&heap_handle, heap) in &tables.descriptor_heaps {
                if heap.device_handle != dev_handle
                    || heap.desc.heap_type != heap_type
                    || heap.gpu_start == 0
                {
                    continue;
                }
                if let Some(heap_span) = u64::from(heap.desc.num_descriptors).checked_mul(inc)
                    && heap_span > 0
                {
                    heaps.push(IndexedHeap {
                        heap_handle,
                        gpu_start: heap.gpu_start,
                        heap_span,
                    });
                }
            }
        }
        heaps.sort_unstable_by_key(|h| (h.gpu_start, h.heap_handle));
        let mut prefix_max_end = Vec::with_capacity(heaps.len());
        let mut max_end = 0u64;
        for h in &heaps {
            max_end = max_end.max(h.gpu_start.saturating_add(h.heap_span));
            prefix_max_end.push(max_end);
        }
        Self {
            inc,
            heaps,
            prefix_max_end,
        }
    }

    fn find_heap<'a>(
        &self,
        tables: &'a ObjectTables,
        base_gpu_handle: u64,
    ) -> Option<(&'a DescriptorHeapState, u64, u32)> {
        if self.inc == 0 || self.heaps.is_empty() {
            return None;
        }
        let mut idx = self
            .heaps
            .partition_point(|h| h.gpu_start <= base_gpu_handle);
        let mut best: Option<(u64, (&'a DescriptorHeapState, u64, u32))> = None;
        while idx > 0 {
            idx -= 1;
            let max_end = self.prefix_max_end[idx];
            if max_end <= base_gpu_handle && max_end != u64::MAX {
                break;
            }
            let entry = &self.heaps[idx];
            let Some(offset) = base_gpu_handle.checked_sub(entry.gpu_start) else {
                continue;
            };
            if offset >= entry.heap_span {
                continue;
            }
            let Some(heap) = tables.descriptor_heaps.get(&entry.heap_handle) else {
                continue;
            };
            let Some(base_cpu) = heap.cpu_start.checked_add(offset) else {
                continue;
            };
            let Some(remaining) = entry
                .heap_span
                .checked_sub(offset)
                .map(|rem| rem.div_ceil(self.inc))
            else {
                continue;
            };
            let Ok(remaining_slots) = u32::try_from(remaining) else {
                continue;
            };
            if best.is_none_or(|(best_h, _)| entry.heap_handle < best_h) {
                best = Some((entry.heap_handle, (heap, base_cpu, remaining_slots)));
            }
        }
        best.map(|(_, found)| found)
    }
}

pub(crate) struct DescriptorTableCache {
    dev_handle: u64,
    cbv_heaps: HeapGpuIndex,
    sampler_heaps: HeapGpuIndex,
    entries: HashMap<TableCacheKey, CachedTableEntries>,
    empty: CachedTableEntries,
}

impl DescriptorTableCache {
    #[must_use]
    pub(crate) fn new(tables: &ObjectTables, dev_handle: u64) -> Self {
        Self {
            dev_handle,
            cbv_heaps: HeapGpuIndex::new(
                tables,
                dev_handle,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            ),
            sampler_heaps: HeapGpuIndex::new(
                tables,
                dev_handle,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            ),
            entries: HashMap::new(),
            empty: Arc::from([]),
        }
    }

    pub(crate) fn find_sampler_heap<'a>(
        &self,
        tables: &'a ObjectTables,
        base_gpu_handle: u64,
    ) -> Option<(&'a DescriptorHeapState, u64, u32)> {
        self.sampler_heaps.find_heap(tables, base_gpu_handle)
    }

    fn scan_heap_slots(
        &self,
        tables: &ObjectTables,
        heap: &DescriptorHeapState,
        base_cpu: u64,
        remaining_slots: u32,
        live_guest_mem: bool,
        slot_limit: Option<u32>,
    ) -> Vec<(u32, CbvSrvUavDescriptor)> {
        let Some(dev) = tables.devices.get(&self.dev_handle) else {
            return Vec::new();
        };
        let scan_slots = slot_limit.map_or(remaining_slots, |limit| remaining_slots.min(limit));
        let use_guest_mem = live_guest_mem && heap.host_alloc.is_some();
        let va_resolver = DescriptorVaResolver {
            va_map: &dev.va_map,
            resources: &tables.resources,
            companions: &dev.storage_companions,
        };
        let mut entries = Vec::new();
        for slot_idx in 0..scan_slots {
            let Some(cpu_handle) = u64::from(slot_idx)
                .checked_mul(self.cbv_heaps.inc)
                .and_then(|off| base_cpu.checked_add(off))
            else {
                break;
            };
            if cpu_handle >= heap.cpu_end {
                break;
            }
            let slot = if use_guest_mem {
                read_heap_slot_descriptor(heap, va_resolver, cpu_handle, live_guest_mem)
            } else {
                dev.cbv_srv_uav_views
                    .get(&cpu_handle)
                    .copied()
                    .map(DescriptorSlotState::Valid)
            };
            match slot {
                Some(DescriptorSlotState::Valid(desc)) => entries.push((slot_idx, desc)),
                Some(DescriptorSlotState::Null) => {}
                Some(DescriptorSlotState::Zeroed) | None => {
                    if slot_limit.is_none() {
                        break;
                    }
                }
            }
        }
        entries
    }

    pub(crate) fn scan_with_limit(
        &mut self,
        tables: &ObjectTables,
        base_gpu_handle: u64,
        live_guest_mem: bool,
        limit: TableScanLimit,
    ) -> Option<CachedTableEntries> {
        let slot_limit = match limit {
            TableScanLimit::Skip => return None,
            TableScanLimit::Bounded(n) => Some(n),
            TableScanLimit::Unbounded => None,
        };
        Some(self.get_or_scan(tables, base_gpu_handle, live_guest_mem, slot_limit))
    }

    pub(crate) fn try_visit_resource_tables<E>(
        &mut self,
        tables: &ObjectTables,
        bindings: RootBindingView<'_>,
        live_guest_mem: bool,
        mut visit: impl FnMut(CbvSrvUavDescriptor) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some(plan) = tables.resource_table_scan_plan(self.dev_handle, bindings) else {
            return Ok(());
        };
        for &(param_idx, base_gpu_handle) in bindings.root_tables {
            let Some(descriptors) = self.scan_with_limit(
                tables,
                base_gpu_handle,
                live_guest_mem,
                plan.limit_for_param(param_idx),
            ) else {
                continue;
            };
            for &(slot_idx, desc) in descriptors.as_ref() {
                for routed in plan.route_descriptor(param_idx, slot_idx, desc) {
                    visit(routed)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn visit_resource_tables(
        &mut self,
        tables: &ObjectTables,
        bindings: RootBindingView<'_>,
        live_guest_mem: bool,
        mut visit: impl FnMut(CbvSrvUavDescriptor),
    ) {
        let Ok(()) = self.try_visit_resource_tables::<std::convert::Infallible>(
            tables,
            bindings,
            live_guest_mem,
            |desc| {
                visit(desc);
                Ok(())
            },
        );
    }

    pub(crate) fn get_or_scan(
        &mut self,
        tables: &ObjectTables,
        base_gpu_handle: u64,
        live_guest_mem: bool,
        slot_limit: Option<u32>,
    ) -> CachedTableEntries {
        if slot_limit == Some(0) {
            return Arc::clone(&self.empty);
        }
        let key = (base_gpu_handle, slot_limit);
        if let Some(cached) = self.entries.get(&key) {
            return Arc::clone(cached);
        }
        let scanned = self
            .cbv_heaps
            .find_heap(tables, base_gpu_handle)
            .map_or_else(Vec::new, |(heap, base_cpu, remaining_slots)| {
                self.scan_heap_slots(
                    tables,
                    heap,
                    base_cpu,
                    remaining_slots,
                    live_guest_mem,
                    slot_limit,
                )
            });
        let shared: CachedTableEntries = Arc::from(scanned);
        self.entries.extend([(key, Arc::clone(&shared))]);
        shared
    }
}
