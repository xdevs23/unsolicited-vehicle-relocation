// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_gfx_core::{BufferHandle, DescriptorBindingWrite, DescriptorResourceRef, SamplerDesc};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    descriptor_increment_size,
};
use crate::descriptor_mem::{
    DescriptorSlotState, SamplerSlotState, read_heap_slot_descriptor, read_heap_slot_sampler,
};
use crate::queue_ops_draw::DrawTranslateCtx;
use crate::state::{
    BoundRootView, CbvSrvUavDescriptor, DescriptorHeapState, ObjectTables, RootViewSource,
};
use crate::uma_mirror::UmaStagingView;

fn find_table_heap(
    tables: &ObjectTables,
    dev_handle: u64,
    heap_type: u32,
    base_gpu_handle: u64,
) -> Option<(&DescriptorHeapState, u64, u32, u64)> {
    let inc = u64::from(descriptor_increment_size(heap_type));
    if inc == 0 {
        return None;
    }
    tables
        .descriptor_heaps
        .iter()
        .filter_map(|(&heap_handle, heap)| {
            if heap.device_handle != dev_handle
                || heap.desc.heap_type != heap_type
                || heap.gpu_start == 0
            {
                return None;
            }
            let heap_span = u64::from(heap.desc.num_descriptors).checked_mul(inc)?;
            let offset = base_gpu_handle.checked_sub(heap.gpu_start)?;
            if offset >= heap_span {
                return None;
            }
            let base_cpu = heap.cpu_start.checked_add(offset)?;
            let remaining = heap_span.checked_sub(offset)?.div_ceil(inc);
            let remaining_slots = u32::try_from(remaining).ok()?;
            Some((heap_handle, (heap, base_cpu, remaining_slots, inc)))
        })
        .min_by_key(|&(heap_handle, _)| heap_handle)
        .map(|(_, found)| found)
}

pub(crate) fn collect_table_descriptors(
    tables: &ObjectTables,
    dev_handle: u64,
    base_gpu_handle: u64,
    live_guest_mem: bool,
    slot_limit: Option<u32>,
) -> Vec<(u32, CbvSrvUavDescriptor)> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return Vec::new();
    };
    let Some((heap, base_cpu, remaining_slots, inc)) = find_table_heap(
        tables,
        dev_handle,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        base_gpu_handle,
    ) else {
        return Vec::new();
    };

    let scan_slots = slot_limit.map_or(remaining_slots, |limit| remaining_slots.min(limit));
    let use_guest_mem = live_guest_mem && heap.host_alloc.is_some();
    let mut entries = Vec::new();
    for slot_idx in 0..scan_slots {
        let Some(cpu_handle) = u64::from(slot_idx)
            .checked_mul(inc)
            .and_then(|off| base_cpu.checked_add(off))
        else {
            break;
        };
        if cpu_handle >= heap.cpu_end {
            break;
        }
        let slot = if use_guest_mem {
            read_heap_slot_descriptor(
                heap,
                &dev.va_map,
                &tables.resources,
                cpu_handle,
                live_guest_mem,
            )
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

struct WrittenBindings {
    low_bits: [u64; 4],
}

impl WrittenBindings {
    const fn new() -> Self {
        Self { low_bits: [0; 4] }
    }

    fn bit_slot(set: u32, binding: u32) -> Option<(usize, u64)> {
        let set_idx = usize::try_from(set).ok()?;
        (set_idx < 4 && binding < 64).then_some((set_idx, 1u64 << binding))
    }

    fn contains(&self, writes: &[DescriptorBindingWrite], set: u32, binding: u32) -> bool {
        Self::bit_slot(set, binding).map_or_else(
            || writes.iter().any(|w| w.set == set && w.binding == binding),
            |(idx, bit)| (self.low_bits[idx] & bit) != 0,
        )
    }

    fn insert(&mut self, writes: &[DescriptorBindingWrite], set: u32, binding: u32) -> bool {
        if let Some((idx, bit)) = Self::bit_slot(set, binding) {
            let fresh = (self.low_bits[idx] & bit) == 0;
            self.low_bits[idx] |= bit;
            return fresh;
        }
        !writes.iter().any(|w| w.set == set && w.binding == binding)
    }
}

fn push_unique_write(
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
    set: u32,
    binding: u32,
    resource: DescriptorResourceRef,
) {
    if written.insert(writes, set, binding) {
        writes.push(DescriptorBindingWrite {
            set,
            binding,
            resource,
        });
    }
}

struct SamplerScanConfig<'a> {
    heap: &'a DescriptorHeapState,
    sampler_views: &'a HashMap<u64, SamplerDesc>,
    base_cpu: u64,
    scan_slots: u32,
    live_guest_mem: bool,
    stop_on_empty: bool,
}

fn scan_sampler_slots_into(
    cfg: &SamplerScanConfig<'_>,
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
    mut max_visited: Option<&mut u32>,
) {
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    if inc == 0 {
        return;
    }
    let use_guest_mem = cfg.live_guest_mem && cfg.heap.host_alloc.is_some();
    if !use_guest_mem && cfg.sampler_views.is_empty() {
        return;
    }
    for slot_idx in 0..cfg.scan_slots {
        if !cfg.stop_on_empty && written.contains(writes, 2, slot_idx) {
            if let Some(visited) = max_visited.as_deref_mut() {
                *visited = slot_idx.saturating_add(1);
            }
            continue;
        }
        let Some(cpu_handle) = u64::from(slot_idx)
            .checked_mul(inc)
            .and_then(|off| cfg.base_cpu.checked_add(off))
        else {
            break;
        };
        if cpu_handle >= cfg.heap.cpu_end {
            break;
        }
        let slot = if use_guest_mem {
            read_heap_slot_sampler(cfg.heap, cpu_handle, cfg.live_guest_mem)
        } else {
            cfg.sampler_views
                .get(&cpu_handle)
                .copied()
                .map(SamplerSlotState::Valid)
        };
        match slot {
            Some(SamplerSlotState::Valid(desc)) => {
                if let Some(visited) = max_visited.as_deref_mut() {
                    *visited = slot_idx.saturating_add(1);
                }
                push_unique_write(
                    writes,
                    written,
                    2,
                    slot_idx,
                    DescriptorResourceRef::Sampler(desc),
                );
            }
            Some(SamplerSlotState::Null) => {
                if let Some(visited) = max_visited.as_deref_mut() {
                    *visited = slot_idx.saturating_add(1);
                }
            }
            Some(SamplerSlotState::Zeroed) | None => {
                if cfg.stop_on_empty {
                    break;
                }
            }
        }
    }
}

fn append_table_samplers(
    tables: &ObjectTables,
    dev_handle: u64,
    base_gpu_handle: u64,
    live_guest_mem: bool,
    slot_limit: Option<u32>,
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
) -> Option<u32> {
    let dev = tables.devices.get(&dev_handle)?;
    let (heap, base_cpu, remaining_slots, _) = find_table_heap(
        tables,
        dev_handle,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        base_gpu_handle,
    )?;
    let scan_slots = slot_limit.map_or(remaining_slots, |limit| remaining_slots.min(limit));
    let mut visited = 0u32;
    scan_sampler_slots_into(
        &SamplerScanConfig {
            heap,
            sampler_views: &dev.sampler_views,
            base_cpu,
            scan_slots,
            live_guest_mem,
            stop_on_empty: slot_limit.is_none(),
        },
        writes,
        written,
        Some(&mut visited),
    );
    Some(visited)
}

fn append_bound_sampler_heap(
    tables: &ObjectTables,
    dev_handle: u64,
    heap_handle: u64,
    live_guest_mem: bool,
    slot_limit: Option<u32>,
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
) {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        return;
    };
    if heap.device_handle != dev_handle || heap.desc.heap_type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
    {
        return;
    }
    let scan_slots = slot_limit.map_or(heap.desc.num_descriptors, |limit| {
        heap.desc.num_descriptors.min(limit)
    });
    if scan_slots == 0 {
        return;
    }
    scan_sampler_slots_into(
        &SamplerScanConfig {
            heap,
            sampler_views: &dev.sampler_views,
            base_cpu: heap.cpu_start,
            scan_slots,
            live_guest_mem,
            stop_on_empty: false,
        },
        writes,
        written,
        None,
    );
}

const fn buf_ref(buffer: BufferHandle, offset: u64, range: u64) -> DescriptorResourceRef {
    DescriptorResourceRef::Buffer {
        buffer,
        offset,
        range,
    }
}

fn resolve_descriptor_resource(
    tables: &ObjectTables,
    uma_staging: Option<UmaStagingView<'_>>,
    desc: CbvSrvUavDescriptor,
) -> Option<(u32, DescriptorResourceRef, bool)> {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
        } => {
            let res = tables.resources.get(&resource_handle)?;
            let buffer = res.gpu_buffer?;
            let remaining = res.byte_size.saturating_sub(offset).max(1);
            let range = if size == 0 {
                remaining
            } else {
                size.min(remaining).max(1)
            };
            Some((0, buf_ref(buffer, offset, range), true))
        }
        CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size } => {
            let (buffer, offset) = uma_staging?.resolve(gpu_va, size)?;
            Some((0, buf_ref(buffer, offset, size.max(1)), true))
        }
        CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav,
            view,
        } => {
            let image = tables.resources.get(&resource_handle)?.gpu_image?;
            let set = if is_uav { 3 } else { 1 };
            Some((set, DescriptorResourceRef::Image { image, view }, !is_uav))
        }
    }
}

fn append_sampler_writes(
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
    samplers: impl IntoIterator<Item = (u32, SamplerDesc)>,
) {
    for (binding, sampler) in samplers {
        push_unique_write(
            writes,
            written,
            2,
            binding,
            DescriptorResourceRef::Sampler(sampler),
        );
    }
}

fn append_root_view_writes(
    ctx: DrawTranslateCtx<'_>,
    root_views: &[BoundRootView],
    writes: &mut Vec<DescriptorBindingWrite>,
    written: &mut WrittenBindings,
) {
    for view in root_views {
        let resolved = match view.source {
            RootViewSource::Resource { handle, offset } => {
                ctx.tables.resources.get(&handle).and_then(|res| {
                    if let Some(buffer) = res.gpu_buffer {
                        Some((
                            0,
                            buf_ref(buffer, offset, res.byte_size.saturating_sub(offset).max(1)),
                        ))
                    } else {
                        res.gpu_image
                            .map(|image| (1, DescriptorResourceRef::Image { image, view: None }))
                    }
                })
            }
            RootViewSource::RawUma { gpu_va } => ctx
                .uma_staging
                .and_then(|s| s.resolve_root_view(gpu_va))
                .map(|(buffer, offset, range)| (0, buf_ref(buffer, offset, range))),
        };
        if let Some((set, resource)) = resolved {
            push_unique_write(writes, written, set, view.param_index, resource);
        }
    }
}

pub(crate) fn build_descriptor_writes(
    ctx: DrawTranslateCtx<'_>,
    root_views: &[BoundRootView],
    root_tables: &[(u32, u64)],
    root_signature: Option<u64>,
    bound_sampler_heap: Option<u64>,
    slot_limit: Option<u32>,
) -> Vec<DescriptorBindingWrite> {
    let mut writes = Vec::with_capacity(root_views.len() + root_tables.len());
    let mut written = WrittenBindings::new();
    append_root_view_writes(ctx, root_views, &mut writes, &mut written);

    let mut slot0_aliases: Vec<(u32, u32, DescriptorResourceRef)> = Vec::new();
    let mut has_explicit_sampler_table = false;
    let mut max_table_sampler_slots = 0u32;
    for &(param_idx, base_gpu_handle) in root_tables {
        let rs_limit = ctx.tables.root_table_slot_limit(root_signature, param_idx);
        let table_limit = slot_limit
            .zip(rs_limit)
            .map(|(p, r)| p.min(r))
            .or(slot_limit)
            .or(rs_limit);
        let descriptors = collect_table_descriptors(
            ctx.tables,
            ctx.dev_handle,
            base_gpu_handle,
            ctx.live_guest_mem,
            table_limit,
        );
        if !descriptors.is_empty() {
            for (slot_idx, desc) in descriptors {
                let Some((set, resource, allow_param_alias)) =
                    resolve_descriptor_resource(ctx.tables, ctx.uma_staging, desc)
                else {
                    continue;
                };
                push_unique_write(&mut writes, &mut written, set, slot_idx, resource);
                if slot_idx == 0 && allow_param_alias && param_idx != 0 {
                    slot0_aliases.push((set, param_idx, resource));
                }
            }
            continue;
        }
        if let Some(visited) = append_table_samplers(
            ctx.tables,
            ctx.dev_handle,
            base_gpu_handle,
            ctx.live_guest_mem,
            slot_limit,
            &mut writes,
            &mut written,
        ) {
            has_explicit_sampler_table = true;
            max_table_sampler_slots = max_table_sampler_slots.max(visited);
        }
    }
    for (set, param_idx, resource) in slot0_aliases {
        push_unique_write(&mut writes, &mut written, set, param_idx, resource);
    }
    if let Some(rs_handle) = root_signature
        && let Some(rs) = ctx.tables.root_signatures.get(&rs_handle)
    {
        append_sampler_writes(
            &mut writes,
            &mut written,
            rs.static_samplers.iter().copied(),
        );
    }
    if let Some(heap_handle) = bound_sampler_heap {
        let bound_heap_limit = match slot_limit {
            Some(limit) => Some(limit),
            None if has_explicit_sampler_table => Some(max_table_sampler_slots),
            None => None,
        };
        append_bound_sampler_heap(
            ctx.tables,
            ctx.dev_handle,
            heap_handle,
            ctx.live_guest_mem,
            bound_heap_limit,
            &mut writes,
            &mut written,
        );
    }
    writes
}
