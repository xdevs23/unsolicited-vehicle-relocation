// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_gfx_core::{
    BufferHandle, DescriptorBindingWrite, DescriptorResourceRef, InlineSamplerBinding,
    RootArgumentLayout, SamplerDesc,
};

use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, descriptor_increment_size};
use crate::descriptor_mem::{SamplerSlotState, read_heap_slot_sampler};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::queue_ops_draw::DrawTranslateCtx;
use crate::state::{
    BoundRootView, CbvSrvUavDescriptor, DescriptorHeapState, ObjectTables, RootViewSource,
};
use crate::uma_mirror::UmaStagingView;

struct WriteCollector {
    writes: Vec<DescriptorBindingWrite>,
    low_bits: [u64; 4],
}

impl WriteCollector {
    fn with_capacity(cap: usize) -> Self {
        Self {
            writes: Vec::with_capacity(cap),
            low_bits: [0; 4],
        }
    }

    fn bit_slot(set: u32, binding: u32) -> Option<(usize, u64)> {
        let set_idx = usize::try_from(set).ok()?;
        (set_idx < 4 && binding < 64).then_some((set_idx, 1u64 << binding))
    }

    fn contains(&self, set: u32, binding: u32) -> bool {
        Self::bit_slot(set, binding).map_or_else(
            || {
                self.writes
                    .iter()
                    .any(|w| w.set == set && w.binding == binding)
            },
            |(idx, bit)| (self.low_bits[idx] & bit) != 0,
        )
    }

    fn push(&mut self, set: u32, binding: u32, resource: DescriptorResourceRef) {
        let fresh = if let Some((idx, bit)) = Self::bit_slot(set, binding) {
            let is_new = (self.low_bits[idx] & bit) == 0;
            self.low_bits[idx] |= bit;
            is_new
        } else {
            !self
                .writes
                .iter()
                .any(|w| w.set == set && w.binding == binding)
        };
        if fresh {
            self.writes.push(DescriptorBindingWrite {
                set,
                binding,
                resource,
            });
        }
    }
}

struct SamplerScanConfig<'a> {
    heap: &'a DescriptorHeapState,
    sampler_views: &'a HashMap<u64, SamplerDesc>,
    base_cpu: u64,
    scan_slots: u32,
    live_guest_mem: bool,
    stop_on_empty: bool,
    table_layout: Option<(&'a RootArgumentLayout, u32)>,
}

fn scan_sampler_slots_into(
    cfg: &SamplerScanConfig<'_>,
    out: &mut WriteCollector,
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
        let Some(binding) = cfg.table_layout.map_or(Some(slot_idx), |(layout, param)| {
            layout.table_binding(param, slot_idx)
        }) else {
            break;
        };
        if !cfg.stop_on_empty && out.contains(2, binding) {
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
                out.push(2, binding, DescriptorResourceRef::Sampler(desc));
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
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &DescriptorTableCache,
    base_gpu_handle: u64,
    slot_limit: Option<u32>,
    table_layout: Option<(&RootArgumentLayout, u32)>,
    out: &mut WriteCollector,
) -> Option<u32> {
    if slot_limit == Some(0) {
        return Some(0);
    }
    let dev = ctx.tables.devices.get(&ctx.dev_handle)?;
    let (heap, base_cpu, remaining_slots) =
        desc_cache.find_sampler_heap(ctx.tables, base_gpu_handle)?;
    let scan_slots = slot_limit.map_or(remaining_slots, |limit| remaining_slots.min(limit));
    let mut visited = 0u32;
    scan_sampler_slots_into(
        &SamplerScanConfig {
            heap,
            sampler_views: &dev.sampler_views,
            base_cpu,
            scan_slots,
            live_guest_mem: ctx.live_guest_mem,
            stop_on_empty: slot_limit.is_none(),
            table_layout,
        },
        out,
        Some(&mut visited),
    );
    Some(visited)
}

fn append_bound_sampler_heap(
    ctx: DrawTranslateCtx<'_>,
    heap_handle: u64,
    slot_limit: Option<u32>,
    out: &mut WriteCollector,
) {
    if slot_limit == Some(0) {
        return;
    }
    let Some(dev) = ctx.tables.devices.get(&ctx.dev_handle) else {
        return;
    };
    let Some(heap) = ctx.tables.descriptor_heaps.get(&heap_handle) else {
        return;
    };
    if heap.device_handle != ctx.dev_handle
        || heap.desc.heap_type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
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
            live_guest_mem: ctx.live_guest_mem,
            stop_on_empty: false,
            table_layout: None,
        },
        out,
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
) -> Option<(u32, DescriptorResourceRef)> {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
            ..
        } => {
            let res = tables.resources.get(&resource_handle)?;
            let buffer = res.gpu_buffer?;
            let remaining = res.byte_size.saturating_sub(offset).max(1);
            let range = if size == 0 {
                remaining
            } else {
                size.min(remaining).max(1)
            };
            Some((0, buf_ref(buffer, offset, range)))
        }
        CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size } => {
            let (buffer, offset) = uma_staging?.resolve(gpu_va, size)?;
            Some((0, buf_ref(buffer, offset, size.max(1))))
        }
        CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav,
            view,
        } => {
            let image = tables.resources.get(&resource_handle)?.gpu_image?;
            let set = if is_uav { 3 } else { 1 };
            Some((set, DescriptorResourceRef::Image { image, view }))
        }
    }
}

fn append_sampler_writes(
    out: &mut WriteCollector,
    samplers: impl IntoIterator<Item = (u32, SamplerDesc)>,
) {
    for (binding, sampler) in samplers {
        out.push(2, binding, DescriptorResourceRef::Sampler(sampler));
    }
}

#[derive(Clone, Copy)]
enum RootViewPass {
    Resource,
    RawUma,
}

fn append_root_view_writes(
    ctx: DrawTranslateCtx<'_>,
    root_views: &[BoundRootView],
    root_layout: Option<&RootArgumentLayout>,
    pass: RootViewPass,
    out: &mut WriteCollector,
) {
    for view in root_views {
        let binding = match root_layout {
            Some(layout) => {
                let Some(b) = layout.root_descriptor_binding(view.param_index) else {
                    continue;
                };
                b
            }
            None => view.param_index,
        };
        let resolved = match (pass, view.source) {
            (RootViewPass::Resource, RootViewSource::Resource { handle, offset }) => {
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
            (RootViewPass::RawUma, RootViewSource::RawUma { gpu_va }) => ctx
                .uma_staging
                .and_then(|s| s.resolve_root_view(gpu_va))
                .map(|(buffer, offset, range)| (0, buf_ref(buffer, offset, range))),
            _ => None,
        };
        if let Some((set, resource)) = resolved {
            out.push(set, binding, resource);
        }
    }
}

pub(crate) struct DescriptorWriteInputs<'a> {
    pub inline_samplers: &'a [InlineSamplerBinding],
    pub root_views: &'a [BoundRootView],
    pub root_tables: &'a [(u32, u64)],
    pub root_signature: Option<u64>,
    pub pso_root_layout: Option<&'a RootArgumentLayout>,
    pub bound_sampler_heap: Option<u64>,
    pub resource_slot_limit: Option<u32>,
    pub sampler_slot_limit: Option<u32>,
    pub uses_sampler_heap: bool,
}

fn append_resource_table_entries(
    ctx: DrawTranslateCtx<'_>,
    descriptors: &[(u32, CbvSrvUavDescriptor)],
    table_layout: Option<(&RootArgumentLayout, u32)>,
    out: &mut WriteCollector,
) {
    for &(slot_idx, desc) in descriptors {
        let Some(binding) = table_layout.map_or(Some(slot_idx), |(layout, param_idx)| {
            layout.table_binding(param_idx, slot_idx)
        }) else {
            continue;
        };
        if let Some((set, resource)) =
            resolve_descriptor_resource(ctx.tables, ctx.uma_staging, desc)
        {
            out.push(set, binding, resource);
        }
    }
}

fn table_scan_limit(
    layout: &RootArgumentLayout,
    param_idx: u32,
    slot_limit: Option<u32>,
) -> Option<u32> {
    let Some(base) = layout.table_base_binding(param_idx) else {
        return Some(0);
    };
    let remaining_used = match slot_limit {
        Some(limit) if limit <= base => return Some(0),
        Some(limit) => Some(limit - base),
        None => None,
    };
    match layout.table_slot_count(param_idx) {
        Some(Some(count)) => Some(remaining_used.map_or(count, |rem| count.min(rem))),
        Some(None) => remaining_used,
        None => Some(0),
    }
}

fn append_root_tables(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    inputs: &DescriptorWriteInputs<'_>,
    root_layout: Option<&RootArgumentLayout>,
    out: &mut WriteCollector,
) -> (bool, u32) {
    let mut has_explicit_sampler_table = false;
    let mut max_table_sampler_slots = 0u32;
    for &(param_idx, base_gpu_handle) in inputs.root_tables {
        if let Some(layout) = root_layout {
            match layout.table_is_sampler(param_idx) {
                Some(false) => {
                    let limit = table_scan_limit(layout, param_idx, inputs.resource_slot_limit);
                    if limit == Some(0) {
                        continue;
                    }
                    let descriptors = desc_cache.get_or_scan(
                        ctx.tables,
                        base_gpu_handle,
                        ctx.live_guest_mem,
                        limit,
                    );
                    append_resource_table_entries(
                        ctx,
                        descriptors.as_ref(),
                        Some((layout, param_idx)),
                        out,
                    );
                }
                Some(true) => {
                    let limit = table_scan_limit(layout, param_idx, inputs.sampler_slot_limit);
                    if let Some(visited) = append_table_samplers(
                        ctx,
                        desc_cache,
                        base_gpu_handle,
                        limit,
                        Some((layout, param_idx)),
                        out,
                    ) {
                        has_explicit_sampler_table = true;
                        max_table_sampler_slots = max_table_sampler_slots.max(visited);
                    }
                }
                None => {}
            }
        } else {
            let descriptors = desc_cache.get_or_scan(
                ctx.tables,
                base_gpu_handle,
                ctx.live_guest_mem,
                inputs.resource_slot_limit,
            );
            if !descriptors.is_empty() {
                append_resource_table_entries(ctx, descriptors.as_ref(), None, out);
                continue;
            }
            if let Some(visited) = append_table_samplers(
                ctx,
                desc_cache,
                base_gpu_handle,
                inputs.sampler_slot_limit,
                None,
                out,
            ) {
                has_explicit_sampler_table = true;
                max_table_sampler_slots = max_table_sampler_slots.max(visited);
            }
        }
    }
    (has_explicit_sampler_table, max_table_sampler_slots)
}

pub(crate) fn build_descriptor_writes(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    inputs: &DescriptorWriteInputs<'_>,
) -> Vec<DescriptorBindingWrite> {
    let root_layout = inputs.pso_root_layout.or_else(|| {
        inputs
            .root_signature
            .and_then(|h| ctx.tables.root_signatures.get(&h))
            .map(|rs| &rs.root_argument_layout)
    });
    let mut out = WriteCollector::with_capacity(
        inputs.inline_samplers.len() + inputs.root_views.len() + inputs.root_tables.len(),
    );
    for entry in inputs.inline_samplers {
        out.push(
            entry.set,
            entry.binding,
            DescriptorResourceRef::Sampler(entry.desc),
        );
    }
    append_root_view_writes(
        ctx,
        inputs.root_views,
        root_layout,
        RootViewPass::Resource,
        &mut out,
    );
    let (has_explicit_sampler_table, max_table_sampler_slots) =
        append_root_tables(ctx, desc_cache, inputs, root_layout, &mut out);
    append_root_view_writes(
        ctx,
        inputs.root_views,
        root_layout,
        RootViewPass::RawUma,
        &mut out,
    );
    if let Some(rs_handle) = inputs.root_signature
        && let Some(rs) = ctx.tables.root_signatures.get(&rs_handle)
    {
        append_sampler_writes(&mut out, rs.static_samplers.iter().copied());
    }
    if !inputs.uses_sampler_heap
        && let Some(heap_handle) = inputs.bound_sampler_heap
    {
        let bound_heap_limit = match inputs.sampler_slot_limit {
            Some(limit) => Some(limit),
            None if has_explicit_sampler_table => Some(max_table_sampler_slots),
            None => None,
        };
        append_bound_sampler_heap(ctx, heap_handle, bound_heap_limit, &mut out);
    }
    out.writes
}
