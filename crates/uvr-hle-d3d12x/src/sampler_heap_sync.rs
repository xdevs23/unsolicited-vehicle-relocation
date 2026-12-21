// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;

use uvr_gfx_core::{GpuFeatureFlags, SamplerHeapUpdate};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    descriptor_increment_size,
};
use crate::descriptor_mem::{SamplerSlotState, read_heap_slot_sampler};
use crate::error::D3D12XError;
use crate::state::{ObjectTables, RecordedCmdOp, RecordedIndirectTarget};

fn collect_sampler_heap_handles(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> Vec<u64> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return Vec::new();
    };
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    for op in recorded_ops {
        let info = match op {
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => Some((
                state.bound_sampler_heap,
                state.pipeline_digest,
                &state.variant,
            )),
            RecordedCmdOp::Dispatch(state) => Some((
                state.bound_sampler_heap,
                state.pipeline_digest,
                &state.variant,
            )),
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => Some((
                    state.bound_sampler_heap,
                    state.pipeline_digest,
                    &state.variant,
                )),
                RecordedIndirectTarget::Compute(state) => Some((
                    state.bound_sampler_heap,
                    state.pipeline_digest,
                    &state.variant,
                )),
            },
            _ => None,
        };
        let candidate = info.and_then(|(bound_heap, digest, variant)| {
            let heap_h = bound_heap?;
            let pipeline = dev.resolved_pipelines.get(&(digest, variant.clone()))?;
            dev.pipeline_uses_sampler_heap
                .get(pipeline)
                .copied()
                .unwrap_or(false)
                .then_some(heap_h)
        });
        if let Some(heap_h) = candidate
            && seen.insert(heap_h)
        {
            ordered.push(heap_h);
        }
    }
    ordered
}

fn collect_sampler_heap_updates(
    tables: &ObjectTables,
    dev_handle: u64,
    heap_handle: u64,
    descriptor_count: u32,
    inc: u64,
    live_guest_mem: bool,
) -> Vec<SamplerHeapUpdate> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return Vec::new();
    };
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        return Vec::new();
    };
    let use_guest_mem = live_guest_mem && heap.host_alloc.is_some();
    let mut changed = Vec::new();
    for slot_idx in 0..descriptor_count {
        let Some(cpu_handle) = u64::from(slot_idx)
            .checked_mul(inc)
            .and_then(|off| heap.cpu_start.checked_add(off))
        else {
            break;
        };
        if cpu_handle >= heap.cpu_end {
            break;
        }
        let current = if use_guest_mem {
            match read_heap_slot_sampler(heap, cpu_handle, live_guest_mem) {
                Some(SamplerSlotState::Valid(desc)) => Some(desc),
                Some(SamplerSlotState::Zeroed) | None => None,
            }
        } else {
            dev.sampler_views.get(&cpu_handle).copied()
        };
        let Ok(slot_usize) = usize::try_from(slot_idx) else {
            break;
        };
        let synced = heap.synced_samplers.get(slot_usize).copied().flatten();
        if let Some(desc) = current
            && synced != Some(desc)
        {
            changed.push(SamplerHeapUpdate {
                index: slot_idx,
                sampler: desc,
            });
        }
    }
    changed
}

pub(crate) fn sync_bound_sampler_heaps(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Result<(), D3D12XError> {
    let Some(gpu_dev) = tables.gpu_device_for(dev_handle) else {
        return Ok(());
    };
    if !gpu_dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING)
    {
        return Ok(());
    }
    let heap_handles = collect_sampler_heap_handles(tables, dev_handle, recorded_ops);
    if heap_handles.is_empty() {
        return Ok(());
    }

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    if inc == 0 {
        return Ok(());
    }

    for heap_handle in heap_handles {
        let Some((descriptor_count, existing_set)) =
            tables.descriptor_heaps.get(&heap_handle).and_then(|heap| {
                let shader_visible =
                    (heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
                (heap.device_handle == dev_handle
                    && heap.desc.heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
                    && shader_visible)
                    .then_some((heap.desc.num_descriptors.max(1), heap.gpu_sampler_heap_set))
            })
        else {
            continue;
        };
        let count_usize =
            usize::try_from(descriptor_count).map_err(|_| D3D12XError::InvalidArgument)?;

        let set_handle = if let Some(handle) = existing_set {
            handle
        } else {
            let created = gpu_dev
                .create_sampler_heap_set(descriptor_count)
                .map_err(D3D12XError::from)?;
            if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                heap.gpu_device = Some(Arc::clone(&gpu_dev));
                heap.gpu_sampler_heap_set = Some(created);
                heap.synced_samplers = vec![None; count_usize];
            }
            created
        };

        let updates = collect_sampler_heap_updates(
            tables,
            dev_handle,
            heap_handle,
            descriptor_count,
            inc,
            live_guest_mem,
        );

        if !updates.is_empty() {
            gpu_dev
                .update_sampler_heap_set(set_handle, &updates)
                .map_err(D3D12XError::from)?;
            if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                if heap.synced_samplers.len() < count_usize {
                    heap.synced_samplers.resize(count_usize, None);
                }
                for update in updates {
                    if let Ok(slot_usize) = usize::try_from(update.index)
                        && let Some(slot) = heap.synced_samplers.get_mut(slot_usize)
                    {
                        *slot = Some(update.sampler);
                    }
                }
            }
        }
    }
    Ok(())
}
