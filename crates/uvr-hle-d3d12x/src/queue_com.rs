// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{FramePaceSample, PipelineResolver, SubmissionTicket};
use uvr_guest_mem::{read_com_proxy_handle, write_u64};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::D3D12CommandQueueDesc;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::fence_cascade::{
    FenceAdvanceEffects, advance_fence_and_cascade, attach_deferred_signal,
    collect_incomplete_wait_tickets, dedup_tickets_by_role, dispatch_fence_effects,
};
use crate::guids::COMMAND_QUEUE_IIDS;
use crate::object_com::{
    ObjectSlotTarget, com_err, com_ok, handle_object_slot, log_trap_slot, write_sret,
};
use crate::queue_page_mappings::queue_copy_page_mappings_batch_x;
use crate::queue_present::queue_present_x;
use crate::queue_submit::queue_execute_command_lists;
use crate::state::{D3D12XInner, DeferredFenceSignal, ObjectTables, PendingFenceSignal};
use crate::state_services::D3D12XServices;

pub(crate) fn queue_invoke_object_slot_on_tables(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    let Some(queue) = tables.command_queues.get_mut(&handle) else {
        return Some(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    handle_object_slot(
        services,
        &mut queue.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12CommandQueue,
            handle,
            supported_iids: COMMAND_QUEUE_IIDS,
            parent_device_handle: Some(queue.device_handle),
        },
        slot,
        args,
    )
}

pub fn invoke_command_queue(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    slot: u16,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    if matches!(slot, 0 | 3..=7) {
        match inner.tables.invoke_queue_object_slot(handle, slot, args) {
            Ok(Some(outcome)) => return outcome,
            Ok(None) => {}
            Err(err) => return com_err(&err),
        }
    }

    match slot {
        8 | 9 | 11..=13 | 23 | 24 => com_ok(HRESULT_S_OK),
        10 | 35 => queue_execute_command_lists(inner, handle, args, live_guest_mem),
        14 | 16 => queue_signal(inner, handle, args),
        15 | 17 => queue_wait(inner, handle, args),
        18 => queue_get_timestamp_frequency(args),
        19 => queue_get_clock_calibration(inner, args),
        20 => queue_get_desc(inner, handle, args),
        31 => queue_copy_page_mappings_batch_x(inner, handle, args),
        32 => queue_present_x(inner, handle, args),
        _ => log_trap_slot(&inner.services, "ID3D12CommandQueue", slot, args),
    }
}

pub(crate) fn notify_graphics_frame_boundary(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    latest_gpu_ticket: Option<SubmissionTicket>,
) {
    let frame_duration_ns = match inner.tables.record_frame_boundary(dev_handle) {
        Ok(duration) => duration,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: failed recording graphics frame boundary: {err}");
            return;
        }
    };
    if let Err(err) = resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns,
        target_frame_ns: None,
        latest_gpu_ticket,
    }) {
        eprintln!("uvr-hle-d3d12x: pipeline frame boundary update failed: {err}");
    }
}

pub(crate) fn resolve_pending_fence_waits(
    tables: &mut ObjectTables,
    queue_handle: u64,
    completed_write_seq: u64,
) {
    let Some(pending) = tables
        .command_queues
        .get_mut(&queue_handle)
        .map(|q| std::mem::take(&mut q.pending_fence_waits))
    else {
        return;
    };
    if pending.is_empty() {
        return;
    }
    let mut resolved_tickets = Vec::new();
    let mut unresolved = Vec::new();
    let mut required_write_seq = 0u64;
    for (fence_handle, target_value) in pending {
        let Some(fence) = tables.fences.get(&fence_handle) else {
            continue;
        };
        if fence.completed_value() >= target_value {
            continue;
        }
        if let Some(sig) = fence
            .pending_signals
            .iter()
            .find(|sig| sig.value >= target_value)
        {
            resolved_tickets.extend_from_slice(&sig.tickets);
            if completed_write_seq < sig.required_write_seq {
                required_write_seq = required_write_seq.max(sig.required_write_seq);
                unresolved.push((fence_handle, target_value));
            }
        } else {
            unresolved.push((fence_handle, target_value));
        }
    }
    if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
        if !resolved_tickets.is_empty() {
            let merged =
                dedup_tickets_by_role(queue.pending_waits.iter().copied().chain(resolved_tickets));
            queue.pending_waits = merged;
        }
        queue.last_write_seq = queue.last_write_seq.max(required_write_seq);
        queue.pending_fence_waits = unresolved;
    }
}

pub(crate) fn queue_signal_on_tables(
    tables: &mut ObjectTables,
    handle: u64,
    fence_handle: u64,
    value: u64,
    completed_write_seq: u64,
) -> Result<FenceAdvanceEffects, ComCallOutcome> {
    if !tables.command_queues.contains_key(&handle) {
        return Err(com_err(&D3D12XError::UnknownHandle { handle }));
    }
    resolve_pending_fence_waits(tables, handle, completed_write_seq);
    let Some((dev_handle, last_ticket, pending_waits, pending_fence_waits, required_write_seq)) =
        tables.command_queues.get(&handle).map(|q| {
            (
                q.device_handle,
                q.last_ticket,
                q.pending_waits.clone(),
                q.pending_fence_waits.clone(),
                q.last_write_seq,
            )
        })
    else {
        return Err(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    if !tables.fences.contains_key(&fence_handle) {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let gpu_dev = tables.gpu_device_for(dev_handle);
    if pending_fence_waits.is_empty() {
        let tickets = match gpu_dev.as_ref() {
            Some(dev) => {
                match collect_incomplete_wait_tickets(dev.as_ref(), last_ticket, &pending_waits) {
                    Ok(tickets) => tickets,
                    Err(err) => return Err(com_err(&D3D12XError::from(err))),
                }
            }
            None => Vec::new(),
        };
        if !tickets.is_empty() || completed_write_seq < required_write_seq {
            if let Some(fence) = tables.fences.get_mut(&fence_handle) {
                fence.pending_signals.push(PendingFenceSignal {
                    value,
                    tickets: tickets.clone(),
                    required_write_seq,
                });
            }
            Ok(FenceAdvanceEffects {
                advanced_any: false,
                ready_events: Vec::new(),
                worker_jobs: vec![(fence_handle, gpu_dev, value, tickets)],
            })
        } else {
            Ok(advance_fence_and_cascade(
                tables,
                fence_handle,
                value,
                completed_write_seq,
            ))
        }
    } else {
        let mut effects = FenceAdvanceEffects::default();
        let deferred = DeferredFenceSignal {
            target_fence: fence_handle,
            target_value: value,
            remaining_waits: pending_fence_waits,
            gpu_tickets: dedup_tickets_by_role(last_ticket.into_iter().chain(pending_waits)),
            gpu_device: gpu_dev,
            required_write_seq,
        };
        match attach_deferred_signal(tables, deferred, &mut effects, completed_write_seq) {
            Ok(Some((fh, val))) => {
                let cascaded = advance_fence_and_cascade(tables, fh, val, completed_write_seq);
                effects.advanced_any |= cascaded.advanced_any;
                effects.ready_events.extend(cascaded.ready_events);
                effects.worker_jobs.extend(cascaded.worker_jobs);
                Ok(effects)
            }
            Ok(None) => Ok(effects),
            Err(err) => Err(com_err(&err)),
        }
    }
}

fn queue_signal(inner: &Arc<D3D12XInner>, handle: u64, args: &[u64]) -> ComCallOutcome {
    let fence_ptr = args.first().copied().unwrap_or(0);
    let value = args.get(1).copied().unwrap_or(0);
    // SAFETY: Caller passed `pFence` as an `ID3D12Fence *` COM proxy.
    let Ok(fence_handle) =
        (unsafe { read_com_proxy_handle(fence_ptr, ComInterfaceId::D3D12Fence) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };

    let effects = match inner.tables.queue_signal(handle, fence_handle, value) {
        Ok(Ok(effects)) => effects,
        Ok(Err(outcome)) => return outcome,
        Err(err) => return com_err(&err),
    };

    dispatch_fence_effects(inner, effects);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn queue_wait_on_tables(
    tables: &mut ObjectTables,
    handle: u64,
    fence_handle: u64,
    value: u64,
    completed_write_seq: u64,
) -> ComCallOutcome {
    if !tables.command_queues.contains_key(&handle) {
        return com_err(&D3D12XError::UnknownHandle { handle });
    }
    let Some(fence) = tables.fences.get(&fence_handle) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if fence.completed_value() < value {
        if let Some(queue) = tables.command_queues.get_mut(&handle) {
            queue.pending_fence_waits.push((fence_handle, value));
        }
        resolve_pending_fence_waits(tables, handle, completed_write_seq);
    }
    com_ok(HRESULT_S_OK)
}

fn queue_wait(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let fence_ptr = args.first().copied().unwrap_or(0);
    let value = args.get(1).copied().unwrap_or(0);
    // SAFETY: Caller passed `pFence` as an `ID3D12Fence *` COM proxy.
    let Ok(fence_handle) =
        (unsafe { read_com_proxy_handle(fence_ptr, ComInterfaceId::D3D12Fence) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    inner
        .tables
        .queue_wait(handle, fence_handle, value)
        .unwrap_or_else(|err| com_err(&err))
}

fn queue_get_timestamp_frequency(args: &[u64]) -> ComCallOutcome {
    let out_ptr = args.first().copied().unwrap_or(0);
    if out_ptr == 0 {
        return com_ok(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passed non-null `pFrequency` (`UINT64 *`).
    if unsafe { write_u64(out_ptr, 1_000_000_000) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_S_OK)
}

fn queue_get_clock_calibration(inner: &D3D12XInner, args: &[u64]) -> ComCallOutcome {
    let ticks = inner.queue_clock_ticks_ns();
    for idx in [0usize, 1usize] {
        let ptr = args.get(idx).copied().unwrap_or(0);
        if ptr != 0 {
            // SAFETY: Caller passed non-null timestamp output pointer (`UINT64 *`).
            if unsafe { write_u64(ptr, ticks) }.is_err() {
                return com_ok(HRESULT_E_POINTER);
            }
        }
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn queue_get_desc_on_tables(
    tables: &ObjectTables,
    handle: u64,
) -> D3D12CommandQueueDesc {
    tables
        .command_queues
        .get(&handle)
        .map_or_else(D3D12CommandQueueDesc::default, |queue| queue.desc)
}

fn queue_get_desc(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let ret_ptr = args.first().copied().unwrap_or(0);
    let desc = match inner.tables.queue_get_desc(handle) {
        Ok(desc) => desc,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: ID3D12CommandQueue::GetDesc error: {err}");
            D3D12CommandQueueDesc::default()
        }
    };
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_COMMAND_QUEUE_DESC` via MSVC x64 `sret` ABI.
    unsafe { write_sret(ret_ptr, desc) }
}
