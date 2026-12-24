// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::ReplyReceiver;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComCallOutcome, EventLane, FenceSignalError, FenceSignalSink};

use crate::D3D12XModule;
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fence_cascade::{
    FenceAdvanceEffects, dispatch_fence_effects, refresh_fence_and_cascade,
};
use crate::guids::{COMMAND_ALLOCATOR_IIDS, FENCE_IIDS};
use crate::object_com::{ObjectSlotTarget, com_err, com_not_impl, com_ok, handle_object_slot};
use crate::state::{D3D12XInner, FenceState, ObjectTables};
use crate::state_services::{D3D12XServices, FenceSyncFlags};
use crate::tables_msg::FenceWaitStep;

pub fn invoke_command_allocator(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(alloc) = tables.command_allocators.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        services,
        &mut alloc.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12CommandAllocator,
            handle,
            supported_iids: COMMAND_ALLOCATOR_IIDS,
            parent_device_handle: Some(alloc.device_handle),
        },
        slot,
        args,
    ) {
        return outcome;
    }
    if matches!(slot, 8 | 9) {
        return com_ok(HRESULT_S_OK);
    }
    com_not_impl()
}

pub(crate) fn signal_events(inner: &D3D12XInner, events: &[NonZeroU64]) {
    if events.is_empty() {
        return;
    }
    let Some(host) = inner.current_carrier_host() else {
        for &ev in events {
            eprintln!(
                "uvr-hle-d3d12x: no carrier host attached to signal Win32 event 0x{:x}",
                ev.get()
            );
        }
        return;
    };
    for &ev in events {
        if let Err(err) = host.signal_event(EventLane::General, ev) {
            eprintln!(
                "uvr-hle-d3d12x: failed to signal Win32 event 0x{:x}: {err}",
                ev.get()
            );
        }
    }
}

pub(crate) fn apply_completed_gpu_signal(
    inner: &Arc<D3D12XInner>,
    fence_handle: u64,
    sig_val: u64,
) {
    match inner
        .tables
        .advance_fence_and_cascade(fence_handle, sig_val, false)
    {
        Ok(effects) => dispatch_fence_effects(inner, effects),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: fence completion update failed: {err}");
        }
    }
}

pub(crate) fn fence_invoke_object_slot_on_tables(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    let Some(fence) = tables.fences.get_mut(&handle) else {
        return Some(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    handle_object_slot(
        services,
        &mut fence.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12Fence,
            handle,
            supported_iids: FENCE_IIDS,
            parent_device_handle: Some(fence.device_handle),
        },
        slot,
        args,
    )
}

pub fn invoke_fence(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(slot, 0 | 3..=7) {
        match inner.tables.invoke_fence_object_slot(handle, slot, args) {
            Ok(Some(outcome)) => return outcome,
            Ok(None) => {}
            Err(err) => return com_err(&err),
        }
    }

    inner.queue_waits.recheck_external_waits();
    match slot {
        8 => fence_get_completed_value(inner, handle),
        9 => fence_set_event_on_completion(inner, handle, args),
        10 => fence_cpu_signal(inner, handle, args),
        11 => fence_get_creation_flags(inner, handle),
        12 => fence_get_completed_value_ptr(inner, handle),
        _ => com_not_impl(),
    }
}

fn fence_get_creation_flags(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    match inner.tables.fast_views().fence(handle) {
        Some(fence) => com_ok(u64::from(fence.flags())),
        None => com_err(&D3D12XError::UnknownHandle { handle }),
    }
}

pub(crate) fn fence_get_completed_value_on_tables(
    tables: &mut ObjectTables,
    handle: u64,
    completed_write_seq: u64,
) -> (u64, FenceAdvanceEffects) {
    if !tables.fences.contains_key(&handle) {
        return (u64::MAX, FenceAdvanceEffects::default());
    }
    let effects = match refresh_fence_and_cascade(tables, handle, completed_write_seq) {
        Ok(effects) => effects,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GetCompletedValue GPU query failed: {err}");
            return (u64::MAX, FenceAdvanceEffects::default());
        }
    };
    let completed = tables
        .fences
        .get(&handle)
        .map_or(u64::MAX, FenceState::completed_value);
    (completed, effects)
}

fn fence_get_completed_value(inner: &Arc<D3D12XInner>, handle: u64) -> ComCallOutcome {
    let Some(fast) = inner.tables.fast_views().fence(handle) else {
        return com_ok(u64::MAX);
    };
    if !fast.has_pending_signals() {
        return com_ok(fast.completed_value());
    }
    let (completed, effects) = match inner.tables.fence_get_completed_value(handle) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GetCompletedValue error: {err}");
            return com_ok(u64::MAX);
        }
    };
    dispatch_fence_effects(inner, effects);
    com_ok(completed)
}

pub(crate) fn fence_get_completed_value_ptr_on_tables(
    tables: &mut ObjectTables,
    handle: u64,
    completed_write_seq: u64,
) -> (u64, FenceAdvanceEffects) {
    let Some(has_pending) = tables
        .fences
        .get(&handle)
        .map(FenceState::has_pending_signals)
    else {
        return (0, FenceAdvanceEffects::default());
    };
    let effects = if has_pending {
        match refresh_fence_and_cascade(tables, handle, completed_write_seq) {
            Ok(effects) => effects,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValuePtrX GPU query failed: {err}");
                FenceAdvanceEffects::default()
            }
        }
    } else {
        FenceAdvanceEffects::default()
    };
    let ptr = tables
        .fences
        .get(&handle)
        .map_or(0, FenceState::completed_value_ptr);
    (ptr, effects)
}

fn fence_get_completed_value_ptr(inner: &Arc<D3D12XInner>, handle: u64) -> ComCallOutcome {
    let Some(fast) = inner.tables.fast_views().fence(handle) else {
        return com_ok(0);
    };
    if !fast.has_pending_signals() {
        return com_ok(fast.completed_value_ptr());
    }
    let (ptr, effects) = match inner.tables.fence_get_completed_value_ptr(handle) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GetCompletedValuePtrX error: {err}");
            return com_ok(0);
        }
    };
    dispatch_fence_effects(inner, effects);
    com_ok(ptr)
}

pub(crate) fn poll_or_register_fence_wait_on_tables(
    tables: &mut ObjectTables,
    fence_sync: &FenceSyncFlags,
    handle: u64,
    target_value: u64,
    register_waiter: &mut dyn FnMut(u64) -> ReplyReceiver<()>,
) -> Result<FenceWaitStep, D3D12XError> {
    let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
        return Err(D3D12XError::UnknownHandle { handle });
    };
    let gpu_dev = tables.gpu_device_for(dev_handle);
    let effects = refresh_fence_and_cascade(tables, handle, fence_sync.completed_write_seq())?;
    let Some(fence) = tables.fences.get(&handle) else {
        return Err(D3D12XError::UnknownHandle { handle });
    };
    if fence.completed_value() >= target_value {
        return Ok(FenceWaitStep::Completed { effects });
    }
    if let Some((dev, sig_val, tickets)) = fence
        .pending_signals()
        .iter()
        .find(|sig| sig.value >= target_value)
        .and_then(|sig| {
            if fence_sync.has_pending_write_values(sig.required_write_seq) {
                return None;
            }
            gpu_dev
                .as_ref()
                .map(|dev| (Arc::clone(dev), sig.value, sig.tickets.clone()))
        })
    {
        return Ok(FenceWaitStep::WaitGpuTickets {
            gpu_dev: dev,
            sig_val,
            tickets,
            effects,
        });
    }
    if effects.advanced_any || !effects.ready_events.is_empty() || !effects.worker_jobs.is_empty() {
        return Ok(FenceWaitStep::RetryAfterEffects { effects });
    }
    if fence_sync.is_shut_down() {
        return Err(D3D12XError::DeviceRemoved);
    }
    let notify = register_waiter(handle);
    Ok(FenceWaitStep::WaitForNotification { notify })
}

fn wait_fence_synchronously(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    target_value: u64,
) -> ComCallOutcome {
    loop {
        match inner
            .tables
            .poll_or_register_fence_wait(handle, target_value)
        {
            Ok(FenceWaitStep::Completed { effects }) => {
                dispatch_fence_effects(inner, effects);
                return com_ok(HRESULT_S_OK);
            }
            Ok(FenceWaitStep::WaitGpuTickets {
                gpu_dev,
                sig_val,
                tickets,
                effects,
            }) => {
                dispatch_fence_effects(inner, effects);
                for ticket in tickets {
                    if let Err(err) = gpu_dev.wait_ticket(ticket) {
                        return com_err(&D3D12XError::from(err));
                    }
                }
                let extra_effects = match inner
                    .tables
                    .advance_fence_and_cascade(handle, sig_val, false)
                {
                    Ok(extra) => extra,
                    Err(err) => return com_err(&err),
                };
                dispatch_fence_effects(inner, extra_effects);
                return com_ok(HRESULT_S_OK);
            }
            Ok(FenceWaitStep::RetryAfterEffects { effects }) => {
                dispatch_fence_effects(inner, effects);
            }
            Ok(FenceWaitStep::WaitForNotification { notify }) => {
                if let Err(err) = notify.recv() {
                    return com_err(&D3D12XError::from(err));
                }
            }
            Err(err) => return com_err(&err),
        }
    }
}

pub(crate) fn fence_set_event_on_tables(
    tables: &mut ObjectTables,
    fence_sync: &FenceSyncFlags,
    handle: u64,
    target_value: u64,
    event_handle: NonZeroU64,
) -> Result<FenceAdvanceEffects, D3D12XError> {
    let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
        return Err(D3D12XError::UnknownHandle { handle });
    };
    let gpu_dev = tables.gpu_device_for(dev_handle);
    let mut effects = refresh_fence_and_cascade(tables, handle, fence_sync.completed_write_seq())?;
    let Some(fence) = tables.fences.get_mut(&handle) else {
        return Err(D3D12XError::UnknownHandle { handle });
    };
    if fence.completed_value() >= target_value {
        effects.ready_events.push(event_handle);
    } else {
        fence.pending_events.push((target_value, event_handle));
        if let Some(sig) = fence
            .pending_signals()
            .iter()
            .find(|sig| sig.value >= target_value)
            && (gpu_dev.is_some() || fence_sync.has_pending_write_values(sig.required_write_seq))
        {
            effects
                .worker_jobs
                .push((handle, gpu_dev, sig.value, sig.tickets.clone()));
        }
    }
    Ok(effects)
}

fn fence_set_event_on_completion(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let target_value = args.first().copied().unwrap_or(0);
    let event_raw = args.get(1).copied().unwrap_or(0);
    let Some(event_handle) = NonZeroU64::new(event_raw) else {
        return wait_fence_synchronously(inner, handle, target_value);
    };
    let effects =
        match inner
            .tables
            .fence_set_event_on_completion(handle, target_value, event_handle)
        {
            Ok(effects) => effects,
            Err(err) => return com_err(&err),
        };
    dispatch_fence_effects(inner, effects);
    com_ok(HRESULT_S_OK)
}

fn signal_fence_value(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    value: u64,
) -> Result<(), D3D12XError> {
    let effects = inner
        .tables
        .advance_fence_and_cascade(handle, value, true)?;
    inner.queue_waits.recheck_external_waits();
    dispatch_fence_effects(inner, effects);
    Ok(())
}

fn fence_cpu_signal(inner: &Arc<D3D12XInner>, handle: u64, args: &[u64]) -> ComCallOutcome {
    let value = args.first().copied().unwrap_or(0);
    match signal_fence_value(inner, handle, value) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}

impl FenceSignalSink for D3D12XModule {
    fn signal_fence(&self, fence_handle: u64, value: u64) -> Result<(), FenceSignalError> {
        signal_fence_value(&self.inner, fence_handle, value).map_err(|err| match err {
            D3D12XError::UnknownHandle { handle } => FenceSignalError::UnknownFence { handle },
            _ => FenceSignalError::StatePoisoned,
        })
    }
}
