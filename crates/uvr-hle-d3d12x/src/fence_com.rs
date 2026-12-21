// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComCallOutcome, FenceSignalError, FenceSignalSink};

use crate::D3D12XModule;
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fence_cascade::{
    FenceAdvanceEffects, advance_fence_and_cascade, dispatch_fence_effects,
    refresh_fence_and_cascade,
};
use crate::guids::{COMMAND_ALLOCATOR_IIDS, FENCE_IIDS};
use crate::object_com::{ObjectSlotTarget, com_err, com_not_impl, com_ok, handle_object_slot};
use crate::state::{D3D12XInner, FenceState};

pub fn invoke_command_allocator(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(alloc) = tables.command_allocators.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        inner,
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
        if let Err(err) = host.signal_event(ev) {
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
    let effects = match inner.lock_tables() {
        Ok(mut tables) => advance_fence_and_cascade(
            &mut tables,
            fence_handle,
            sig_val,
            inner.completed_write_seq(),
        ),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: fence completion lock failed: {err}");
            FenceAdvanceEffects::default()
        }
    };
    inner.notify_fences();
    dispatch_fence_effects(inner, effects);
}

pub fn invoke_fence(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(slot, 0 | 3..=7) {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        if let Some(outcome) = handle_object_slot(
            inner,
            &mut fence.meta,
            &ObjectSlotTarget {
                iface: ComInterfaceId::D3D12Fence,
                handle,
                supported_iids: FENCE_IIDS,
                parent_device_handle: Some(fence.device_handle),
            },
            slot,
            args,
        ) {
            return outcome;
        }
    }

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
    let tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(fence) = tables.fences.get(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    com_ok(u64::from(fence.flags))
}

fn fence_get_completed_value(inner: &Arc<D3D12XInner>, handle: u64) -> ComCallOutcome {
    let (completed, effects) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValue lock error: {err}");
                return com_ok(u64::MAX);
            }
        };
        if !tables.fences.contains_key(&handle) {
            return com_ok(u64::MAX);
        }
        let effects =
            match refresh_fence_and_cascade(&mut tables, handle, inner.completed_write_seq()) {
                Ok(effects) => effects,
                Err(err) => {
                    eprintln!("uvr-hle-d3d12x: GetCompletedValue GPU query failed: {err}");
                    return com_ok(u64::MAX);
                }
            };
        let completed = tables
            .fences
            .get(&handle)
            .map_or(u64::MAX, FenceState::completed_value);
        (completed, effects)
    };
    dispatch_fence_effects(inner, effects);
    com_ok(completed)
}

fn fence_get_completed_value_ptr(inner: &Arc<D3D12XInner>, handle: u64) -> ComCallOutcome {
    let (ptr, effects) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValuePtrX lock error: {err}");
                return com_ok(0);
            }
        };
        let Some(has_pending) = tables
            .fences
            .get(&handle)
            .map(|f| !f.pending_signals.is_empty())
        else {
            return com_ok(0);
        };
        let effects = if has_pending {
            match refresh_fence_and_cascade(&mut tables, handle, inner.completed_write_seq()) {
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
    };
    dispatch_fence_effects(inner, effects);
    com_ok(ptr)
}

fn wait_fence_synchronously(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    target_value: u64,
) -> ComCallOutcome {
    loop {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let effects =
            match refresh_fence_and_cascade(&mut tables, handle, inner.completed_write_seq()) {
                Ok(effects) => effects,
                Err(err) => return com_err(&err),
            };
        let Some(fence) = tables.fences.get(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let completed_now = fence.completed_value() >= target_value;
        let pending_gpu = if completed_now {
            None
        } else {
            fence
                .pending_signals
                .iter()
                .find(|sig| sig.value >= target_value)
                .and_then(|sig| {
                    if inner.has_pending_write_values(sig.required_write_seq) {
                        return None;
                    }
                    gpu_dev
                        .as_ref()
                        .map(|dev| (Arc::clone(dev), sig.value, sig.tickets.clone()))
                })
        };

        if completed_now {
            drop(tables);
            dispatch_fence_effects(inner, effects);
            return com_ok(HRESULT_S_OK);
        }

        if let Some((dev, sig_val, tickets)) = pending_gpu {
            drop(tables);
            dispatch_fence_effects(inner, effects);
            for ticket in tickets {
                if let Err(err) = dev.wait_ticket(ticket) {
                    return com_err(&D3D12XError::from(err));
                }
            }
            let extra_effects = {
                let mut tables_after = match inner.lock_tables() {
                    Ok(guard) => guard,
                    Err(err) => return com_err(&err),
                };
                advance_fence_and_cascade(
                    &mut tables_after,
                    handle,
                    sig_val,
                    inner.completed_write_seq(),
                )
            };
            inner.notify_fences();
            dispatch_fence_effects(inner, extra_effects);
            return com_ok(HRESULT_S_OK);
        }

        if effects.advanced_any
            || !effects.ready_events.is_empty()
            || !effects.worker_jobs.is_empty()
        {
            drop(tables);
            dispatch_fence_effects(inner, effects);
            continue;
        }

        if inner.is_fence_worker_shut_down() {
            drop(tables);
            return com_err(&D3D12XError::DeviceRemoved);
        }

        let waited = match inner.wait_fences(tables) {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        drop(waited);
    }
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

    let (ready_now, mut effects) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let mut effects =
            match refresh_fence_and_cascade(&mut tables, handle, inner.completed_write_seq()) {
                Ok(effects) => effects,
                Err(err) => return com_err(&err),
            };
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        if fence.completed_value() >= target_value {
            (true, effects)
        } else {
            fence.pending_events.push((target_value, event_handle));
            if let Some(sig) = fence
                .pending_signals
                .iter()
                .find(|sig| sig.value >= target_value)
                && (gpu_dev.is_some() || inner.has_pending_write_values(sig.required_write_seq))
            {
                effects
                    .worker_jobs
                    .push((handle, gpu_dev, sig.value, sig.tickets.clone()));
            }
            (false, effects)
        }
    };

    if ready_now {
        effects.ready_events.push(event_handle);
    }
    dispatch_fence_effects(inner, effects);
    com_ok(HRESULT_S_OK)
}

fn signal_fence_value(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    value: u64,
) -> Result<(), D3D12XError> {
    let effects = {
        let mut tables = inner.lock_tables()?;
        if !tables.fences.contains_key(&handle) {
            return Err(D3D12XError::UnknownHandle { handle });
        }
        advance_fence_and_cascade(&mut tables, handle, value, inner.completed_write_seq())
    };
    inner.notify_fences();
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
