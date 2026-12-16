// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{GraphicsDevice, SubmissionTicket};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{D3D12XError, HRESULT_S_OK};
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

pub(crate) fn drain_satisfied_events(fence: &mut FenceState) -> Vec<NonZeroU64> {
    let mut ready = Vec::new();
    let completed = fence.completed_value();
    fence.pending_events.retain(|&(target, ev_handle)| {
        if target <= completed {
            ready.push(ev_handle);
            false
        } else {
            true
        }
    });
    ready
}

fn refresh_fence_completion(
    fence: &mut FenceState,
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
) -> Result<(bool, Vec<NonZeroU64>), D3D12XError> {
    let prev = fence.completed_value();
    let mut completed = prev;
    if let Some(dev) = gpu_device {
        let mut remaining = Vec::new();
        for &(val, ticket) in &fence.pending_signals {
            if dev.is_ticket_completed(ticket)? {
                completed = completed.max(val);
            } else {
                remaining.push((val, ticket));
            }
        }
        fence.pending_signals = remaining;
    } else {
        for (val, _) in fence.pending_signals.drain(..) {
            completed = completed.max(val);
        }
    }
    if completed > prev {
        fence.set_completed_value(completed);
    }
    let advanced = completed > prev;
    Ok((advanced, drain_satisfied_events(fence)))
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

pub(crate) fn wait_for_gpu_ticket(
    fence_handle: u64,
    gpu_dev: &Arc<dyn GraphicsDevice>,
    ticket: SubmissionTicket,
) -> bool {
    match gpu_dev.is_ticket_completed(ticket) {
        Ok(true) => true,
        Ok(false) => match gpu_dev.wait_ticket(ticket) {
            Ok(()) => true,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: fence 0x{fence_handle:x} GPU ticket wait failed: {err}");
                false
            }
        },
        Err(err) => {
            eprintln!(
                "uvr-hle-d3d12x: fence 0x{fence_handle:x} GPU ticket status check failed: {err}"
            );
            false
        }
    }
}

pub(crate) fn apply_completed_gpu_signal(inner: &D3D12XInner, fence_handle: u64, sig_val: u64) {
    let ready_events = match inner.lock_tables() {
        Ok(mut tables) => {
            if let Some(fence) = tables.fences.get_mut(&fence_handle) {
                fence.advance_completed_value(sig_val);
                drain_satisfied_events(fence)
            } else {
                Vec::new()
            }
        }
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: fence completion lock failed: {err}");
            Vec::new()
        }
    };
    inner.notify_fences();
    signal_events(inner, &ready_events);
}

pub(crate) fn complete_gpu_signal_and_notify(
    inner: &D3D12XInner,
    fence_handle: u64,
    gpu_dev: &Arc<dyn GraphicsDevice>,
    sig_val: u64,
    ticket: SubmissionTicket,
) {
    if !wait_for_gpu_ticket(fence_handle, gpu_dev, ticket) {
        inner.notify_fences();
        return;
    }
    apply_completed_gpu_signal(inner, fence_handle, sig_val);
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

fn fence_get_completed_value(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let (completed, advanced, ready_events) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValue lock error: {err}");
                return com_ok(u64::MAX);
            }
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_ok(u64::MAX);
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_ok(u64::MAX);
        };
        match refresh_fence_completion(fence, gpu_dev.as_ref()) {
            Ok((adv, events)) => (fence.completed_value(), adv, events),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValue GPU query failed: {err}");
                return com_ok(u64::MAX);
            }
        }
    };
    if advanced {
        inner.notify_fences();
    }
    signal_events(inner, &ready_events);
    com_ok(completed)
}

fn fence_get_completed_value_ptr(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let (ptr, advanced, ready_events) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: GetCompletedValuePtrX lock error: {err}");
                return com_ok(0);
            }
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_ok(0);
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_ok(0);
        };
        let (adv, events) = if fence.pending_signals.is_empty() {
            (false, Vec::new())
        } else {
            match refresh_fence_completion(fence, gpu_dev.as_ref()) {
                Ok(res) => res,
                Err(err) => {
                    eprintln!("uvr-hle-d3d12x: GetCompletedValuePtrX GPU query failed: {err}");
                    (false, Vec::new())
                }
            }
        };
        (fence.completed_value_ptr(), adv, events)
    };
    if advanced {
        inner.notify_fences();
    }
    signal_events(inner, &ready_events);
    com_ok(ptr)
}

fn wait_fence_synchronously(inner: &D3D12XInner, handle: u64, target_value: u64) -> ComCallOutcome {
    loop {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let (advanced, ready_events) = match refresh_fence_completion(fence, gpu_dev.as_ref()) {
            Ok(res) => res,
            Err(err) => return com_err(&err),
        };
        let completed_now = fence.completed_value() >= target_value;
        let pending_gpu = if completed_now {
            None
        } else {
            fence
                .pending_signals
                .iter()
                .copied()
                .find(|&(val, _)| val >= target_value)
                .and_then(|(sig_val, ticket)| {
                    gpu_dev
                        .as_ref()
                        .map(|dev| (Arc::clone(dev), sig_val, ticket))
                })
        };

        if completed_now {
            drop(tables);
            if advanced {
                inner.notify_fences();
            }
            signal_events(inner, &ready_events);
            return com_ok(HRESULT_S_OK);
        }

        if let Some((dev, sig_val, ticket)) = pending_gpu {
            drop(tables);
            if advanced {
                inner.notify_fences();
            }
            signal_events(inner, &ready_events);
            if let Err(err) = dev.wait_ticket(ticket) {
                return com_err(&D3D12XError::from(err));
            }
            let extra_events = {
                let mut tables_after = match inner.lock_tables() {
                    Ok(guard) => guard,
                    Err(err) => return com_err(&err),
                };
                if let Some(f) = tables_after.fences.get_mut(&handle) {
                    f.advance_completed_value(sig_val);
                    drain_satisfied_events(f)
                } else {
                    Vec::new()
                }
            };
            inner.notify_fences();
            signal_events(inner, &extra_events);
            return com_ok(HRESULT_S_OK);
        }

        if !ready_events.is_empty() {
            drop(tables);
            if advanced {
                inner.notify_fences();
            }
            signal_events(inner, &ready_events);
            continue;
        }

        if advanced {
            inner.notify_fences();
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

    let (ready_now, advanced, wait_job, ready_events) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let (adv, events) = match refresh_fence_completion(fence, gpu_dev.as_ref()) {
            Ok(res) => res,
            Err(err) => return com_err(&err),
        };
        if fence.completed_value() >= target_value {
            (true, adv, None, events)
        } else {
            fence.pending_events.push((target_value, event_handle));
            let job = fence
                .pending_signals
                .iter()
                .copied()
                .find(|&(val, _)| val >= target_value)
                .and_then(|(sig_val, ticket)| gpu_dev.map(|dev| (dev, sig_val, ticket)));
            (false, adv, job, events)
        }
    };

    if advanced {
        inner.notify_fences();
    }
    signal_events(inner, &ready_events);

    if ready_now {
        signal_events(inner, &[event_handle]);
        return com_ok(HRESULT_S_OK);
    }

    if let Some((gpu_dev, sig_val, ticket)) = wait_job {
        inner.enqueue_gpu_fence_signal(handle, gpu_dev, sig_val, ticket);
    }

    com_ok(HRESULT_S_OK)
}

fn fence_cpu_signal(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let value = args.first().copied().unwrap_or(0);
    let ready_events = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        fence.advance_completed_value(value);
        drain_satisfied_events(fence)
    };
    inner.notify_fences();
    signal_events(inner, &ready_events);
    com_ok(HRESULT_S_OK)
}
