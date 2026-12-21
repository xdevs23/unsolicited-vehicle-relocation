// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{GfxError, GraphicsDevice, SubmissionTicket};

use crate::error::D3D12XError;
use crate::fence_com::signal_events;
use crate::state::{
    D3D12XInner, DeferredFenceSignal, FenceState, ObjectTables, PendingFenceSignal,
};

pub(crate) type FenceWorkerJob = (
    u64,
    Option<Arc<dyn GraphicsDevice>>,
    u64,
    Vec<SubmissionTicket>,
);

#[derive(Default)]
pub(crate) struct FenceAdvanceEffects {
    pub advanced_any: bool,
    pub ready_events: Vec<NonZeroU64>,
    pub worker_jobs: Vec<FenceWorkerJob>,
}

pub(crate) fn dedup_tickets_by_role(
    tickets: impl IntoIterator<Item = SubmissionTicket>,
) -> Vec<SubmissionTicket> {
    let mut by_role: Vec<SubmissionTicket> = Vec::new();
    for ticket in tickets {
        if let Some(existing) = by_role.iter_mut().find(|t| t.role == ticket.role) {
            if ticket.point > existing.point {
                *existing = ticket;
            }
        } else {
            by_role.push(ticket);
        }
    }
    by_role
}

pub(crate) fn collect_incomplete_wait_tickets(
    dev: &dyn GraphicsDevice,
    last_ticket: Option<SubmissionTicket>,
    pending_waits: &[SubmissionTicket],
) -> Result<Vec<SubmissionTicket>, GfxError> {
    let deduped =
        dedup_tickets_by_role(last_ticket.into_iter().chain(pending_waits.iter().copied()));
    let mut incomplete = Vec::new();
    for ticket in deduped {
        if !dev.is_ticket_completed(ticket)? {
            incomplete.push(ticket);
        }
    }
    Ok(incomplete)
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

fn drain_satisfied_triggers(fence: &mut FenceState) -> Vec<DeferredFenceSignal> {
    let completed = fence.completed_value();
    let existing = std::mem::take(&mut fence.pending_triggers);
    let mut ready = Vec::new();
    let mut remaining = Vec::new();
    for (wait_val, deferred) in existing {
        if wait_val <= completed {
            ready.push(deferred);
        } else {
            remaining.push((wait_val, deferred));
        }
    }
    fence.pending_triggers = remaining;
    ready
}

pub(crate) fn attach_deferred_signal(
    tables: &mut ObjectTables,
    mut deferred: DeferredFenceSignal,
    effects: &mut FenceAdvanceEffects,
    completed_write_seq: u64,
) -> Result<Option<(u64, u64)>, D3D12XError> {
    let waits = std::mem::take(&mut deferred.remaining_waits);
    let mut wait_iter = waits.into_iter();
    while let Some((wait_fence, wait_val)) = wait_iter.next() {
        let Some(fence) = tables.fences.get(&wait_fence) else {
            continue;
        };
        if fence.completed_value() >= wait_val {
            continue;
        }
        if let Some(sig) = fence
            .pending_signals
            .iter()
            .find(|sig| sig.value >= wait_val)
        {
            deferred.gpu_tickets.extend_from_slice(&sig.tickets);
            deferred.required_write_seq = deferred.required_write_seq.max(sig.required_write_seq);
            continue;
        }
        deferred.remaining_waits = wait_iter.collect();
        if let Some(fence_mut) = tables.fences.get_mut(&wait_fence) {
            fence_mut.pending_triggers.push((wait_val, deferred));
        }
        return Ok(None);
    }

    let incomplete = if let Some(dev) = deferred.gpu_device.as_ref() {
        collect_incomplete_wait_tickets(dev.as_ref(), None, &deferred.gpu_tickets)?
    } else {
        Vec::new()
    };
    if !incomplete.is_empty() || completed_write_seq < deferred.required_write_seq {
        if let Some(target) = tables.fences.get_mut(&deferred.target_fence)
            && target.completed_value() < deferred.target_value
        {
            target.push_pending_signal(PendingFenceSignal {
                value: deferred.target_value,
                tickets: incomplete.clone(),
                required_write_seq: deferred.required_write_seq,
            });
            effects.worker_jobs.push((
                deferred.target_fence,
                deferred.gpu_device,
                deferred.target_value,
                incomplete,
            ));
        }
        return Ok(None);
    }
    Ok(Some((deferred.target_fence, deferred.target_value)))
}

pub(crate) fn advance_fence_and_cascade(
    tables: &mut ObjectTables,
    initial_fence: u64,
    value: u64,
    completed_write_seq: u64,
) -> FenceAdvanceEffects {
    let mut effects = FenceAdvanceEffects::default();
    let mut queue = VecDeque::from([(initial_fence, value)]);
    while let Some((fh, next_val)) = queue.pop_front() {
        let triggers = {
            let Some(fence) = tables.fences.get_mut(&fh) else {
                continue;
            };
            let prev = fence.completed_value();
            fence.advance_completed_value(next_val);
            if fence.completed_value() > prev {
                effects.advanced_any = true;
            }
            effects.ready_events.extend(drain_satisfied_events(fence));
            drain_satisfied_triggers(fence)
        };
        for deferred in triggers {
            match attach_deferred_signal(tables, deferred, &mut effects, completed_write_seq) {
                Ok(Some(ready)) => queue.push_back(ready),
                Ok(None) => {}
                Err(err) => {
                    eprintln!("uvr-hle-d3d12x: deferred fence trigger failed: {err}");
                }
            }
        }
    }
    effects
}

pub(crate) fn refresh_fence_and_cascade(
    tables: &mut ObjectTables,
    handle: u64,
    completed_write_seq: u64,
) -> Result<FenceAdvanceEffects, D3D12XError> {
    let Some(dev_handle) = tables.fences.get(&handle).map(|f| f.device_handle) else {
        return Ok(FenceAdvanceEffects::default());
    };
    let gpu_dev = tables.gpu_device_for(dev_handle);
    let (prev, completed) = {
        let Some(fence) = tables.fences.get_mut(&handle) else {
            return Ok(FenceAdvanceEffects::default());
        };
        let prev = fence.completed_value();
        let mut completed = prev;
        let pending = std::mem::take(&mut fence.pending_signals);
        let mut remaining = Vec::with_capacity(pending.len());
        for sig in pending {
            let mut all_done = completed_write_seq >= sig.required_write_seq;
            if all_done && let Some(dev) = gpu_dev.as_ref() {
                for &ticket in &sig.tickets {
                    if !dev.is_ticket_completed(ticket)? {
                        all_done = false;
                        break;
                    }
                }
            }
            if all_done {
                completed = completed.max(sig.value);
            } else {
                remaining.push(sig);
            }
        }
        if completed > prev {
            fence.pending_signals = remaining;
        } else {
            fence.replace_pending_signals(remaining);
        }
        (prev, completed)
    };
    if completed > prev {
        Ok(advance_fence_and_cascade(
            tables,
            handle,
            completed,
            completed_write_seq,
        ))
    } else if let Some(fence) = tables.fences.get_mut(&handle) {
        Ok(FenceAdvanceEffects {
            advanced_any: false,
            ready_events: drain_satisfied_events(fence),
            worker_jobs: Vec::new(),
        })
    } else {
        Ok(FenceAdvanceEffects::default())
    }
}

pub(crate) fn dispatch_fence_effects(inner: &Arc<D3D12XInner>, effects: FenceAdvanceEffects) {
    signal_events(inner, &effects.ready_events);
    for (fence_handle, gpu_dev, sig_val, tickets) in effects.worker_jobs {
        inner.enqueue_gpu_fence_signal(fence_handle, gpu_dev, sig_val, tickets);
    }
}
