// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{FramePaceSample, PipelineResolver, SubmissionTicket};
use uvr_guest_mem::{read_com_proxy_handle, write_u64};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::D3D12CommandQueueDesc;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::fence_com::{drain_satisfied_events, signal_events};
use crate::guids::COMMAND_QUEUE_IIDS;
use crate::object_com::{
    ObjectSlotTarget, com_err, com_ok, handle_object_slot, log_trap_slot, write_sret,
};
use crate::queue_page_mappings::queue_copy_page_mappings_batch_x;
use crate::queue_present::queue_present_x;
use crate::queue_submit::queue_execute_command_lists;
use crate::state::D3D12XInner;

pub fn invoke_command_queue(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    slot: u16,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    if matches!(slot, 0 | 3..=7) {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some(queue) = tables.command_queues.get_mut(&handle) else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        if let Some(outcome) = handle_object_slot(
            inner,
            &mut queue.meta,
            &ObjectSlotTarget {
                iface: ComInterfaceId::D3D12CommandQueue,
                handle,
                supported_iids: COMMAND_QUEUE_IIDS,
                parent_device_handle: Some(queue.device_handle),
            },
            slot,
            args,
        ) {
            return outcome;
        }
    }

    match slot {
        8 | 9 | 11..=13 | 23 | 24 => com_ok(HRESULT_S_OK),
        10 | 35 => queue_execute_command_lists(inner, handle, args, live_guest_mem),
        14 | 16 => queue_signal(inner, handle, args),
        15 | 17 => queue_wait(inner, handle, args),
        18 => queue_get_timestamp_frequency(args),
        19 => queue_get_clock_calibration(args),
        20 => queue_get_desc(inner, handle, args),
        31 => queue_copy_page_mappings_batch_x(inner, handle, args),
        32 => queue_present_x(inner, handle, args),
        _ => log_trap_slot(inner, "ID3D12CommandQueue", slot, args),
    }
}

pub(crate) fn notify_graphics_frame_boundary(
    inner: &D3D12XInner,
    dev_handle: u64,
    resolver: &dyn PipelineResolver,
    latest_gpu_ticket: Option<SubmissionTicket>,
) {
    let frame_duration_ns = inner.lock_tables().ok().and_then(|mut tables| {
        let dev = tables.devices.get_mut(&dev_handle)?;
        let now = Instant::now();
        let prev = dev.last_frame_instant.replace(now)?;
        let elapsed_ns =
            u64::try_from(now.saturating_duration_since(prev).as_nanos()).unwrap_or(u64::MAX);
        NonZeroU64::new(elapsed_ns)
    });
    if let Err(err) = resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns,
        target_frame_ns: None,
        latest_gpu_ticket,
    }) {
        eprintln!("uvr-hle-d3d12x: pipeline frame boundary update failed: {err}");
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

    let (ready_events, waiter_job) = {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some((dev_handle, last_ticket)) = tables
            .command_queues
            .get(&handle)
            .map(|q| (q.device_handle, q.last_ticket))
        else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };
        let gpu_dev = tables.gpu_device_for(dev_handle);
        let Some(fence) = tables.fences.get_mut(&fence_handle) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        if let (Some(dev), Some(ticket)) = (gpu_dev, last_ticket) {
            match dev.is_ticket_completed(ticket) {
                Ok(true) => {
                    fence.advance_completed_value(value);
                    (drain_satisfied_events(fence), None)
                }
                Ok(false) => {
                    fence.pending_signals.push((value, ticket));
                    (Vec::new(), Some((dev, value, ticket)))
                }
                Err(err) => return com_err(&D3D12XError::from(err)),
            }
        } else {
            fence.advance_completed_value(value);
            (drain_satisfied_events(fence), None)
        }
    };

    inner.notify_fences();
    signal_events(inner, &ready_events);
    if let Some((gpu_dev, sig_val, ticket)) = waiter_job {
        inner.enqueue_gpu_fence_signal(fence_handle, gpu_dev, sig_val, ticket);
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
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    if !tables.command_queues.contains_key(&handle) {
        return com_err(&D3D12XError::UnknownHandle { handle });
    }
    let Some(fence) = tables.fences.get(&fence_handle) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let wait_ticket = (fence.completed_value() < value)
        .then(|| {
            fence
                .pending_signals
                .iter()
                .find(|&&(val, _)| val >= value)
                .map(|&(_, ticket)| ticket)
        })
        .flatten();
    if let (Some(ticket), Some(queue)) = (wait_ticket, tables.command_queues.get_mut(&handle)) {
        queue.pending_waits.push(ticket);
    }
    com_ok(HRESULT_S_OK)
}

static QUEUE_CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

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

fn queue_get_clock_calibration(args: &[u64]) -> ComCallOutcome {
    let epoch = QUEUE_CLOCK_EPOCH.get_or_init(Instant::now);
    let ticks = u64::try_from(epoch.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1);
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

fn queue_get_desc(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let ret_ptr = args.first().copied().unwrap_or(0);
    let desc = match inner.lock_tables() {
        Ok(tables) => tables
            .command_queues
            .get(&handle)
            .map_or_else(D3D12CommandQueueDesc::default, |queue| queue.desc),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: ID3D12CommandQueue::GetDesc error: {err}");
            D3D12CommandQueueDesc::default()
        }
    };
    // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_COMMAND_QUEUE_DESC` via MSVC x64 `sret` ABI.
    unsafe { write_sret(ret_ptr, desc) }
}
