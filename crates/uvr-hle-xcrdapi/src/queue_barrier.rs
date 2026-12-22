// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::PublishedMap;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{CarrierHost, FenceSignalSink};

use crate::abi::{
    DSTORAGE_COMMAND_TYPE_EVENT, DSTORAGE_COMMAND_TYPE_SIGNAL, DSTORAGE_COMMAND_TYPE_STATUS,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY};
use crate::queue::{QueueState, resolve_com_proxy_handle};
use crate::status::{BarrierAction, StagedBarrier, StatusArrayState};

fn try_stage_status(
    queue: &mut QueueState,
    status_proxy_ptr: u64,
    index: usize,
    status_arrays: &PublishedMap<u64, StatusArrayState>,
) -> Result<(), u64> {
    if queue.closed {
        return Err(HRESULT_E_INVALIDARG);
    }
    let status_handle =
        resolve_com_proxy_handle(status_proxy_ptr, ComInterfaceId::DStorageStatusArray)
            .ok_or(HRESULT_E_INVALIDARG)?;
    let status_array = status_arrays
        .get(&status_handle)
        .ok_or(HRESULT_E_INVALIDARG)?;
    queue
        .staged_barriers
        .try_reserve(1)
        .map_err(|_| HRESULT_E_OUTOFMEMORY)?;
    status_array
        .reset_slot(index)
        .map_err(|_| HRESULT_E_INVALIDARG)?;
    let start_seq = queue.last_status_seq;
    let end_seq = queue.enqueued_seq;
    queue.last_status_seq = end_seq;
    if end_seq > start_seq {
        queue.barriers.note_status_boundary(end_seq);
    }
    queue.staged_barriers.push(StagedBarrier {
        start_seq,
        end_seq,
        action: BarrierAction::Status {
            status_array,
            slot_index: index,
        },
    });
    Ok(())
}

pub fn stage_status(
    queue: &mut QueueState,
    status_proxy_ptr: u64,
    index: usize,
    status_arrays: &PublishedMap<u64, StatusArrayState>,
) {
    if queue.closed {
        return;
    }
    if let Err(hr) = try_stage_status(queue, status_proxy_ptr, index, status_arrays) {
        queue
            .errors
            .record_failure(hr, DSTORAGE_COMMAND_TYPE_STATUS);
    }
}

fn try_stage_signal(
    queue: &mut QueueState,
    fence_proxy_ptr: u64,
    value: u64,
    fence_sink: Option<Arc<dyn FenceSignalSink>>,
) -> Result<(), u64> {
    if queue.closed {
        return Err(HRESULT_E_INVALIDARG);
    }
    let fence_handle = resolve_com_proxy_handle(fence_proxy_ptr, ComInterfaceId::D3D12Fence)
        .ok_or(HRESULT_E_INVALIDARG)?;
    queue
        .staged_barriers
        .try_reserve(1)
        .map_err(|_| HRESULT_E_OUTOFMEMORY)?;
    let end_seq = queue.enqueued_seq;
    queue.staged_barriers.push(StagedBarrier {
        start_seq: end_seq,
        end_seq,
        action: BarrierAction::FenceSignal {
            fence_handle,
            value,
            fence_sink,
        },
    });
    Ok(())
}

pub fn stage_signal(
    queue: &mut QueueState,
    fence_proxy_ptr: u64,
    value: u64,
    fence_sink: Option<Arc<dyn FenceSignalSink>>,
) {
    if queue.closed {
        return;
    }
    if let Err(hr) = try_stage_signal(queue, fence_proxy_ptr, value, fence_sink) {
        queue
            .errors
            .record_failure(hr, DSTORAGE_COMMAND_TYPE_SIGNAL);
    }
}

fn try_stage_event(
    queue: &mut QueueState,
    event_handle: NonZeroU64,
    carrier_host: Option<Arc<dyn CarrierHost>>,
) -> Result<(), u64> {
    if queue.closed {
        return Err(HRESULT_E_INVALIDARG);
    }
    queue
        .staged_barriers
        .try_reserve(1)
        .map_err(|_| HRESULT_E_OUTOFMEMORY)?;
    let end_seq = queue.enqueued_seq;
    queue.staged_barriers.push(StagedBarrier {
        start_seq: end_seq,
        end_seq,
        action: BarrierAction::Event {
            event_handle,
            carrier_host,
        },
    });
    Ok(())
}

pub fn stage_event(
    queue: &mut QueueState,
    event_handle: NonZeroU64,
    carrier_host: Option<Arc<dyn CarrierHost>>,
) {
    if queue.closed {
        return;
    }
    if let Err(hr) = try_stage_event(queue, event_handle, carrier_host) {
        queue.errors.record_failure(hr, DSTORAGE_COMMAND_TYPE_EVENT);
    }
}
