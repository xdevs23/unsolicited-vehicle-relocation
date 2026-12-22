// SPDX-License-Identifier: MIT

use uvr_bridge_abi::{
    BridgeStatus, COM_OUT_FLAG_CALLBACK_COM_ALLOC, COM_OUT_FLAG_CALLBACK_CONTINUE,
    COM_OUT_FLAG_CALLBACK_GUEST_CALL, COM_OUT_FLAG_CALLBACK_HOST_ALLOC,
    COM_OUT_FLAG_ENSURE_ASYNC_WORKER, COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER,
    COM_OUT_FLAG_ENSURE_EVENT_WORKER, ComInvokeArgs, ComReleaseArgs,
};
use uvr_runtime_core::{ComCallbackRequest, CreatedComObject, EventLane};

use crate::dispatch::ComReleaseOutcome;
use crate::event_worker::take_event_worker_request;

const fn event_worker_flag(lane: EventLane) -> u16 {
    match lane {
        EventLane::General => COM_OUT_FLAG_ENSURE_EVENT_WORKER,
        EventLane::Audio => COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER,
    }
}

#[must_use]
pub(crate) fn take_requested_event_worker_flags() -> u16 {
    [EventLane::General, EventLane::Audio]
        .into_iter()
        .filter(|&lane| take_event_worker_request(lane))
        .fold(0, |flags, lane| flags | event_worker_flag(lane))
}

pub(crate) fn apply_created_com(
    created: Option<CreatedComObject>,
    out_iface_id: &mut u32,
    out_arg_index: &mut u16,
    out_flags: &mut u16,
    out_handle: &mut u64,
) {
    let (iface_id, arg_index, flags, handle) = created.map_or((0, 0, 0, 0), |obj| {
        (obj.iface_id, obj.out_arg_index, obj.flags, obj.handle)
    });
    *out_iface_id = iface_id;
    *out_arg_index = arg_index;
    *out_flags = flags;
    *out_handle = handle;
}

pub(crate) fn apply_com_invoke_created(
    packet: &mut ComInvokeArgs,
    created: Option<CreatedComObject>,
) {
    apply_created_com(
        created,
        &mut packet.out_com_iface_id,
        &mut packet.out_com_arg_index,
        &mut packet.out_com_flags,
        &mut packet.out_com_handle,
    );
}

pub(crate) fn apply_com_callback_request(
    packet: &mut ComInvokeArgs,
    request: ComCallbackRequest,
) -> BridgeStatus {
    match request {
        ComCallbackRequest::AllocateGuestMemory { size, attributes } => {
            packet.return_value = 0;
            packet.callback_size = size;
            packet.callback_attributes = attributes;
            packet.out_com_flags = COM_OUT_FLAG_CALLBACK_HOST_ALLOC;
        }
        ComCallbackRequest::InvokeGuestCallback {
            fn_ptr,
            args,
            com_arg,
            return_value,
        } => {
            packet.return_value = return_value;
            packet.callback_fn = fn_ptr;
            packet.callback_args = args;
            apply_com_invoke_created(packet, com_arg);
            packet.out_com_flags |= COM_OUT_FLAG_CALLBACK_GUEST_CALL;
        }
        ComCallbackRequest::InvokeGuestCallbackContinuation {
            fn_ptr,
            args,
            continuation_token,
            ensure_async_worker,
        } => {
            packet.return_value = 0;
            packet.callback_fn = fn_ptr;
            packet.callback_args = args;
            packet.callback_attributes = continuation_token;
            let worker_flag = if ensure_async_worker {
                COM_OUT_FLAG_ENSURE_ASYNC_WORKER
            } else {
                0
            };
            packet.out_com_flags =
                COM_OUT_FLAG_CALLBACK_GUEST_CALL | COM_OUT_FLAG_CALLBACK_CONTINUE | worker_flag;
        }
        ComCallbackRequest::InvokeGuestCallbackAndEnsureWorker {
            fn_ptr,
            args,
            return_value,
        } => {
            packet.return_value = return_value;
            packet.callback_fn = fn_ptr;
            packet.callback_args = args;
            packet.out_com_flags =
                COM_OUT_FLAG_CALLBACK_GUEST_CALL | COM_OUT_FLAG_ENSURE_ASYNC_WORKER;
        }
        ComCallbackRequest::EnsureAsyncWorker { return_value } => {
            packet.return_value = return_value;
            packet.out_com_flags = COM_OUT_FLAG_ENSURE_ASYNC_WORKER;
        }
        ComCallbackRequest::AllocateComTaskMemory { size } => {
            packet.return_value = 0;
            packet.callback_size = size;
            packet.out_com_flags = COM_OUT_FLAG_CALLBACK_COM_ALLOC;
        }
        ComCallbackRequest::EnsureEventWorker { lane, return_value } => {
            packet.return_value = return_value;
            packet.out_com_flags = event_worker_flag(lane);
        }
    }
    BridgeStatus::Success
}

pub(crate) fn apply_com_release_outcome(
    packet: &mut ComReleaseArgs,
    outcome: ComReleaseOutcome,
) -> BridgeStatus {
    if let Some(req) = outcome.free_request {
        packet.free_ptr = req.ptr;
        packet.free_attributes = req.attributes;
    } else {
        packet.free_ptr = 0;
        packet.free_attributes = 0;
    }
    packet.status = outcome.status.code();
    outcome.status
}
