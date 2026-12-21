// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};
use std::sync::atomic::AtomicU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome};

use crate::error::{
    HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_E_POINTER,
    HRESULT_ERROR_NETWORK_UNREACHABLE, HRESULT_S_OK,
};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgr_wire::{
    complete_async_hr, peek_async_status, query_single_interface, take_async_status,
    write_registration_token,
};

pub(crate) const API_XNETWORKING: [u8; 16] = [
    0x07, 0x69, 0xe5, 0x37, 0x10, 0x2f, 0xe8, 0x41, 0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a,
];
pub(crate) const IID_XNETWORKING: [u8; 16] = [
    0xb2, 0x46, 0x23, 0xbf, 0xaf, 0x39, 0x58, 0x46, 0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3,
];

const PREFERRED_LOCAL_UDP_PORT: u16 = 3074;
const CONNECTIVITY_LEVEL_NONE: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ConnectivityHint {
    pub(crate) connectivity_level: u32,
    pub(crate) connectivity_cost: u32,
    pub(crate) iana_interface_type: u32,
    pub(crate) network_initialized: u8,
    pub(crate) approaching_data_limit: u8,
    pub(crate) over_data_limit: u8,
    pub(crate) roaming: u8,
}

const _: () = {
    assert!(size_of::<ConnectivityHint>() == 16);
    assert!(offset_of!(ConnectivityHint, connectivity_level) == 0);
    assert!(offset_of!(ConnectivityHint, connectivity_cost) == 4);
    assert!(offset_of!(ConnectivityHint, iana_interface_type) == 8);
    assert!(offset_of!(ConnectivityHint, network_initialized) == 12);
    assert!(offset_of!(ConnectivityHint, approaching_data_limit) == 13);
    assert!(offset_of!(ConnectivityHint, over_data_limit) == 14);
    assert!(offset_of!(ConnectivityHint, roaming) == 15);
};

pub(crate) struct XNetworkingState {
    next_token: AtomicU64,
}

impl XNetworkingState {
    pub(crate) fn new() -> Self {
        Self {
            next_token: AtomicU64::new(1),
        }
    }

    pub(crate) fn invoke_com(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        match slot {
            0 => ComInvokeOutcome::Completed(query_single_interface(
                handle,
                ComInterfaceId::XNetworkingApi,
                &[IID_XNETWORKING, API_XNETWORKING],
                args,
            )),
            3 => ComInvokeOutcome::Completed(get_preferred_udp_port(args)),
            4 => query_preferred_udp_port_async(args, xasync),
            5 => ComInvokeOutcome::Completed(query_preferred_udp_port_result(args, xasync)),
            6 | 16 => ComInvokeOutcome::Completed(self.register_change(args)),
            7 | 17 => ComInvokeOutcome::Completed(com_outcome(1, None)),
            8 | 11 => query_security_info_async(args, xasync),
            9 | 12 => ComInvokeOutcome::Completed(peek_async_status(args, xasync)),
            10 | 13 => ComInvokeOutcome::Completed(take_async_status(args, xasync)),
            14 => ComInvokeOutcome::Completed(com_outcome(HRESULT_ERROR_NETWORK_UNREACHABLE, None)),
            15 => ComInvokeOutcome::Completed(get_connectivity_hint(args)),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    fn register_change(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_token_ptr) = args.get(3) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        write_registration_token(&self.next_token, out_token_ptr)
    }
}

fn get_preferred_udp_port(args: &[u64]) -> ComCallOutcome {
    let Some(&out_port_ptr) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if out_port_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Guest `XNetworkingGetPreferredLocalUdpMultiplayerPort` passes a writable `uint16_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u16>(out_port_ptr, PREFERRED_LOCAL_UDP_PORT) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn query_preferred_udp_port_async(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComInvokeOutcome {
    let Some(&async_ptr) = args.first() else {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    };
    if async_ptr == 0 {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    }
    completion_to_outcome(xasync.enqueue_async_completion(
        async_ptr,
        HRESULT_S_OK,
        u64::from(PREFERRED_LOCAL_UDP_PORT),
        Vec::new(),
    ))
}

fn query_preferred_udp_port_result(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let (Some(&async_ptr), Some(&out_port_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    if out_port_ptr == 0 || validate_ptr_alignment::<u16>(out_port_ptr).is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    let completed = match xasync.take_completed_async(async_ptr) {
        Ok(Some(entry)) => entry,
        Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
        Err(hr) => return com_outcome(hr, None),
    };
    if completed.hr != HRESULT_S_OK {
        return com_outcome(completed.hr, None);
    }
    let port = u16::try_from(completed.result_u64).unwrap_or(PREFERRED_LOCAL_UDP_PORT);
    // SAFETY: Guest `XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult` passes a writable `uint16_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u16>(out_port_ptr, port) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn query_security_info_async(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComInvokeOutcome {
    let (Some(&url_ptr), Some(&async_ptr)) = (args.first(), args.get(1)) else {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    };
    if url_ptr == 0 {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    }
    complete_async_hr(async_ptr, HRESULT_ERROR_NETWORK_UNREACHABLE, xasync)
}

fn get_connectivity_hint(args: &[u64]) -> ComCallOutcome {
    let Some(&hint_ptr) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if hint_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    let hint = ConnectivityHint {
        connectivity_level: CONNECTIVITY_LEVEL_NONE,
        connectivity_cost: 0,
        iana_interface_type: 0,
        network_initialized: 1,
        approaching_data_limit: 0,
        over_data_limit: 0,
        roaming: 0,
    };
    // SAFETY: Guest `XNetworkingGetConnectivityHint` passes a writable `XNetworkingConnectivityHint *` (16-byte, 4-byte aligned) out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<ConnectivityHint>(hint_ptr, hint) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}
