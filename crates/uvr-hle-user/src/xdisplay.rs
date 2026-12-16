// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::ComCallOutcome;

use crate::error::HRESULT_E_NOTIMPL;
use crate::xgameruntime::com_outcome;
use crate::xgr_wire::query_single_interface;

pub(crate) const API_XDISPLAY_HDR: [u8; 16] = [
    0x74, 0xfe, 0xf0, 0x03, 0xd9, 0xfd, 0x5c, 0x4e, 0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5,
];
pub(crate) const IID_XDISPLAY_HDR: [u8; 16] = [
    0x70, 0x76, 0xf0, 0x35, 0x6e, 0x70, 0xfb, 0x4b, 0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3,
];

const DISPLAY_HDR_MODE_DISABLED: u64 = 2;

pub(crate) fn invoke_display_hdr_com(handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
    match slot {
        0 => query_single_interface(
            handle,
            ComInterfaceId::XDisplayHdrApi,
            &[IID_XDISPLAY_HDR, API_XDISPLAY_HDR],
            args,
        ),
        4 => com_outcome(DISPLAY_HDR_MODE_DISABLED, None),
        _ => com_outcome(HRESULT_E_NOTIMPL, None),
    }
}
