// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::write_aligned;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum DisplayHdrModeResult {
    Unknown = 0,
    Disabled = 2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct DisplayHdrModeInfo {
    pub(crate) min_tone_map: f32,
    pub(crate) max_tone_map: f32,
    pub(crate) max_full_frame: f32,
}

const _: () = {
    assert!(size_of::<DisplayHdrModeInfo>() == 12);
    assert!(offset_of!(DisplayHdrModeInfo, min_tone_map) == 0);
    assert!(offset_of!(DisplayHdrModeInfo, max_tone_map) == 4);
    assert!(offset_of!(DisplayHdrModeInfo, max_full_frame) == 8);
};

const SDR_MODE_INFO: DisplayHdrModeInfo = DisplayHdrModeInfo {
    min_tone_map: 0.0,
    max_tone_map: 80.0,
    max_full_frame: 80.0,
};

pub(crate) fn invoke_display_hdr_com(handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
    match slot {
        0 => query_single_interface(
            handle,
            ComInterfaceId::XDisplayHdrApi,
            &[IID_XDISPLAY_HDR, API_XDISPLAY_HDR],
            args,
        ),
        4 => enable_hdr_mode(args),
        _ => com_outcome(HRESULT_E_NOTIMPL, None),
    }
}

fn enable_hdr_mode(args: &[u64]) -> ComCallOutcome {
    let (Some(_), Some(&info_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(DisplayHdrModeResult::Unknown as u64, None);
    };
    if info_ptr != 0 {
        // SAFETY: Writing to a guest output pointer across the COM FFI boundary requires raw pointer access; `write_aligned` validates non-null, 4-byte alignment, and non-overflowing address arithmetic, and the guest caller provides writable `XDisplayHdrModeInfo` storage.
        if unsafe { write_aligned(info_ptr, SDR_MODE_INFO) }.is_err() {
            return com_outcome(DisplayHdrModeResult::Unknown as u64, None);
        }
    }
    com_outcome(DisplayHdrModeResult::Disabled as u64, None)
}
