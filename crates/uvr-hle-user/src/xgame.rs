// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::write_aligned;
use uvr_runtime_core::ComCallOutcome;

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::title_config::TitleConfig;
use crate::xgameruntime::com_outcome;
use crate::xgamesave_wire::read_optional_utf8_cstr;
use crate::xgr_wire::query_single_interface;

pub(crate) const API_XGAME: [u8; 16] = [
    0x4e, 0x34, 0x3a, 0x97, 0xbf, 0x24, 0x0f, 0x4d, 0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29,
];
pub(crate) const IID_XGAME: [u8; 16] = [
    0x42, 0xf1, 0x49, 0x25, 0x19, 0x64, 0x06, 0x4a, 0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34,
];

pub(crate) struct XGameState {
    title_id: Option<u32>,
}

impl XGameState {
    pub(crate) const fn new(config: &TitleConfig) -> Self {
        Self {
            title_id: config.title_id,
        }
    }

    pub(crate) fn invoke_com(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => query_single_interface(
                handle,
                ComInterfaceId::XGameApi,
                &[IID_XGAME, API_XGAME],
                args,
            ),
            3 => self.get_title_id(args),
            4 => launch_new_game(args),
            _ => com_outcome(HRESULT_E_NOTIMPL, None),
        }
    }

    fn get_title_id(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_title_id_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_title_id_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Some(title_id) = self.title_id else {
            return com_outcome(HRESULT_E_FAIL, None);
        };
        // SAFETY: Guest title-id query passes a writable `uint32_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(out_title_id_ptr, title_id) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }
}

fn launch_new_game(args: &[u64]) -> ComCallOutcome {
    let exe_ptr = args.first().copied().unwrap_or(0);
    let args_ptr = args.get(1).copied().unwrap_or(0);
    // SAFETY: Guest `XGameLaunchNewGame` passes an optional NUL-terminated UTF-8 executable path C string.
    let exe = unsafe { read_optional_utf8_cstr(exe_ptr) }.ok().flatten();
    // SAFETY: Guest `XGameLaunchNewGame` passes an optional NUL-terminated UTF-8 command-line arguments C string.
    let cmd = unsafe { read_optional_utf8_cstr(args_ptr) }.ok().flatten();
    eprintln!(
        "uvr-hle-user: XGameLaunchNewGame exe={} args={}",
        exe.as_deref().unwrap_or("<null>"),
        cmd.as_deref().unwrap_or("<null>"),
    );
    com_outcome(0, None)
}
