// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiModule, SymbolKey};

use crate::chad::ChadModule;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK};
use crate::tests::ptr_u64;

#[test]
fn chad_enforces_stream_limit_and_cascades_disconnect() {
    let chad = ChadModule::new();
    let mut session: u64 = 0;
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspConnectWithMaximumStreamLimit")),
            &[0x1000, 0x60000, 1, 128, 1, ptr_u64(&raw mut session)],
        )
        .return_value,
        HRESULT_S_OK
    );
    let desc = [0u8; 32];
    let mut status_va: u64 = 0;
    let mut stream1: u64 = 0;
    let mut stream2: u64 = 0;
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspActivate")),
            &[
                session,
                ptr_u64(desc.as_ptr()),
                ptr_u64(&raw mut status_va),
                ptr_u64(&raw mut stream1),
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspActivate")),
            &[
                session,
                ptr_u64(desc.as_ptr()),
                ptr_u64(&raw mut status_va),
                ptr_u64(&raw mut stream2),
            ],
        )
        .return_value,
        HRESULT_E_OUTOFMEMORY
    );
    assert_eq!(
        chad.invoke(&SymbolKey::Name(String::from("XDspDeactivate")), &[stream1])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspActivate")),
            &[
                session,
                ptr_u64(desc.as_ptr()),
                ptr_u64(&raw mut status_va),
                ptr_u64(&raw mut stream2),
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        chad.invoke(&SymbolKey::Name(String::from("XDspDisconnect")), &[session])
            .return_value,
        HRESULT_S_OK
    );
    let mut cmd = [0u8; 16];
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspSubmitCommand")),
            &[stream2, ptr_u64(cmd.as_mut_ptr()), 0],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );
}
