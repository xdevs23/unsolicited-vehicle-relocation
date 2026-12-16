// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, HRESULT_E_GAMESTORE_NETWORK_ERROR,
    HRESULT_E_ILLEGAL_METHOD_CALL, HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG,
    HRESULT_E_POINTER, HRESULT_ERROR_NETWORK_UNREACHABLE, HRESULT_S_OK,
};
use crate::tests_xgr_support::{com_hr, cstr, ptr_u64, query_api};
use crate::title_config::TitleConfig;
use crate::xasync_queue::API_XASYNC_TASK_QUEUE;
use crate::xdisplay::{API_XDISPLAY_HDR, IID_XDISPLAY_HDR};
use crate::xgame::{API_XGAME, IID_XGAME};
use crate::xgameruntime::XGameRuntimeModule;
use crate::xnetworking::{API_XNETWORKING, ConnectivityHint, IID_XNETWORKING};
use crate::xspeech::{API_XSPEECH, IID_XSPEECH};
use crate::xstore::{API_XSTORE, IID_XSTORE, IID_XSTORE_DURABLES, StoreGameLicense};

fn configured_store_module() -> (XGameRuntimeModule, u32, u64, u64) {
    let config = TitleConfig {
        title_id: Some(0x1234_ABCD),
        store_id: Some(String::from("9NBLGGH42VT6")),
        storage_quota_bytes: None,
        package_root: None,
    };
    let module = XGameRuntimeModule::with_config(&config, None, None);
    let iface = ComInterfaceId::XStoreApi.as_u32();
    let handle = query_api(&module, &API_XSTORE, &IID_XSTORE, ComInterfaceId::XStoreApi);
    let mut ctx = 0u64;
    assert_eq!(
        com_hr(&module, iface, handle, 3, &[0, ptr_u64(&raw mut ctx)]),
        HRESULT_S_OK
    );
    assert_ne!(ctx, 0);
    (module, iface, handle, ctx)
}

#[test]
fn xnetworking_reports_udp_port_hint_tokens_and_offline_security() {
    let m = XGameRuntimeModule::with_config(&TitleConfig::default(), None, None);
    let iface = ComInterfaceId::XNetworkingApi.as_u32();
    let h = query_api(
        &m,
        &API_XNETWORKING,
        &IID_XNETWORKING,
        ComInterfaceId::XNetworkingApi,
    );

    let mut port = 0u16;
    assert_eq!(
        com_hr(&m, iface, h, 3, &[ptr_u64(&raw mut port)]),
        HRESULT_S_OK
    );
    assert_eq!(port, 3074);

    let async_block = [0u64; 3];
    let async_ptr = ptr_u64(async_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 4, &[async_ptr]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 5, &[async_ptr, 0]), HRESULT_E_POINTER);
    let mut async_port = 0u16;
    assert_eq!(
        com_hr(&m, iface, h, 5, &[async_ptr, ptr_u64(&raw mut async_port)]),
        HRESULT_S_OK
    );
    assert_eq!(async_port, 3074);

    let (mut tok1, mut tok2) = (0u64, 0u64);
    assert_eq!(
        com_hr(&m, iface, h, 6, &[0, 0, 0, ptr_u64(&raw mut tok1)]),
        HRESULT_S_OK
    );
    assert_eq!(
        com_hr(&m, iface, h, 16, &[0, 0, 0, ptr_u64(&raw mut tok2)]),
        HRESULT_S_OK
    );
    assert!(tok1 > 0 && tok2 > tok1);
    assert_eq!(com_hr(&m, iface, h, 7, &[tok1, 1]), 1);
    assert_eq!(com_hr(&m, iface, h, 17, &[tok2, 1]), 1);

    let url = cstr("https://example.invalid");
    let sec_block = [0u64; 3];
    let sec_ptr = ptr_u64(sec_block.as_ptr());
    assert_eq!(
        com_hr(&m, iface, h, 8, &[ptr_u64(url.as_ptr()), sec_ptr]),
        HRESULT_S_OK
    );
    let mut sec_size = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 9, &[sec_ptr, ptr_u64(&raw mut sec_size)]),
        HRESULT_ERROR_NETWORK_UNREACHABLE
    );
    assert_eq!(
        com_hr(&m, iface, h, 10, &[sec_ptr, 0, 0, 0, 0]),
        HRESULT_ERROR_NETWORK_UNREACHABLE
    );
    assert_eq!(
        com_hr(&m, iface, h, 14, &[0, 0]),
        HRESULT_ERROR_NETWORK_UNREACHABLE
    );

    let mut hint = ConnectivityHint {
        connectivity_level: 0,
        connectivity_cost: 9,
        iana_interface_type: 9,
        network_initialized: 0,
        approaching_data_limit: 1,
        over_data_limit: 1,
        roaming: 1,
    };
    assert_eq!(
        com_hr(&m, iface, h, 15, &[ptr_u64(&raw mut hint)]),
        HRESULT_S_OK
    );
    assert_eq!(hint.connectivity_level, 1);
    assert_eq!(hint.network_initialized, 1);
    assert_eq!(hint.roaming, 0);
}

#[test]
fn xstore_exposes_active_game_and_package_licenses() {
    let (m, iface, h, ctx) = configured_store_module();
    let lic_block = [0u64; 3];
    let lic_ptr = ptr_u64(lic_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 28, &[ctx, lic_ptr]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 29, &[lic_ptr, 0]), HRESULT_E_POINTER);
    let mut lic = StoreGameLicense {
        sku_store_id: [0; 18],
        is_active: 0,
        is_trial_owned_by_this_user: 1,
        is_disc_license: 1,
        is_trial: 1,
        pad0: [0; 2],
        trial_seconds_remaining: 5,
        trial_unique_id: [0; 64],
        pad1: [0; 4],
        expiration: 9,
    };
    assert_eq!(
        com_hr(&m, iface, h, 29, &[lic_ptr, ptr_u64(&raw mut lic)]),
        HRESULT_S_OK
    );
    assert_eq!(&lic.sku_store_id, b"9NBLGGH42VT6/0010\0");
    assert_eq!(lic.is_active, 1);
    assert_eq!(lic.is_trial, 0);
    assert_eq!(lic.expiration, 0);

    let pkg_id = cstr("1234ABCD");
    let pkg_lic_block = [0u64; 3];
    let pkg_lic_ptr = ptr_u64(pkg_lic_block.as_ptr());
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            20,
            &[ctx, ptr_u64(pkg_id.as_ptr()), pkg_lic_ptr]
        ),
        HRESULT_S_OK
    );
    let mut pkg_lic = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 21, &[pkg_lic_ptr, ptr_u64(&raw mut pkg_lic)]),
        HRESULT_S_OK
    );
    assert_eq!(com_hr(&m, iface, h, 22, &[pkg_lic]), 1);
    assert_eq!(com_hr(&m, iface, h, 23, &[pkg_lic]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 22, &[pkg_lic]), 0);

    let mut ev_tok = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 66, &[ctx, 0, 0, 0, ptr_u64(&raw mut ev_tok)]),
        HRESULT_S_OK
    );
    assert_ne!(ev_tok, 0);
    assert_eq!(com_hr(&m, iface, h, 67, &[ctx, ev_tok, 1]), 1);
    assert_eq!(com_hr(&m, iface, h, 4, &[ctx]), HRESULT_S_OK);
}

#[test]
fn xstore_exposes_empty_entitlements_and_package_id_lookup() {
    let (m, iface, h, ctx) = configured_store_module();

    let ent_block = [0u64; 3];
    let ent_ptr = ptr_u64(ent_block.as_ptr());
    assert_eq!(
        com_hr(&m, iface, h, 9, &[ctx, 0xFF, 25, ent_ptr]),
        HRESULT_S_OK
    );
    let mut qh = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 10, &[ent_ptr, ptr_u64(&raw mut qh)]),
        HRESULT_S_OK
    );
    assert_eq!(com_hr(&m, iface, h, 15, &[qh, 0, 0]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 16, &[qh]), 0);
    let next_block = [0u64; 3];
    let next_ptr = ptr_u64(next_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 17, &[qh, next_ptr]), HRESULT_S_OK);
    let mut next_q = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 18, &[next_ptr, ptr_u64(&raw mut next_q)]),
        HRESULT_E_ILLEGAL_METHOD_CALL
    );
    assert_eq!(com_hr(&m, iface, h, 19, &[qh]), HRESULT_S_OK);

    let store_id = cstr("9NBLGGH42VT6");
    let mut out_pkg = [0u8; 16];
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            65,
            &[
                ptr_u64(store_id.as_ptr()),
                16,
                ptr_u64(out_pkg.as_mut_ptr())
            ]
        ),
        HRESULT_S_OK
    );
    assert_eq!(&out_pkg[..9], b"1234ABCD\0");

    let other_id = cstr("9ZZZZZZZZZZZ");
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            65,
            &[
                ptr_u64(other_id.as_ptr()),
                16,
                ptr_u64(out_pkg.as_mut_ptr())
            ]
        ),
        HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER
    );
}

#[test]
fn xstore_handles_durables_download_and_product_page_offline() {
    let (m, iface, h, ctx) = configured_store_module();
    let durables_h = query_api(
        &m,
        &API_XSTORE,
        &IID_XSTORE_DURABLES,
        ComInterfaceId::XStoreApi,
    );
    assert_ne!(h, durables_h);

    let other_id = cstr("9ZZZZZZZZZZZ");
    let dur_block = [0u64; 3];
    let dur_ptr = ptr_u64(dur_block.as_ptr());
    assert_eq!(
        com_hr(
            &m,
            iface,
            durables_h,
            71,
            &[ctx, ptr_u64(other_id.as_ptr()), dur_ptr]
        ),
        HRESULT_S_OK
    );
    assert_eq!(
        com_hr(&m, iface, durables_h, 72, &[dur_ptr, 0]),
        HRESULT_E_POINTER
    );
    let mut dur_lic = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            durables_h,
            72,
            &[dur_ptr, ptr_u64(&raw mut dur_lic)]
        ),
        HRESULT_S_OK
    );
    assert_ne!(dur_lic, 0);
    assert_eq!(com_hr(&m, iface, h, 22, &[dur_lic]), 0);
    assert_eq!(com_hr(&m, iface, h, 23, &[dur_lic]), HRESULT_S_OK);

    let dl_block = [0u64; 3];
    let dl_ptr = ptr_u64(dl_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 62, &[ctx, 0, 0, dl_ptr]), HRESULT_S_OK);
    let mut dl_count = 0u32;
    assert_eq!(
        com_hr(&m, iface, h, 63, &[dl_ptr, ptr_u64(&raw mut dl_count)]),
        HRESULT_E_GAMESTORE_NETWORK_ERROR
    );
    assert_eq!(
        com_hr(&m, iface, h, 64, &[dl_ptr, 0, 0]),
        HRESULT_E_GAMESTORE_NETWORK_ERROR
    );

    let prod_block = [0u64; 3];
    let prod_ptr = ptr_u64(prod_block.as_ptr());
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            75,
            &[ctx, ptr_u64(other_id.as_ptr()), prod_ptr]
        ),
        HRESULT_S_OK
    );
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xasync_h = query_api(
        &m,
        &API_XASYNC_TASK_QUEUE,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    assert_eq!(
        com_hr(&m, xasync_iface, xasync_h, 3, &[prod_ptr, 0]),
        HRESULT_E_GAMESTORE_NETWORK_ERROR
    );

    let upd_block = [0u64; 3];
    let upd_ptr = ptr_u64(upd_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 55, &[ctx, upd_ptr]), HRESULT_S_OK);
    let mut upd_count = 0u32;
    assert_eq!(
        com_hr(&m, iface, h, 56, &[upd_ptr, ptr_u64(&raw mut upd_count)]),
        HRESULT_E_GAMESTORE_NETWORK_ERROR
    );
    assert_eq!(
        com_hr(&m, iface, h, 57, &[upd_ptr, 0, 0]),
        HRESULT_E_GAMESTORE_NETWORK_ERROR
    );
}

#[test]
fn xgame_and_xdisplay_hdr_report_title_id_and_sdr_mode() {
    let config = TitleConfig {
        title_id: Some(0xDEAD_BEEF),
        ..TitleConfig::default()
    };
    let m = XGameRuntimeModule::with_config(&config, None, None);
    let game_iface = ComInterfaceId::XGameApi.as_u32();
    let gh = query_api(&m, &API_XGAME, &IID_XGAME, ComInterfaceId::XGameApi);
    let mut title_id = 0u32;
    assert_eq!(
        com_hr(&m, game_iface, gh, 3, &[ptr_u64(&raw mut title_id)]),
        HRESULT_S_OK
    );
    assert_eq!(title_id, 0xDEAD_BEEF);
    assert_eq!(com_hr(&m, game_iface, gh, 4, &[0, 0, 0]), 0);

    let missing_m = XGameRuntimeModule::with_config(&TitleConfig::default(), None, None);
    let mgh = query_api(&missing_m, &API_XGAME, &IID_XGAME, ComInterfaceId::XGameApi);
    assert_eq!(
        com_hr(
            &missing_m,
            game_iface,
            mgh,
            3,
            &[ptr_u64(&raw mut title_id)]
        ),
        HRESULT_E_FAIL
    );

    let hdr_iface = ComInterfaceId::XDisplayHdrApi.as_u32();
    let hh = query_api(
        &m,
        &API_XDISPLAY_HDR,
        &IID_XDISPLAY_HDR,
        ComInterfaceId::XDisplayHdrApi,
    );
    assert_eq!(com_hr(&m, hdr_iface, hh, 4, &[1, 0]), 2);
}

#[test]
fn xspeech_synthesizes_valid_silent_wav_stream() {
    let m = XGameRuntimeModule::with_config(&TitleConfig::default(), None, None);
    let iface = ComInterfaceId::XSpeechSynthesizerApi.as_u32();
    let h = query_api(
        &m,
        &API_XSPEECH,
        &IID_XSPEECH,
        ComInterfaceId::XSpeechSynthesizerApi,
    );
    assert_eq!(com_hr(&m, iface, h, 8, &[0, 0]), HRESULT_S_OK);
    let mut synth = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 9, &[ptr_u64(&raw mut synth)]),
        HRESULT_S_OK
    );
    assert_eq!(com_hr(&m, iface, h, 11, &[synth]), HRESULT_S_OK);
    let text = cstr("hello");
    let mut stream = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            13,
            &[synth, ptr_u64(text.as_ptr()), ptr_u64(&raw mut stream)]
        ),
        HRESULT_S_OK
    );
    let mut wav_size = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 15, &[stream, ptr_u64(&raw mut wav_size)]),
        HRESULT_S_OK
    );
    assert_eq!(wav_size, 44);
    let mut small = [0u8; 16];
    let mut used = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            16,
            &[
                stream,
                16,
                ptr_u64(small.as_mut_ptr()),
                ptr_u64(&raw mut used)
            ]
        ),
        HRESULT_E_INSUFFICIENT_BUFFER
    );
    assert_eq!(used, 44);
    let mut wav = [0u8; 44];
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            16,
            &[
                stream,
                44,
                ptr_u64(wav.as_mut_ptr()),
                ptr_u64(&raw mut used)
            ]
        ),
        HRESULT_S_OK
    );
    assert_eq!(used, 44);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        16_000
    );
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
    assert_eq!(com_hr(&m, iface, h, 14, &[stream]), HRESULT_S_OK);
    assert_eq!(
        com_hr(&m, iface, h, 15, &[stream, ptr_u64(&raw mut wav_size)]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(com_hr(&m, iface, h, 10, &[synth]), HRESULT_S_OK);
}
