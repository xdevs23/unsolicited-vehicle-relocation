// SPDX-License-Identifier: MIT

use std::fs;
use std::os::unix::fs::symlink;

use uvr_bridge_abi::ComInterfaceId;

use crate::error::{
    HRESULT_E_ILLEGAL_METHOD_CALL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL,
    HRESULT_ERROR_NOT_FOUND, HRESULT_S_OK,
};
use crate::tests_xgr_support::{com_hr, cstr, ptr_u64, query_api};
use crate::title_config::TitleConfig;
use crate::xdisplay::{
    API_XDISPLAY_HDR, DisplayHdrModeInfo, DisplayHdrModeResult, IID_XDISPLAY_HDR,
};
use crate::xgameruntime::XGameRuntimeModule;
use crate::xnetworking::{API_XNETWORKING, IID_XNETWORKING};
use crate::xpackage::{API_XPACKAGE, IID_XPACKAGE};
use crate::xspeech::{API_XSPEECH, IID_XSPEECH};
use crate::xstore::{API_XSTORE, IID_XSTORE};

#[repr(align(8))]
struct AlignedScratch([u8; 32]);

#[test]
fn xdisplay_hdr_writes_sdr_info_and_rejects_unaligned_pointer() {
    let module = XGameRuntimeModule::with_config(&TitleConfig::default(), None, None);
    let iface = ComInterfaceId::XDisplayHdrApi.as_u32();
    let handle = query_api(
        &module,
        &API_XDISPLAY_HDR,
        &IID_XDISPLAY_HDR,
        ComInterfaceId::XDisplayHdrApi,
    );

    assert_eq!(com_hr(&module, iface, handle, 3, &[]), HRESULT_E_NOTIMPL);

    let mut info = DisplayHdrModeInfo {
        min_tone_map: -1.0,
        max_tone_map: -1.0,
        max_full_frame: -1.0,
    };
    assert_eq!(
        com_hr(&module, iface, handle, 4, &[0, ptr_u64(&raw mut info)]),
        DisplayHdrModeResult::Disabled as u64
    );
    assert_eq!(info.min_tone_map.to_bits(), 0.0f32.to_bits());
    assert_eq!(info.max_tone_map.to_bits(), 80.0f32.to_bits());
    assert_eq!(info.max_full_frame.to_bits(), 80.0f32.to_bits());

    let mut scratch = AlignedScratch([0u8; 32]);
    let unaligned_ptr = ptr_u64(scratch.0.as_mut_ptr()) + 1;
    assert_eq!(
        com_hr(&module, iface, handle, 4, &[0, unaligned_ptr]),
        DisplayHdrModeResult::Unknown as u64
    );
}

#[test]
fn xpackage_mount_returns_wine_guest_path_and_validates_handles() {
    let dir = std::env::temp_dir().join(format!("uvr-xpkg-mount-{}", std::process::id()));
    let _cleanup = fs::remove_dir_all(&dir);
    let pkg_dir = dir.join("game");
    let prefix = dir.join("prefix");
    let dosdevices = prefix.join("dosdevices");
    assert!(fs::create_dir_all(&pkg_dir).is_ok());
    assert!(fs::create_dir_all(&dosdevices).is_ok());
    assert!(symlink("/", dosdevices.join("z:")).is_ok());

    let config = TitleConfig {
        title_id: Some(0xABCD_1234),
        store_id: None,
        storage_quota_bytes: None,
        package_root: Some(pkg_dir),
    };
    let module = XGameRuntimeModule::with_config(&config, None, Some(prefix));
    let iface = ComInterfaceId::XPackageApi.as_u32();
    let handle = query_api(
        &module,
        &API_XPACKAGE,
        &IID_XPACKAGE,
        ComInterfaceId::XPackageApi,
    );

    let pkg_id = cstr(&config.package_identifier());
    let mut async_block = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            37,
            &[ptr_u64(pkg_id.as_ptr()), ptr_u64(async_block.as_mut_ptr())],
        ),
        HRESULT_S_OK
    );
    let mut mount = 0u64;
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            38,
            &[ptr_u64(async_block.as_mut_ptr()), ptr_u64(&raw mut mount)],
        ),
        HRESULT_S_OK
    );
    assert_ne!(mount, 0);

    let mut path_buf = [0u8; 512];
    let path_buf_len = u64::try_from(path_buf.len()).unwrap_or(0);
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            25,
            &[mount, path_buf_len, ptr_u64(path_buf.as_mut_ptr())],
        ),
        HRESULT_S_OK
    );
    let nul = path_buf.iter().position(|&b| b == 0).unwrap_or(0);
    let path_str = std::str::from_utf8(&path_buf[..nul]).unwrap_or("");
    assert!(path_str.starts_with("Z:\\"), "got {path_str}");
    assert!(path_str.ends_with('\\'), "got {path_str}");

    assert_eq!(com_hr(&module, iface, handle, 26, &[mount]), HRESULT_S_OK);
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            25,
            &[mount, path_buf_len, ptr_u64(path_buf.as_mut_ptr())],
        ),
        HRESULT_E_INVALIDARG
    );
    assert!(fs::remove_dir_all(&dir).is_ok());
}

#[test]
fn xstore_separates_context_and_license_event_handles_and_validates_inputs() {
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
    let pkg_id = cstr(&config.package_identifier());
    let mut async_lic = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            20,
            &[
                ctx,
                ptr_u64(pkg_id.as_ptr()),
                ptr_u64(async_lic.as_mut_ptr()),
            ],
        ),
        HRESULT_S_OK
    );
    let mut license = 0u64;
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            21,
            &[ptr_u64(async_lic.as_mut_ptr()), ptr_u64(&raw mut license)],
        ),
        HRESULT_S_OK
    );
    assert_ne!(license, 0);

    let mut token = 0u64;
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            66,
            &[ctx, 0, 0, 0, ptr_u64(&raw mut token)],
        ),
        HRESULT_S_OK
    );
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            68,
            &[ctx, 0, 0, 0, ptr_u64(&raw mut token)],
        ),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            68,
            &[license, 0, 0, 0, ptr_u64(&raw mut token)],
        ),
        HRESULT_S_OK
    );
}

#[test]
fn xstore_validates_next_page_query_and_durables_utf8() {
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

    let mut async_page = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            17,
            &[999, ptr_u64(async_page.as_mut_ptr())],
        ),
        HRESULT_E_INVALIDARG
    );

    let mut async_ent = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            9,
            &[ctx, 0, 0, ptr_u64(async_ent.as_mut_ptr())],
        ),
        HRESULT_S_OK
    );
    let mut query = 0u64;
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            10,
            &[ptr_u64(async_ent.as_mut_ptr()), ptr_u64(&raw mut query)],
        ),
        HRESULT_S_OK
    );
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            17,
            &[query, ptr_u64(async_page.as_mut_ptr())],
        ),
        HRESULT_S_OK
    );
    let mut async_status = 0u64;
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            18,
            &[
                ptr_u64(async_page.as_mut_ptr()),
                ptr_u64(&raw mut async_status),
            ],
        ),
        HRESULT_E_ILLEGAL_METHOD_CALL
    );

    let bad_utf8 = [0xFFu8, 0xFE, 0];
    let mut async_dur = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            71,
            &[
                ctx,
                ptr_u64(bad_utf8.as_ptr()),
                ptr_u64(async_dur.as_mut_ptr()),
            ],
        ),
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn xspeech_and_xnetworking_validate_guest_strings_safely() {
    let module = XGameRuntimeModule::with_config(&TitleConfig::default(), None, None);
    let sp_iface = ComInterfaceId::XSpeechSynthesizerApi.as_u32();
    let sp_handle = query_api(
        &module,
        &API_XSPEECH,
        &IID_XSPEECH,
        ComInterfaceId::XSpeechSynthesizerApi,
    );
    let mut synth = 0u64;
    assert_eq!(
        com_hr(&module, sp_iface, sp_handle, 9, &[ptr_u64(&raw mut synth)]),
        HRESULT_S_OK
    );
    let voice = cstr("voice-id");
    assert_eq!(
        com_hr(
            &module,
            sp_iface,
            sp_handle,
            12,
            &[synth, ptr_u64(voice.as_ptr())],
        ),
        HRESULT_ERROR_NOT_FOUND
    );
    let bad_utf8 = [0xC3u8, 0x28, 0];
    let mut stream = 0u64;
    assert_eq!(
        com_hr(
            &module,
            sp_iface,
            sp_handle,
            13,
            &[synth, ptr_u64(bad_utf8.as_ptr()), ptr_u64(&raw mut stream)],
        ),
        HRESULT_E_INVALIDARG
    );

    let net_iface = ComInterfaceId::XNetworkingApi.as_u32();
    let net_handle = query_api(
        &module,
        &API_XNETWORKING,
        &IID_XNETWORKING,
        ComInterfaceId::XNetworkingApi,
    );
    let mut async_sec = [0u64; 4];
    assert_eq!(
        com_hr(
            &module,
            net_iface,
            net_handle,
            8,
            &[0, ptr_u64(async_sec.as_mut_ptr())],
        ),
        HRESULT_E_INVALIDARG
    );
}
