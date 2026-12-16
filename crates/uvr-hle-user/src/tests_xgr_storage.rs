// SPDX-License-Identifier: MIT

use std::fs;
use std::os::unix::fs::symlink;

use uvr_bridge_abi::ComInterfaceId;

use crate::error::{
    HRESULT_E_ABORT, HRESULT_E_FAIL, HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER,
    HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_S_OK,
};
use crate::profile::create_storage_dir;
use crate::tests_xgr_support::{TempDir, com_hr, cstr, ptr_u64, query_api};
use crate::title_config::{GAME_CONFIG_FILENAME, TitleConfig, package_bytes};
use crate::xgameruntime::XGameRuntimeModule;
use crate::xpackage::{API_XPACKAGE, IID_XPACKAGE, InstallationProgress};
use crate::xstorage::{API_XSTORAGE, IID_XSTORAGE_2026, IID_XSTORAGE_LEGACY};
use crate::xstorage_fs::SpaceInfo;

fn build_package_fixture() -> (TempDir, XGameRuntimeModule, u32, u64) {
    let dir = TempDir::new("pkg");
    if let Err(err) = fs::write(dir.root.join("content.pak"), [7u8; 512]) {
        panic!("write payload failed: {err}");
    }
    let config = TitleConfig {
        title_id: Some(0x00AB_CDEF),
        package_root: Some(dir.root.clone()),
        ..TitleConfig::default()
    };
    let module = XGameRuntimeModule::with_config(&config, None, None);
    let iface = ComInterfaceId::XPackageApi.as_u32();
    let handle = query_api(
        &module,
        &API_XPACKAGE,
        &IID_XPACKAGE,
        ComInterfaceId::XPackageApi,
    );
    (dir, module, iface, handle)
}

#[test]
fn title_config_parses_game_manifest_and_handles_symlink_cycles() {
    let dir = TempDir::new("config");
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Game configVersion="1">
  <TitleId>4B5A00FF</TitleId>
  <StoreId> 9N1234567890 </StoreId>
  <PersistentLocalStorage>
    <SizeMB>64</SizeMB>
    <GrowableToMB>128</GrowableToMB>
  </PersistentLocalStorage>
</Game>
"#;
    if let Err(err) = fs::write(
        dir.root.join(GAME_CONFIG_FILENAME.to_ascii_uppercase()),
        xml,
    ) {
        panic!("write config failed: {err}");
    }
    let ext = TempDir::new("ext-file");
    let target_file = ext.root.join("big.bin");
    if let Err(err) = fs::write(&target_file, vec![0xAAu8; 128]) {
        panic!("write target file failed: {err}");
    }
    if let Err(err) = symlink(&target_file, dir.root.join("staged.bin")) {
        panic!("symlink file failed: {err}");
    }
    let sub = dir.root.join("sub");
    if let Err(err) = fs::create_dir_all(&sub) {
        panic!("mkdir sub failed: {err}");
    }
    if let Err(err) = symlink(&dir.root, sub.join("loop")) {
        panic!("symlink loop failed: {err}");
    }

    let cfg = TitleConfig::from_dir(&dir.root);
    assert_eq!(cfg.title_id, Some(0x4B5A_00FF));
    assert_eq!(cfg.store_id.as_deref(), Some("9N1234567890"));
    assert_eq!(cfg.storage_quota_bytes, Some(128 * 1024 * 1024));
    assert_eq!(cfg.package_identifier(), "4B5A00FF");

    let expected_bytes = u64::try_from(xml.len()).unwrap_or(0) + 128;
    assert_eq!(package_bytes(&dir.root), expected_bytes);
}

#[test]
fn xpackage_reports_identifier_monitor_progress_and_locale() {
    let (dir, m, iface, h) = build_package_fixture();
    let mut id_buf = [0u8; 16];
    assert_eq!(
        com_hr(&m, iface, h, 3, &[4, ptr_u64(id_buf.as_mut_ptr())]),
        HRESULT_E_INSUFFICIENT_BUFFER
    );
    assert_eq!(
        com_hr(&m, iface, h, 3, &[16, ptr_u64(id_buf.as_mut_ptr())]),
        HRESULT_S_OK
    );
    assert_eq!(&id_buf[..9], b"00ABCDEF\0");
    assert_eq!(com_hr(&m, iface, h, 4, &[]), 1);

    let bad_id = cstr("DEADBEEF");
    let mut monitor = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            5,
            &[
                ptr_u64(bad_id.as_ptr()),
                0,
                0,
                0,
                0,
                ptr_u64(&raw mut monitor)
            ]
        ),
        HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER
    );
    let good_id = cstr("00ABCDEF");
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            5,
            &[
                ptr_u64(good_id.as_ptr()),
                0,
                0,
                0,
                0,
                ptr_u64(&raw mut monitor)
            ]
        ),
        HRESULT_S_OK
    );
    assert_ne!(monitor, 0);

    let mut progress = InstallationProgress {
        total_bytes: 0,
        installed_bytes: 0,
        launch_bytes: 0,
        launchable: 0,
        completed: 0,
        pad: [0; 6],
    };
    assert_eq!(
        com_hr(&m, iface, h, 7, &[monitor, ptr_u64(&raw mut progress)]),
        HRESULT_S_OK
    );
    assert_eq!(progress.total_bytes, 512);
    assert_eq!(progress.installed_bytes, 512);
    assert_eq!(progress.launch_bytes, 512);
    assert_eq!(progress.launchable, 1);
    assert_eq!(progress.completed, 1);
    assert_eq!(com_hr(&m, iface, h, 8, &[monitor]), 1);

    let mut tok = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 9, &[monitor, 0, 0, ptr_u64(&raw mut tok)]),
        HRESULT_S_OK
    );
    assert_ne!(tok, 0);
    assert_eq!(com_hr(&m, iface, h, 10, &[monitor, tok, 1]), 1);

    let mut locale = [0u8; 16];
    assert_eq!(
        com_hr(&m, iface, h, 11, &[16, ptr_u64(locale.as_mut_ptr())]),
        HRESULT_S_OK
    );
    assert_eq!(&locale[..6], b"en-US\0");
    assert_eq!(com_hr(&m, iface, h, 6, &[monitor]), HRESULT_S_OK);
    drop(dir);
}

#[test]
fn xpackage_handles_chunks_mounts_and_enumeration() {
    let (dir, m, iface, h) = build_package_fixture();
    let good_id = cstr("00ABCDEF");
    let bad_id = cstr("DEADBEEF");

    let mut avail = 99u32;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            12,
            &[ptr_u64(good_id.as_ptr()), 0, 0, ptr_u64(&raw mut avail)]
        ),
        HRESULT_S_OK
    );
    assert_eq!(avail, 0);
    assert_eq!(
        com_hr(&m, iface, h, 14, &[ptr_u64(good_id.as_ptr()), 0, 0]),
        HRESULT_S_OK
    );

    let mut dl_bytes = 99u64;
    let mut confirm = 1u8;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            18,
            &[
                ptr_u64(good_id.as_ptr()),
                0,
                0,
                ptr_u64(&raw mut dl_bytes),
                ptr_u64(&raw mut confirm),
            ],
        ),
        HRESULT_S_OK
    );
    assert_eq!(dl_bytes, 0);
    assert_eq!(confirm, 0);

    let inst_block = [0u64; 3];
    let inst_ptr = ptr_u64(inst_block.as_ptr());
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            16,
            &[ptr_u64(good_id.as_ptr()), 0, 0, 0, 1, inst_ptr]
        ),
        HRESULT_S_OK
    );
    let mut inst_mon = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 17, &[inst_ptr, ptr_u64(&raw mut inst_mon)]),
        HRESULT_S_OK
    );
    assert_ne!(inst_mon, 0);
    assert_eq!(com_hr(&m, iface, h, 6, &[inst_mon]), HRESULT_S_OK);
    assert_eq!(
        com_hr(&m, iface, h, 19, &[ptr_u64(good_id.as_ptr()), 0, 0]),
        HRESULT_S_OK
    );
    assert_eq!(
        com_hr(&m, iface, h, 19, &[ptr_u64(bad_id.as_ptr()), 0, 0]),
        HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER
    );
    assert_eq!(com_hr(&m, iface, h, 25, &[1, 16, 0]), HRESULT_E_INVALIDARG);
    assert_eq!(com_hr(&m, iface, h, 26, &[1]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 34, &[ptr_u64(good_id.as_ptr())]), 0);
    let mount_block = [0u64; 3];
    let mount_ptr = ptr_u64(mount_block.as_ptr());
    assert_eq!(
        com_hr(&m, iface, h, 37, &[ptr_u64(bad_id.as_ptr()), mount_ptr]),
        HRESULT_S_OK
    );
    let mut mount_out = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 38, &[mount_ptr, ptr_u64(&raw mut mount_out)]),
        HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER
    );
    assert_eq!(com_hr(&m, iface, h, 39, &[0, 0, 0, 0]), HRESULT_S_OK);
    drop(dir);
}

#[test]
fn xstorage_resolves_p_drive_and_enforces_quota() {
    let data = TempDir::new("storage-data");
    let storage_dir = match create_storage_dir(&data.root) {
        Ok(dir) => dir,
        Err(err) => panic!("create_storage_dir failed: {err}"),
    };
    if let Err(err) = fs::write(storage_dir.join("cache.bin"), [1u8; 1024]) {
        panic!("write cache file failed: {err}");
    }
    let prefix = TempDir::new("wineprefix");
    if let Err(err) = fs::create_dir_all(prefix.root.join("dosdevices")) {
        panic!("mkdir dosdevices failed: {err}");
    }
    if let Err(err) = symlink(&storage_dir, prefix.root.join("dosdevices").join("p:")) {
        panic!("symlink p: failed: {err}");
    }

    let quota = 4096u64;
    let config = TitleConfig {
        storage_quota_bytes: Some(quota),
        ..TitleConfig::default()
    };
    let m = XGameRuntimeModule::with_config(&config, Some(storage_dir), Some(prefix.root.clone()));
    let iface = ComInterfaceId::XPersistentLocalStorageApi.as_u32();
    let h = query_api(
        &m,
        &API_XSTORAGE,
        &IID_XSTORAGE_2026,
        ComInterfaceId::XPersistentLocalStorageApi,
    );
    let legacy = query_api(
        &m,
        &API_XSTORAGE,
        &IID_XSTORAGE_LEGACY,
        ComInterfaceId::XPersistentLocalStorageApi,
    );
    assert_ne!(h, legacy);

    let mut path_size = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 3, &[ptr_u64(&raw mut path_size)]),
        HRESULT_S_OK
    );
    assert_eq!(path_size, 4);

    let mut path_buf = [0u8; 8];
    let mut used = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            4,
            &[3, ptr_u64(path_buf.as_mut_ptr()), ptr_u64(&raw mut used)]
        ),
        HRESULT_E_FAIL
    );
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            4,
            &[8, ptr_u64(path_buf.as_mut_ptr()), ptr_u64(&raw mut used)]
        ),
        HRESULT_S_OK
    );
    assert_eq!(used, 4);
    assert_eq!(&path_buf[..4], b"P:\\\0");

    let mut info = SpaceInfo {
        available_free: 0,
        total_free: 0,
        used: 0,
        total: 0,
    };
    assert_eq!(
        com_hr(&m, iface, h, 5, &[ptr_u64(&raw mut info)]),
        HRESULT_S_OK
    );
    assert_eq!(info.used, 1024);
    assert_eq!(info.total, quota);
    assert_eq!(info.total_free, quota - 1024);
    assert!(info.available_free <= info.total_free);

    assert_eq!(com_hr(&m, iface, h, 6, &[1024, 0]), HRESULT_E_INVALIDARG);
    let ok_block = [0u64; 3];
    let ok_ptr = ptr_u64(ok_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 6, &[1024, ok_ptr]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 7, &[ok_ptr]), HRESULT_S_OK);

    let big_block = [0u64; 3];
    let big_ptr = ptr_u64(big_block.as_ptr());
    assert_eq!(com_hr(&m, iface, h, 6, &[quota * 2, big_ptr]), HRESULT_S_OK);
    assert_eq!(com_hr(&m, iface, h, 7, &[big_ptr]), HRESULT_E_ABORT);
}

#[test]
fn xstorage_falls_back_to_z_drive_without_p_dosdevice() {
    let data = TempDir::new("storage-z");
    let storage_dir = match create_storage_dir(&data.root) {
        Ok(dir) => dir,
        Err(err) => panic!("create_storage_dir failed: {err}"),
    };
    let m = XGameRuntimeModule::with_config(&TitleConfig::default(), Some(storage_dir), None);
    let iface = ComInterfaceId::XPersistentLocalStorageApi.as_u32();
    let h = query_api(
        &m,
        &API_XSTORAGE,
        &IID_XSTORAGE_2026,
        ComInterfaceId::XPersistentLocalStorageApi,
    );
    let mut z_size = 0u64;
    assert_eq!(
        com_hr(&m, iface, h, 3, &[ptr_u64(&raw mut z_size)]),
        HRESULT_S_OK
    );
    let mut z_buf = vec![0u8; usize::try_from(z_size).unwrap_or(0)];
    let mut z_used = 0u64;
    assert_eq!(
        com_hr(
            &m,
            iface,
            h,
            4,
            &[
                z_size,
                ptr_u64(z_buf.as_mut_ptr()),
                ptr_u64(&raw mut z_used)
            ]
        ),
        HRESULT_S_OK
    );
    assert_eq!(z_used, z_size);
    let z_str = std::str::from_utf8(&z_buf[..z_buf.len() - 1]).unwrap_or("");
    assert!(z_str.starts_with("Z:\\"));
    assert!(z_str.ends_with('\\'));
}

#[test]
fn xstorage_rejects_mismatched_or_dangling_p_drive_and_reports_quota_free() {
    let data = TempDir::new("storage-mismatch");
    let storage_dir = match create_storage_dir(&data.root) {
        Ok(dir) => dir,
        Err(err) => panic!("create_storage_dir failed: {err}"),
    };
    if let Err(err) = fs::write(storage_dir.join("blob.bin"), [2u8; 512]) {
        panic!("write blob failed: {err}");
    }
    let other_dir = TempDir::new("other-target");
    let prefix = TempDir::new("bad-prefix");
    let dosdevices = prefix.root.join("dosdevices");
    if let Err(err) = fs::create_dir_all(&dosdevices) {
        panic!("mkdir dosdevices failed: {err}");
    }
    let p_link = dosdevices.join("p:");
    if let Err(err) = symlink(&other_dir.root, &p_link) {
        panic!("symlink mismatched p: failed: {err}");
    }

    let huge_quota = u64::MAX / 2;
    let config = TitleConfig {
        storage_quota_bytes: Some(huge_quota),
        ..TitleConfig::default()
    };
    let m = XGameRuntimeModule::with_config(&config, Some(storage_dir), Some(prefix.root.clone()));
    let iface = ComInterfaceId::XPersistentLocalStorageApi.as_u32();
    let h = query_api(
        &m,
        &API_XSTORAGE,
        &IID_XSTORAGE_2026,
        ComInterfaceId::XPersistentLocalStorageApi,
    );

    let read_guest_path = || {
        let mut size = 0u64;
        assert_eq!(
            com_hr(&m, iface, h, 3, &[ptr_u64(&raw mut size)]),
            HRESULT_S_OK
        );
        let mut buf = vec![0u8; usize::try_from(size).unwrap_or(0)];
        assert_eq!(
            com_hr(&m, iface, h, 4, &[size, ptr_u64(buf.as_mut_ptr()), 0]),
            HRESULT_S_OK
        );
        String::from_utf8(buf[..buf.len().saturating_sub(1)].to_vec()).unwrap_or_default()
    };

    let mismatched_path = read_guest_path();
    assert_ne!(mismatched_path, "P:\\");
    assert!(mismatched_path.starts_with("Z:\\"));
    assert!(mismatched_path.ends_with('\\'));

    if let Err(err) = fs::remove_file(&p_link) {
        panic!("remove p: failed: {err}");
    }
    if let Err(err) = symlink(prefix.root.join("missing-target"), &p_link) {
        panic!("symlink dangling p: failed: {err}");
    }
    let dangling_path = read_guest_path();
    assert_ne!(dangling_path, "P:\\");
    assert!(dangling_path.starts_with("Z:\\"));

    let mut info = SpaceInfo {
        available_free: 0,
        total_free: 0,
        used: 0,
        total: 0,
    };
    assert_eq!(
        com_hr(&m, iface, h, 5, &[ptr_u64(&raw mut info)]),
        HRESULT_S_OK
    );
    assert_eq!(info.used, 512);
    assert_eq!(info.total, huge_quota);
    assert_eq!(info.total_free, huge_quota - 512);
    assert!(info.available_free <= info.total_free);
}
