// SPDX-License-Identifier: MIT

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    CreatedComObject, SymbolKey,
};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_KIND_GAMEPAD, GameInputGamepadState, IID_IGAME_INPUT_DEVICE,
    IID_IUNKNOWN,
};
use crate::com::GameInputModule;
use crate::device::{
    GAME_INPUT_DEVICE_CONNECTED, GAME_INPUT_FAMILY_CONSOLE, GameInputBatteryState,
    GameInputDeviceInfo, PRIMARY_GAMEPAD_DEVICE_ID,
};
use crate::error::{
    GAMEINPUT_E_DEVICE_DISCONNECTED, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK,
};
use crate::evdev::EvdevInputBackend;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct VirtualGamepadFixture {
    root: PathBuf,
    dev_dir: PathBuf,
    sysfs_dir: PathBuf,
    writer: Option<File>,
}

impl VirtualGamepadFixture {
    fn new(label: &str, with_gamepad: bool) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-hle-input-{label}-{}-{seq}",
            std::process::id()
        ));
        let dev_dir = root.join("dev");
        let sysfs_dir = root.join("sysfs");
        if let Err(err) = fs::create_dir_all(&dev_dir) {
            panic!("failed to create {}: {err}", dev_dir.display());
        }
        if let Err(err) = fs::create_dir_all(&sysfs_dir) {
            panic!("failed to create {}: {err}", sysfs_dir.display());
        }
        let writer = if with_gamepad {
            let caps_dir = sysfs_dir.join("event0").join("device").join("capabilities");
            if let Err(err) = fs::create_dir_all(&caps_dir) {
                panic!("failed to create {}: {err}", caps_dir.display());
            }
            if let Err(err) = fs::write(caps_dir.join("key"), "1000000000000 0 0 0 0\n") {
                panic!("failed to write key caps: {err}");
            }
            if let Err(err) = fs::write(caps_dir.join("abs"), "3\n") {
                panic!("failed to write abs caps: {err}");
            }
            let fifo_path = dev_dir.join("event0");
            let status = match Command::new("mkfifo").arg(&fifo_path).status() {
                Ok(st) => st,
                Err(err) => panic!("failed to run mkfifo: {err}"),
            };
            assert!(
                status.success(),
                "mkfifo failed for {}",
                fifo_path.display()
            );
            match OpenOptions::new().read(true).write(true).open(&fifo_path) {
                Ok(file) => Some(file),
                Err(err) => panic!("failed to open fifo {}: {err}", fifo_path.display()),
            }
        } else {
            None
        };
        Self {
            root,
            dev_dir,
            sysfs_dir,
            writer,
        }
    }

    fn backend(&self) -> EvdevInputBackend {
        EvdevInputBackend::with_paths(self.dev_dir.clone(), self.sysfs_dir.clone())
    }

    fn write_evdev_event(&mut self, ev_type: u16, code: u16, value: i32) {
        let Some(writer) = self.writer.as_mut() else {
            panic!("fixture has no gamepad fifo");
        };
        let mut raw = [0u8; 24];
        raw[16..18].copy_from_slice(&ev_type.to_ne_bytes());
        raw[18..20].copy_from_slice(&code.to_ne_bytes());
        raw[20..24].copy_from_slice(&value.to_ne_bytes());
        if let Err(err) = writer.write_all(&raw) {
            panic!("failed to write evdev event: {err}");
        }
    }
}

impl Drop for VirtualGamepadFixture {
    fn drop(&mut self) {
        self.writer = None;
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove {}: {err}", self.root.display());
        }
    }
}

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn create_gameinput(module: &GameInputModule) -> u64 {
    let mut out_gi: u64 = 0;
    let res = module.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out_gi)]);
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(created) = res.created_object else {
        panic!("expected CreatedComObject for GameInput");
    };
    created.handle
}

#[test]
fn gameinput_device_info_layout_matches_x64_abi_offsets() {
    assert_eq!(size_of::<GameInputDeviceInfo>(), 0x140);
    assert_eq!(offset_of!(GameInputDeviceInfo, info_size), 0x00);
    assert_eq!(offset_of!(GameInputDeviceInfo, vendor_id), 0x04);
    assert_eq!(offset_of!(GameInputDeviceInfo, product_id), 0x06);
    assert_eq!(offset_of!(GameInputDeviceInfo, revision_number), 0x08);
    assert_eq!(offset_of!(GameInputDeviceInfo, interface_number), 0x0A);
    assert_eq!(offset_of!(GameInputDeviceInfo, collection_number), 0x0B);
    assert_eq!(offset_of!(GameInputDeviceInfo, usage_page), 0x0C);
    assert_eq!(offset_of!(GameInputDeviceInfo, usage_id), 0x0E);
    assert_eq!(offset_of!(GameInputDeviceInfo, hardware_version), 0x10);
    assert_eq!(offset_of!(GameInputDeviceInfo, firmware_version), 0x18);
    assert_eq!(offset_of!(GameInputDeviceInfo, device_id), 0x20);
    assert_eq!(offset_of!(GameInputDeviceInfo, device_root_id), 0x40);
    assert_eq!(offset_of!(GameInputDeviceInfo, device_family), 0x60);
    assert_eq!(offset_of!(GameInputDeviceInfo, capabilities), 0x64);
    assert_eq!(offset_of!(GameInputDeviceInfo, supported_input), 0x68);
    assert_eq!(
        offset_of!(GameInputDeviceInfo, supported_rumble_motors),
        0x6C
    );
    assert_eq!(offset_of!(GameInputDeviceInfo, trailing), 0x70);

    let info = GameInputDeviceInfo::primary_gamepad();
    assert_eq!(info.info_size, 0x140);
    assert_eq!(info.vendor_id, 0x045E);
    assert_eq!(info.product_id, 0x02EA);
    assert_eq!(info.device_id, PRIMARY_GAMEPAD_DEVICE_ID);
    assert_eq!(info.device_root_id, PRIMARY_GAMEPAD_DEVICE_ID);
    assert_eq!(info.device_family, GAME_INPUT_FAMILY_CONSOLE);
    assert_eq!(info.supported_input, GAME_INPUT_KIND_GAMEPAD);
    assert!(info.trailing.iter().all(|&word| word == 0));
}

#[test]
fn register_device_callback_enumerates_connected_gamepad() {
    let fixture = VirtualGamepadFixture::new("enum", true);
    let module = GameInputModule::with_backend(fixture.backend());
    assert!(module.handles_interface(ComInterfaceId::GameInputDevice.as_u32()));

    let gi_handle = create_gameinput(&module);
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();

    let mut token: u64 = 0;
    let cb_fn = 0x0000_7FFF_AA00_1234u64;
    let cb_ctx = 0x0000_0000_CAFE_BABEu64;
    let outcome = module.invoke_com_with_context(
        gi_id,
        gi_handle,
        9,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            GAME_INPUT_DEVICE_CONNECTED,
            2,
            cb_ctx,
            cb_fn,
            ptr_u64(&raw mut token),
        ],
        ComInvokeContext::default(),
    );
    assert_ne!(token, 0);
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallback {
        fn_ptr,
        args,
        com_arg,
        return_value,
    }) = outcome
    else {
        panic!("expected InvokeGuestCallback from RegisterDeviceCallback: {outcome:?}");
    };
    assert_eq!(fn_ptr, cb_fn);
    assert_eq!(return_value, HRESULT_S_OK);
    assert_eq!(args[0], token);
    assert_eq!(args[1], cb_ctx);
    assert_eq!(args[2], 0);
    assert!(args[3] >= 1);
    assert_eq!(args[4], GAME_INPUT_DEVICE_CONNECTED);
    assert_eq!(args[5], 0);
    assert_eq!(
        com_arg,
        Some(CreatedComObject {
            iface_id: dev_id,
            handle: module.inner.device_handle,
            out_arg_index: 2,
            flags: 0,
        })
    );

    let mut no_enum_token: u64 = 0;
    let no_enum = module.invoke_com_with_context(
        gi_id,
        gi_handle,
        9,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            GAME_INPUT_DEVICE_CONNECTED,
            0,
            cb_ctx,
            cb_fn,
            ptr_u64(&raw mut no_enum_token),
        ],
        ComInvokeContext::default(),
    );
    assert_ne!(no_enum_token, 0);
    assert!(
        matches!(no_enum, ComInvokeOutcome::Completed(out) if out.return_value == HRESULT_S_OK)
    );
    module.release_com(gi_id, gi_handle);
}

#[test]
fn gameinput_device_exposes_info_status_battery_and_query_interface() {
    let fixture = VirtualGamepadFixture::new("device", true);
    let module = GameInputModule::with_backend(fixture.backend());
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();
    let dev_handle = module.inner.device_handle;

    let info_addr = module.invoke_com(dev_id, dev_handle, 3, &[]).return_value;
    assert_ne!(info_addr, 0);
    let info_usize = match usize::try_from(info_addr) {
        Ok(val) => val,
        Err(err) => panic!("address conversion failed: {err}"),
    };
    let info_ptr = std::ptr::with_exposed_provenance::<GameInputDeviceInfo>(info_usize);
    // SAFETY: `info_ptr` points to the pinned `GameInputDeviceInfo` owned by `module` for this test.
    let info = unsafe { *info_ptr };
    assert_eq!(info, GameInputDeviceInfo::primary_gamepad());

    assert_eq!(
        module.invoke_com(dev_id, dev_handle, 4, &[]).return_value,
        GAME_INPUT_DEVICE_CONNECTED
    );

    let mut battery = GameInputBatteryState {
        charge_rate: 1.0,
        max_charge_rate: 2.0,
        remaining_capacity: 3.0,
        full_charge_capacity: 4.0,
        status: 5,
    };
    assert_eq!(
        module
            .invoke_com(dev_id, dev_handle, 5, &[ptr_u64(&raw mut battery)])
            .return_value,
        0
    );
    assert_eq!(battery, GameInputBatteryState::default());

    let rumble_res = module.invoke_com(dev_id, dev_handle, 10, &[0]);
    assert_eq!(rumble_res.status, ApiStatus::Ok);
    assert_eq!(rumble_res.return_value, 0);

    for slot in (6u16..=9u16).chain(11u16..=18u16) {
        let res = module.invoke_com(dev_id, dev_handle, slot, &[]);
        assert_eq!(res.status, ApiStatus::Ok);
        assert_eq!(res.return_value, 0);
    }

    let mut qi_out: u64 = 0;
    for iid in [IID_IUNKNOWN, IID_IGAME_INPUT_DEVICE] {
        let qi = module.invoke_com(
            dev_id,
            dev_handle,
            0,
            &[ptr_u64(&raw const iid), ptr_u64(&raw mut qi_out)],
        );
        assert_eq!(qi.return_value, HRESULT_S_OK);
        assert_eq!(
            qi.created_object,
            Some(CreatedComObject {
                iface_id: dev_id,
                handle: dev_handle,
                out_arg_index: 1,
                flags: 0,
            })
        );
    }
    let unknown_iid = crate::abi::Guid {
        data1: 0xDEAD_BEEF,
        data2: 0,
        data3: 0,
        data4: [0; 8],
    };
    qi_out = 0x1234;
    let bad_qi = module.invoke_com(
        dev_id,
        dev_handle,
        0,
        &[ptr_u64(&raw const unknown_iid), ptr_u64(&raw mut qi_out)],
    );
    assert_eq!(bad_qi.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(qi_out, 0);
    assert_eq!(
        module.invoke_com(dev_id, 0x9999, 3, &[]).return_value,
        HRESULT_E_INVALIDARG
    );

    module.release_com(dev_id, dev_handle);
    assert_eq!(
        module.invoke_com(dev_id, dev_handle, 3, &[]).return_value,
        info_addr
    );
}

#[test]
fn find_device_from_id_and_reading_get_device_work_end_to_end() {
    let mut fixture = VirtualGamepadFixture::new("reading", true);
    let module = GameInputModule::with_backend(fixture.backend());
    let gi_handle = create_gameinput(&module);
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let reading_id = ComInterfaceId::GameInputReading.as_u32();
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();

    let mut found_out: u64 = 0;
    let found = module.invoke_com(
        gi_id,
        gi_handle,
        16,
        &[
            ptr_u64(PRIMARY_GAMEPAD_DEVICE_ID.as_ptr()),
            ptr_u64(&raw mut found_out),
        ],
    );
    assert_eq!(found.status, ApiStatus::Ok);
    assert_eq!(found.return_value, HRESULT_S_OK);
    assert_eq!(
        found.created_object,
        Some(CreatedComObject {
            iface_id: dev_id,
            handle: module.inner.device_handle,
            out_arg_index: 1,
            flags: 0,
        })
    );

    let wrong_id = [0xAAu8; 32];
    let mut wrong_out: u64 = 0xBEEF;
    let not_found = module.invoke_com(
        gi_id,
        gi_handle,
        16,
        &[ptr_u64(wrong_id.as_ptr()), ptr_u64(&raw mut wrong_out)],
    );
    assert_eq!(not_found.return_value, GAMEINPUT_E_DEVICE_DISCONNECTED);
    assert_eq!(wrong_out, 0);

    fixture.write_evdev_event(0x01, 0x130, 1);
    fixture.write_evdev_event(0x03, 0x00, 32767);
    let mut reading_out: u64 = 0;
    let current = module.invoke_com(
        gi_id,
        gi_handle,
        4,
        &[
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            0,
            ptr_u64(&raw mut reading_out),
        ],
    );
    assert_eq!(current.return_value, HRESULT_S_OK);
    let Some(created_reading) = current.created_object else {
        panic!("expected CreatedComObject for GameInputReading");
    };
    assert_eq!(created_reading.iface_id, reading_id);

    let mut dev_out: u64 = 0;
    let get_dev = module.invoke_com(
        reading_id,
        created_reading.handle,
        6,
        &[ptr_u64(&raw mut dev_out)],
    );
    assert_eq!(get_dev.status, ApiStatus::Ok);
    assert_eq!(get_dev.return_value, 0);
    assert_eq!(
        get_dev.created_object,
        Some(CreatedComObject {
            iface_id: dev_id,
            handle: module.inner.device_handle,
            out_arg_index: 0,
            flags: 0,
        })
    );

    let mut gp_state = GameInputGamepadState::default();
    assert_eq!(
        module
            .invoke_com(
                reading_id,
                created_reading.handle,
                22,
                &[ptr_u64(&raw mut gp_state)],
            )
            .return_value,
        1
    );
    assert_eq!(gp_state.buttons, GAME_INPUT_GAMEPAD_A);
    assert!((gp_state.left_thumbstick_x - 1.0).abs() < 0.001);

    module.release_com(reading_id, created_reading.handle);
    module.release_com(gi_id, gi_handle);
}
