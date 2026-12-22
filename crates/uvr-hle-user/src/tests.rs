// SPDX-License-Identifier: MIT

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::format_guid_bytes;
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModule, ApiModuleSlot, ApiStatus, ComDispatcher, ComDispatcherSlot, SymbolKey,
};

use crate::appnotify::{
    APPNOTIFY_L110_DLL_NAME, APPNOTIFY_L111_DLL_NAME, APPNOTIFY_TWINAPI_DLL_NAME, AppNotifyInner,
    AppNotifyL110Module, AppNotifyL111Module, AppNotifyTwinApiModule,
};
use crate::error::{
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG,
    HRESULT_E_NOINTERFACE, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::profile::create_save_dir;
use crate::register;
use crate::xgameruntime::{
    API_XSYSTEM_SANDBOX, IID_XSYSTEM_SANDBOX, XGAMERUNTIME_DLL_NAME, XGameRuntimeModule,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-hle-user-test-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&root) {
            panic!("failed to create temp dir {}: {err}", root.display());
        }
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove temp dir {}: {err}", self.root.display());
        }
    }
}

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

#[test]
fn appnotify_registers_tracks_and_unregisters_across_all_three_dlls() {
    let inner = Arc::new(AppNotifyInner::new());
    let l110 = AppNotifyL110Module::from_inner(Arc::clone(&inner));
    let l111 = AppNotifyL111Module::from_inner(Arc::clone(&inner));
    let twin = AppNotifyTwinApiModule::from_inner(inner);

    assert_eq!(l110.dll_name(), APPNOTIFY_L110_DLL_NAME);
    assert_eq!(l111.dll_name(), APPNOTIFY_L111_DLL_NAME);
    assert_eq!(twin.dll_name(), APPNOTIFY_TWINAPI_DLL_NAME);

    let mut reg1: u64 = 0;
    let r1 = l110.invoke(
        &SymbolKey::Name(String::from("RegisterAppStateChangeNotification")),
        &[0x1000, 0x2000, ptr_u64(&raw mut reg1)],
    );
    assert_eq!(r1.status, ApiStatus::Ok);
    assert_eq!(r1.return_value, ERROR_SUCCESS);
    assert_ne!(reg1, 0);

    let mut reg2: u64 = 0;
    let r2 = l111.invoke(
        &SymbolKey::Name(String::from("RegisterAppConstrainedChangeNotification")),
        &[0x3000, 0x4000, ptr_u64(&raw mut reg2)],
    );
    assert_eq!(r2.status, ApiStatus::Ok);
    assert_eq!(r2.return_value, ERROR_SUCCESS);
    assert_ne!(reg2, 0);
    assert_ne!(reg1, reg2);

    let mut reg3: u64 = 0;
    let r3 = twin.invoke(
        &SymbolKey::Name(String::from("RegisterAppStateChangeNotification")),
        &[0x5000, 0x6000, ptr_u64(&raw mut reg3)],
    );
    assert_eq!(r3.status, ApiStatus::Ok);
    assert_eq!(r3.return_value, ERROR_SUCCESS);
    assert_ne!(reg3, 0);
    assert_ne!(reg3, reg1);
    assert_ne!(reg3, reg2);

    let mut reg4: u64 = 0;
    let r4 = twin.invoke(
        &SymbolKey::Name(String::from("RegisterAppConstrainedChangeNotification")),
        &[0x7000, 0x8000, ptr_u64(&raw mut reg4)],
    );
    assert_eq!(r4.status, ApiStatus::Ok);
    assert_eq!(r4.return_value, ERROR_SUCCESS);
    assert_ne!(reg4, 0);
    assert_ne!(reg4, reg3);

    let bad_cb = twin.invoke(
        &SymbolKey::Name(String::from("RegisterAppStateChangeNotification")),
        &[0, 0, ptr_u64(&raw mut reg1)],
    );
    assert_eq!(bad_cb.return_value, ERROR_INVALID_PARAMETER);

    let bad_out = twin.invoke(
        &SymbolKey::Name(String::from("RegisterAppStateChangeNotification")),
        &[0x1000, 0, 0],
    );
    assert_eq!(bad_out.return_value, ERROR_INVALID_PARAMETER);

    let u1 = twin.invoke(
        &SymbolKey::Name(String::from("UnregisterAppStateChangeNotification")),
        &[reg1],
    );
    assert_eq!(u1.status, ApiStatus::Ok);
    assert_eq!(u1.return_value, ERROR_SUCCESS);

    let u2 = twin.invoke(
        &SymbolKey::Name(String::from("UnregisterAppConstrainedChangeNotification")),
        &[reg2],
    );
    assert_eq!(u2.status, ApiStatus::Ok);
    assert_eq!(u2.return_value, ERROR_SUCCESS);

    let u3 = l110.invoke(
        &SymbolKey::Name(String::from("UnregisterAppStateChangeNotification")),
        &[reg3],
    );
    assert_eq!(u3.status, ApiStatus::Ok);
    assert_eq!(u3.return_value, ERROR_SUCCESS);

    let u4 = l111.invoke(
        &SymbolKey::Name(String::from("UnregisterAppConstrainedChangeNotification")),
        &[reg4],
    );
    assert_eq!(u4.status, ApiStatus::Ok);
    assert_eq!(u4.return_value, ERROR_SUCCESS);
}

#[test]
fn create_save_dir_creates_saves_subdirectory() {
    let temp = TempDir::new("profile");
    let saves = match create_save_dir(&temp.root) {
        Ok(path) => path,
        Err(err) => panic!("failed to create save directory: {err}"),
    };
    assert_eq!(saves, temp.root.join("saves"));
    assert!(saves.is_dir());
}

#[test]
fn xgameruntime_initialize_and_uninitialize_track_state() {
    let module = XGameRuntimeModule::new();
    let cloned = module.clone();
    assert_eq!(module.dll_name(), XGAMERUNTIME_DLL_NAME);
    assert!(!module.inner.initialized.load(Ordering::Acquire));
    assert!(!cloned.inner.initialized.load(Ordering::Acquire));

    let init = module.invoke(&SymbolKey::Name(String::from("InitializeApiImpl")), &[0, 0]);
    assert_eq!(init.status, ApiStatus::Ok);
    assert_eq!(init.return_value, HRESULT_S_OK);
    assert!(module.inner.initialized.load(Ordering::Acquire));
    assert!(cloned.inner.initialized.load(Ordering::Acquire));

    let uninit = module.invoke(&SymbolKey::Name(String::from("UninitializeApiImpl")), &[]);
    assert_eq!(uninit.status, ApiStatus::Ok);
    assert_eq!(uninit.return_value, HRESULT_S_OK);
    assert!(!module.inner.initialized.load(Ordering::Acquire));
    assert!(!cloned.inner.initialized.load(Ordering::Acquire));

    let init_ex = module.invoke(
        &SymbolKey::Name(String::from("InitializeApiImplEx")),
        &[0, 0, 0],
    );
    assert_eq!(init_ex.status, ApiStatus::Ok);
    assert_eq!(init_ex.return_value, HRESULT_S_OK);
    assert!(module.inner.initialized.load(Ordering::Acquire));

    let init_ex2 = module.invoke(
        &SymbolKey::Name(String::from("InitializeApiImplEx2")),
        &[1, 0, 0, 0],
    );
    assert_eq!(init_ex2.status, ApiStatus::Ok);
    assert_eq!(init_ex2.return_value, HRESULT_S_OK);
    assert!(module.inner.initialized.load(Ordering::Acquire));

    let uninit2 = module.invoke(&SymbolKey::Name(String::from("UninitializeApiImpl")), &[]);
    assert_eq!(uninit2.status, ApiStatus::Ok);
    assert_eq!(uninit2.return_value, HRESULT_S_OK);
    assert!(!module.inner.initialized.load(Ordering::Acquire));

    let unknown = module.invoke(&SymbolKey::Name(String::from("UnknownExport")), &[]);
    assert_eq!(unknown.status, ApiStatus::NotImplemented);
}

#[test]
fn xgameruntime_error_report_handles_null_and_cstr_messages() {
    let module = XGameRuntimeModule::new();

    let null_msg = module.invoke(
        &SymbolKey::Name(String::from("XErrorReport")),
        &[0x8000_4005, 0],
    );
    assert_eq!(null_msg.status, ApiStatus::Ok);
    assert_eq!(null_msg.return_value, HRESULT_S_OK);

    let msg = b"runtime bootstrap notice\0";
    let with_msg = module.invoke(
        &SymbolKey::Name(String::from("XErrorReport")),
        &[0x8924_0107, ptr_u64(msg.as_ptr())],
    );
    assert_eq!(with_msg.status, ApiStatus::Ok);
    assert_eq!(with_msg.return_value, HRESULT_S_OK);

    let utf8_msg = "status: \u{2713}\0".as_bytes();
    let with_utf8 = module.invoke(
        &SymbolKey::Name(String::from("XErrorReport")),
        &[0x8007_0057, ptr_u64(utf8_msg.as_ptr())],
    );
    assert_eq!(with_utf8.status, ApiStatus::Ok);
    assert_eq!(with_utf8.return_value, HRESULT_S_OK);
}

#[test]
fn xgameruntime_query_api_validates_pointers_zeros_out_slot_and_formats_guids() {
    let module = XGameRuntimeModule::new();
    let api_id: [u8; 16] = [
        0x78, 0x56, 0x34, 0x12, 0xBC, 0x9A, 0xF0, 0xDE, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ];
    let iid: [u8; 16] = [
        0x0C, 0xEA, 0x24, 0x69, 0xCD, 0xC3, 0x26, 0x48, 0xB1, 0x0A, 0xF6, 0x4F, 0x4E, 0xD9, 0x27,
        0xC1,
    ];
    assert_eq!(
        format_guid_bytes(&api_id, false),
        "{12345678-9abc-def0-1122-334455667788}"
    );
    assert_eq!(
        format_guid_bytes(&iid, false),
        "{6924ea0c-c3cd-4826-b10a-f64f4ed927c1}"
    );

    let short_args = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[ptr_u64(api_id.as_ptr()), ptr_u64(iid.as_ptr())],
    );
    assert_eq!(short_args.status, ApiStatus::Ok);
    assert_eq!(short_args.return_value, HRESULT_E_INVALIDARG);

    let null_out = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[ptr_u64(api_id.as_ptr()), ptr_u64(iid.as_ptr()), 0],
    );
    assert_eq!(null_out.status, ApiStatus::Ok);
    assert_eq!(null_out.return_value, HRESULT_E_POINTER);

    let unaligned_buf = [0u8; 16];
    let unaligned_out = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(unaligned_buf.as_ptr()) + 1,
        ],
    );
    assert_eq!(unaligned_out.status, ApiStatus::Ok);
    assert_eq!(unaligned_out.return_value, HRESULT_E_INVALIDARG);

    let mut out_ppv: u64 = 0xDEAD_BEEF;
    let null_api = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[0, ptr_u64(iid.as_ptr()), ptr_u64(&raw mut out_ppv)],
    );
    assert_eq!(null_api.status, ApiStatus::Ok);
    assert_eq!(null_api.return_value, HRESULT_E_POINTER);
    assert_eq!(out_ppv, 0);

    out_ppv = 0xCAFE_BABE;
    let null_iid = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[ptr_u64(api_id.as_ptr()), 0, ptr_u64(&raw mut out_ppv)],
    );
    assert_eq!(null_iid.status, ApiStatus::Ok);
    assert_eq!(null_iid.return_value, HRESULT_E_POINTER);
    assert_eq!(out_ppv, 0);

    out_ppv = 0x1234_5678_9ABC_DEF0;
    let queried = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(queried.status, ApiStatus::Ok);
    assert_eq!(queried.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(out_ppv, 0);
}

#[test]
fn xgameruntime_sandbox_com_shares_state_across_api_and_com_slots() {
    let api_mod = XGameRuntimeModule::new();
    let com_mod = api_mod.clone();
    let iface_id = ComInterfaceId::XSystemSandboxApi.as_u32();
    assert!(com_mod.handles_interface(iface_id));

    let mut out_ppv: u64 = 0;
    let query = api_mod.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(API_XSYSTEM_SANDBOX.as_ptr()),
            ptr_u64(IID_XSYSTEM_SANDBOX.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(query.status, ApiStatus::Ok);
    assert_eq!(query.return_value, HRESULT_S_OK);
    let Some(created) = query.created_object else {
        panic!("QueryApiImpl(API_XSYSTEM_SANDBOX) returned no COM object");
    };
    assert_eq!(created.iface_id, iface_id);

    let mut qi_out = 0u64;
    let qi = com_mod.invoke_com(
        iface_id,
        created.handle,
        0,
        &[
            ptr_u64(IID_XSYSTEM_SANDBOX.as_ptr()),
            ptr_u64(&raw mut qi_out),
        ],
    );
    assert_eq!(qi.return_value, HRESULT_S_OK);
    assert!(qi.created_object.is_some());

    let mut buf = [0u8; 64];
    let mut used: u64 = 0;
    let xsystem_cases: [(u16, &[u8], u64); 3] = [
        (
            3,
            b"00000000000000000000000000000000000001\0",
            HRESULT_E_INSUFFICIENT_BUFFER,
        ),
        (4, b"RETAIL\0", HRESULT_E_INVALIDARG),
        (
            5,
            b"dXZyLW9mZmxpbmUtZGV2aWNlLWlkZW50aXR5MDAwMDA=\0",
            HRESULT_E_INSUFFICIENT_BUFFER,
        ),
    ];
    for (slot, expected, too_small_hr) in xsystem_cases {
        let too_small = com_mod.invoke_com(
            iface_id,
            created.handle,
            slot,
            &[3, ptr_u64(buf.as_mut_ptr()), ptr_u64(&raw mut used)],
        );
        assert_eq!(too_small.return_value, too_small_hr);
        let ok = com_mod.invoke_com(
            iface_id,
            created.handle,
            slot,
            &[64, ptr_u64(buf.as_mut_ptr()), ptr_u64(&raw mut used)],
        );
        assert_eq!(ok.return_value, HRESULT_S_OK);
        assert_eq!(used, u64::try_from(expected.len()).unwrap_or(0));
        assert_eq!(&buf[..expected.len()], expected);
    }

    com_mod.release_com(iface_id, created.handle);
    let after_release = com_mod.invoke_com(
        iface_id,
        created.handle,
        4,
        &[16, ptr_u64(buf.as_mut_ptr()), ptr_u64(&raw mut used)],
    );
    assert_eq!(after_release.return_value, HRESULT_E_INVALIDARG);

    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(store.all::<ApiModuleSlot>().map(|v| v.len()), Ok(4));
    assert_eq!(store.all::<ComDispatcherSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(
        store
            .all::<uvr_runtime_core::TelemetryConsumerSlot>()
            .map(|v| v.len()),
        Ok(1)
    );
}

#[test]
fn xgameruntime_query_api_impl_reports_missing_guid_to_telemetry_sink() {
    use uvr_actor::ConsistentCell;
    use uvr_runtime_core::{
        DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, MissingApiKind,
        ShaderCompileActivity, TelemetryConsumer, TelemetrySink,
    };

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedMissing {
        module: String,
        kind: MissingApiKind,
        api_id: Option<String>,
        iid: Option<String>,
        symbol: Option<String>,
    }

    struct CaptureSink {
        missing: ConsistentCell<Vec<RecordedMissing>>,
    }

    impl TelemetrySink for CaptureSink {
        fn metrics_enabled(&self) -> bool {
            true
        }

        fn record_dx_metric(&self, _: DxMetricKind, _: u64) {}

        fn dx_trace_enabled(&self) -> bool {
            false
        }

        fn record_dx_trace(&self, _: DxTraceEvent<'_>) {}

        fn record_io(&self, _: IoMetricKind, _: u64, _: u64) {}

        fn record_io_file(&self, _: &str, _: u64) {}

        fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
        fn record_missing_api(&self, event: MissingApiEvent<'_>) {
            self.missing.modify(|current| {
                let mut next = current.clone();
                next.push(RecordedMissing {
                    module: event.module.to_owned(),
                    kind: event.kind,
                    api_id: event.api_id.map(ToOwned::to_owned),
                    iid: event.iid.map(ToOwned::to_owned),
                    symbol: event.symbol.map(ToOwned::to_owned),
                });
                (next, ())
            });
        }

        fn set_shader_compile_activity(&self, _: u64, _: Option<ShaderCompileActivity>) {}
    }

    let sink = Arc::new(CaptureSink {
        missing: ConsistentCell::new(Vec::new()),
    });
    let module = XGameRuntimeModule::new();
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);

    let api_id = [0x11u8; 16];
    let iid = [0x22u8; 16];
    let mut out_ppv = 0xDEAD_BEEFu64;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(out_ppv, 0);

    let recorded = sink.missing.read();
    assert_eq!(
        *recorded,
        vec![RecordedMissing {
            module: String::from("uvr-hle-user"),
            kind: MissingApiKind::QueryApiImpl,
            api_id: Some(format_guid_bytes(&api_id, false)),
            iid: Some(format_guid_bytes(&iid, false)),
            symbol: None,
        }]
    );
}
