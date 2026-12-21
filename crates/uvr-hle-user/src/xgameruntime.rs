// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use uvr_bridge_abi::{ComInterfaceId, XASYNC_WORKER_WAIT_SLOT};
use uvr_guest_mem::{
    arg_u32_at, format_guid_bytes, read_bytes, validate_ptr_alignment, write_aligned,
};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, ComInvokeContext,
    ComInvokeOutcome, CreatedComObject, MissingApiEvent, MissingApiKind, SymbolKey,
    TelemetryConsumer, TelemetrySink,
};

use crate::error::{
    HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL,
    HRESULT_E_POINTER, HRESULT_S_OK, UserError,
};
use crate::profile::env_storage_dir;
use crate::title_config::TitleConfig;
use crate::xasync_queue::XAsyncTaskQueueState;
use crate::xasync_types::{CONTINUATION_TOKEN_PREFIX_MASK, XASYNC_CONTINUATION_TOKEN_PREFIX};
use crate::xdisplay::invoke_display_hdr_com;
use crate::xgame::XGameState;
use crate::xgamesave::XGameSaveState;
use crate::xgamesave_store::XGAMESAVE_CONTINUATION_TOKEN_PREFIX;
use crate::xgr_wire::{
    handled_xgr_interface, query_single_interface, read_optional_cstr, resolve_api_interface,
    write_cstr_buffer,
};
use crate::xnetworking::XNetworkingState;
use crate::xpackage::XPackageState;
use crate::xspeech::XSpeechState;
use crate::xstorage::XStorageState;
use crate::xstorage_fs::env_wineprefix;
use crate::xstore::XStoreState;
use crate::xuser::XUserState;

pub(crate) const XGAMERUNTIME_DLL_NAME: &str = "xgameruntime.dll";
const RETAIL_SANDBOX_ID: &str = "RETAIL";
const OFFLINE_CONSOLE_ID: &str = "00000000000000000000000000000000000001";
const OFFLINE_APP_DEVICE_ID: &str = "dXZyLW9mZmxpbmUtZGV2aWNlLWlkZW50aXR5MDAwMDA=";

pub(crate) const API_XSYSTEM_SANDBOX: [u8; 16] = [
    0x1a, 0xbd, 0x49, 0xe3, 0x20, 0xfc, 0x40, 0x4e, 0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f,
];
pub(crate) const IID_XSYSTEM_SANDBOX: [u8; 16] = [
    0x2e, 0xcf, 0x61, 0x18, 0x8b, 0xe1, 0x34, 0x48, 0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf,
];
pub(crate) const IID_IUNKNOWN_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];

pub(crate) struct XGameRuntimeInner {
    pub(crate) initialized: AtomicBool,
    next_handle: AtomicU64,
    com_objects: Mutex<HashMap<u64, ComInterfaceId>>,
    xasync: XAsyncTaskQueueState,
    xuser: XUserState,
    xgamesave: XGameSaveState,
    xnetworking: XNetworkingState,
    xpackage: XPackageState,
    xstore: XStoreState,
    xgame: XGameState,
    xstorage: XStorageState,
    xspeech: XSpeechState,
    telemetry: Arc<OnceLock<Arc<dyn TelemetrySink>>>,
}

impl XGameRuntimeInner {
    fn with_config(
        config: &TitleConfig,
        storage_dir: Option<PathBuf>,
        wineprefix: Option<PathBuf>,
    ) -> Self {
        let telemetry = Arc::new(OnceLock::new());
        Self {
            initialized: AtomicBool::new(false),
            next_handle: AtomicU64::new(1),
            com_objects: Mutex::new(HashMap::new()),
            xasync: XAsyncTaskQueueState::new(),
            xuser: XUserState::new(),
            xgamesave: XGameSaveState::new(Arc::clone(&telemetry)),
            xnetworking: XNetworkingState::new(),
            xpackage: XPackageState::new(config, wineprefix.clone()),
            xstore: XStoreState::new(config),
            xgame: XGameState::new(config),
            xstorage: XStorageState::new(storage_dir, wineprefix, config.storage_quota_bytes),
            xspeech: XSpeechState::new(),
            telemetry,
        }
    }

    fn alloc_com_handle(&self, iface: ComInterfaceId) -> Result<u64, UserError> {
        let mut objects = self
            .com_objects
            .lock()
            .map_err(|_| UserError::StatePoisoned)?;
        let max_attempts = objects.len().saturating_add(1);
        for _ in 0..max_attempts {
            let candidate = self.next_handle.fetch_add(1, Ordering::Relaxed);
            if candidate != 0
                && !objects.contains_key(&candidate)
                && objects.insert(candidate, iface).is_none()
            {
                return Ok(candidate);
            }
        }
        Err(UserError::Overflow)
    }

    fn has_com_handle(&self, iface: ComInterfaceId, handle: u64) -> Result<bool, UserError> {
        let objects = self
            .com_objects
            .lock()
            .map_err(|_| UserError::StatePoisoned)?;
        Ok(objects.get(&handle) == Some(&iface))
    }
}

#[derive(Clone)]
pub(crate) struct XGameRuntimeModule {
    pub(crate) inner: Arc<XGameRuntimeInner>,
}

impl Default for XGameRuntimeModule {
    fn default() -> Self {
        Self::new()
    }
}

impl XGameRuntimeModule {
    #[must_use]
    pub(crate) fn new() -> Self {
        let config = TitleConfig::from_env();
        Self::with_config(&config, env_storage_dir(), env_wineprefix())
    }

    #[must_use]
    pub(crate) fn with_config(
        config: &TitleConfig,
        storage_dir: Option<PathBuf>,
        wineprefix: Option<PathBuf>,
    ) -> Self {
        Self {
            inner: Arc::new(XGameRuntimeInner::with_config(
                config,
                storage_dir,
                wineprefix,
            )),
        }
    }

    fn initialize(&self) -> CallOutcome {
        self.inner.initialized.store(true, Ordering::Release);
        call_hresult(HRESULT_S_OK)
    }

    fn uninitialize(&self) -> CallOutcome {
        let was_initialized = self.inner.initialized.swap(false, Ordering::AcqRel);
        if !was_initialized {
            eprintln!("uvr-hle-user: UninitializeApiImpl called while not initialized");
        }
        call_hresult(HRESULT_S_OK)
    }
}

impl TelemetryConsumer for XGameRuntimeModule {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        if self.inner.telemetry.set(sink).is_err() {
            eprintln!("uvr-hle-user: telemetry sink already attached");
        }
    }
}

impl ApiModule for XGameRuntimeModule {
    fn dll_name(&self) -> &'static str {
        XGAMERUNTIME_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "InitializeApiImpl" | "InitializeApiImplEx" | "InitializeApiImplEx2" => {
                self.initialize()
            }
            "UninitializeApiImpl" => self.uninitialize(),
            "XErrorReport" => report_error(args),
            "QueryApiImpl" => self.query_api_impl(args),
            _ => call_not_impl(),
        }
    }
}

fn report_error(args: &[u64]) -> CallOutcome {
    let hr = arg_u32_at(args, 0).unwrap_or(0);
    let msg_ptr = args.get(1).copied().unwrap_or(0);
    // SAFETY: Unavoidable across the C FFI boundary because the guest `const char *` message
    // pointer arrives as a raw integer address; `read_optional_cstr` handles null safely and
    // bounds the read, and the caller guarantees readable bytes through the NUL terminator.
    let message = unsafe { read_optional_cstr(msg_ptr) };
    let msg_display = message.as_deref().unwrap_or("<null>");
    eprintln!("uvr-hle-user: XErrorReport hr=0x{hr:08x} msg={msg_display}");
    call_hresult(HRESULT_S_OK)
}

impl XGameRuntimeModule {
    fn query_api_impl(&self, args: &[u64]) -> CallOutcome {
        let (Some(&api_id_ptr), Some(&iid_ptr), Some(&out_ppv_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if out_ppv_ptr == 0 {
            return call_hresult(HRESULT_E_POINTER);
        }
        if validate_ptr_alignment::<u64>(out_ppv_ptr).is_err() {
            return call_hresult(HRESULT_E_INVALIDARG);
        }
        // SAFETY: Unavoidable across the C FFI boundary because the guest `void **` out-pointer
        // arrives as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees writable `u64` storage for this call.
        if unsafe { write_aligned::<u64>(out_ppv_ptr, 0) }.is_err() {
            return call_hresult(HRESULT_E_POINTER);
        }
        if api_id_ptr == 0 || iid_ptr == 0 {
            return call_hresult(HRESULT_E_POINTER);
        }
        // SAFETY: Unavoidable across the C FFI boundary because the guest `const GUID *` API ID
        // pointer arrives as a raw integer address. `read_bytes::<16>` verifies non-null and
        // non-overflowing bounds; the caller guarantees 16 readable bytes for this call.
        let Ok(api_id) = (unsafe { read_bytes::<16>(api_id_ptr) }) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        // SAFETY: Unavoidable across the C FFI boundary because the guest `REFIID` pointer arrives
        // as a raw integer address. `read_bytes::<16>` verifies non-null and non-overflowing bounds;
        // the caller guarantees 16 readable bytes for this call.
        let Ok(iid) = (unsafe { read_bytes::<16>(iid_ptr) }) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Some(target_iface) = resolve_api_interface(&api_id, &iid) {
            let handle = match self.inner.alloc_com_handle(target_iface) {
                Ok(handle) => handle,
                Err(err) => {
                    eprintln!("uvr-hle-user: {err}");
                    let status = if matches!(err, UserError::StatePoisoned) {
                        ApiStatus::Fault
                    } else {
                        ApiStatus::Ok
                    };
                    return CallOutcome {
                        status,
                        return_value: HRESULT_E_INVALIDARG,
                        created_object: None,
                    };
                }
            };
            return CallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_S_OK,
                created_object: Some(CreatedComObject {
                    iface_id: target_iface.as_u32(),
                    handle,
                    out_arg_index: 2,
                    flags: 0,
                }),
            };
        }
        if let Some(sink) = self.inner.telemetry.get()
            && sink.metrics_enabled()
        {
            let formatted_api = format_guid_bytes(&api_id, false);
            let formatted_iid = format_guid_bytes(&iid, false);
            sink.record_missing_api(MissingApiEvent {
                module: "uvr-hle-user",
                kind: MissingApiKind::QueryApiImpl,
                api_id: Some(&formatted_api),
                iid: Some(&formatted_iid),
                symbol: None,
            });
        }
        call_hresult(HRESULT_E_NOINTERFACE)
    }
    fn dispatch_com_interface(
        &self,
        iface: ComInterfaceId,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComInvokeOutcome {
        match iface {
            ComInterfaceId::XSystemSandboxApi => ComInvokeOutcome::Completed(match slot {
                0 => query_single_interface(
                    handle,
                    ComInterfaceId::XSystemSandboxApi,
                    &[IID_XSYSTEM_SANDBOX],
                    args,
                ),
                3 => write_xsystem_string(OFFLINE_CONSOLE_ID, args, HRESULT_E_INSUFFICIENT_BUFFER),
                4 => write_xsystem_string(RETAIL_SANDBOX_ID, args, HRESULT_E_INVALIDARG),
                5 => {
                    write_xsystem_string(OFFLINE_APP_DEVICE_ID, args, HRESULT_E_INSUFFICIENT_BUFFER)
                }
                _ => com_outcome(HRESULT_E_NOTIMPL, None),
            }),
            ComInterfaceId::XAsyncTaskQueueApi => self.inner.xasync.invoke_com(handle, slot, args),
            ComInterfaceId::XUserApi => {
                self.inner
                    .xuser
                    .invoke_user_com(handle, slot, args, &self.inner.xasync, || {
                        self.inner
                            .alloc_com_handle(ComInterfaceId::XUserGamertagApi)
                    })
            }
            ComInterfaceId::XUserGamertagApi => {
                ComInvokeOutcome::Completed(XUserState::invoke_gamertag_com(handle, slot, args))
            }
            ComInterfaceId::XGameSaveApi => {
                self.inner
                    .xgamesave
                    .invoke_com(handle, slot, args, &self.inner.xasync)
            }
            ComInterfaceId::XNetworkingApi => {
                self.inner
                    .xnetworking
                    .invoke_com(handle, slot, args, &self.inner.xasync)
            }
            ComInterfaceId::XPackageApi => {
                self.inner
                    .xpackage
                    .invoke_com(handle, slot, args, &self.inner.xasync)
            }
            ComInterfaceId::XStoreApi => {
                self.inner
                    .xstore
                    .invoke_com(handle, slot, args, &self.inner.xasync)
            }
            ComInterfaceId::XGameApi => {
                ComInvokeOutcome::Completed(self.inner.xgame.invoke_com(handle, slot, args))
            }
            ComInterfaceId::XPersistentLocalStorageApi => {
                self.inner
                    .xstorage
                    .invoke_com(handle, slot, args, &self.inner.xasync)
            }
            ComInterfaceId::XDisplayHdrApi => {
                ComInvokeOutcome::Completed(invoke_display_hdr_com(handle, slot, args))
            }
            ComInterfaceId::XSpeechSynthesizerApi => {
                ComInvokeOutcome::Completed(self.inner.xspeech.invoke_com(handle, slot, args))
            }
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }
}

impl ComDispatcher for XGameRuntimeModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        handled_xgr_interface(iface_id).is_some()
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match self.invoke_com_with_context(
            iface_id,
            handle,
            slot,
            args,
            ComInvokeContext::default(),
        ) {
            ComInvokeOutcome::Completed(outcome) => outcome,
            ComInvokeOutcome::Callback(_) => ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: HRESULT_E_INVALIDARG,
                created_object: None,
            },
        }
    }

    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.host_alloc_result.is_some() {
            return invalid_continuation_outcome();
        }
        let Some(iface) = handled_xgr_interface(iface_id) else {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            });
        };
        if iface == ComInterfaceId::XAsyncTaskQueueApi && slot == XASYNC_WORKER_WAIT_SLOT {
            if let Some(cb_res) = ctx.guest_callback_result {
                if (cb_res.continuation_token & CONTINUATION_TOKEN_PREFIX_MASK)
                    != XASYNC_CONTINUATION_TOKEN_PREFIX
                {
                    return invalid_continuation_outcome();
                }
                return self.inner.xasync.continue_guest_callback(cb_res, true);
            }
            return self.inner.xasync.wait_next_threadpool_callback();
        }
        match self.inner.has_com_handle(iface, handle) {
            Ok(true) => {}
            Ok(false) => {
                return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
            }
            Err(err) => {
                eprintln!("uvr-hle-user: {err}");
                return ComInvokeOutcome::Completed(ComCallOutcome {
                    status: ApiStatus::Fault,
                    return_value: HRESULT_E_INVALIDARG,
                    created_object: None,
                });
            }
        }
        if let Some(cb_res) = ctx.guest_callback_result {
            return match cb_res.continuation_token & CONTINUATION_TOKEN_PREFIX_MASK {
                XGAMESAVE_CONTINUATION_TOKEN_PREFIX if iface == ComInterfaceId::XGameSaveApi => {
                    self.inner.xgamesave.continue_guest_callback(cb_res)
                }
                XASYNC_CONTINUATION_TOKEN_PREFIX => {
                    self.inner.xasync.continue_guest_callback(cb_res, false)
                }
                _ => invalid_continuation_outcome(),
            };
        }
        self.dispatch_com_interface(iface, handle, slot, args)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        if let Some(iface) = handled_xgr_interface(iface_id)
            && let Ok(mut objects) = self.inner.com_objects.lock()
        {
            objects.retain(|&id, &mut stored| !(id == handle && stored == iface));
        }
    }

    fn shutdown(&self) {
        self.inner.xasync.signal_shutdown();
    }
}

fn write_xsystem_string(text: &str, args: &[u64], too_small_hr: u64) -> ComCallOutcome {
    let (Some(&buf_size), Some(&buf_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if buf_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    write_cstr_buffer(text, buf_size, buf_ptr, args.get(2).copied(), too_small_hr)
}

pub(crate) const fn com_outcome(
    return_value: u64,
    created_object: Option<CreatedComObject>,
) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object,
    }
}

const fn call_hresult(code: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value: code,
        created_object: None,
    }
}

const fn invalid_continuation_outcome() -> ComInvokeOutcome {
    ComInvokeOutcome::Completed(ComCallOutcome {
        status: ApiStatus::InvalidArgument,
        return_value: 0,
        created_object: None,
    })
}

const fn call_not_impl() -> CallOutcome {
    CallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}
