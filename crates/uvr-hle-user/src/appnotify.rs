// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_guest_mem::{validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ApiModule, ApiStatus, CallOutcome, SymbolKey};

use crate::error::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, HRESULT_E_NOTIMPL, UserError};

pub(crate) const APPNOTIFY_L110_DLL_NAME: &str = "api-ms-win-core-psm-appnotify-l1-1-0.dll";
pub(crate) const APPNOTIFY_L111_DLL_NAME: &str = "api-ms-win-core-psm-appnotify-l1-1-1.dll";
pub(crate) const APPNOTIFY_TWINAPI_DLL_NAME: &str = "twinapi.appcore.dll";

const HANDLE_TAG_PREFIX: u64 = 0x5053_4D00_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NotificationKind {
    AppState,
    AppConstrained,
}

pub(crate) struct AppNotifyInner {
    next_handle: AtomicU64,
    registrations: Mutex<HashMap<u64, NotificationKind>>,
}

impl AppNotifyInner {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            registrations: Mutex::new(HashMap::new()),
        }
    }

    fn alloc_handle(&self) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        HANDLE_TAG_PREFIX | (seq & 0x0000_00FF_FFFF_FFFF)
    }

    fn lock_registrations(
        &self,
    ) -> Result<MutexGuard<'_, HashMap<u64, NotificationKind>>, UserError> {
        self.registrations
            .lock()
            .map_err(|_| UserError::StatePoisoned)
    }

    fn register_notification(&self, kind: NotificationKind, args: &[u64]) -> CallOutcome {
        if args.len() < 3 {
            return call_win32(ERROR_INVALID_PARAMETER);
        }
        let callback = args[0];
        let out_reg_ptr = args[2];
        if callback == 0 {
            return call_win32(ERROR_INVALID_PARAMETER);
        }
        if let Err(err) = validate_ptr_alignment::<u64>(out_reg_ptr) {
            return call_error(&UserError::GuestMem(err));
        }

        let handle = {
            let mut map = match self.lock_registrations() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let max_attempts = map.len().saturating_add(1);
            let mut attempts = 0usize;
            let mut allocated = None;
            while attempts < max_attempts {
                let candidate = self.alloc_handle();
                if let Entry::Vacant(vacant) = map.entry(candidate) {
                    allocated = Some(*vacant.insert_entry(kind).key());
                    break;
                }
                attempts += 1;
            }
            let Some(handle) = allocated else {
                return call_error(&UserError::Overflow);
            };
            handle
        };

        // SAFETY: Unavoidable across the C FFI boundary because the guest `PAPPSTATE_REGISTRATION`
        // out-pointer arrives as a raw integer address. `write_aligned` verifies non-null, alignment,
        // and non-overflowing bounds; the caller guarantees writable `u64` storage for this call.
        if let Err(err) = unsafe { write_aligned::<u64>(out_reg_ptr, handle) } {
            if let Ok(mut map) = self.lock_registrations() {
                map.retain(|&id, _| id != handle);
            }
            return call_error(&UserError::GuestMem(err));
        }

        call_win32(ERROR_SUCCESS)
    }

    fn unregister_notification(&self, kind: NotificationKind, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_win32(ERROR_INVALID_PARAMETER);
        };
        let mut map = match self.lock_registrations() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        map.retain(|&id, existing_kind| !(id == handle && *existing_kind == kind));
        call_win32(ERROR_SUCCESS)
    }
}

#[derive(Clone)]
pub(crate) struct AppNotifyL110Module {
    inner: Arc<AppNotifyInner>,
}

impl AppNotifyL110Module {
    #[must_use]
    pub(crate) fn from_inner(inner: Arc<AppNotifyInner>) -> Self {
        Self { inner }
    }
}

impl ApiModule for AppNotifyL110Module {
    fn dll_name(&self) -> &'static str {
        APPNOTIFY_L110_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "RegisterAppStateChangeNotification" => self
                .inner
                .register_notification(NotificationKind::AppState, args),
            "UnregisterAppStateChangeNotification" => self
                .inner
                .unregister_notification(NotificationKind::AppState, args),
            _ => call_not_impl(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AppNotifyL111Module {
    inner: Arc<AppNotifyInner>,
}

impl AppNotifyL111Module {
    #[must_use]
    pub(crate) fn from_inner(inner: Arc<AppNotifyInner>) -> Self {
        Self { inner }
    }
}

impl ApiModule for AppNotifyL111Module {
    fn dll_name(&self) -> &'static str {
        APPNOTIFY_L111_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "RegisterAppConstrainedChangeNotification" => self
                .inner
                .register_notification(NotificationKind::AppConstrained, args),
            "UnregisterAppConstrainedChangeNotification" => self
                .inner
                .unregister_notification(NotificationKind::AppConstrained, args),
            _ => call_not_impl(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AppNotifyTwinApiModule {
    inner: Arc<AppNotifyInner>,
}

impl AppNotifyTwinApiModule {
    #[must_use]
    pub(crate) fn from_inner(inner: Arc<AppNotifyInner>) -> Self {
        Self { inner }
    }
}

impl ApiModule for AppNotifyTwinApiModule {
    fn dll_name(&self) -> &'static str {
        APPNOTIFY_TWINAPI_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "RegisterAppStateChangeNotification" => self
                .inner
                .register_notification(NotificationKind::AppState, args),
            "UnregisterAppStateChangeNotification" => self
                .inner
                .unregister_notification(NotificationKind::AppState, args),
            "RegisterAppConstrainedChangeNotification" => self
                .inner
                .register_notification(NotificationKind::AppConstrained, args),
            "UnregisterAppConstrainedChangeNotification" => self
                .inner
                .unregister_notification(NotificationKind::AppConstrained, args),
            _ => call_not_impl(),
        }
    }
}

fn call_error(err: &UserError) -> CallOutcome {
    eprintln!("uvr-hle-user: {err}");
    let status = if matches!(err, UserError::StatePoisoned) {
        ApiStatus::Fault
    } else {
        ApiStatus::Ok
    };
    CallOutcome {
        status,
        return_value: err.to_win32_error(),
        created_object: None,
    }
}

const fn call_win32(code: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value: code,
        created_object: None,
    }
}

const fn call_not_impl() -> CallOutcome {
    CallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}
