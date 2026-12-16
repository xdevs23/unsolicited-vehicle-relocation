// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ApiModule, ApiStatus, CallOutcome, SymbolKey};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};

pub(crate) const CHAD_DLL_NAME: &str = "chad.dll";
const XDSP_HANDLE_PREFIX: u64 = 0x5844_5350_0000_0000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionState {
    Connected,
    Active,
}

struct ChadInner {
    next_handle: AtomicU64,
    sessions: Mutex<HashMap<u64, SessionState>>,
}

impl ChadInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    fn alloc_handle(&self) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        XDSP_HANDLE_PREFIX | (seq & 0x0000_0000_FFFF_FFFF)
    }

    fn lock_sessions(&self) -> Result<MutexGuard<'_, HashMap<u64, SessionState>>, AudioError> {
        self.sessions.lock().map_err(|_| AudioError::StatePoisoned)
    }
}

#[derive(Clone)]
pub(crate) struct ChadModule {
    inner: Arc<ChadInner>,
}

impl ChadModule {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(ChadInner::new()),
        }
    }

    fn connect(&self, args: &[u64]) -> CallOutcome {
        let (Some(max_streams), Some(&out_handle_ptr)) = (arg_u32_at(args, 2), args.get(5)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if max_streams == 0 {
            return call_hresult(HRESULT_E_INVALIDARG);
        }
        if let Err(err) = validate_ptr_alignment::<u64>(out_handle_ptr) {
            return call_error(&AudioError::from(err));
        }
        let handle = {
            let mut sessions = match self.inner.lock_sessions() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let max_attempts = sessions.len().saturating_add(1);
            let mut attempts = 0usize;
            let mut created = None;
            while attempts < max_attempts {
                let candidate = self.inner.alloc_handle();
                if let Entry::Vacant(vacant) = sessions.entry(candidate) {
                    created = Some(*vacant.insert_entry(SessionState::Connected).key());
                    break;
                }
                attempts += 1;
            }
            let Some(handle) = created else {
                return call_error(&AudioError::Overflow);
            };
            handle
        };

        // SAFETY: Unavoidable across the C FFI boundary because the guest output handle pointer
        // arrives as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees writable `u64` storage for this call.
        if let Err(err) = unsafe { write_aligned::<u64>(out_handle_ptr, handle) } {
            if let Ok(mut sessions) = self.inner.lock_sessions() {
                sessions.retain(|&id, _| id != handle);
            }
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }

    fn disconnect(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let mut sessions = match self.inner.lock_sessions() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        if sessions.remove(&handle).is_some() {
            call_hresult(HRESULT_S_OK)
        } else {
            call_error(&AudioError::InvalidHandle)
        }
    }

    fn set_active(&self, args: &[u64], active: bool) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let mut sessions = match self.inner.lock_sessions() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let Some(state) = sessions.get_mut(&handle) else {
            return call_error(&AudioError::InvalidHandle);
        };
        *state = if active {
            SessionState::Active
        } else {
            SessionState::Connected
        };
        call_hresult(HRESULT_S_OK)
    }

    fn submit_command(&self, args: &[u64]) -> CallOutcome {
        let (Some(&handle), Some(&cmd_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if cmd_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        let sessions = match self.inner.lock_sessions() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        if !sessions.contains_key(&handle) {
            return call_error(&AudioError::InvalidHandle);
        }
        call_hresult(HRESULT_S_OK)
    }
}

impl ApiModule for ChadModule {
    fn dll_name(&self) -> &'static str {
        CHAD_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "XDspConnectWithMaximumStreamLimit" => self.connect(args),
            "XDspDisconnect" => self.disconnect(args),
            "XDspActivate" => self.set_active(args, true),
            "XDspDeactivate" => self.set_active(args, false),
            "XDspSubmitCommand" => self.submit_command(args),
            _ => call_not_impl(),
        }
    }
}

fn call_error(err: &AudioError) -> CallOutcome {
    report_error(err);
    CallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

const fn call_hresult(return_value: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value,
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
