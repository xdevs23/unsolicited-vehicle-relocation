// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_guest_mem::{validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ApiModule, ApiStatus, CallOutcome, SymbolKey};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_S_OK,
    report_error,
};

pub(crate) const XAPU_DLL_NAME: &str = "xapu.dll";
const XAPU_HANDLE_PREFIX: u64 = 0x5841_5055_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct XApuResult {
    pub(crate) status: u32,
    pub(crate) flags: u32,
    pub(crate) command_tag: u64,
}

struct XApuConnection {
    results: VecDeque<XApuResult>,
    next_seq: u64,
}

struct XApuInner {
    next_handle: AtomicU64,
    connections: Mutex<HashMap<u64, XApuConnection>>,
}

impl XApuInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            connections: Mutex::new(HashMap::new()),
        }
    }

    fn alloc_handle(&self) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        XAPU_HANDLE_PREFIX | (seq & 0x0000_0000_FFFF_FFFF)
    }

    fn lock_connections(&self) -> Result<MutexGuard<'_, HashMap<u64, XApuConnection>>, AudioError> {
        self.connections
            .lock()
            .map_err(|_| AudioError::StatePoisoned)
    }
}

#[derive(Clone)]
pub(crate) struct XApuModule {
    inner: Arc<XApuInner>,
}

impl XApuModule {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(XApuInner::new()),
        }
    }

    fn connect(&self, args: &[u64]) -> CallOutcome {
        let Some(&out_handle_ptr) = args.get(2) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_handle_ptr) {
            return call_error(&AudioError::from(err));
        }
        let handle = {
            let mut conns = match self.inner.lock_connections() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let max_attempts = conns.len().saturating_add(1);
            let mut attempts = 0usize;
            let mut created = None;
            while attempts < max_attempts {
                let candidate = self.inner.alloc_handle();
                if let Entry::Vacant(vacant) = conns.entry(candidate) {
                    created = Some(
                        *vacant
                            .insert_entry(XApuConnection {
                                results: VecDeque::new(),
                                next_seq: 1,
                            })
                            .key(),
                    );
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
            if let Ok(mut conns) = self.inner.lock_connections()
                && let Some(removed) = conns.remove(&handle)
            {
                drop(removed);
            }
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }

    fn disconnect(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let mut conns = match self.inner.lock_connections() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        if let Some(removed) = conns.remove(&handle) {
            drop(removed);
            call_hresult(HRESULT_S_OK)
        } else {
            call_error(&AudioError::InvalidHandle)
        }
    }

    fn enqueue_command(&self, args: &[u64]) -> CallOutcome {
        let (Some(&handle), Some(&cmd_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if cmd_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        let mut conns = match self.inner.lock_connections() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let Some(conn) = conns.get_mut(&handle) else {
            return call_error(&AudioError::InvalidHandle);
        };
        if conn.results.try_reserve(1).is_err() {
            return call_error(&AudioError::OutOfMemory);
        }
        let seq = conn.next_seq;
        conn.next_seq = seq.saturating_add(1);
        conn.results.push_back(XApuResult {
            status: 0,
            flags: 0,
            command_tag: seq,
        });
        call_hresult(HRESULT_S_OK)
    }

    fn get_result_count(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_error(&AudioError::InvalidArgument);
        };
        let conns = match self.inner.lock_connections() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let Some(conn) = conns.get(&handle) else {
            return call_error(&AudioError::InvalidHandle);
        };
        let Ok(count) = u64::try_from(conn.results.len()) else {
            return call_error(&AudioError::Overflow);
        };
        call_hresult(count)
    }

    fn dequeue_result(&self, args: &[u64]) -> CallOutcome {
        let (Some(&handle), Some(&out_result_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<XApuResult>(out_result_ptr) {
            return call_error(&AudioError::from(err));
        }
        let result = {
            let mut conns = match self.inner.lock_connections() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let Some(conn) = conns.get_mut(&handle) else {
                return call_error(&AudioError::InvalidHandle);
            };
            let Some(item) = conn.results.pop_front() else {
                return call_hresult(HRESULT_E_PENDING);
            };
            item
        };

        // SAFETY: Unavoidable across the C FFI boundary because the guest `XApuResult*` output
        // arrives as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees writable `XApuResult` storage for this call.
        if let Err(err) = unsafe { write_aligned(out_result_ptr, result) } {
            if let Ok(mut conns) = self.inner.lock_connections()
                && let Some(conn) = conns.get_mut(&handle)
            {
                conn.results.push_front(result);
            }
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }
}

impl ApiModule for XApuModule {
    fn dll_name(&self) -> &'static str {
        XAPU_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "XApuConnect" => self.connect(args),
            "XApuDisconnect" => self.disconnect(args),
            "XApuEnqueueCommand" => self.enqueue_command(args),
            "XApuGetResultCount" => self.get_result_count(args),
            "XApuDequeueResult" => self.dequeue_result(args),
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
