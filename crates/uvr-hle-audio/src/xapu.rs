// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use uvr_guest_mem::{read_bytes, validate_ptr_alignment, write_aligned, write_bytes};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, CarrierHost, CarrierHostConsumer, CarrierVmError, SymbolKey,
};

use crate::apu_mmap::MappedApuRegion;
use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};
use crate::xapu_abi::{
    XAPU_CMD_NOTIFY, XAPU_CMD_OPT_SIGNAL, XAPU_COMMAND_ID_WIRE_SIZE, XAPU_CONN_OPT_RESULT_EVENT,
    XAPU_CONNECT_INPUT_WIRE_SIZE, XAPU_DLL_NAME, XAPU_E_INVALID_STREAM, XAPU_E_PENDING_RESULTS,
    XAPU_E_QUEUE_FULL, XAPU_PROCESS_CONVERT_PCM, XAPU_PROCESS_DECODE_CONVERT_OPUS,
    XAPU_PROCESS_DECODE_OPUS, XApuCommandId, XApuConnectInput, XApuConnectOutput, XApuResult,
};
use crate::xapu_exec::{XApuStream, execute_xapu_command};

const XAPU_HANDLE_PREFIX: u64 = 0x5841_5055_0000_0000;
const MAX_XAPU_STREAMS: u32 = 500;
const MAX_XAPU_COMMANDS_PER_STREAM: u32 = 16;

pub(crate) struct XApuConnection {
    memory: MappedApuRegion,
    result_event: Option<NonZeroU64>,
    pub(crate) process: u32,
    pub(crate) options: u32,
    per_stream_limit: u32,
    pub(crate) chunk_frames: usize,
    pub(crate) streams: Vec<Option<XApuStream>>,
    queued_per_stream: Vec<u32>,
    results: VecDeque<XApuResult>,
    total_commands: u32,
    total_dequeued: u32,
    pub(crate) pcm_scratch: Vec<f32>,
    pub(crate) convert_scratch: Vec<f32>,
}

impl XApuConnection {
    #[must_use]
    pub(crate) fn contains_memory_range(&self, addr: u64, len: u64) -> bool {
        self.memory.contains_range(addr, len)
    }
}

struct XApuInner {
    next_handle: AtomicU64,
    connections: Mutex<HashMap<u64, XApuConnection>>,
    carrier_host: RwLock<Option<Arc<dyn CarrierHost>>>,
}

impl XApuInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            connections: Mutex::new(HashMap::new()),
            carrier_host: RwLock::new(None),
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

    fn current_carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.carrier_host
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    fn close_event(&self, event: Option<NonZeroU64>) {
        if let Some(handle) = event
            && let Some(host) = self.current_carrier_host()
            && let Err(err) = host.close_handle(handle)
        {
            eprintln!("uvr-hle-audio: failed to close xapu result event: {err}");
        }
    }
}

impl Drop for XApuInner {
    fn drop(&mut self) {
        let host = self.current_carrier_host();
        if let Ok(mut conns) = self.connections.lock() {
            for (_, conn) in conns.drain() {
                if let (Some(event), Some(carrier)) = (conn.result_event, host.as_ref())
                    && let Err(err) = carrier.close_handle(event)
                {
                    eprintln!("uvr-hle-audio: failed to close xapu result event on drop: {err}");
                }
            }
        }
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

    fn build_connection(&self, input: XApuConnectInput) -> Result<XApuConnection, AudioError> {
        let memory = MappedApuRegion::allocate(u64::from(input.memory))?;
        let result_event = if (input.options & XAPU_CONN_OPT_RESULT_EVENT) != 0 {
            let host = self
                .inner
                .current_carrier_host()
                .ok_or(AudioError::CarrierEventFailed {
                    source: CarrierVmError::Unsupported,
                })?;
            let event = host
                .create_event(false, false)
                .map_err(|source| AudioError::CarrierEventFailed { source })?;
            Some(event)
        } else {
            None
        };
        let Ok(stream_count) = usize::try_from(input.streams) else {
            self.inner.close_event(result_event);
            return Err(AudioError::Overflow);
        };
        let Ok(chunk_frames) = usize::try_from(input.frames_per_output) else {
            self.inner.close_event(result_event);
            return Err(AudioError::Overflow);
        };
        Ok(XApuConnection {
            memory,
            result_event,
            process: input.process,
            options: input.options,
            per_stream_limit: input.commands_per_stream,
            chunk_frames,
            streams: (0..stream_count).map(|_| None).collect(),
            queued_per_stream: vec![0; stream_count],
            results: VecDeque::new(),
            total_commands: 0,
            total_dequeued: 0,
            pcm_scratch: Vec::new(),
            convert_scratch: Vec::new(),
        })
    }

    fn connect(&self, args: &[u64]) -> CallOutcome {
        let (Some(&in_ptr), Some(&out_ptr), Some(&out_handle_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if in_ptr == 0 || out_ptr == 0 {
            return call_hresult(HRESULT_E_INVALIDARG);
        }
        if let Err(err) = validate_ptr_alignment::<u64>(out_handle_ptr) {
            return call_error(&AudioError::from(err));
        }
        // SAFETY: `in_ptr` is non-null; `read_bytes::<24>` checks non-null and non-overflowing
        // bounds, and the caller guarantees readable `XApuConnectInput` storage.
        let raw_in = match unsafe { read_bytes::<XAPU_CONNECT_INPUT_WIRE_SIZE>(in_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return call_error(&AudioError::from(err)),
        };
        let input = XApuConnectInput::from_le_bytes(raw_in);
        if let Err(hresult) = validate_connect_input(input) {
            return call_hresult(hresult);
        }
        let conn = match self.build_connection(input) {
            Ok(conn) => conn,
            Err(err) => return call_error(&err),
        };
        let (handle, mem_base, event_raw) = {
            let mut conns = match self.inner.lock_connections() {
                Ok(guard) => guard,
                Err(err) => {
                    self.inner.close_event(conn.result_event);
                    return call_error(&err);
                }
            };
            let candidate = self.inner.alloc_handle();
            match conns.entry(candidate) {
                Entry::Vacant(vacant) => {
                    let entry = vacant.insert_entry(conn);
                    (
                        *entry.key(),
                        entry.get().memory.base(),
                        entry.get().result_event.map_or(0, NonZeroU64::get),
                    )
                }
                Entry::Occupied(_) => {
                    self.inner.close_event(conn.result_event);
                    return call_error(&AudioError::Overflow);
                }
            }
        };

        let out_bytes = XApuConnectOutput {
            memory: mem_base,
            result_event: event_raw,
        }
        .to_le_bytes();
        // SAFETY: `out_ptr` is non-null; `write_bytes::<16>` checks non-null and non-overflowing
        // bounds, and the caller guarantees writable `XApuConnectOutput` storage.
        if let Err(err) = unsafe { write_bytes(out_ptr, &out_bytes) } {
            self.rollback_connection(handle);
            return call_error(&AudioError::from(err));
        }
        // SAFETY: `out_handle_ptr` was validated aligned above; caller owns `HANDLE*`.
        if let Err(err) = unsafe { write_aligned::<u64>(out_handle_ptr, handle) } {
            self.rollback_connection(handle);
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }

    fn rollback_connection(&self, handle: u64) {
        let removed = self
            .inner
            .lock_connections()
            .ok()
            .and_then(|mut conns| conns.remove(&handle));
        if let Some(conn) = removed {
            self.inner.close_event(conn.result_event);
            drop(conn);
        }
    }

    fn disconnect(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let removed = {
            let mut conns = match self.inner.lock_connections() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            conns.remove(&handle)
        };
        if let Some(conn) = removed {
            self.inner.close_event(conn.result_event);
            drop(conn);
            call_hresult(HRESULT_S_OK)
        } else {
            call_error(&AudioError::InvalidHandle)
        }
    }

    fn enqueue_command(&self, args: &[u64]) -> CallOutcome {
        let (Some(&handle), Some(&cmd_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let total_out_ptr = args.get(2).copied().unwrap_or(0);
        if cmd_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        // SAFETY: `cmd_ptr` is non-null; every XApu command begins with 24-byte `XApuCommandId`
        // owned by the caller for this call.
        let raw_id = match unsafe { read_bytes::<XAPU_COMMAND_ID_WIRE_SIZE>(cmd_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return call_error(&AudioError::from(err)),
        };
        let cmd_id = XApuCommandId::from_le_bytes(raw_id);
        let Ok(stream_idx) = usize::try_from(cmd_id.stream) else {
            return call_hresult(XAPU_E_INVALID_STREAM);
        };
        let should_signal =
            (cmd_id.options & XAPU_CMD_OPT_SIGNAL) != 0 || cmd_id.kind == XAPU_CMD_NOTIFY;

        let (total_commands, event_to_signal) = {
            let mut conns = match self.inner.lock_connections() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let Some(conn) = conns.get_mut(&handle) else {
                return call_error(&AudioError::InvalidHandle);
            };
            if stream_idx >= conn.streams.len() {
                return call_hresult(XAPU_E_INVALID_STREAM);
            }
            if conn.queued_per_stream[stream_idx] >= conn.per_stream_limit {
                return call_hresult(XAPU_E_QUEUE_FULL);
            }
            if conn.results.try_reserve(1).is_err() {
                return call_error(&AudioError::OutOfMemory);
            }
            let result = match execute_xapu_command(conn, cmd_ptr, cmd_id, stream_idx) {
                Ok(res) => res,
                Err(hresult) => return call_hresult(hresult),
            };
            conn.queued_per_stream[stream_idx] =
                conn.queued_per_stream[stream_idx].saturating_add(1);
            conn.total_commands = conn.total_commands.wrapping_add(1);
            conn.results.push_back(result);
            let event = if should_signal {
                conn.result_event
            } else {
                None
            };
            (conn.total_commands, event)
        };

        if let Some(event) = event_to_signal
            && let Some(host) = self.inner.current_carrier_host()
            && let Err(err) = host.signal_event(event)
        {
            eprintln!("uvr-hle-audio: failed to signal xapu result event: {err}");
        }

        if total_out_ptr != 0 {
            // SAFETY: Optional non-null `UINT32*` out parameter verified by `write_aligned`.
            if let Err(err) = unsafe { write_aligned::<u32>(total_out_ptr, total_commands) } {
                return call_error(&AudioError::from(err));
            }
        }
        call_hresult(HRESULT_S_OK)
    }

    fn get_result_count(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_error(&AudioError::InvalidArgument);
        };
        let total_out_ptr = args.get(1).copied().unwrap_or(0);
        let (count, dequeued) = {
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
            (count, conn.total_dequeued)
        };
        if total_out_ptr != 0 {
            // SAFETY: Optional non-null `UINT32*` out parameter verified by `write_aligned`.
            if let Err(err) = unsafe { write_aligned::<u32>(total_out_ptr, dequeued) } {
                report_error(&AudioError::from(err));
            }
        }
        call_hresult(count)
    }

    fn dequeue_result(&self, args: &[u64]) -> CallOutcome {
        let (Some(&handle), Some(&out_result_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if out_result_ptr == 0 {
            return call_error(&AudioError::NullPointer);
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
                return call_hresult(XAPU_E_PENDING_RESULTS);
            };
            if let Ok(stream_idx) = usize::try_from(item.id.stream)
                && let Some(slot) = conn.queued_per_stream.get_mut(stream_idx)
            {
                *slot = slot.saturating_sub(1);
            }
            conn.total_dequeued = conn.total_dequeued.wrapping_add(1);
            item
        };

        let bytes = result.to_le_bytes();
        // SAFETY: `out_result_ptr` is non-null; `write_bytes::<80>` checks non-null and
        // non-overflowing bounds, and the caller guarantees writable `XApuResult` storage.
        if let Err(err) = unsafe { write_bytes(out_result_ptr, &bytes) } {
            if let Ok(mut conns) = self.inner.lock_connections()
                && let Some(conn) = conns.get_mut(&handle)
            {
                if let Ok(stream_idx) = usize::try_from(result.id.stream)
                    && let Some(slot) = conn.queued_per_stream.get_mut(stream_idx)
                {
                    *slot = slot.saturating_add(1);
                }
                conn.total_dequeued = conn.total_dequeued.wrapping_sub(1);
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

impl CarrierHostConsumer for XApuModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        if let Ok(mut slot) = self.inner.carrier_host.write() {
            *slot = Some(host);
        }
    }
}

fn validate_connect_input(input: XApuConnectInput) -> Result<(), u64> {
    if !(1..=MAX_XAPU_STREAMS).contains(&input.streams)
        || !(1..=MAX_XAPU_COMMANDS_PER_STREAM).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return Err(HRESULT_E_INVALIDARG);
    }
    match (input.process, input.frames_per_output) {
        (XAPU_PROCESS_DECODE_OPUS, 0)
        | (
            XAPU_PROCESS_DECODE_CONVERT_OPUS | XAPU_PROCESS_CONVERT_PCM,
            256 | 480 | 512 | 960 | 1024,
        ) => Ok(()),
        (
            XAPU_PROCESS_DECODE_OPUS | XAPU_PROCESS_DECODE_CONVERT_OPUS | XAPU_PROCESS_CONVERT_PCM,
            _,
        ) => Err(HRESULT_E_INVALIDARG),
        _ => Err(HRESULT_E_NOTIMPL),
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
