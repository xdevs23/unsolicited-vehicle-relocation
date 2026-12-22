// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::Arc;

use uvr_guest_mem::{read_bytes, validate_ptr_alignment, write_aligned, write_bytes};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, CarrierHost, CarrierHostConsumer, CarrierVmError, EventLane,
    SymbolKey,
};

use crate::apu_mmap::MappedApuRegion;
use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};
use crate::xapu_abi::{
    XAPU_CMD_NOTIFY, XAPU_CMD_OPT_SIGNAL, XAPU_COMMAND_ID_WIRE_SIZE, XAPU_CONN_OPT_RESULT_EVENT,
    XAPU_CONNECT_INPUT_WIRE_SIZE, XAPU_DLL_NAME, XAPU_E_INVALID_STREAM, XAPU_E_PENDING_RESULTS,
    XAPU_PROCESS_CONVERT_PCM, XAPU_PROCESS_DECODE_CONVERT_OPUS, XAPU_PROCESS_DECODE_OPUS,
    XApuCommandId, XApuConnectInput, XApuConnectOutput,
};
pub(crate) use crate::xapu_actor::XApuConnection;
use crate::xapu_actor::{DequeueOutcome, EnqueueOutcome, XApuCommand, XApuInner};

const MAX_XAPU_STREAMS: u32 = 500;
const MAX_XAPU_COMMANDS_PER_STREAM: u32 = 16;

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
        let event_backup = conn.result_event;
        let (handle, mem_base, event_raw) = match self
            .inner
            .ask(|reply| XApuCommand::InsertConnection { conn, reply })
        {
            Ok(Ok(triple)) => triple,
            Ok(Err(err)) => return call_error(&err),
            Err(err) => {
                self.inner.close_event(event_backup);
                return call_error(&err);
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
            self.inner.tell(XApuCommand::RollbackConnection { handle });
            return call_error(&AudioError::from(err));
        }
        // SAFETY: `out_handle_ptr` was validated aligned above; caller owns `HANDLE*`.
        if let Err(err) = unsafe { write_aligned::<u64>(out_handle_ptr, handle) } {
            self.inner.tell(XApuCommand::RollbackConnection { handle });
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }

    fn disconnect(&self, args: &[u64]) -> CallOutcome {
        let Some(&handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        match self
            .inner
            .ask(|reply| XApuCommand::RemoveConnection { handle, reply })
        {
            Ok(Ok(event)) => {
                self.inner.close_event(event);
                call_hresult(HRESULT_S_OK)
            }
            Ok(Err(err)) | Err(err) => call_error(&err),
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

        let (total_commands, event_to_signal) =
            match self.inner.ask(|reply| XApuCommand::EnqueueCommand {
                handle,
                cmd_ptr,
                cmd_id,
                stream_idx,
                should_signal,
                reply,
            }) {
                Ok(EnqueueOutcome::Ok {
                    total_commands,
                    event,
                }) => (total_commands, event),
                Ok(EnqueueOutcome::Hresult(hr)) => return call_hresult(hr),
                Ok(EnqueueOutcome::Error(err)) | Err(err) => return call_error(&err),
            };

        if let Some(event) = event_to_signal
            && let Some(host) = self.inner.current_carrier_host()
            && let Err(err) = host.signal_event(EventLane::Audio, event)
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
        let (count, dequeued) = match self
            .inner
            .ask(|reply| XApuCommand::GetResultCount { handle, reply })
        {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) | Err(err) => return call_error(&err),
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
        let result = match self
            .inner
            .ask(|reply| XApuCommand::DequeueResult { handle, reply })
        {
            Ok(DequeueOutcome::Ok(item)) => item,
            Ok(DequeueOutcome::Pending) => return call_hresult(XAPU_E_PENDING_RESULTS),
            Ok(DequeueOutcome::Error(err)) | Err(err) => return call_error(&err),
        };

        let bytes = result.to_le_bytes();
        // SAFETY: `out_result_ptr` is non-null; `write_bytes::<80>` checks non-null and
        // non-overflowing bounds, and the caller guarantees writable `XApuResult` storage.
        if let Err(err) = unsafe { write_bytes(out_result_ptr, &bytes) } {
            self.inner
                .tell(XApuCommand::RollbackDequeue { handle, result });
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
        if self.inner.carrier_host.publish(Some(host)) == 0 {
            eprintln!("uvr-hle-audio: xapu carrier host version wrapped");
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
