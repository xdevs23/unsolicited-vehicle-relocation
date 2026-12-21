// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ApiModule, ApiStatus, CallOutcome, SymbolKey};

use crate::apu_mmap::MappedApuRegion;
use crate::error::{
    AudioActorRole, AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};

pub(crate) const CHAD_DLL_NAME: &str = "chad.dll";
const XDSP_HANDLE_PREFIX: u64 = 0x5844_5350_0000_0000;
const XDSP_STREAM_HANDLE_PREFIX: u64 = 0x5844_5353_0000_0000;
const XDSP_STATUS_BLOCK_BYTES: u64 = 64;

struct DspConnection {
    max_streams: u32,
}

struct DspStream {
    dsp_handle: u64,
    status_region: MappedApuRegion,
    completed: u32,
}

enum ChadCommand {
    Connect {
        max_streams: u32,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    RollbackConnect {
        handle: u64,
    },
    Disconnect {
        handle: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    Activate {
        dsp_handle: u64,
        status_region: MappedApuRegion,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    RollbackStream {
        stream_handle: u64,
    },
    Deactivate {
        stream_handle: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    SubmitCommand {
        stream_handle: u64,
        reply: ReplySender<Result<u32, AudioError>>,
    },
}

struct ChadActor {
    next_handle: u64,
    connections: HashMap<u64, DspConnection>,
    streams: HashMap<u64, DspStream>,
}

impl ChadActor {
    fn new() -> Self {
        Self {
            next_handle: 1,
            connections: HashMap::new(),
            streams: HashMap::new(),
        }
    }

    fn alloc_handle(&mut self, prefix: u64) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        prefix | (seq & 0x0000_0000_FFFF_FFFF)
    }

    fn connect(&mut self, max_streams: u32) -> Result<u64, AudioError> {
        let candidate = self.alloc_handle(XDSP_HANDLE_PREFIX);
        match self.connections.entry(candidate) {
            Entry::Vacant(vacant) => Ok(*vacant.insert_entry(DspConnection { max_streams }).key()),
            Entry::Occupied(_) => Err(AudioError::Overflow),
        }
    }

    fn activate(
        &mut self,
        dsp_handle: u64,
        status_region: MappedApuRegion,
    ) -> Result<u64, AudioError> {
        let Some(conn) = self.connections.get(&dsp_handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let active_count = self
            .streams
            .values()
            .filter(|s| s.dsp_handle == dsp_handle)
            .count();
        if u32::try_from(active_count).unwrap_or(u32::MAX) >= conn.max_streams {
            return Err(AudioError::OutOfMemory);
        }
        let candidate = self.alloc_handle(XDSP_STREAM_HANDLE_PREFIX);
        match self.streams.entry(candidate) {
            Entry::Vacant(vacant) => Ok(*vacant
                .insert_entry(DspStream {
                    dsp_handle,
                    status_region,
                    completed: 0,
                })
                .key()),
            Entry::Occupied(_) => Err(AudioError::Overflow),
        }
    }

    fn submit_command(&mut self, stream_handle: u64) -> Result<u32, AudioError> {
        let Some(stream) = self.streams.get_mut(&stream_handle) else {
            return Err(AudioError::InvalidHandle);
        };
        stream.completed = stream.completed.wrapping_add(1);
        let ticket = stream.completed;
        if let Ok(addr) = usize::try_from(stream.status_region.base())
            && addr != 0
            && addr.is_multiple_of(4)
        {
            let ptr = ptr::with_exposed_provenance_mut::<u32>(addr);
            // SAFETY: `status_region.base()` is page-aligned and maps at least one writable
            // OS page owned by `DspStream`; atomic store publishes completion to guest readers.
            unsafe { AtomicU32::from_ptr(ptr) }.store(ticket, Ordering::Release);
        }
        Ok(ticket)
    }
}

impl Actor for ChadActor {
    type Message = ChadCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            ChadCommand::Connect { max_streams, reply } => {
                reply.send(self.connect(max_streams));
            }
            ChadCommand::RollbackConnect { handle } => {
                self.connections.retain(|&id, _| id != handle);
            }
            ChadCommand::Disconnect { handle, reply } => {
                let res = if self.connections.remove(&handle).is_some() {
                    self.streams.retain(|_, stream| stream.dsp_handle != handle);
                    Ok(())
                } else {
                    Err(AudioError::InvalidHandle)
                };
                reply.send(res);
            }
            ChadCommand::Activate {
                dsp_handle,
                status_region,
                reply,
            } => {
                reply.send(self.activate(dsp_handle, status_region));
            }
            ChadCommand::RollbackStream { stream_handle } => {
                drop(self.streams.remove(&stream_handle));
            }
            ChadCommand::Deactivate {
                stream_handle,
                reply,
            } => {
                let res = if self.streams.remove(&stream_handle).is_some() {
                    Ok(())
                } else {
                    Err(AudioError::InvalidHandle)
                };
                reply.send(res);
            }
            ChadCommand::SubmitCommand {
                stream_handle,
                reply,
            } => {
                reply.send(self.submit_command(stream_handle));
            }
        }
        Flow::Continue
    }
}

struct ChadInner {
    actor: Option<ActorHandle<ChadCommand>>,
}

impl ChadInner {
    fn new() -> Self {
        let actor = match spawn("uvr-chad", Intake::unbounded(), ChadActor::new()) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn chad actor: {err}");
                None
            }
        };
        Self { actor }
    }

    fn ask<R, F>(&self, build: F) -> Result<R, AudioError>
    where
        F: FnOnce(ReplySender<R>) -> ChadCommand,
        R: Send + 'static,
    {
        let Some(actor) = &self.actor else {
            return Err(AudioError::ActorUnavailable {
                actor: AudioActorRole::Chad,
            });
        };
        actor
            .ask(build)
            .map_err(|source| AudioError::ActorAskFailed {
                actor: AudioActorRole::Chad,
                source,
            })
    }

    fn tell(&self, command: ChadCommand) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(command)
        {
            eprintln!("uvr-hle-audio: chad actor tell failed: {err}");
        }
    }
}

impl Drop for ChadInner {
    fn drop(&mut self) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-audio: chad actor stop failed: {err}");
        }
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
        let handle = match self
            .inner
            .ask(|reply| ChadCommand::Connect { max_streams, reply })
        {
            Ok(Ok(handle)) => handle,
            Ok(Err(err)) | Err(err) => return call_error(&err),
        };

        // SAFETY: Unavoidable across the C FFI boundary because the guest output handle pointer
        // arrives as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees writable `u64` storage for this call.
        if let Err(err) = unsafe { write_aligned::<u64>(out_handle_ptr, handle) } {
            self.inner.tell(ChadCommand::RollbackConnect { handle });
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
            .ask(|reply| ChadCommand::Disconnect { handle, reply })
        {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
    }

    fn activate(&self, args: &[u64]) -> CallOutcome {
        let (Some(&dsp_handle), Some(&desc_ptr), Some(&out_status_pp), Some(&out_stream_pp)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if desc_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        if out_status_pp != 0
            && let Err(err) = validate_ptr_alignment::<u64>(out_status_pp)
        {
            return call_error(&AudioError::from(err));
        }
        if let Err(err) = validate_ptr_alignment::<u64>(out_stream_pp) {
            return call_error(&AudioError::from(err));
        }

        let status_region = match MappedApuRegion::allocate(XDSP_STATUS_BLOCK_BYTES) {
            Ok(region) => region,
            Err(err) => return call_error(&err),
        };
        let status_va = status_region.base();

        let stream_handle = match self.inner.ask(|reply| ChadCommand::Activate {
            dsp_handle,
            status_region,
            reply,
        }) {
            Ok(Ok(handle)) => handle,
            Ok(Err(err)) | Err(err) => return call_error(&err),
        };

        if out_status_pp != 0 {
            // SAFETY: Validated non-null and 8-byte aligned above; caller owns `status**` storage.
            if let Err(err) = unsafe { write_aligned::<u64>(out_status_pp, status_va) } {
                self.inner
                    .tell(ChadCommand::RollbackStream { stream_handle });
                return call_error(&AudioError::from(err));
            }
        }
        // SAFETY: Validated non-null and 8-byte aligned above; caller owns `stream*` storage.
        if let Err(err) = unsafe { write_aligned::<u64>(out_stream_pp, stream_handle) } {
            self.inner
                .tell(ChadCommand::RollbackStream { stream_handle });
            return call_error(&AudioError::from(err));
        }
        call_hresult(HRESULT_S_OK)
    }

    fn deactivate(&self, args: &[u64]) -> CallOutcome {
        let Some(&stream_handle) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        match self.inner.ask(|reply| ChadCommand::Deactivate {
            stream_handle,
            reply,
        }) {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
    }

    fn submit_command(&self, args: &[u64]) -> CallOutcome {
        let (Some(&stream_handle), Some(&cmd_ptr)) = (args.first(), args.get(1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let out_ticket_ptr = args.get(2).copied().unwrap_or(0);
        if cmd_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        if out_ticket_ptr != 0
            && let Err(err) = validate_ptr_alignment::<u32>(out_ticket_ptr)
        {
            return call_error(&AudioError::from(err));
        }
        let completed = match self.inner.ask(|reply| ChadCommand::SubmitCommand {
            stream_handle,
            reply,
        }) {
            Ok(Ok(ticket)) => ticket,
            Ok(Err(err)) | Err(err) => return call_error(&err),
        };
        if out_ticket_ptr != 0 {
            // SAFETY: Validated non-null and 4-byte aligned above; caller owns `UINT32*` ticket slot.
            if let Err(err) = unsafe { write_aligned::<u32>(out_ticket_ptr, completed) } {
                return call_error(&AudioError::from(err));
            }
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
            "XDspActivate" => self.activate(args),
            "XDspDeactivate" => self.deactivate(args),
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
