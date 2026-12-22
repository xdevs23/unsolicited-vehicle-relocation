// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, Latest, LatestReader, ReplySender, spawn};
use uvr_runtime_core::{CarrierHost, EventLane};

use crate::apu_mmap::MappedApuRegion;
use crate::error::{AudioActorRole, AudioError};
use crate::xapu_abi::{XAPU_E_INVALID_STREAM, XAPU_E_QUEUE_FULL, XApuCommandId, XApuResult};
use crate::xapu_exec::{XApuStream, execute_xapu_command};

const XAPU_HANDLE_PREFIX: u64 = 0x5841_5055_0000_0000;

pub(crate) struct XApuConnection {
    pub(crate) memory: MappedApuRegion,
    pub(crate) result_event: Option<NonZeroU64>,
    pub(crate) process: u32,
    pub(crate) options: u32,
    pub(crate) per_stream_limit: u32,
    pub(crate) chunk_frames: usize,
    pub(crate) streams: Vec<Option<XApuStream>>,
    pub(crate) queued_per_stream: Vec<u32>,
    pub(crate) results: VecDeque<XApuResult>,
    pub(crate) total_commands: u32,
    pub(crate) total_dequeued: u32,
    pub(crate) pcm_scratch: Vec<f32>,
    pub(crate) convert_scratch: Vec<f32>,
}

impl XApuConnection {
    #[must_use]
    pub(crate) fn contains_memory_range(&self, addr: u64, len: u64) -> bool {
        self.memory.contains_range(addr, len)
    }
}

pub(crate) enum EnqueueOutcome {
    Ok {
        total_commands: u32,
        event: Option<NonZeroU64>,
    },
    Hresult(u64),
    Error(AudioError),
}

pub(crate) enum DequeueOutcome {
    Ok(XApuResult),
    Pending,
    Error(AudioError),
}

pub(crate) enum XApuCommand {
    InsertConnection {
        conn: XApuConnection,
        reply: ReplySender<Result<(u64, u64, u64), AudioError>>,
    },
    RemoveConnection {
        handle: u64,
        reply: ReplySender<Result<Option<NonZeroU64>, AudioError>>,
    },
    RollbackConnection {
        handle: u64,
    },
    EnqueueCommand {
        handle: u64,
        cmd_ptr: u64,
        cmd_id: XApuCommandId,
        stream_idx: usize,
        should_signal: bool,
        reply: ReplySender<EnqueueOutcome>,
    },
    GetResultCount {
        handle: u64,
        reply: ReplySender<Result<(u64, u32), AudioError>>,
    },
    DequeueResult {
        handle: u64,
        reply: ReplySender<DequeueOutcome>,
    },
    RollbackDequeue {
        handle: u64,
        result: XApuResult,
    },
}

struct XApuActor {
    next_handle: u64,
    connections: HashMap<u64, XApuConnection>,
    carrier_host: LatestReader<Option<Arc<dyn CarrierHost>>>,
}

impl XApuActor {
    fn new(carrier_host: LatestReader<Option<Arc<dyn CarrierHost>>>) -> Self {
        Self {
            next_handle: 1,
            connections: HashMap::new(),
            carrier_host,
        }
    }

    fn alloc_handle(&mut self) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        XAPU_HANDLE_PREFIX | (seq & 0x0000_0000_FFFF_FFFF)
    }

    fn close_event(&self, event: Option<NonZeroU64>) {
        if let Some(handle) = event
            && let Some(host) = self.carrier_host.load().as_ref()
            && let Err(err) = host.close_handle(EventLane::Audio, handle)
        {
            eprintln!("uvr-hle-audio: failed to close xapu result event: {err}");
        }
    }

    fn enqueue_command(
        &mut self,
        handle: u64,
        cmd_ptr: u64,
        cmd_id: XApuCommandId,
        stream_idx: usize,
        should_signal: bool,
    ) -> EnqueueOutcome {
        let Some(conn) = self.connections.get_mut(&handle) else {
            return EnqueueOutcome::Error(AudioError::InvalidHandle);
        };
        if stream_idx >= conn.streams.len() {
            return EnqueueOutcome::Hresult(XAPU_E_INVALID_STREAM);
        }
        if conn.queued_per_stream[stream_idx] >= conn.per_stream_limit {
            return EnqueueOutcome::Hresult(XAPU_E_QUEUE_FULL);
        }
        if conn.results.try_reserve(1).is_err() {
            return EnqueueOutcome::Error(AudioError::OutOfMemory);
        }
        let result = match execute_xapu_command(conn, cmd_ptr, cmd_id, stream_idx) {
            Ok(res) => res,
            Err(hresult) => return EnqueueOutcome::Hresult(hresult),
        };
        conn.queued_per_stream[stream_idx] = conn.queued_per_stream[stream_idx].saturating_add(1);
        conn.total_commands = conn.total_commands.wrapping_add(1);
        conn.results.push_back(result);
        let event = if should_signal {
            conn.result_event
        } else {
            None
        };
        EnqueueOutcome::Ok {
            total_commands: conn.total_commands,
            event,
        }
    }

    fn dequeue_result(&mut self, handle: u64) -> DequeueOutcome {
        let Some(conn) = self.connections.get_mut(&handle) else {
            return DequeueOutcome::Error(AudioError::InvalidHandle);
        };
        let Some(item) = conn.results.pop_front() else {
            return DequeueOutcome::Pending;
        };
        if let Ok(stream_idx) = usize::try_from(item.id.stream)
            && let Some(slot) = conn.queued_per_stream.get_mut(stream_idx)
        {
            *slot = slot.saturating_sub(1);
        }
        conn.total_dequeued = conn.total_dequeued.wrapping_add(1);
        DequeueOutcome::Ok(item)
    }
}

impl Actor for XApuActor {
    type Message = XApuCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            XApuCommand::InsertConnection { conn, reply } => {
                let candidate = self.alloc_handle();
                let res = match self.connections.entry(candidate) {
                    Entry::Vacant(vacant) => {
                        let entry = vacant.insert_entry(conn);
                        Ok((
                            *entry.key(),
                            entry.get().memory.base(),
                            entry.get().result_event.map_or(0, NonZeroU64::get),
                        ))
                    }
                    Entry::Occupied(_) => {
                        self.close_event(conn.result_event);
                        Err(AudioError::Overflow)
                    }
                };
                reply.send(res);
            }
            XApuCommand::RemoveConnection { handle, reply } => {
                let res = match self.connections.remove(&handle) {
                    Some(conn) => {
                        let event = conn.result_event;
                        drop(conn);
                        Ok(event)
                    }
                    None => Err(AudioError::InvalidHandle),
                };
                reply.send(res);
            }
            XApuCommand::RollbackConnection { handle } => {
                if let Some(conn) = self.connections.remove(&handle) {
                    self.close_event(conn.result_event);
                    drop(conn);
                }
            }
            XApuCommand::EnqueueCommand {
                handle,
                cmd_ptr,
                cmd_id,
                stream_idx,
                should_signal,
                reply,
            } => {
                reply.send(self.enqueue_command(
                    handle,
                    cmd_ptr,
                    cmd_id,
                    stream_idx,
                    should_signal,
                ));
            }
            XApuCommand::GetResultCount { handle, reply } => {
                let res = match self.connections.get(&handle) {
                    Some(conn) => u64::try_from(conn.results.len())
                        .map(|count| (count, conn.total_dequeued))
                        .map_err(|_| AudioError::Overflow),
                    None => Err(AudioError::InvalidHandle),
                };
                reply.send(res);
            }
            XApuCommand::DequeueResult { handle, reply } => {
                reply.send(self.dequeue_result(handle));
            }
            XApuCommand::RollbackDequeue { handle, result } => {
                if let Some(conn) = self.connections.get_mut(&handle) {
                    if let Ok(stream_idx) = usize::try_from(result.id.stream)
                        && let Some(slot) = conn.queued_per_stream.get_mut(stream_idx)
                    {
                        *slot = slot.saturating_add(1);
                    }
                    conn.total_dequeued = conn.total_dequeued.wrapping_sub(1);
                    conn.results.push_front(result);
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        let host = self.carrier_host.load();
        for (_, conn) in self.connections.drain() {
            if let (Some(event), Some(carrier)) = (conn.result_event, host.as_ref())
                && let Err(err) = carrier.close_handle(EventLane::Audio, event)
            {
                eprintln!("uvr-hle-audio: failed to close xapu result event on drop: {err}");
            }
        }
    }
}

pub(crate) struct XApuInner {
    actor: Option<ActorHandle<XApuCommand>>,
    pub(crate) carrier_host: Latest<Option<Arc<dyn CarrierHost>>>,
}

impl XApuInner {
    pub(crate) fn new() -> Self {
        let carrier_host = Latest::new(None);
        let reader = carrier_host.reader();
        let actor = match spawn("uvr-xapu", Intake::unbounded(), XApuActor::new(reader)) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn xapu actor: {err}");
                None
            }
        };
        Self {
            actor,
            carrier_host,
        }
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, AudioError>
    where
        F: FnOnce(ReplySender<R>) -> XApuCommand,
        R: Send + 'static,
    {
        let Some(actor) = &self.actor else {
            return Err(AudioError::ActorUnavailable {
                actor: AudioActorRole::XApu,
            });
        };
        actor
            .ask(build)
            .map_err(|source| AudioError::ActorAskFailed {
                actor: AudioActorRole::XApu,
                source,
            })
    }

    pub(crate) fn tell(&self, command: XApuCommand) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(command)
        {
            eprintln!("uvr-hle-audio: xapu actor tell failed: {err}");
        }
    }

    pub(crate) fn current_carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.carrier_host.load().as_ref().as_ref().map(Arc::clone)
    }

    pub(crate) fn close_event(&self, event: Option<NonZeroU64>) {
        if let Some(handle) = event
            && let Some(host) = self.current_carrier_host()
            && let Err(err) = host.close_handle(EventLane::Audio, handle)
        {
            eprintln!("uvr-hle-audio: failed to close xapu result event: {err}");
        }
    }
}

impl Drop for XApuInner {
    fn drop(&mut self) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-audio: xapu actor stop failed: {err}");
        }
    }
}
