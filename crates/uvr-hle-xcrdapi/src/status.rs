// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use uvr_actor::{Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, spawn};
use uvr_runtime_core::{CarrierHost, EventLane, FenceSignalSink, StreamCompletion};

use crate::abi::DStorageErrorRecord;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK, XcrdError};

const PENDING_BIT: u64 = 1u64 << 63;
const PENDING_SLOT_VALUE: u64 = PENDING_BIT | HRESULT_E_PENDING;
const HRESULT_MASK: u64 = 0x0000_0000_FFFF_FFFF;

pub(crate) struct LateSlot<T: ?Sized> {
    cell: ConsistentCell<Option<Arc<T>>>,
    attached: Arc<AtomicBool>,
}

impl<T: ?Sized> Clone for LateSlot<T> {
    fn clone(&self) -> Self {
        Self {
            cell: self.cell.clone(),
            attached: Arc::clone(&self.attached),
        }
    }
}

impl<T: ?Sized> LateSlot<T> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            cell: ConsistentCell::new(None),
            attached: Arc::new(AtomicBool::new(false)),
        }
    }

    #[must_use]
    pub(crate) fn is_attached(&self) -> bool {
        self.attached.load(Ordering::Relaxed)
    }

    pub(crate) fn set(&self, value: Arc<T>) -> bool {
        let attached = self.cell.modify(|current| match current {
            Some(existing) => (Some(Arc::clone(existing)), false),
            None => (Some(value), true),
        });
        if attached {
            self.attached.store(true, Ordering::Release);
        }
        attached
    }

    #[must_use]
    pub(crate) fn get(&self) -> Option<Arc<T>> {
        if !self.is_attached() {
            return None;
        }
        self.cell.read().as_ref().map(Arc::clone)
    }
}

pub struct StatusArrayState {
    slots: Box<[AtomicU64]>,
}

impl StatusArrayState {
    pub fn new(capacity: usize) -> Result<Self, XcrdError> {
        if capacity == 0 {
            return Err(XcrdError::InvalidArgument);
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|source| XcrdError::AllocationCapacity { source })?;
        for _ in 0..capacity {
            slots.push(AtomicU64::new(HRESULT_S_OK));
        }
        Ok(Self {
            slots: slots.into_boxed_slice(),
        })
    }

    pub fn reset_slot(&self, index: usize) -> Result<(), XcrdError> {
        let slot = self.slots.get(index).ok_or(XcrdError::InvalidArgument)?;
        slot.store(PENDING_SLOT_VALUE, Ordering::Release);
        Ok(())
    }

    pub fn mark_complete(&self, index: usize, hresult: u64) {
        if let Some(slot) = self.slots.get(index) {
            slot.store(hresult & HRESULT_MASK, Ordering::Release);
        }
    }

    #[must_use]
    pub fn is_complete(&self, index: usize) -> bool {
        self.slots
            .get(index)
            .is_none_or(|slot| (slot.load(Ordering::Acquire) & PENDING_BIT) == 0)
    }

    #[must_use]
    pub fn hresult(&self, index: usize) -> u64 {
        self.slots.get(index).map_or(HRESULT_E_INVALIDARG, |slot| {
            let raw = slot.load(Ordering::Acquire);
            if (raw & PENDING_BIT) != 0 {
                HRESULT_E_PENDING
            } else {
                raw
            }
        })
    }
}

const fn hresult_low_u32(hresult: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = hresult.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

pub enum BarrierAction {
    Status {
        status_array: Arc<StatusArrayState>,
        slot_index: usize,
    },
    Event {
        event_handle: NonZeroU64,
        carrier_host: Option<Arc<dyn CarrierHost>>,
    },
    FenceSignal {
        fence_handle: u64,
        value: u64,
        fence_sink: Option<Arc<dyn FenceSignalSink>>,
    },
}

pub struct StagedBarrier {
    pub start_seq: u64,
    pub end_seq: u64,
    pub action: BarrierAction,
}

pub struct QueueBarrierTracker {
    completed_watermark: u64,
    completed_ahead: BTreeSet<u64>,
    failed_seqs: BTreeMap<u64, u64>,
    status_boundaries: BTreeSet<u64>,
    last_flushed_status_end: u64,
    active_barriers: VecDeque<StagedBarrier>,
}

impl QueueBarrierTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            completed_watermark: 0,
            completed_ahead: BTreeSet::new(),
            failed_seqs: BTreeMap::new(),
            status_boundaries: BTreeSet::new(),
            last_flushed_status_end: 0,
            active_barriers: VecDeque::new(),
        }
    }

    pub fn note_status_boundary(&mut self, end_seq: u64) {
        if end_seq > self.last_flushed_status_end {
            self.status_boundaries.extend([end_seq]);
        }
    }

    fn record_failed_seq(&mut self, seq: u64, hresult: u64) {
        if seq <= self.last_flushed_status_end {
            return;
        }
        let prev_boundary = self
            .status_boundaries
            .range(..seq)
            .next_back()
            .copied()
            .unwrap_or(self.last_flushed_status_end);
        let bucket_start = prev_boundary.saturating_add(1);
        let bucket_end = self
            .status_boundaries
            .range(seq..)
            .next()
            .copied()
            .unwrap_or(u64::MAX);
        match self
            .failed_seqs
            .range(bucket_start..=bucket_end)
            .next()
            .map(|(&existing_seq, _)| existing_seq)
        {
            None => {
                self.failed_seqs.extend([(seq, hresult)]);
            }
            Some(existing_seq) if seq < existing_seq => {
                if self.failed_seqs.remove(&existing_seq).is_some() {
                    self.failed_seqs.extend([(seq, hresult)]);
                }
            }
            Some(_) => {}
        }
    }

    fn flush_ready(&mut self) -> Vec<(BarrierAction, u64)> {
        let mut ready = Vec::new();
        while let Some(front) = self.active_barriers.front() {
            if front.end_seq > self.completed_watermark {
                break;
            }
            let Some(barrier) = self.active_barriers.pop_front() else {
                break;
            };
            let hr = if matches!(barrier.action, BarrierAction::Status { .. })
                && barrier.end_seq > barrier.start_seq
            {
                let first_err = self
                    .failed_seqs
                    .range((barrier.start_seq.saturating_add(1))..=barrier.end_seq)
                    .next()
                    .map_or(HRESULT_S_OK, |(_, &err_hr)| err_hr);
                self.last_flushed_status_end = self.last_flushed_status_end.max(barrier.end_seq);
                if let Some(after_end) = barrier.end_seq.checked_add(1) {
                    self.failed_seqs = self.failed_seqs.split_off(&after_end);
                    self.status_boundaries = self.status_boundaries.split_off(&after_end);
                } else {
                    self.failed_seqs.clear();
                    self.status_boundaries.clear();
                }
                first_err
            } else {
                HRESULT_S_OK
            };
            ready.push((barrier.action, hr));
        }
        ready
    }

    fn notify_ready(ready: Vec<(BarrierAction, u64)>) {
        for (action, hr) in ready {
            match action {
                BarrierAction::Status {
                    status_array,
                    slot_index,
                } => status_array.mark_complete(slot_index, hr),
                BarrierAction::Event {
                    event_handle,
                    carrier_host,
                } => match carrier_host {
                    Some(host) => {
                        if let Err(err) = host.signal_event(EventLane::General, event_handle) {
                            eprintln!(
                                "uvr-hle-xcrdapi: failed to signal host event 0x{:x}: {err}",
                                event_handle.get()
                            );
                        }
                    }
                    None => {
                        eprintln!(
                            "uvr-hle-xcrdapi: no carrier host attached to signal host event 0x{:x}",
                            event_handle.get()
                        );
                    }
                },
                BarrierAction::FenceSignal {
                    fence_handle,
                    value,
                    fence_sink,
                } => match fence_sink {
                    Some(sink) => {
                        if let Err(err) = sink.signal_fence(fence_handle, value) {
                            eprintln!(
                                "uvr-hle-xcrdapi: failed to signal fence 0x{fence_handle:x} to {value}: {err}"
                            );
                        }
                    }
                    None => {
                        eprintln!(
                            "uvr-hle-xcrdapi: no fence signal sink attached to signal fence 0x{fence_handle:x} to {value}"
                        );
                    }
                },
            }
        }
    }

    pub fn activate_barriers(&mut self, barriers: Vec<StagedBarrier>) {
        if barriers.is_empty() {
            return;
        }
        for barrier in &barriers {
            if matches!(barrier.action, BarrierAction::Status { .. })
                && barrier.end_seq > barrier.start_seq
            {
                self.note_status_boundary(barrier.end_seq);
            }
        }
        self.active_barriers.extend(barriers);
        let ready = self.flush_ready();
        Self::notify_ready(ready);
    }

    pub fn complete_seq(&mut self, seq: u64, hresult: u64) {
        if seq == 0 {
            return;
        }
        if hresult != HRESULT_S_OK {
            self.record_failed_seq(seq, hresult);
        }
        if seq == self.completed_watermark.saturating_add(1) {
            self.completed_watermark = seq;
            loop {
                let next = self.completed_watermark.saturating_add(1);
                if !self.completed_ahead.remove(&next) {
                    break;
                }
                self.completed_watermark = next;
            }
        } else if seq > self.completed_watermark {
            self.completed_ahead.extend([seq]);
        }
        let ready = self.flush_ready();
        Self::notify_ready(ready);
    }
}

pub struct QueueErrorTracker {
    record: DStorageErrorRecord,
}

impl QueueErrorTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            record: DStorageErrorRecord {
                failure_count: 0,
                pad0: 0,
                first_failure_hresult: 0,
                first_failure_command_type: 0,
            },
        }
    }

    pub fn record_failure(&mut self, hresult: u64, command_type: u32) {
        if self.record.failure_count == 0 {
            self.record.first_failure_hresult = hresult_low_u32(hresult).cast_signed();
            self.record.first_failure_command_type = command_type;
        }
        self.record.failure_count = self.record.failure_count.saturating_add(1);
    }

    pub fn restore_if_empty(&mut self, record: DStorageErrorRecord) {
        if record.failure_count != 0 && self.record.failure_count == 0 {
            self.record = record;
        }
    }

    #[must_use]
    pub fn take_record(&mut self) -> DStorageErrorRecord {
        let snapshot = self.record;
        self.record = DStorageErrorRecord {
            failure_count: 0,
            pad0: 0,
            first_failure_hresult: 0,
            first_failure_command_type: 0,
        };
        snapshot
    }
}

enum CompletionHubCommand {
    Push(StreamCompletion),
    WaitNext(ReplySender<Option<StreamCompletion>>),
    Close,
}

struct CompletionHubActor {
    queue: VecDeque<StreamCompletion>,
    waiters: VecDeque<ReplySender<Option<StreamCompletion>>>,
    closed: bool,
}

impl Actor for CompletionHubActor {
    type Message = CompletionHubCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CompletionHubCommand::Push(item) => {
                if let Some(waiter) = self.waiters.pop_front() {
                    waiter.send(Some(item));
                } else {
                    self.queue.push_back(item);
                }
            }
            CompletionHubCommand::WaitNext(reply) => {
                if let Some(item) = self.queue.pop_front() {
                    reply.send(Some(item));
                } else if self.closed {
                    reply.send(None);
                } else {
                    self.waiters.push_back(reply);
                }
            }
            CompletionHubCommand::Close => {
                self.closed = true;
                for waiter in self.waiters.drain(..) {
                    waiter.send(None);
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        for waiter in self.waiters.drain(..) {
            waiter.send(None);
        }
    }
}

#[derive(Clone)]
pub struct CompletionHub {
    handle: Option<ActorHandle<CompletionHubCommand>>,
}

impl CompletionHub {
    #[must_use]
    pub fn new() -> Self {
        let actor = CompletionHubActor {
            queue: VecDeque::new(),
            waiters: VecDeque::new(),
            closed: false,
        };
        let handle = match spawn("uvr-xcrd-hub", Intake::unbounded(), actor) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-xcrdapi: failed to spawn completion hub actor: {err}");
                None
            }
        };
        Self { handle }
    }

    pub fn push(&self, completion: StreamCompletion) {
        if let Some(handle) = &self.handle
            && handle.tell(CompletionHubCommand::Push(completion)).is_err()
        {
            eprintln!("uvr-hle-xcrdapi: completion hub stopped before accepting completion");
        }
    }

    pub fn close(&self) {
        if let Some(handle) = &self.handle
            && handle.tell(CompletionHubCommand::Close).is_err()
        {
            handle.stop();
        }
    }

    pub fn wait_next(&self) -> Result<Option<StreamCompletion>, XcrdError> {
        let Some(handle) = &self.handle else {
            return Err(XcrdError::ActorStopped);
        };
        handle
            .ask(CompletionHubCommand::WaitNext)
            .map_err(|_| XcrdError::ActorStopped)
    }
}

#[cfg(test)]
#[path = "tests/barrier_tracker.rs"]
mod barrier_tests;
