// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use uvr_runtime_core::{CarrierHost, FenceSignalSink, StreamCompletion};

use crate::abi::DStorageErrorRecord;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK, XcrdError};

#[derive(Debug, Clone, Copy)]
struct StatusSlot {
    completed: bool,
    hresult: u64,
}

pub struct StatusArrayState {
    slots: Mutex<Vec<StatusSlot>>,
    ready: Condvar,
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
        slots.resize(
            capacity,
            StatusSlot {
                completed: true,
                hresult: HRESULT_S_OK,
            },
        );
        Ok(Self {
            slots: Mutex::new(slots),
            ready: Condvar::new(),
        })
    }

    fn lock_slots(&self) -> Result<MutexGuard<'_, Vec<StatusSlot>>, XcrdError> {
        self.slots.lock().map_err(|_| XcrdError::StatePoisoned)
    }

    pub fn reset_slot(&self, index: usize) -> Result<(), XcrdError> {
        let mut guard = self.lock_slots()?;
        let slot = guard.get_mut(index).ok_or(XcrdError::InvalidArgument)?;
        slot.completed = false;
        slot.hresult = HRESULT_E_PENDING;
        Ok(())
    }

    pub fn mark_complete(&self, index: usize, hresult: u64) {
        if let Ok(mut guard) = self.slots.lock()
            && let Some(slot) = guard.get_mut(index)
        {
            slot.completed = true;
            slot.hresult = hresult;
            self.ready.notify_all();
        }
    }

    #[must_use]
    pub fn is_complete(&self, index: usize) -> bool {
        self.slots
            .lock()
            .ok()
            .and_then(|guard| guard.get(index).map(|slot| slot.completed))
            .unwrap_or(true)
    }

    #[must_use]
    pub fn hresult(&self, index: usize) -> u64 {
        self.slots
            .lock()
            .ok()
            .and_then(|guard| {
                guard.get(index).map(|slot| {
                    if slot.completed {
                        slot.hresult
                    } else {
                        HRESULT_E_PENDING
                    }
                })
            })
            .unwrap_or(HRESULT_E_INVALIDARG)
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

struct BarrierTrackerInner {
    completed_watermark: u64,
    completed_ahead: BTreeSet<u64>,
    failed_seqs: BTreeMap<u64, u64>,
    active_barriers: VecDeque<StagedBarrier>,
}

pub struct QueueBarrierTracker {
    dispatch_lock: Mutex<()>,
    inner: Mutex<BarrierTrackerInner>,
}

impl QueueBarrierTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dispatch_lock: Mutex::new(()),
            inner: Mutex::new(BarrierTrackerInner {
                completed_watermark: 0,
                completed_ahead: BTreeSet::new(),
                failed_seqs: BTreeMap::new(),
                active_barriers: VecDeque::new(),
            }),
        }
    }

    fn flush_ready(inner: &mut BarrierTrackerInner) -> Vec<(BarrierAction, u64)> {
        let mut ready = Vec::new();
        while let Some(front) = inner.active_barriers.front() {
            if front.end_seq > inner.completed_watermark {
                break;
            }
            let Some(barrier) = inner.active_barriers.pop_front() else {
                break;
            };
            let hr = if matches!(barrier.action, BarrierAction::Status { .. })
                && barrier.end_seq > barrier.start_seq
            {
                let first_err = inner
                    .failed_seqs
                    .range((barrier.start_seq.saturating_add(1))..=barrier.end_seq)
                    .next()
                    .map_or(HRESULT_S_OK, |(_, &err_hr)| err_hr);
                inner.failed_seqs = inner
                    .failed_seqs
                    .split_off(&(barrier.end_seq.saturating_add(1)));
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
                        if let Err(err) = host.signal_event(event_handle) {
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

    pub fn activate_barriers(&self, barriers: Vec<StagedBarrier>) {
        if barriers.is_empty() {
            return;
        }
        let dispatch_guard = self.dispatch_lock.lock();
        let ready = if let Ok(mut guard) = self.inner.lock() {
            guard.active_barriers.extend(barriers);
            Self::flush_ready(&mut guard)
        } else {
            barriers
                .into_iter()
                .filter_map(|b| match b.action {
                    BarrierAction::Status { .. } => {
                        Some((b.action, XcrdError::StatePoisoned.to_hresult()))
                    }
                    BarrierAction::Event { event_handle, .. } => {
                        eprintln!(
                            "uvr-hle-xcrdapi: dropped host event 0x{:x} on poisoned barrier tracker",
                            event_handle.get()
                        );
                        None
                    }
                    BarrierAction::FenceSignal {
                        fence_handle,
                        value,
                        ..
                    } => {
                        eprintln!(
                            "uvr-hle-xcrdapi: dropped fence signal 0x{fence_handle:x}={value} on poisoned barrier tracker"
                        );
                        None
                    }
                })
                .collect()
        };
        Self::notify_ready(ready);
        drop(dispatch_guard);
    }

    pub fn complete_seq(&self, seq: u64, hresult: u64) {
        if seq == 0 {
            return;
        }
        let dispatch_guard = self.dispatch_lock.lock();
        let ready = if let Ok(mut guard) = self.inner.lock() {
            if hresult != HRESULT_S_OK {
                guard.failed_seqs.extend([(seq, hresult)]);
            }
            if seq == guard.completed_watermark.saturating_add(1) {
                guard.completed_watermark = seq;
                loop {
                    let next = guard.completed_watermark.saturating_add(1);
                    if !guard.completed_ahead.remove(&next) {
                        break;
                    }
                    guard.completed_watermark = next;
                }
            } else if seq > guard.completed_watermark {
                guard.completed_ahead.extend([seq]);
            }
            Self::flush_ready(&mut guard)
        } else {
            Vec::new()
        };
        Self::notify_ready(ready);
        drop(dispatch_guard);
    }
}

pub struct QueueErrorTracker {
    record: Mutex<DStorageErrorRecord>,
}

impl QueueErrorTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            record: Mutex::new(DStorageErrorRecord {
                failure_count: 0,
                pad0: 0,
                first_failure_hresult: 0,
                first_failure_command_type: 0,
            }),
        }
    }

    pub fn record_failure(&self, hresult: u64, command_type: u32) {
        if let Ok(mut guard) = self.record.lock() {
            if guard.failure_count == 0 {
                guard.first_failure_hresult = hresult_low_u32(hresult).cast_signed();
                guard.first_failure_command_type = command_type;
            }
            guard.failure_count = guard.failure_count.saturating_add(1);
        }
    }

    pub fn restore_if_empty(&self, record: DStorageErrorRecord) {
        if record.failure_count == 0 {
            return;
        }
        if let Ok(mut guard) = self.record.lock()
            && guard.failure_count == 0
        {
            *guard = record;
        }
    }

    #[must_use]
    pub fn take_record(&self) -> DStorageErrorRecord {
        let empty = DStorageErrorRecord {
            failure_count: 0,
            pad0: 0,
            first_failure_hresult: 0,
            first_failure_command_type: 0,
        };
        if let Ok(mut guard) = self.record.lock() {
            let snapshot = *guard;
            *guard = empty;
            snapshot
        } else {
            empty
        }
    }
}

pub struct QueueInFlightGate {
    pending: Mutex<usize>,
    drained: Condvar,
}

impl QueueInFlightGate {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Mutex::new(0),
            drained: Condvar::new(),
        }
    }

    #[must_use]
    pub fn pending_count(&self) -> Option<usize> {
        self.pending.lock().ok().map(|guard| *guard)
    }

    pub fn add_in_flight(&self, count: usize) {
        if count == 0 {
            return;
        }
        if let Ok(mut guard) = self.pending.lock() {
            *guard = guard.saturating_add(count);
        }
    }

    pub fn finish_one(&self) {
        if let Ok(mut guard) = self.pending.lock() {
            *guard = guard.saturating_sub(1);
            if *guard == 0 {
                self.drained.notify_all();
            }
        }
    }

    pub fn wait_drained(&self) {
        if let Ok(mut guard) = self.pending.lock() {
            while *guard > 0 {
                match self.drained.wait(guard) {
                    Ok(next) => guard = next,
                    Err(_) => break,
                }
            }
        }
    }
}

struct CompletionHubInner {
    queue: VecDeque<StreamCompletion>,
    closed: bool,
}

pub struct CompletionHub {
    inner: Mutex<CompletionHubInner>,
    ready: Condvar,
}

impl CompletionHub {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(CompletionHubInner {
                queue: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
        }
    }

    pub fn push(&self, completion: StreamCompletion) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.queue.push_back(completion);
            self.ready.notify_one();
        }
    }

    pub fn close(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.closed = true;
            self.ready.notify_all();
        }
    }

    pub fn wait_next(&self) -> Result<Option<StreamCompletion>, XcrdError> {
        let mut guard = self.inner.lock().map_err(|_| XcrdError::StatePoisoned)?;
        loop {
            if let Some(item) = guard.queue.pop_front() {
                return Ok(Some(item));
            }
            if guard.closed {
                return Ok(None);
            }
            guard = self
                .ready
                .wait(guard)
                .map_err(|_| XcrdError::StatePoisoned)?;
        }
    }
}
