// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::io;
use std::time::Instant;

use uvr_actor::{ReplySender, ThreadSchedulingClass, set_thread_scheduling};

use crate::compile_lease::{CompileAdmission, CompileLease};
use crate::lane_budget::{CompileLaneClass, CompletedCompile, read_compile_memory};
use crate::worker_coord::CompileCoordinatorActor;
use crate::worker_types::{CompileKey, CompilePriority, WorkerThread};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneHolder {
    Worker {
        priority: CompilePriority,
        worker_idx: usize,
    },
    SubmitThread,
}

impl LaneHolder {
    pub(crate) const fn is_background(self) -> bool {
        match self {
            Self::Worker { priority, .. } => priority.is_background(),
            Self::SubmitThread => false,
        }
    }

    pub(crate) const fn is_urgent_async(self) -> bool {
        matches!(
            self,
            Self::Worker {
                priority: CompilePriority::UrgentAsyncDraw,
                ..
            }
        )
    }

    pub(crate) const fn worker_idx(self) -> Option<usize> {
        match self {
            Self::Worker { worker_idx, .. } => Some(worker_idx),
            Self::SubmitThread => None,
        }
    }

    const fn lane_class(self) -> CompileLaneClass {
        if self.is_background() {
            CompileLaneClass::Background
        } else {
            CompileLaneClass::Submit
        }
    }
}

pub(crate) struct InFlightCompile {
    pub(crate) holder: LaneHolder,
    pub(crate) has_tier2: bool,
    estimated_cost: Option<u64>,
    started_at: Instant,
    started_in_trial: u64,
    peak_active_lanes: usize,
    saturated: bool,
    pub(crate) urgent_waiting: bool,
    joiners: Vec<(u64, ReplySender<CompileAdmission>)>,
    worker_thread: Option<WorkerThread>,
}

fn promote_worker_thread(thread: WorkerThread) -> io::Result<()> {
    set_thread_scheduling(
        thread.tid.as_raw_nonzero().get(),
        ThreadSchedulingClass::Normal,
    )?;
    rustix::process::setpriority_process(Some(thread.tid), thread.inherited_nice)
        .map_err(io::Error::from)
}

struct LeaseRequest {
    key: CompileKey,
    estimated_cost: u64,
    reply: ReplySender<CompileAdmission>,
}

#[derive(Default)]
pub(crate) struct LeaseQueue {
    waiting: BTreeMap<(Reverse<u64>, u64), LeaseRequest>,
    next_arrival: u64,
}

impl LeaseQueue {
    pub(crate) fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    fn push(&mut self, request: LeaseRequest) {
        let order = (Reverse(request.estimated_cost), self.next_arrival);
        self.next_arrival = self.next_arrival.wrapping_add(1);
        self.waiting.extend([(order, request)]);
    }

    fn pop(&mut self) -> Option<LeaseRequest> {
        self.waiting.pop_first().map(|(_, request)| request)
    }

    pub(crate) fn clear(&mut self) {
        self.waiting.clear();
    }
}

impl CompileCoordinatorActor {
    pub(super) fn has_worker_jobs(&self) -> bool {
        !self.superseded_background.is_empty()
            || self
                .in_flight
                .values()
                .any(|entry| matches!(entry.holder, LaneHolder::Worker { .. }))
    }

    fn has_foreground_compile(&self) -> bool {
        self.in_flight
            .values()
            .any(|entry| !entry.holder.is_background())
    }

    pub(super) fn has_foreground_lane(&self) -> bool {
        !self.has_foreground_compile() || self.has_free_lane()
    }

    pub(super) fn has_background_lane(&self) -> bool {
        if !self.leases.is_empty() || self.pending.has_priority(CompilePriority::UrgentAsyncDraw) {
            return false;
        }
        let active = self.in_flight.len();
        let limit = self.lanes.lane_limit(self.memory_sample);
        let bg_limit = if limit > 1 { limit - 1 } else { limit };
        active < bg_limit
    }

    fn has_free_lane(&self) -> bool {
        self.in_flight.len() < self.lanes.lane_limit(self.memory_sample)
    }

    fn is_coordinator_saturated(&self, active: usize) -> bool {
        let limit = self.lanes.lane_limit(self.memory_sample);
        if active >= limit {
            return true;
        }
        let worker_count = self.workers.len();
        let worker_only = worker_count > 0
            && self
                .in_flight
                .values()
                .all(|entry| !matches!(entry.holder, LaneHolder::SubmitThread));
        if worker_only && active >= worker_count {
            return true;
        }
        let bg_cap = CompilePriority::background_worker_cap(worker_count);
        let bg_only = bg_cap > 0
            && self
                .in_flight
                .values()
                .all(|entry| entry.holder.is_background());
        if bg_only && active >= bg_cap {
            return true;
        }
        let has_waiting_demand =
            !self.leases.is_empty() || !self.pending.is_empty() || !self.backlog.is_empty();
        has_waiting_demand && active >= limit.min(worker_count.max(1))
    }

    pub(super) fn open_lane(
        &mut self,
        key: CompileKey,
        holder: LaneHolder,
        has_tier2: bool,
        estimated_cost: Option<u64>,
    ) {
        self.memory_sample = read_compile_memory();
        if let Some(sample) = self.memory_sample.filter(|_| self.in_flight.is_empty()) {
            self.lanes.observe_idle_memory(sample);
        }
        self.in_flight.extend([(
            key,
            InFlightCompile {
                holder,
                has_tier2,
                estimated_cost,
                started_at: Instant::now(),
                started_in_trial: self.lanes.trial(),
                peak_active_lanes: 0,
                saturated: false,
                urgent_waiting: false,
                joiners: Vec::new(),
                worker_thread: None,
            },
        )]);
        let active = self.in_flight.len();
        if let Some(sample) = self.memory_sample {
            self.lanes.observe_busy_memory(active, sample);
        }
        let saturated = self.is_coordinator_saturated(active);
        for entry in self.in_flight.values_mut() {
            entry.peak_active_lanes = entry.peak_active_lanes.max(active);
            entry.saturated |= saturated;
        }
        self.sync_active_background();
    }

    pub(super) fn close_lane(&mut self, key: CompileKey) -> Option<LaneHolder> {
        let active_before = self.in_flight.len();
        let finished = self.in_flight.remove(&key)?;
        self.memory_sample = read_compile_memory();
        if let Some(sample) = self.memory_sample {
            if self.in_flight.is_empty() {
                self.lanes.observe_idle_memory(sample);
            } else {
                self.lanes.observe_busy_memory(active_before, sample);
            }
        }
        if let Some(estimated_cost) = finished.estimated_cost {
            self.lanes.observe_completion(CompletedCompile {
                class: finished.holder.lane_class(),
                estimated_cost,
                elapsed: finished.started_at.elapsed(),
                active_lanes: finished.peak_active_lanes.max(active_before),
                saturated: finished.saturated,
                started_in_trial: finished.started_in_trial,
            });
        }
        for (_, joiner) in finished.joiners {
            joiner.send(CompileAdmission::InFlightFinished);
        }
        self.sync_active_background();
        Some(finished.holder)
    }

    pub(super) fn supersede_unpromotable_background(&mut self, key: CompileKey) {
        let Some(worker_idx) = self
            .in_flight
            .get(&key)
            .filter(|entry| entry.holder.is_background())
            .and_then(|entry| entry.holder.worker_idx())
        else {
            return;
        };
        let Some(entry) = self.in_flight.remove(&key) else {
            return;
        };
        self.superseded_background.extend([(worker_idx, key)]);
        for (estimated_cost, reply) in entry.joiners {
            self.leases.push(LeaseRequest {
                key,
                estimated_cost,
                reply,
            });
        }
        self.sync_active_background();
    }

    pub(super) fn apply_promotion_result(&mut self, key: CompileKey, result: io::Result<()>) {
        if let Err(err) = result {
            eprintln!(
                "uvr-shader-tiers: joined background compile keeps background scheduling: {err}"
            );
            if err.kind() == io::ErrorKind::PermissionDenied {
                self.raise_priority_denied = true;
            }
            self.supersede_unpromotable_background(key);
        }
    }

    pub(super) fn try_promote_or_supersede(&mut self, key: CompileKey) {
        let Some(entry) = self.in_flight.get(&key) else {
            return;
        };
        if !entry.holder.is_background() || (entry.joiners.is_empty() && !entry.urgent_waiting) {
            return;
        }
        if self.raise_priority_denied {
            self.supersede_unpromotable_background(key);
            return;
        }
        if let Some(thread) = entry.worker_thread {
            let result = promote_worker_thread(thread);
            self.apply_promotion_result(key, result);
        }
    }

    pub(super) fn record_worker_thread(
        &mut self,
        key: CompileKey,
        thread: WorkerThread,
        raise_priority_denied: bool,
    ) {
        if raise_priority_denied {
            self.raise_priority_denied = true;
        }
        if let Some(entry) = self.in_flight.get_mut(&key) {
            entry.worker_thread = Some(thread);
        }
        self.try_promote_or_supersede(key);
    }

    pub(super) fn request_lease(
        &mut self,
        key: CompileKey,
        estimated_cost: u64,
        reply: ReplySender<CompileAdmission>,
    ) {
        if self.shutting_down {
            return;
        }
        self.cancel_queued_prewarm(key);
        self.leases.push(LeaseRequest {
            key,
            estimated_cost,
            reply,
        });
        self.join_in_flight_requests();
    }

    fn join_in_flight_requests(&mut self) {
        let in_flight = &mut self.in_flight;
        let joining = self
            .leases
            .waiting
            .extract_if(.., |_, request| in_flight.contains_key(&request.key));
        let joining: Vec<LeaseRequest> = joining.map(|(_, request)| request).collect();
        let mut promote_keys = Vec::new();
        for request in joining {
            if let Some(entry) = self.in_flight.get_mut(&request.key) {
                entry.joiners.push((request.estimated_cost, request.reply));
                if entry.holder.is_background() {
                    promote_keys.push(request.key);
                }
            }
        }
        for key in promote_keys {
            self.try_promote_or_supersede(key);
        }
    }

    pub(super) fn grant_one_waiting_lease(&mut self) -> bool {
        let Some(request) = self.leases.pop() else {
            return false;
        };
        self.open_lane(
            request.key,
            LaneHolder::SubmitThread,
            false,
            Some(request.estimated_cost),
        );
        request
            .reply
            .send(CompileAdmission::Granted(CompileLease::new(
                request.key,
                self.weak_self.clone(),
            )));
        self.join_in_flight_requests();
        true
    }

    pub(super) fn release_lease(&mut self, key: CompileKey) {
        if self.close_lane(key).is_none() {
            eprintln!(
                "uvr-shader-tiers: released compile lease {} not tracked",
                key.digest()
            );
        }
    }
}
