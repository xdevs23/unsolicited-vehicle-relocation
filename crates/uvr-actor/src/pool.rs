// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::affinity::restore_host_affinity;
use crate::error::{PoolClosedError, SpawnError};
use crate::fork_join::default_parallelism;
use crate::handle::validate_thread_name;
use crate::pool_types::{HeadroomGate, PRIORITY_COUNT, PoolMetrics, Priority, UnlimitedHeadroom};
use crate::reply::{ReplyReceiver, reply_channel};
use crate::sync::{lock_unpoisoned, wait_unpoisoned};

type BoxedJob = Box<dyn FnOnce() + Send + 'static>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShutdownMode {
    Running,
    Draining,
    Closed,
}

struct PoolState {
    worker_count: usize,
    active_workers: usize,
    active_by_lane: [usize; PRIORITY_COUNT],
    lanes: [VecDeque<BoxedJob>; PRIORITY_COUNT],
    panicked_jobs: usize,
    panicked_gates: usize,
    panicked_workers: usize,
    change_epoch: u64,
    shutdown: ShutdownMode,
}

impl PoolState {
    fn new(worker_count: usize) -> Self {
        Self {
            worker_count,
            active_workers: 0,
            active_by_lane: [0; PRIORITY_COUNT],
            lanes: std::array::from_fn(|_| VecDeque::new()),
            panicked_jobs: 0,
            panicked_gates: 0,
            panicked_workers: 0,
            change_epoch: 0,
            shutdown: ShutdownMode::Running,
        }
    }

    fn has_queued_jobs(&self) -> bool {
        self.lanes.iter().any(|lane| !lane.is_empty())
    }

    fn bump_epoch(&mut self) {
        self.change_epoch = self.change_epoch.wrapping_add(1);
    }

    fn metrics(&self) -> PoolMetrics {
        PoolMetrics {
            worker_count: self.worker_count,
            active_workers: self.active_workers,
            active_by_priority: self.active_by_lane,
            queued_by_priority: [
                self.lanes[0].len(),
                self.lanes[1].len(),
                self.lanes[2].len(),
                self.lanes[3].len(),
            ],
            panicked_jobs: self.panicked_jobs,
            panicked_gates: self.panicked_gates,
            panicked_workers: self.panicked_workers,
        }
    }

    fn urgent_contention(&self) -> bool {
        let crit = Priority::Critical.lane_index();
        let high = Priority::High.lane_index();
        self.active_by_lane[crit] > 0
            || self.active_by_lane[high] > 0
            || !self.lanes[crit].is_empty()
            || !self.lanes[high].is_empty()
    }

    fn lane_structurally_allowed(&self, priority: Priority) -> bool {
        match priority {
            Priority::Critical | Priority::High => true,
            Priority::Normal => {
                self.worker_count <= 1
                    || self.active_workers + 1 < self.worker_count
                    || !self.urgent_contention()
            }
            Priority::Background => {
                self.worker_count <= 1 || self.active_workers + 1 < self.worker_count
            }
        }
    }

    fn pop_lane(&mut self, priority: Priority) -> Option<(Priority, BoxedJob)> {
        if !self.lane_structurally_allowed(priority) {
            return None;
        }
        let lane = priority.lane_index();
        let job = self.lanes[lane].pop_front()?;
        self.active_workers += 1;
        self.active_by_lane[lane] += 1;
        self.bump_epoch();
        Some((priority, job))
    }

    fn eligible_gated_lanes(&self) -> [bool; PRIORITY_COUNT] {
        let mut eligible = [false; PRIORITY_COUNT];
        for priority in [Priority::High, Priority::Normal, Priority::Background] {
            let lane = priority.lane_index();
            eligible[lane] =
                !self.lanes[lane].is_empty() && self.lane_structurally_allowed(priority);
        }
        eligible
    }

    fn drain_all_jobs(&mut self) -> Vec<BoxedJob> {
        let mut drained = Vec::new();
        for lane in &mut self.lanes {
            drained.extend(lane.drain(..));
        }
        drained
    }
}

struct PoolShared {
    state: Mutex<PoolState>,
    wake: Condvar,
    gate: Arc<dyn HeadroomGate>,
}

impl PoolShared {
    fn submit_boxed(&self, priority: Priority, job: BoxedJob) -> Result<(), PoolClosedError> {
        let mut state = lock_unpoisoned(&self.state);
        if state.shutdown != ShutdownMode::Running {
            return Err(PoolClosedError);
        }
        state.lanes[priority.lane_index()].push_back(job);
        state.bump_epoch();
        drop(state);
        self.wake.notify_one();
        Ok(())
    }

    fn notify_headroom_changed(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.bump_epoch();
        drop(state);
        self.wake.notify_all();
    }

    fn begin_drain(&self) {
        let mut state = lock_unpoisoned(&self.state);
        if state.shutdown == ShutdownMode::Running {
            state.shutdown = ShutdownMode::Draining;
            state.bump_epoch();
        }
        drop(state);
        self.wake.notify_all();
    }

    fn shutdown(&self) {
        let remaining = {
            let mut state = lock_unpoisoned(&self.state);
            state.shutdown = ShutdownMode::Closed;
            state.bump_epoch();
            state.drain_all_jobs()
        };
        self.wake.notify_all();
        drop(remaining);
    }

    fn record_worker_panic(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.panicked_workers += 1;
    }
}

struct ActiveJobGuard<'a> {
    shared: &'a PoolShared,
    priority: Priority,
    panicked: bool,
}

impl Drop for ActiveJobGuard<'_> {
    fn drop(&mut self) {
        let mut state = lock_unpoisoned(&self.shared.state);
        state.active_workers = state.active_workers.saturating_sub(1);
        let lane = self.priority.lane_index();
        state.active_by_lane[lane] = state.active_by_lane[lane].saturating_sub(1);
        if self.panicked {
            state.panicked_jobs += 1;
        }
        state.bump_epoch();
        drop(state);
        self.shared.wake.notify_all();
    }
}

fn evaluate_gate_outside_lock(
    gate: &dyn HeadroomGate,
    eligible: [bool; PRIORITY_COUNT],
    metrics: PoolMetrics,
) -> (Option<Priority>, usize) {
    let mut gate_panics = 0_usize;
    for priority in [Priority::High, Priority::Normal, Priority::Background] {
        if !eligible[priority.lane_index()] {
            continue;
        }
        match panic::catch_unwind(AssertUnwindSafe(|| gate.permit(priority, metrics))) {
            Ok(true) => return (Some(priority), gate_panics),
            Ok(false) => {}
            Err(_) => {
                gate_panics += 1;
            }
        }
    }
    (None, gate_panics)
}

fn take_next_job(shared: &PoolShared) -> Option<(Priority, BoxedJob)> {
    let mut state = lock_unpoisoned(&shared.state);
    loop {
        if state.shutdown == ShutdownMode::Closed {
            return None;
        }
        if let Some(taken) = state.pop_lane(Priority::Critical) {
            return Some(taken);
        }

        let eligible = state.eligible_gated_lanes();
        if !eligible.iter().any(|&ready| ready) {
            if state.shutdown == ShutdownMode::Draining && !state.has_queued_jobs() {
                return None;
            }
            state = wait_unpoisoned(&shared.wake, state);
            continue;
        }

        let metrics = state.metrics();
        let observed_epoch = state.change_epoch;
        drop(state);

        let (permitted, gate_panics) =
            evaluate_gate_outside_lock(shared.gate.as_ref(), eligible, metrics);

        state = lock_unpoisoned(&shared.state);
        state.panicked_gates += gate_panics;

        if state.shutdown == ShutdownMode::Closed {
            return None;
        }
        if let Some(taken) = state.pop_lane(Priority::Critical) {
            return Some(taken);
        }
        if let Some(priority) = permitted {
            if let Some(taken) = state.pop_lane(priority) {
                return Some(taken);
            }
            continue;
        }
        if state.shutdown == ShutdownMode::Draining && !state.has_queued_jobs() {
            return None;
        }
        if state.change_epoch == observed_epoch {
            state = wait_unpoisoned(&shared.wake, state);
        }
    }
}

fn worker_loop(shared: &PoolShared) {
    while let Some((priority, job)) = take_next_job(shared) {
        let mut active_guard = ActiveJobGuard {
            shared,
            priority,
            panicked: false,
        };
        if panic::catch_unwind(AssertUnwindSafe(job)).is_err() {
            active_guard.panicked = true;
        }
        drop(active_guard);
    }
}

#[derive(Clone)]
pub struct PriorityPoolHandle {
    shared: Arc<PoolShared>,
}

impl PriorityPoolHandle {
    pub fn submit<F>(&self, priority: Priority, job: F) -> Result<(), PoolClosedError>
    where
        F: FnOnce() + Send + 'static,
    {
        self.shared.submit_boxed(priority, Box::new(job))
    }

    pub fn submit_with_reply<R, F>(
        &self,
        priority: Priority,
        job: F,
    ) -> Result<ReplyReceiver<R>, PoolClosedError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (reply_tx, reply_rx) = reply_channel();
        self.shared.submit_boxed(
            priority,
            Box::new(move || {
                reply_tx.send(job());
            }),
        )?;
        Ok(reply_rx)
    }

    pub fn notify_headroom_changed(&self) {
        self.shared.notify_headroom_changed();
    }

    #[must_use]
    pub fn worker_count(&self) -> usize {
        lock_unpoisoned(&self.shared.state).worker_count
    }

    #[must_use]
    pub fn metrics(&self) -> PoolMetrics {
        lock_unpoisoned(&self.shared.state).metrics()
    }
}

pub struct PriorityPool {
    handle: PriorityPoolHandle,
    workers: Vec<JoinHandle<()>>,
}

impl PriorityPool {
    pub fn new(name: &str) -> Result<Self, SpawnError> {
        Self::with_gate(name, default_parallelism(), UnlimitedHeadroom)
    }

    pub fn with_workers(name: &str, workers: NonZeroUsize) -> Result<Self, SpawnError> {
        Self::with_gate(name, workers, UnlimitedHeadroom)
    }

    pub fn with_gate<G>(name: &str, workers: NonZeroUsize, gate: G) -> Result<Self, SpawnError>
    where
        G: HeadroomGate,
    {
        validate_thread_name(name)?;
        let worker_count = workers.get();
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState::new(worker_count)),
            wake: Condvar::new(),
            gate: Arc::new(gate),
        });

        let mut handles = Vec::with_capacity(worker_count);
        for index in 0..worker_count {
            let shared_worker = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("{name}-{index}"))
                .spawn(move || {
                    restore_host_affinity();
                    worker_loop(&shared_worker);
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(source) => {
                    shared.shutdown();
                    for handle in handles {
                        if handle.join().is_err() {
                            shared.record_worker_panic();
                        }
                    }
                    return Err(SpawnError::ThreadSpawn { source });
                }
            }
        }

        Ok(Self {
            handle: PriorityPoolHandle { shared },
            workers: handles,
        })
    }

    #[must_use]
    pub fn handle(&self) -> PriorityPoolHandle {
        self.handle.clone()
    }

    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.handle.worker_count()
    }

    #[must_use]
    pub fn metrics(&self) -> PoolMetrics {
        self.handle.metrics()
    }

    pub fn submit<F>(&self, priority: Priority, job: F) -> Result<(), PoolClosedError>
    where
        F: FnOnce() + Send + 'static,
    {
        self.handle.submit(priority, job)
    }

    pub fn submit_with_reply<R, F>(
        &self,
        priority: Priority,
        job: F,
    ) -> Result<ReplyReceiver<R>, PoolClosedError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.handle.submit_with_reply(priority, job)
    }

    pub fn notify_headroom_changed(&self) {
        self.handle.notify_headroom_changed();
    }

    pub fn shutdown(&self) {
        self.handle.shared.shutdown();
    }

    pub fn drain_and_shutdown(mut self) {
        self.handle.shared.begin_drain();
        self.join_workers();
    }

    fn join_workers(&mut self) {
        for handle in self.workers.drain(..) {
            if handle.join().is_err() {
                self.handle.shared.record_worker_panic();
            }
        }
    }
}

impl Drop for PriorityPool {
    fn drop(&mut self) {
        self.handle.shared.shutdown();
        self.join_workers();
    }
}
