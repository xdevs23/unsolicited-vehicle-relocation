// SPDX-License-Identifier: MIT

use std::mem;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GraphicsDevice, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLinkMode, PipelineStateDescriptor,
};

use crate::disk_cache::Tier2Strategy;

const LOWEST_LINUX_NICE: i32 = 19;

pub(crate) fn lower_current_thread_priority(worker_name: &str) {
    let tid = rustix::thread::gettid();
    if let Err(err) = rustix::process::setpriority_process(Some(tid), LOWEST_LINUX_NICE) {
        eprintln!("uvr-shader-tiers: failed lowering {worker_name} scheduling priority: {err}");
    }
}

pub struct Tier2Job {
    pub key: ContentDigest,
    pub layout: PipelineLayoutHandle,
    pub gpl_libraries: Option<[PipelineLibraryHandle; 4]>,
    pub desc: PipelineStateDescriptor,
    pub variant: DrawVariantKey,
    pub compiled_stages: Vec<CompiledShaderStage>,
    pub touch_count: u64,
}

pub struct CompletedTier2 {
    pub key: ContentDigest,
    pub handle: PipelineHandle,
    pub build_us: u64,
    pub strategy: Tier2Strategy,
}

#[derive(Default)]
pub struct WorkerDrain {
    pub completed: Vec<CompletedTier2>,
    pub failed: Vec<ContentDigest>,
    pub cancelled: Vec<ContentDigest>,
}

struct WorkerState {
    pending: Vec<Tier2Job>,
    in_flight: usize,
    ready_swaps: Vec<CompletedTier2>,
    failed_keys: Vec<ContentDigest>,
    headroom_open: bool,
    flush_waiters: usize,
    shutdown: bool,
    worker_exited: bool,
}

impl WorkerState {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            in_flight: 0,
            ready_swaps: Vec::new(),
            failed_keys: Vec::new(),
            headroom_open: false,
            flush_waiters: 0,
            shutdown: false,
            worker_exited: false,
        }
    }

    fn take_drain(&mut self) -> WorkerDrain {
        WorkerDrain {
            completed: mem::take(&mut self.ready_swaps),
            failed: mem::take(&mut self.failed_keys),
            cancelled: Vec::new(),
        }
    }
}

struct WorkerShared {
    state: Mutex<WorkerState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct InFlightGuard<'a> {
    shared: &'a WorkerShared,
    job_key: ContentDigest,
    disarmed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut state = match self.shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        state.failed_keys.push(self.job_key);
        self.shared.done_cv.notify_all();
    }
}

struct WorkerExitGuard<'a> {
    shared: &'a WorkerShared,
}

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut state = match self.shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let state = &mut *state;
        state.worker_exited = true;
        state
            .failed_keys
            .extend(state.pending.drain(..).map(|job| job.key));
        self.shared.done_cv.notify_all();
    }
}

struct FlushWaiterGuard<'a> {
    shared: &'a WorkerShared,
}

impl Drop for FlushWaiterGuard<'_> {
    fn drop(&mut self) {
        let mut state = match self.shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.flush_waiters = state.flush_waiters.saturating_sub(1);
    }
}

fn pop_highest_priority(pending: &mut Vec<Tier2Job>) -> Option<Tier2Job> {
    let mut best_idx: Option<usize> = None;
    for (idx, job) in pending.iter().enumerate() {
        let is_better = match best_idx {
            None => true,
            Some(best) => {
                let current_best = &pending[best];
                job.touch_count > current_best.touch_count
                    || (job.touch_count == current_best.touch_count && job.key < current_best.key)
            }
        };
        if is_better {
            best_idx = Some(idx);
        }
    }
    best_idx.map(|idx| pending.swap_remove(idx))
}

fn build_tier2_pipeline(
    device: &dyn GraphicsDevice,
    job: &Tier2Job,
) -> Result<(PipelineHandle, Tier2Strategy), GfxError> {
    if let Some(libs) = job.gpl_libraries {
        match device.link_graphics_pipeline(&libs, job.layout, PipelineLinkMode::LinkTimeOptimized)
        {
            Ok(created) => return Ok((created.handle, Tier2Strategy::LinkTimeOptimized)),
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: LTO link failed for {}, trying monolithic fallback: {err}",
                    job.key
                );
            }
        }
    }
    let created = device.create_monolithic_graphics_pipeline(
        &job.desc,
        &job.variant,
        &job.compiled_stages,
        job.layout,
    )?;
    Ok((created.handle, Tier2Strategy::Monolithic))
}

fn run_worker_loop(device: &Arc<dyn GraphicsDevice>, shared: &Arc<WorkerShared>) {
    let exit_guard = WorkerExitGuard { shared };
    lower_current_thread_priority("tier2 worker");

    loop {
        let job = {
            let Ok(mut state) = shared.state.lock() else {
                break;
            };
            while !state.shutdown
                && (state.pending.is_empty() || (!state.headroom_open && state.flush_waiters == 0))
            {
                let Ok(next) = shared.work_cv.wait(state) else {
                    return;
                };
                state = next;
            }
            if state.shutdown {
                break;
            }
            let Some(job) = pop_highest_priority(&mut state.pending) else {
                continue;
            };
            state.in_flight = state.in_flight.saturating_add(1);
            job
        };

        let mut in_flight_guard = InFlightGuard {
            shared,
            job_key: job.key,
            disarmed: false,
        };
        let started = Instant::now();
        let build_result = build_tier2_pipeline(device.as_ref(), &job);
        let build_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

        let Ok(mut state) = shared.state.lock() else {
            in_flight_guard.disarmed = true;
            drop(in_flight_guard);
            if let Ok((handle, _)) = build_result
                && let Err(err) = device.destroy_pipeline(handle)
            {
                eprintln!(
                    "uvr-shader-tiers: failed destroying orphaned tier2 pipeline {handle}: {err}"
                );
            }
            break;
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        in_flight_guard.disarmed = true;
        drop(in_flight_guard);

        match build_result {
            Ok((handle, strategy)) => {
                if state.shutdown {
                    if state.in_flight == 0 {
                        shared.done_cv.notify_all();
                    }
                    drop(state);
                    if let Err(err) = device.destroy_pipeline(handle) {
                        eprintln!(
                            "uvr-shader-tiers: failed destroying shutdown tier2 pipeline {handle}: {err}"
                        );
                    }
                    break;
                }
                state.ready_swaps.push(CompletedTier2 {
                    key: job.key,
                    handle,
                    build_us,
                    strategy,
                });
            }
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: tier2 optimization failed for {}: {err}",
                    job.key
                );
                state.failed_keys.push(job.key);
            }
        }
        if state.in_flight == 0 {
            shared.done_cv.notify_all();
        }
    }
    drop(exit_guard);
}

pub struct Tier2Worker {
    shared: Arc<WorkerShared>,
    thread: Option<JoinHandle<()>>,
}

impl Tier2Worker {
    pub fn spawn(device: Arc<dyn GraphicsDevice>) -> Result<Self, GfxError> {
        let shared = Arc::new(WorkerShared {
            state: Mutex::new(WorkerState::new()),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name(String::from("uvr-tier2-opt"))
            .spawn(move || run_worker_loop(&device, &worker_shared))
            .map_err(|_| GfxError::CompletionActorStopped)?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, WorkerState>, GfxError> {
        self.shared
            .state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    pub fn enqueue(&self, job: Tier2Job) -> Result<(), GfxError> {
        let mut state = self.lock_state()?;
        if state.shutdown || state.worker_exited {
            state.failed_keys.push(job.key);
            return Ok(());
        }
        state.pending.push(job);
        if state.headroom_open || state.flush_waiters > 0 {
            self.shared.work_cv.notify_one();
        }
        Ok(())
    }

    pub fn set_headroom_and_drain(&self, headroom_open: bool) -> Result<WorkerDrain, GfxError> {
        let mut state = self.lock_state()?;
        state.headroom_open = headroom_open;
        let drain = state.take_drain();
        if (state.headroom_open || state.flush_waiters > 0) && !state.pending.is_empty() {
            self.shared.work_cv.notify_one();
        }
        Ok(drain)
    }

    pub fn flush_and_drain(&self) -> Result<WorkerDrain, GfxError> {
        {
            let mut state = self.lock_state()?;
            if state.shutdown || state.worker_exited {
                return Ok(state.take_drain());
            }
            state.flush_waiters = state.flush_waiters.saturating_add(1);
            self.shared.work_cv.notify_all();
        }
        let flush_guard = FlushWaiterGuard {
            shared: &self.shared,
        };
        let drain = {
            let mut state = self.lock_state()?;
            while !state.shutdown
                && !state.worker_exited
                && (!state.pending.is_empty() || state.in_flight > 0)
            {
                state = self
                    .shared
                    .done_cv
                    .wait(state)
                    .map_err(|_| GfxError::SynchronizationPoisoned)?;
            }
            state.take_drain()
        };
        drop(flush_guard);
        Ok(drain)
    }

    pub fn cancel_pending_and_wait_in_flight(&self) -> Result<WorkerDrain, GfxError> {
        let mut state = self.lock_state()?;
        state.headroom_open = false;
        let mut cancelled: Vec<ContentDigest> =
            state.pending.drain(..).map(|job| job.key).collect();
        while !state.shutdown && !state.worker_exited && state.in_flight > 0 {
            state = self
                .shared
                .done_cv
                .wait(state)
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
        }
        cancelled.extend(state.pending.drain(..).map(|job| job.key));
        let mut drain = state.take_drain();
        drain.cancelled.extend(cancelled);
        Ok(drain)
    }

    pub fn shutdown_and_join(&mut self) -> Vec<CompletedTier2> {
        {
            let mut state = match self.shared.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            state.shutdown = true;
            state.pending.clear();
            self.shared.work_cv.notify_all();
            self.shared.done_cv.notify_all();
        }
        if let Some(handle) = self.thread.take()
            && let Err(err) = handle.join()
        {
            eprintln!("uvr-shader-tiers: tier2 worker thread panicked: {err:?}");
        }
        let mut state = match self.shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        mem::take(&mut state.ready_swaps)
    }
}

impl Drop for Tier2Worker {
    fn drop(&mut self) {
        let unapplied = self.shutdown_and_join();
        if !unapplied.is_empty() {
            eprintln!(
                "uvr-shader-tiers: tier2 worker dropped with {} unapplied pipelines",
                unapplied.len()
            );
        }
    }
}
