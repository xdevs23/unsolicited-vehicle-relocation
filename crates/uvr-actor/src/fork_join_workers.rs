// SPDX-License-Identifier: MIT

use std::any::Any;
use std::io;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::affinity::restore_host_affinity;
use crate::error::SpawnError;
use crate::priority::{ThreadSchedulingClass, current_thread_nice, current_thread_scheduling};
use crate::sync::{lock_unpoisoned, wait_unpoisoned};

static IDLE_WORKERS: Mutex<Vec<LaneWorker>> = Mutex::new(Vec::new());

type PanicPayload = Box<dyn Any + Send>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct WorkerScheduling {
    class: ThreadSchedulingClass,
    nice: i32,
}

impl WorkerScheduling {
    fn current() -> io::Result<Self> {
        Ok(Self {
            class: current_thread_scheduling()?,
            nice: current_thread_nice()?,
        })
    }
}

fn idle_worker_limit() -> usize {
    thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

#[derive(Default)]
struct LaneProgress {
    pending: usize,
    first_panic: Option<(usize, PanicPayload)>,
}

#[derive(Default)]
struct LaneCompletion {
    progress: Mutex<LaneProgress>,
    all_finished: Condvar,
}

impl LaneCompletion {
    fn begin_lane(&self) {
        lock_unpoisoned(&self.progress).pending += 1;
    }

    fn finish_lane(&self, lane: usize, panicked: Option<PanicPayload>) {
        let discarded = {
            let mut progress = lock_unpoisoned(&self.progress);
            let discarded = match panicked {
                Some(payload)
                    if progress
                        .first_panic
                        .as_ref()
                        .is_none_or(|&(earliest, _)| lane < earliest) =>
                {
                    progress
                        .first_panic
                        .replace((lane, payload))
                        .map(|(_, prev)| prev)
                }
                other => other,
            };
            progress.pending -= 1;
            let finished = progress.pending == 0;
            drop(progress);
            if finished {
                self.all_finished.notify_all();
            }
            discarded
        };
        if let Some(payload) = discarded {
            let drop_result = panic::catch_unwind(AssertUnwindSafe(move || drop(payload)));
            if drop_result.is_err() {
                eprintln!("uvr-actor: fork_join discarded panic payload panicked on drop");
            }
        }
    }

    fn wait_all(&self) {
        let mut progress = lock_unpoisoned(&self.progress);
        while progress.pending > 0 {
            progress = wait_unpoisoned(&self.all_finished, progress);
        }
    }

    fn take_first_panic(&self) -> Option<PanicPayload> {
        lock_unpoisoned(&self.progress)
            .first_panic
            .take()
            .map(|(_, payload)| payload)
    }
}

struct WaitAllOnDrop<'a>(&'a LaneCompletion);

impl Drop for WaitAllOnDrop<'_> {
    fn drop(&mut self) {
        self.0.wait_all();
    }
}

struct LaneTask {
    operation: *const (),
    invoke: unsafe fn(*const (), usize),
    lane: usize,
    completion: Arc<LaneCompletion>,
}

// SAFETY: `operation` only ever points to an `H: Fn(usize) + Sync` borrowed by `run_lanes`, so it may be called from another thread; `run_lanes` blocks until every dispatched lane finished, which keeps the borrow alive for the whole use.
unsafe impl Send for LaneTask {}

impl LaneTask {
    fn run(&self) -> Option<PanicPayload> {
        panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `invoke` was instantiated for the exact type behind `operation`, and `run_lanes` keeps that value borrowed until `finish_lane` reports this lane.
            unsafe { (self.invoke)(self.operation, self.lane) }
        }))
        .err()
    }
}

// SAFETY: Callers pass an `operation` obtained from a live `&H` that outlives the call.
unsafe fn invoke_lane<H: Fn(usize) + Sync>(operation: *const (), lane: usize) {
    // SAFETY: The caller guarantees `operation` points to a live `H`, and `H: Sync` permits shared use from this thread.
    let operation = unsafe { &*operation.cast::<H>() };
    operation(lane);
}

struct LaneDispatchTask {
    task: LaneTask,
    return_slot: LaneWorker,
}

#[derive(Clone)]
struct LaneWorker {
    tasks: SyncSender<LaneDispatchTask>,
    scheduling: WorkerScheduling,
}

impl LaneWorker {
    fn spawn(scheduling: WorkerScheduling) -> Result<Self, SpawnError> {
        let (tasks, inbox) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("uvr-fork-join".to_owned())
            .spawn(move || Self::serve(scheduling, &inbox))
            .map(drop)
            .map_err(|source| SpawnError::ThreadSpawn { source })?;
        Ok(Self { tasks, scheduling })
    }

    fn take_idle_or_spawn(scheduling: WorkerScheduling) -> Result<Self, SpawnError> {
        let idle = {
            let mut workers = lock_unpoisoned(&IDLE_WORKERS);
            workers
                .iter()
                .rposition(|worker| worker.scheduling == scheduling)
                .map(|index| workers.remove(index))
        };
        idle.map_or_else(|| Self::spawn(scheduling), Ok)
    }

    fn serve(scheduling: WorkerScheduling, inbox: &Receiver<LaneDispatchTask>) {
        restore_host_affinity();
        let retain_limit = idle_worker_limit();
        while let Ok(LaneDispatchTask { task, return_slot }) = inbox.recv() {
            let panicked = task.run();
            let intact = WorkerScheduling::current().ok() == Some(scheduling);
            let retained = if intact && retain_limit > 0 {
                let mut workers = lock_unpoisoned(&IDLE_WORKERS);
                while workers.len() >= retain_limit {
                    drop(workers.remove(0));
                }
                workers.push(return_slot);
                true
            } else {
                drop(return_slot);
                false
            };
            task.completion.finish_lane(task.lane, panicked);
            if !retained {
                break;
            }
        }
    }
}

pub(crate) struct LaneDispatch {
    pub(crate) helper_lanes: usize,
    pub(crate) refusal: Option<SpawnError>,
}

fn dispatch_lanes<H: Fn(usize) + Sync>(
    lane_count: usize,
    operation: &H,
    completion: &Arc<LaneCompletion>,
) -> LaneDispatch {
    let refused = |helper_lanes, refusal| LaneDispatch {
        helper_lanes,
        refusal: Some(refusal),
    };
    let scheduling = match WorkerScheduling::current() {
        Ok(scheduling) => scheduling,
        Err(source) => return refused(0, SpawnError::ThreadSpawn { source }),
    };
    for lane in 0..lane_count {
        let worker = match LaneWorker::take_idle_or_spawn(scheduling) {
            Ok(worker) => worker,
            Err(err) => return refused(lane, err),
        };
        completion.begin_lane();
        let task = LaneTask {
            operation: std::ptr::from_ref(operation).cast(),
            invoke: invoke_lane::<H>,
            lane,
            completion: Arc::clone(completion),
        };
        let sender = worker.tasks.clone();
        let sent = sender.send(LaneDispatchTask {
            task,
            return_slot: worker,
        });
        drop(sender);
        if sent.is_err() {
            completion.finish_lane(lane, None);
            let source = io::Error::from(io::ErrorKind::BrokenPipe);
            return refused(lane, SpawnError::ThreadSpawn { source });
        }
    }
    LaneDispatch {
        helper_lanes: lane_count,
        refusal: None,
    }
}

pub(crate) fn run_lanes<T, H, L>(lane_count: usize, operation: &H, local: L) -> T
where
    H: Fn(usize) + Sync,
    L: FnOnce(LaneDispatch) -> T,
{
    let completion = Arc::new(LaneCompletion::default());
    let wait_all = WaitAllOnDrop(&completion);
    let dispatch = dispatch_lanes(lane_count, operation, &completion);
    let value = local(dispatch);
    drop(wait_all);
    if let Some(payload) = completion.take_first_panic() {
        panic::resume_unwind(payload);
    }
    value
}

#[cfg(test)]
mod pool_tests {
    use std::sync::{Condvar, Mutex};

    use super::{IDLE_WORKERS, idle_worker_limit, run_lanes};
    use crate::sync::{lock_unpoisoned, wait_unpoisoned};

    fn wait_barrier(count: &Mutex<usize>, ready: &Condvar, target: usize) {
        let mut arrived = lock_unpoisoned(count);
        *arrived += 1;
        if *arrived >= target {
            ready.notify_all();
        } else {
            while *arrived < target {
                arrived = wait_unpoisoned(ready, arrived);
            }
        }
    }

    #[test]
    fn idle_worker_pool_stays_bounded_by_hardware_parallelism_after_a_burst() {
        let limit = idle_worker_limit();
        let burst = limit.saturating_mul(2).saturating_add(4);
        let arrived = Mutex::new(0usize);
        let ready = Condvar::new();
        run_lanes(
            burst,
            &|_| wait_barrier(&arrived, &ready, burst + 1),
            |dispatch| {
                assert!(dispatch.refusal.is_none());
                wait_barrier(&arrived, &ready, burst + 1);
            },
        );
        let retained = lock_unpoisoned(&IDLE_WORKERS).len();
        assert!(retained <= limit, "retained {retained} > limit {limit}");
    }
}
