// SPDX-License-Identifier: MIT

use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, LOWEST_LINUX_NICE, SpawnError, ThreadSchedulingClass,
    WeakActorHandle, set_current_thread_scheduling, spawn_with_weak,
};
use uvr_gfx_core::GraphicsDevice;
use uvr_runtime_core::{DxMetricKind, TelemetrySink};

use crate::cost_model::Tier2Key;
use crate::prewarm_hints::CompileTelemetrySlot;
use crate::tier2_build::{Tier2BuildEnv, build_tier2_pipeline};
use crate::worker::{CoordMessage, JobOutcome, WorkerBuildMsg};
use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, Tier2Job, WorkerThread,
};

pub(crate) fn current_thread_nice() -> i32 {
    rustix::process::getpriority_process(None).unwrap_or(0)
}

pub(crate) fn lower_current_thread_priority(worker_name: &str) {
    if let Err(err) = set_current_thread_scheduling(ThreadSchedulingClass::Idle) {
        eprintln!("uvr-shader-tiers: failed setting {worker_name} idle scheduling policy: {err}");
    }
    let tid = rustix::thread::gettid();
    if let Err(err) = rustix::process::setpriority_process(Some(tid), LOWEST_LINUX_NICE) {
        eprintln!("uvr-shader-tiers: failed lowering {worker_name} scheduling priority: {err}");
    }
}

pub(crate) fn set_current_thread_background_priority(
    background: bool,
    inherited_nice: i32,
) -> Result<(), rustix::io::Errno> {
    let class = if background {
        ThreadSchedulingClass::Idle
    } else {
        ThreadSchedulingClass::Normal
    };
    if let Err(err) = set_current_thread_scheduling(class) {
        eprintln!(
            "uvr-shader-tiers: failed setting compile worker scheduling policy (background={background}): {err}"
        );
    }
    let tid = rustix::thread::gettid();
    let target_nice = if background {
        LOWEST_LINUX_NICE
    } else {
        inherited_nice
    };
    rustix::process::setpriority_process(Some(tid), target_nice)
}

struct JobCompletionGuard {
    weak_coord: WeakActorHandle<CoordMessage>,
    worker_idx: usize,
    key: CompileKey,
    tier2_key: Option<Tier2Key>,
    disarmed: bool,
}

impl Drop for JobCompletionGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Err(err) = self.weak_coord.tell(CoordMessage::JobFinished {
            worker_idx: self.worker_idx,
            key: self.key,
            tier2_key: self.tier2_key,
            outcome: JobOutcome::Panicked,
        }) {
            eprintln!(
                "uvr-shader-tiers: failed reporting panicked compile job {}: {err}",
                self.key.digest()
            );
        }
    }
}

pub(crate) fn run_tier2_work(
    env: &Tier2BuildEnv,
    job: &Tier2Job,
) -> Result<CompletedTier2, Tier2Key> {
    let started = Instant::now();
    match build_tier2_pipeline(env, job) {
        Ok(built) => Ok(CompletedTier2 {
            key: job.key,
            handle: built.handle,
            compile_duration: started.elapsed(),
            strategy: built.strategy,
            profile: built.profile,
            ir_chars: built.ir_chars,
        }),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: tier2 optimization failed for {}: {err}",
                job.key.digest
            );
            Err(job.key)
        }
    }
}

struct CompileTelemetryGuard {
    sink: Option<Arc<dyn TelemetrySink>>,
}

impl CompileTelemetryGuard {
    fn enter(slot: &CompileTelemetrySlot) -> Self {
        let sink = slot.read().as_ref().map(Arc::clone);
        if let Some(ref telemetry) = sink {
            telemetry.record_dx_metric(DxMetricKind::ShaderCompileStart, 1);
        }
        Self { sink }
    }
}

impl Drop for CompileTelemetryGuard {
    fn drop(&mut self) {
        if let Some(ref telemetry) = self.sink {
            telemetry.record_dx_metric(DxMetricKind::ShaderCompileDone, 1);
        }
    }
}

fn run_compile_job(
    device: &Arc<dyn GraphicsDevice>,
    telemetry: &CompileTelemetrySlot,
    weak_coord: &WeakActorHandle<CoordMessage>,
    worker_idx: usize,
    job: CompileJob,
) {
    let telemetry_guard = CompileTelemetryGuard::enter(telemetry);
    let CompileJob {
        key,
        tier2_key,
        work,
        ..
    } = job;
    let mut guard = JobCompletionGuard {
        weak_coord: weak_coord.clone(),
        worker_idx,
        key,
        tier2_key,
        disarmed: false,
    };
    let outcome = match panic::catch_unwind(AssertUnwindSafe(work)) {
        Ok(Some(Ok(completed))) => JobOutcome::Tier2Built(Box::new(completed)),
        Ok(Some(Err(failed_key))) => JobOutcome::Tier2Failed(failed_key),
        Ok(None) => JobOutcome::TaskDone,
        Err(_) => {
            eprintln!(
                "uvr-shader-tiers: background compile panicked for {}",
                key.digest()
            );
            JobOutcome::Panicked
        }
    };
    guard.disarmed = true;
    drop(guard);
    drop(telemetry_guard);

    if let Err(send_err) = weak_coord.tell(CoordMessage::JobFinished {
        worker_idx,
        key,
        tier2_key,
        outcome,
    }) && let CoordMessage::JobFinished {
        outcome: JobOutcome::Tier2Built(completed),
        ..
    } = send_err.into_inner()
        && let Err(err) = device.destroy_pipeline(completed.handle)
    {
        eprintln!(
            "uvr-shader-tiers: failed destroying orphaned tier2 pipeline {}: {err}",
            completed.handle
        );
    }
}

pub(crate) struct CompileWorkerActor {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) telemetry: CompileTelemetrySlot,
    pub(crate) inherited_nice: i32,
    pub(crate) last_is_background: Option<bool>,
    pub(crate) raise_priority_denied: bool,
}

impl CompileWorkerActor {
    fn report_background_start(&self, message: &WorkerBuildMsg) {
        let key = message.job.key;
        if let Err(err) = message.weak_coord.tell(CoordMessage::JobStarted {
            key,
            thread: WorkerThread {
                tid: rustix::thread::gettid(),
                inherited_nice: self.inherited_nice,
            },
            raise_priority_denied: self.raise_priority_denied,
        }) {
            eprintln!(
                "uvr-shader-tiers: failed reporting started compile job {}: {err}",
                key.digest()
            );
        }
    }

    fn apply_job_priority(&mut self, priority: CompilePriority) {
        let is_background = priority.is_background();
        if !is_background && self.last_is_background == Some(false) {
            return;
        }
        if !is_background && self.raise_priority_denied {
            return;
        }
        match set_current_thread_background_priority(is_background, self.inherited_nice) {
            Ok(()) => {
                self.last_is_background = Some(is_background);
            }
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: failed setting compile worker scheduling priority (background={is_background}): {err}"
                );
                if !is_background
                    && matches!(err, rustix::io::Errno::ACCESS | rustix::io::Errno::PERM)
                {
                    self.raise_priority_denied = true;
                }
            }
        }
    }
}

impl Actor for CompileWorkerActor {
    type Message = WorkerBuildMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        self.apply_job_priority(message.job.priority);
        if message.job.priority.is_background() {
            self.report_background_start(&message);
        }
        run_compile_job(
            &self.device,
            &self.telemetry,
            &message.weak_coord,
            message.worker_idx,
            *message.job,
        );
        Flow::Continue
    }
}

pub(crate) fn spawn_worker_actors(
    device: &Arc<dyn GraphicsDevice>,
    count: usize,
    telemetry: &CompileTelemetrySlot,
) -> Result<Vec<ActorHandle<WorkerBuildMsg>>, SpawnError> {
    let mut workers = Vec::with_capacity(count);
    for idx in 0..count {
        let worker_device = Arc::clone(device);
        let worker_telemetry = Arc::clone(telemetry);
        let name = format!("uvr-compile-{idx}");
        match spawn_with_weak(&name, Intake::unbounded(), move |_| CompileWorkerActor {
            device: worker_device,
            telemetry: worker_telemetry,
            inherited_nice: current_thread_nice(),
            last_is_background: Some(false),
            raise_priority_denied: false,
        }) {
            Ok(handle) => workers.push(handle),
            Err(err) => {
                for handle in workers {
                    if let Err(wait_err) = handle.stop_and_wait() {
                        eprintln!(
                            "uvr-shader-tiers: failed stopping compile worker after spawn error: {wait_err}"
                        );
                    }
                }
                return Err(err);
            }
        }
    }
    Ok(workers)
}
