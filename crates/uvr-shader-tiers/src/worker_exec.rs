// SPDX-License-Identifier: MIT

use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, SpawnError, WeakActorHandle, spawn_with_weak};
use uvr_gfx_core::{ContentDigest, GfxError, GraphicsDevice, PipelineHandle, PipelineLinkMode};

use crate::disk_cache::Tier2Strategy;
use crate::worker::{CoordMessage, JobOutcome, WorkerBuildMsg};
use crate::worker_types::{
    CompileJob, CompileKey, CompletedTier2, Tier2Job, lower_current_thread_priority,
};

struct JobCompletionGuard {
    weak_coord: WeakActorHandle<CoordMessage>,
    worker_idx: usize,
    key: CompileKey,
    tier2_key: Option<ContentDigest>,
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

pub(crate) fn run_tier2_work(
    device: &dyn GraphicsDevice,
    job: &Tier2Job,
) -> Result<CompletedTier2, ContentDigest> {
    let started = Instant::now();
    match build_tier2_pipeline(device, job) {
        Ok((handle, strategy)) => {
            let build_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            Ok(CompletedTier2 {
                key: job.key,
                handle,
                build_us,
                strategy,
            })
        }
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: tier2 optimization failed for {}: {err}",
                job.key
            );
            Err(job.key)
        }
    }
}

fn run_compile_job(
    device: &Arc<dyn GraphicsDevice>,
    weak_coord: &WeakActorHandle<CoordMessage>,
    worker_idx: usize,
    job: CompileJob,
) {
    let CompileJob {
        key,
        tier2_key,
        pso_warm_permit,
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
        Ok(Some(Ok(completed))) => JobOutcome::Tier2Built(completed),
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
    drop(pso_warm_permit);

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
}

impl Actor for CompileWorkerActor {
    type Message = WorkerBuildMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        run_compile_job(
            &self.device,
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
) -> Result<Vec<ActorHandle<WorkerBuildMsg>>, SpawnError> {
    let mut workers = Vec::with_capacity(count);
    for idx in 0..count {
        let worker_device = Arc::clone(device);
        let name = format!("uvr-compile-{idx}");
        match spawn_with_weak(&name, Intake::unbounded(), move |_| {
            lower_current_thread_priority("compile worker");
            CompileWorkerActor {
                device: worker_device,
            }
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
