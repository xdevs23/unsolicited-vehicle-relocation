// SPDX-License-Identifier: MIT

use std::mem;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

use uvr_actor::{
    Actor, ActorHandle, AskError, Flow, Intake, ReplySender, SpawnError, WeakActorHandle,
    spawn_with_weak,
};
use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GraphicsDevice, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLinkMode, PipelineStateDescriptor,
};

use crate::cache_types::send_error_to_ask_error;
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

enum JobOutcome {
    Built(CompletedTier2),
    Failed(GfxError),
    Panicked,
}

enum Tier2Message {
    Enqueue(Box<Tier2Job>),
    SetHeadroomAndDrain {
        headroom_open: bool,
        reply: ReplySender<WorkerDrain>,
    },
    FlushAndDrain {
        reply: ReplySender<WorkerDrain>,
    },
    CancelPendingAndWait {
        reply: ReplySender<WorkerDrain>,
    },
    JobFinished {
        key: ContentDigest,
        outcome: JobOutcome,
    },
    Shutdown {
        reply: ReplySender<Vec<CompletedTier2>>,
    },
}

struct Tier2BuildMsg {
    job: Box<Tier2Job>,
    weak_coord: WeakActorHandle<Tier2Message>,
}

struct JobCompletionGuard {
    weak_coord: WeakActorHandle<Tier2Message>,
    key: ContentDigest,
    disarmed: bool,
}

impl Drop for JobCompletionGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Err(err) = self.weak_coord.tell(Tier2Message::JobFinished {
            key: self.key,
            outcome: JobOutcome::Panicked,
        }) {
            eprintln!(
                "uvr-shader-tiers: failed reporting panicked tier2 job {}: {err}",
                self.key
            );
        }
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

fn run_tier2_job(
    device: &Arc<dyn GraphicsDevice>,
    weak_coord: &WeakActorHandle<Tier2Message>,
    job: &Tier2Job,
) {
    let mut guard = JobCompletionGuard {
        weak_coord: weak_coord.clone(),
        key: job.key,
        disarmed: false,
    };
    let started = Instant::now();
    let outcome = match panic::catch_unwind(AssertUnwindSafe(|| {
        build_tier2_pipeline(device.as_ref(), job)
    })) {
        Ok(Ok((handle, strategy))) => {
            let build_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            JobOutcome::Built(CompletedTier2 {
                key: job.key,
                handle,
                build_us,
                strategy,
            })
        }
        Ok(Err(err)) => JobOutcome::Failed(err),
        Err(_) => {
            eprintln!(
                "uvr-shader-tiers: tier2 optimization panicked for {}",
                job.key
            );
            JobOutcome::Panicked
        }
    };
    guard.disarmed = true;
    drop(guard);

    if let Err(send_err) = weak_coord.tell(Tier2Message::JobFinished {
        key: job.key,
        outcome,
    }) && let Tier2Message::JobFinished {
        outcome: JobOutcome::Built(completed),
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

struct Tier2BuildActor {
    device: Arc<dyn GraphicsDevice>,
}

impl Actor for Tier2BuildActor {
    type Message = Tier2BuildMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        run_tier2_job(&self.device, &message.weak_coord, &message.job);
        Flow::Continue
    }
}

struct Tier2CoordinatorActor {
    device: Arc<dyn GraphicsDevice>,
    builder: ActorHandle<Tier2BuildMsg>,
    weak_self: WeakActorHandle<Tier2Message>,
    pending: Vec<Tier2Job>,
    in_flight: usize,
    ready_swaps: Vec<CompletedTier2>,
    failed_keys: Vec<ContentDigest>,
    headroom_open: bool,
    flush_waiters: Vec<ReplySender<WorkerDrain>>,
    cancel_waiters: Vec<(Vec<ContentDigest>, ReplySender<WorkerDrain>)>,
    shutting_down: bool,
    shutdown_waiters: Vec<ReplySender<Vec<CompletedTier2>>>,
}

impl Tier2CoordinatorActor {
    fn take_drain(&mut self) -> WorkerDrain {
        WorkerDrain {
            completed: mem::take(&mut self.ready_swaps),
            failed: mem::take(&mut self.failed_keys),
            cancelled: Vec::new(),
        }
    }

    fn maybe_dispatch_next(&mut self) {
        while self.in_flight == 0
            && !self.shutting_down
            && self.cancel_waiters.is_empty()
            && (self.headroom_open || !self.flush_waiters.is_empty())
        {
            let Some(job) = pop_highest_priority(&mut self.pending) else {
                break;
            };
            let job_key = job.key;
            self.in_flight = self.in_flight.saturating_add(1);
            if let Err(err) = self.builder.tell(Tier2BuildMsg {
                job: Box::new(job),
                weak_coord: self.weak_self.clone(),
            }) {
                eprintln!(
                    "uvr-shader-tiers: failed dispatching tier2 job {job_key} to build actor: {err}"
                );
                self.in_flight = self.in_flight.saturating_sub(1);
                self.failed_keys.push(job_key);
            }
        }
    }

    fn resolve_waiters(&mut self) -> Flow {
        if self.shutting_down && self.in_flight == 0 {
            for (cancelled, reply) in self.cancel_waiters.drain(..) {
                reply.send(WorkerDrain {
                    completed: Vec::new(),
                    failed: Vec::new(),
                    cancelled,
                });
            }
            for reply in self.flush_waiters.drain(..) {
                reply.send(WorkerDrain::default());
            }
            let mut first = Some(mem::take(&mut self.ready_swaps));
            for reply in self.shutdown_waiters.drain(..) {
                reply.send(first.take().unwrap_or_default());
            }
            return Flow::Stop;
        }

        if self.in_flight == 0 && !self.cancel_waiters.is_empty() {
            let mut extra_cancelled: Vec<ContentDigest> =
                self.pending.drain(..).map(|job| job.key).collect();
            let waiters = mem::take(&mut self.cancel_waiters);
            let mut first_drain = Some(self.take_drain());
            for (mut cancelled, reply) in waiters {
                let mut drain = first_drain.take().unwrap_or_default();
                if !extra_cancelled.is_empty() {
                    cancelled.append(&mut extra_cancelled);
                }
                drain.cancelled.extend(cancelled);
                reply.send(drain);
            }
        }

        self.maybe_dispatch_next();

        if self.in_flight == 0 && self.pending.is_empty() && !self.flush_waiters.is_empty() {
            let waiters = mem::take(&mut self.flush_waiters);
            let mut first_drain = Some(self.take_drain());
            for reply in waiters {
                reply.send(first_drain.take().unwrap_or_default());
            }
        }
        Flow::Continue
    }
}

impl Actor for Tier2CoordinatorActor {
    type Message = Tier2Message;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            Tier2Message::Enqueue(job) => {
                if self.shutting_down {
                    self.failed_keys.push(job.key);
                } else {
                    self.pending.push(*job);
                }
            }
            Tier2Message::SetHeadroomAndDrain {
                headroom_open,
                reply,
            } => {
                self.headroom_open = headroom_open;
                let drain = self.take_drain();
                reply.send(drain);
            }
            Tier2Message::FlushAndDrain { reply } => {
                self.flush_waiters.push(reply);
            }
            Tier2Message::CancelPendingAndWait { reply } => {
                self.headroom_open = false;
                let cancelled: Vec<ContentDigest> =
                    self.pending.drain(..).map(|job| job.key).collect();
                self.cancel_waiters.push((cancelled, reply));
            }
            Tier2Message::JobFinished { key, outcome } => {
                self.in_flight = self.in_flight.saturating_sub(1);
                match outcome {
                    JobOutcome::Built(completed) => {
                        self.ready_swaps.push(completed);
                    }
                    JobOutcome::Failed(err) => {
                        eprintln!("uvr-shader-tiers: tier2 optimization failed for {key}: {err}");
                        self.failed_keys.push(key);
                    }
                    JobOutcome::Panicked => {
                        self.failed_keys.push(key);
                    }
                }
            }
            Tier2Message::Shutdown { reply } => {
                self.shutting_down = true;
                self.pending.clear();
                self.shutdown_waiters.push(reply);
            }
        }
        self.resolve_waiters()
    }

    fn on_stop(&mut self) {
        for item in self.ready_swaps.drain(..) {
            if let Err(err) = self.device.destroy_pipeline(item.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying uncollected tier2 pipeline {}: {err}",
                    item.handle
                );
            }
        }
    }
}

pub struct Tier2Worker {
    device: Arc<dyn GraphicsDevice>,
    coord: ActorHandle<Tier2Message>,
    builder: ActorHandle<Tier2BuildMsg>,
}

impl Tier2Worker {
    pub fn spawn(device: Arc<dyn GraphicsDevice>) -> Result<Self, SpawnError> {
        let build_device = Arc::clone(&device);
        let builder = spawn_with_weak("uvr-tier2-opt", Intake::unbounded(), move |_| {
            lower_current_thread_priority("tier2 worker");
            Tier2BuildActor {
                device: build_device,
            }
        })?;
        let coord_device = Arc::clone(&device);
        let coord_builder = builder.clone();
        let coord = match spawn_with_weak(
            "uvr-tier2-coord",
            Intake::unbounded(),
            move |weak_self| Tier2CoordinatorActor {
                device: coord_device,
                builder: coord_builder,
                weak_self,
                pending: Vec::new(),
                in_flight: 0,
                ready_swaps: Vec::new(),
                failed_keys: Vec::new(),
                headroom_open: false,
                flush_waiters: Vec::new(),
                cancel_waiters: Vec::new(),
                shutting_down: false,
                shutdown_waiters: Vec::new(),
            },
        ) {
            Ok(coord) => coord,
            Err(err) => {
                if let Err(wait_err) = builder.stop_and_wait() {
                    eprintln!(
                        "uvr-shader-tiers: failed stopping tier2 build actor after spawn error: {wait_err}"
                    );
                }
                return Err(err);
            }
        };
        Ok(Self {
            device,
            coord,
            builder,
        })
    }

    pub fn enqueue(&self, job: Tier2Job) -> Result<(), AskError> {
        self.coord
            .tell(Tier2Message::Enqueue(Box::new(job)))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn set_headroom_and_drain(&self, headroom_open: bool) -> Result<WorkerDrain, AskError> {
        self.coord.ask(|reply| Tier2Message::SetHeadroomAndDrain {
            headroom_open,
            reply,
        })
    }

    pub fn flush_and_drain(&self) -> Result<WorkerDrain, AskError> {
        self.coord
            .ask(|reply| Tier2Message::FlushAndDrain { reply })
    }

    pub fn cancel_pending_and_wait_in_flight(&self) -> Result<WorkerDrain, AskError> {
        self.coord
            .ask(|reply| Tier2Message::CancelPendingAndWait { reply })
    }

    pub fn shutdown_and_join(&self) -> Vec<CompletedTier2> {
        let unapplied = if self.coord.is_closed() {
            Vec::new()
        } else {
            let unapplied = match self.coord.ask(|reply| Tier2Message::Shutdown { reply }) {
                Ok(unapplied) => unapplied,
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: failed collecting unapplied tier2 pipelines on shutdown: {err}"
                    );
                    Vec::new()
                }
            };
            if let Err(err) = self.coord.wait_stopped() {
                eprintln!("uvr-shader-tiers: failed waiting for tier2 coordinator shutdown: {err}");
            }
            unapplied
        };
        if let Err(err) = self.builder.stop_and_wait() {
            eprintln!("uvr-shader-tiers: failed stopping tier2 build actor: {err}");
        }
        unapplied
    }
}

impl Drop for Tier2Worker {
    fn drop(&mut self) {
        let unapplied = self.shutdown_and_join();
        if !unapplied.is_empty() {
            if let Err(err) = self.device.wait_idle() {
                eprintln!(
                    "uvr-shader-tiers: failed waiting for device idle before destroying unapplied tier2 pipelines: {err}"
                );
            }
            for item in unapplied {
                if let Err(err) = self.device.destroy_pipeline(item.handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying unapplied tier2 pipeline {}: {err}",
                        item.handle
                    );
                }
            }
        }
    }
}
