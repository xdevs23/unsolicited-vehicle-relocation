// SPDX-License-Identifier: MIT

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Duration;

use uvr_actor::{ReplySender, WeakActorHandle, default_parallelism};
use uvr_gfx_core::{ContentDigest, PipelineHandle};
use uvr_shader_core::LoweringProfile;

use crate::cache_types::PipelineCacheKind;
use crate::cost_model::{IrCharacteristics, Tier2Candidate, Tier2Key};
use crate::disk_cache::Tier2Strategy;
use crate::prewarm::PrewarmContext;
use crate::registration_backlog::RegistrationEntry;
use crate::tier2_build::Tier2BuildTemplate;

const NORMAL_LINUX_NICE: i32 = 0;
const LOWEST_LINUX_NICE: i32 = 19;

pub(crate) fn lower_current_thread_priority(worker_name: &str) {
    let tid = rustix::thread::gettid();
    if let Err(err) = rustix::process::setpriority_process(Some(tid), LOWEST_LINUX_NICE) {
        eprintln!("uvr-shader-tiers: failed lowering {worker_name} scheduling priority: {err}");
    }
}

pub(crate) fn set_current_thread_background_priority(
    background: bool,
) -> Result<(), rustix::io::Errno> {
    let tid = rustix::thread::gettid();
    let target_nice = if background {
        LOWEST_LINUX_NICE
    } else {
        NORMAL_LINUX_NICE
    };
    rustix::process::setpriority_process(Some(tid), target_nice)
}

#[must_use]
pub fn derive_pool_worker_count() -> NonZeroUsize {
    let parallelism = default_parallelism().get();
    let background = parallelism.saturating_sub(1).max(1);
    NonZeroUsize::new(background).unwrap_or(NonZeroUsize::MIN)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompileKey {
    Pipeline(PipelineCacheKind, ContentDigest),
    PsoStages(ContentDigest),
}

impl CompileKey {
    #[must_use]
    pub const fn digest(self) -> ContentDigest {
        match self {
            Self::Pipeline(_, digest) | Self::PsoStages(digest) => digest,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilePriority {
    UrgentAsyncDraw,
    ObservedPrewarm,
    PsoRegistrationWarm,
    Tier2Optimize,
    SpeculativeGraphicsStageWarm,
}

impl CompilePriority {
    pub const COUNT: usize = 5;

    pub const DISPATCH_ORDER: [Self; Self::COUNT] = [
        Self::UrgentAsyncDraw,
        Self::ObservedPrewarm,
        Self::PsoRegistrationWarm,
        Self::Tier2Optimize,
        Self::SpeculativeGraphicsStageWarm,
    ];

    #[must_use]
    pub const fn is_background(self) -> bool {
        match self {
            Self::UrgentAsyncDraw => false,
            Self::ObservedPrewarm
            | Self::PsoRegistrationWarm
            | Self::Tier2Optimize
            | Self::SpeculativeGraphicsStageWarm => true,
        }
    }

    #[must_use]
    pub const fn dispatch_index(self) -> usize {
        match self {
            Self::UrgentAsyncDraw => 0,
            Self::ObservedPrewarm => 1,
            Self::PsoRegistrationWarm => 2,
            Self::Tier2Optimize => 3,
            Self::SpeculativeGraphicsStageWarm => 4,
        }
    }

    #[must_use]
    pub const fn speculative_worker_cap(worker_count: usize) -> usize {
        if worker_count <= 1 {
            worker_count
        } else {
            worker_count - 1
        }
    }

    const fn clamp_open_concurrency(concurrency: usize, max_workers: usize) -> usize {
        if max_workers == 0 {
            0
        } else if concurrency < 1 {
            1
        } else if concurrency > max_workers {
            max_workers
        } else {
            concurrency
        }
    }

    #[must_use]
    pub const fn concurrency_limit(
        self,
        regime: HeadroomRegime,
        worker_count: usize,
        flushing: bool,
    ) -> usize {
        if flushing {
            return match self {
                Self::SpeculativeGraphicsStageWarm => 0,
                Self::UrgentAsyncDraw
                | Self::ObservedPrewarm
                | Self::PsoRegistrationWarm
                | Self::Tier2Optimize => worker_count,
            };
        }
        match self {
            Self::UrgentAsyncDraw => match regime {
                HeadroomRegime::Boot | HeadroomRegime::Open { .. } => worker_count,
                HeadroomRegime::Tight => {
                    if worker_count > 0 {
                        1
                    } else {
                        0
                    }
                }
            },
            Self::ObservedPrewarm | Self::PsoRegistrationWarm => match regime {
                HeadroomRegime::Boot => {
                    if worker_count > 1 {
                        1
                    } else {
                        0
                    }
                }
                HeadroomRegime::Open { concurrency } => {
                    Self::clamp_open_concurrency(concurrency, worker_count)
                }
                HeadroomRegime::Tight => 0,
            },
            Self::Tier2Optimize => match regime {
                HeadroomRegime::Boot | HeadroomRegime::Tight => 0,
                HeadroomRegime::Open { concurrency } => {
                    Self::clamp_open_concurrency(concurrency, worker_count)
                }
            },
            Self::SpeculativeGraphicsStageWarm => match regime {
                HeadroomRegime::Boot | HeadroomRegime::Tight => 0,
                HeadroomRegime::Open { concurrency } => Self::clamp_open_concurrency(
                    concurrency,
                    Self::speculative_worker_cap(worker_count),
                ),
            },
        }
    }
}

impl Ord for CompilePriority {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dispatch_index().cmp(&self.dispatch_index())
    }
}

impl PartialOrd for CompilePriority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadroomRegime {
    Boot,
    Open { concurrency: usize },
    Tight,
}

pub struct Tier2Job {
    pub key: Tier2Key,
    pub template: Box<Tier2BuildTemplate>,
    pub candidate: Tier2Candidate,
    pub secondary_rank: u64,
    pub tertiary_rank: u64,
}

pub(crate) fn duration_as_nanos_u64(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn duration_as_micros_u64(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

pub struct CompletedTier2 {
    pub key: Tier2Key,
    pub handle: PipelineHandle,
    pub compile_duration: Duration,
    pub strategy: Tier2Strategy,
    pub profile: LoweringProfile,
    pub ir_chars: IrCharacteristics,
}

#[derive(Default)]
pub struct WorkerDrain {
    pub completed: Vec<CompletedTier2>,
    pub failed: Vec<Tier2Key>,
    pub cancelled: Vec<Tier2Key>,
}

impl WorkerDrain {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.completed.is_empty() && self.failed.is_empty() && self.cancelled.is_empty()
    }
}

pub type CompileWorkResult = Option<Result<CompletedTier2, Tier2Key>>;
pub type CompileWorkFn = Box<dyn FnOnce() -> CompileWorkResult + Send + 'static>;

pub struct CompileJob {
    pub key: CompileKey,
    pub priority: CompilePriority,
    pub secondary_rank: u64,
    pub tertiary_rank: u64,
    pub tier2_key: Option<Tier2Key>,
    pub counts_as_prewarm_pipeline: bool,
    pub work: CompileWorkFn,
}

pub(crate) enum JobOutcome {
    Tier2Built(Box<CompletedTier2>),
    Tier2Failed(Tier2Key),
    TaskDone,
    Panicked,
}

pub(crate) enum CoordMessage {
    SetPrewarmContext(Box<PrewarmContext>),
    RegisterPsoHint {
        entry: Box<RegistrationEntry>,
    },
    Enqueue(Box<CompileJob>),
    EnqueueBatch(Vec<CompileJob>),
    CancelKey(CompileKey),
    SetRegime(HeadroomRegime),
    SetRegimeAndDrain {
        regime: HeadroomRegime,
        reply: ReplySender<WorkerDrain>,
    },
    FlushAndDrain {
        reply: ReplySender<WorkerDrain>,
    },
    CancelPendingAndWait {
        reply: ReplySender<WorkerDrain>,
    },
    JobFinished {
        worker_idx: usize,
        key: CompileKey,
        tier2_key: Option<Tier2Key>,
        outcome: JobOutcome,
    },
    Shutdown {
        reply: ReplySender<Vec<CompletedTier2>>,
    },
}

pub(crate) struct WorkerBuildMsg {
    pub(crate) worker_idx: usize,
    pub(crate) job: Box<CompileJob>,
    pub(crate) weak_coord: WeakActorHandle<CoordMessage>,
}

#[derive(Clone, Default)]
pub(crate) struct CoordCounters {
    pub(crate) prewarm_queued: Arc<AtomicU64>,
    pub(crate) async_graphics_queued: Arc<AtomicU64>,
    pub(crate) async_graphics_failed: Arc<AtomicU64>,
    pub(crate) async_graphics_cancelled: Arc<AtomicU64>,
    pub(crate) enqueue_epoch: Arc<AtomicU64>,
    pub(crate) idle_epoch: Arc<AtomicU64>,
}

impl CoordCounters {
    fn inc(counter: &AtomicU64, label: &str) {
        if counter.fetch_add(1, AtomicOrdering::Release) == u64::MAX {
            eprintln!("uvr-shader-tiers: {label} counter wrapped");
        }
    }

    pub(crate) fn record_prewarm_queued(&self) {
        Self::inc(&self.prewarm_queued, "prewarm queued");
    }

    pub(crate) fn decrement_prewarm_queued_by(&self, count: usize) {
        let Ok(delta) = u64::try_from(count) else {
            return;
        };
        if delta > 0
            && self
                .prewarm_queued
                .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |cur| {
                    cur.checked_sub(delta)
                })
                .is_err()
        {
            eprintln!("uvr-shader-tiers: prewarm queued counter underflowed");
        }
    }

    pub(crate) fn record_async_graphics_queued(&self) {
        Self::inc(&self.async_graphics_queued, "async graphics queued");
    }

    pub(crate) fn record_async_graphics_failed(&self) {
        Self::inc(&self.async_graphics_failed, "async graphics failed");
    }

    pub(crate) fn record_async_graphics_cancelled(&self) {
        Self::inc(&self.async_graphics_cancelled, "async graphics cancelled");
    }
}

pub(crate) struct WorkerIdlePool {
    idle: VecDeque<usize>,
    lowered: Vec<bool>,
}

impl WorkerIdlePool {
    pub(crate) fn new(count: usize) -> Self {
        Self {
            idle: (0..count).collect(),
            lowered: vec![false; count],
        }
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.idle.is_empty()
    }

    pub(crate) fn take(&mut self, priority: CompilePriority) -> Option<usize> {
        let worker_idx = if priority.is_background() {
            self.idle.pop_back()?
        } else {
            self.idle.pop_front()?
        };
        if priority.is_background() {
            self.lowered[worker_idx] = true;
        }
        Some(worker_idx)
    }

    pub(crate) fn return_worker(&mut self, worker_idx: usize) {
        if self.lowered[worker_idx] {
            self.idle.push_back(worker_idx);
        } else {
            self.idle.push_front(worker_idx);
        }
    }
}

pub(crate) fn send_first_or_default<T: Default>(
    waiters: impl IntoIterator<Item = ReplySender<T>>,
    value: T,
) {
    let mut first = Some(value);
    for reply in waiters {
        reply.send(first.take().unwrap_or_default());
    }
}

type PriorityOrderKey = (Reverse<u64>, Reverse<u64>, CompileKey);

pub(crate) struct PendingCompileQueue {
    jobs: BTreeMap<CompileKey, CompileJob>,
    lanes: [BTreeSet<PriorityOrderKey>; CompilePriority::COUNT],
}

impl PendingCompileQueue {
    pub(crate) fn new() -> Self {
        Self {
            jobs: BTreeMap::new(),
            lanes: std::array::from_fn(|_| BTreeSet::new()),
        }
    }

    const fn order_key(job: &CompileJob) -> PriorityOrderKey {
        (
            Reverse(job.secondary_rank),
            Reverse(job.tertiary_rank),
            job.key,
        )
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub(crate) fn contains_key(&self, key: &CompileKey) -> bool {
        self.jobs.contains_key(key)
    }

    pub(crate) fn get(&self, key: &CompileKey) -> Option<&CompileJob> {
        self.jobs.get(key)
    }

    pub(crate) fn insert(&mut self, job: CompileJob) {
        let ord = Self::order_key(&job);
        let lane = job.priority.dispatch_index();
        self.lanes[lane].extend([ord]);
        self.jobs.extend([(job.key, job)]);
    }

    pub(crate) fn remove(&mut self, key: CompileKey) -> Option<CompileJob> {
        let job = self.jobs.remove(&key)?;
        let ord = Self::order_key(&job);
        if !self.lanes[job.priority.dispatch_index()].remove(&ord) {
            eprintln!(
                "uvr-shader-tiers: compile job {} missing from priority queue",
                key.digest()
            );
        }
        Some(job)
    }

    pub(crate) fn pop_eligible(
        &mut self,
        priority: CompilePriority,
        mut is_in_flight: impl FnMut(CompileKey) -> bool,
    ) -> Option<CompileJob> {
        let lane = priority.dispatch_index();
        let key = self.lanes[lane]
            .iter()
            .find(|(_, _, key)| !is_in_flight(*key))
            .map(|(_, _, key)| *key)?;
        self.remove(key)
    }

    pub(crate) fn drain_lane(&mut self, priority: CompilePriority) -> Vec<CompileJob> {
        let lane = priority.dispatch_index();
        mem::take(&mut self.lanes[lane])
            .into_iter()
            .filter_map(|(_, _, key)| self.jobs.remove(&key))
            .collect()
    }

    pub(crate) fn clear(&mut self) -> BTreeMap<CompileKey, CompileJob> {
        for queue in &mut self.lanes {
            queue.clear();
        }
        mem::take(&mut self.jobs)
    }

    pub(crate) fn tier2_keys(&self) -> Vec<Tier2Key> {
        self.jobs.values().filter_map(|job| job.tier2_key).collect()
    }
}
