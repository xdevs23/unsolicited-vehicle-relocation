// SPDX-License-Identifier: MIT

use std::cmp::Ordering;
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

const SPEC_PERMIT_SHIFT: u32 = u32::BITS;
const PERMIT_MASK: u64 = (1u64 << u32::BITS) - 1;

pub(crate) enum WarmPermitAcquisition {
    Acquired(Option<PsoWarmPermit>),
    Exhausted,
}

pub(crate) struct PsoWarmPermit {
    counter: Arc<AtomicU64>,
    priority: CompilePriority,
}

impl PsoWarmPermit {
    pub(crate) fn try_acquire(
        counter: &Arc<AtomicU64>,
        priority: CompilePriority,
        worker_count: usize,
    ) -> WarmPermitAcquisition {
        let delta = match priority {
            CompilePriority::PsoRegistrationWarm => 1u64,
            CompilePriority::SpeculativeGraphicsStageWarm => 1u64 << SPEC_PERMIT_SHIFT,
            CompilePriority::UrgentAsyncDraw
            | CompilePriority::ObservedPrewarm
            | CompilePriority::Tier2Optimize => {
                return WarmPermitAcquisition::Acquired(None);
            }
        };
        let max_total = u64::try_from(worker_count).unwrap_or(u64::MAX);
        let max_spec = u64::try_from(CompilePriority::speculative_worker_cap(worker_count))
            .unwrap_or(u64::MAX);
        let acquired = counter
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |packed| {
                let compute = packed & PERMIT_MASK;
                let spec = packed >> SPEC_PERMIT_SHIFT;
                let total = compute.saturating_add(spec);
                let within_total = worker_count <= 1 || total < max_total;
                let can_take = match priority {
                    CompilePriority::PsoRegistrationWarm => {
                        compute < max_total && compute < PERMIT_MASK && within_total
                    }
                    CompilePriority::SpeculativeGraphicsStageWarm => {
                        spec < max_spec && spec < PERMIT_MASK && within_total
                    }
                    CompilePriority::UrgentAsyncDraw
                    | CompilePriority::ObservedPrewarm
                    | CompilePriority::Tier2Optimize => false,
                };
                can_take.then(|| packed.wrapping_add(delta))
            })
            .is_ok();
        if acquired {
            WarmPermitAcquisition::Acquired(Some(Self {
                counter: Arc::clone(counter),
                priority,
            }))
        } else {
            WarmPermitAcquisition::Exhausted
        }
    }
}

impl Drop for PsoWarmPermit {
    fn drop(&mut self) {
        if self
            .counter
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |packed| {
                let compute = packed & PERMIT_MASK;
                let spec = packed >> SPEC_PERMIT_SHIFT;
                match self.priority {
                    CompilePriority::PsoRegistrationWarm => {
                        let next_compute = compute.checked_sub(1)?;
                        Some((spec << SPEC_PERMIT_SHIFT) | next_compute)
                    }
                    CompilePriority::SpeculativeGraphicsStageWarm => {
                        let next_spec = spec.checked_sub(1)?;
                        Some((next_spec << SPEC_PERMIT_SHIFT) | compute)
                    }
                    CompilePriority::UrgentAsyncDraw
                    | CompilePriority::ObservedPrewarm
                    | CompilePriority::Tier2Optimize => None,
                }
            })
            .is_err()
        {
            eprintln!("uvr-shader-tiers: pso warm slot release underflowed");
        }
    }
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
    pub(crate) pso_warm_permit: Option<PsoWarmPermit>,
    pub work: CompileWorkFn,
}

pub(crate) enum JobOutcome {
    Tier2Built(Box<CompletedTier2>),
    Tier2Failed(Tier2Key),
    TaskDone,
    Panicked,
}

pub(crate) enum CoordMessage {
    Enqueue(Box<CompileJob>),
    EnqueueBatch(Vec<CompileJob>),
    CancelKey(CompileKey),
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
