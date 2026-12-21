// SPDX-License-Identifier: MIT

use std::cmp::Ordering;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::thread;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineStateDescriptor,
};

use crate::cache_types::PipelineCacheKind;
use crate::disk_cache::Tier2Strategy;

const LOWEST_LINUX_NICE: i32 = 19;

pub(crate) fn lower_current_thread_priority(worker_name: &str) {
    let tid = rustix::thread::gettid();
    if let Err(err) = rustix::process::setpriority_process(Some(tid), LOWEST_LINUX_NICE) {
        eprintln!("uvr-shader-tiers: failed lowering {worker_name} scheduling priority: {err}");
    }
}

#[must_use]
pub fn derive_pool_worker_count() -> NonZeroUsize {
    let parallelism = thread::available_parallelism().map_or(1, NonZeroUsize::get);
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

    const fn same(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::UrgentAsyncDraw, Self::UrgentAsyncDraw)
                | (Self::ObservedPrewarm, Self::ObservedPrewarm)
                | (Self::PsoRegistrationWarm, Self::PsoRegistrationWarm)
                | (Self::Tier2Optimize, Self::Tier2Optimize)
                | (
                    Self::SpeculativeGraphicsStageWarm,
                    Self::SpeculativeGraphicsStageWarm
                )
        )
    }

    const fn single_worker_limit(worker_count: usize) -> usize {
        if worker_count > 0 { 1 } else { 0 }
    }

    #[must_use]
    pub const fn dispatch_index(self) -> usize {
        let mut idx = 0;
        while idx < Self::DISPATCH_ORDER.len() {
            if self.same(Self::DISPATCH_ORDER[idx]) {
                return idx;
            }
            idx += 1;
        }
        0
    }

    #[must_use]
    pub const fn allowed_during_boot(self) -> bool {
        matches!(
            self,
            Self::UrgentAsyncDraw | Self::ObservedPrewarm | Self::PsoRegistrationWarm
        )
    }

    #[must_use]
    pub const fn concurrency_limit(
        self,
        regime: HeadroomRegime,
        worker_count: usize,
        flushing: bool,
    ) -> usize {
        if flushing {
            return worker_count;
        }
        if self.same(Self::UrgentAsyncDraw) {
            return match regime {
                HeadroomRegime::Boot | HeadroomRegime::Open { .. } => worker_count,
                HeadroomRegime::Tight => Self::single_worker_limit(worker_count),
            };
        }
        match regime {
            HeadroomRegime::Boot => {
                if self.allowed_during_boot() {
                    Self::single_worker_limit(worker_count)
                } else {
                    0
                }
            }
            HeadroomRegime::Open { concurrency } => {
                if worker_count == 0 {
                    0
                } else if concurrency < 1 {
                    1
                } else if concurrency > worker_count {
                    worker_count
                } else {
                    concurrency
                }
            }
            HeadroomRegime::Tight => 0,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsoWarmKind {
    Compute,
    SpeculativeGraphicsStages,
}

pub(crate) struct PsoWarmPermit {
    counter: Arc<AtomicUsize>,
}

impl PsoWarmPermit {
    pub(crate) fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        counter
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |current| {
                (current < limit).then_some(current.saturating_add(1))
            })
            .ok()
            .map(|_| Self {
                counter: Arc::clone(counter),
            })
    }
}

impl Drop for PsoWarmPermit {
    fn drop(&mut self) {
        if self
            .counter
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |current| {
                current.checked_sub(1)
            })
            .is_err()
        {
            eprintln!("uvr-shader-tiers: pso warm slot release underflowed");
        }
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

impl WorkerDrain {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.completed.is_empty() && self.failed.is_empty() && self.cancelled.is_empty()
    }
}

pub type CompileWorkResult = Option<Result<CompletedTier2, ContentDigest>>;
pub type CompileWorkFn = Box<dyn FnOnce() -> CompileWorkResult + Send + 'static>;

pub struct CompileJob {
    pub key: CompileKey,
    pub priority: CompilePriority,
    pub secondary_rank: u64,
    pub tertiary_rank: u64,
    pub tier2_key: Option<ContentDigest>,
    pub counts_as_prewarm_pipeline: bool,
    pub(crate) pso_warm_permit: Option<PsoWarmPermit>,
    pub work: CompileWorkFn,
}
