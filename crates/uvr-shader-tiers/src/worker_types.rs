// SPDX-License-Identifier: MIT

use std::cmp::Ordering;
use std::num::NonZeroUsize;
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

pub type CompileKey = (PipelineCacheKind, ContentDigest);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilePriority {
    UrgentAsyncDraw,
    ObservedPrewarm,
    PsoRegistrationWarm,
    Tier2Optimize,
    HotSpecialize,
}

impl CompilePriority {
    pub const DISPATCH_ORDER: [Self; 5] = [
        Self::UrgentAsyncDraw,
        Self::ObservedPrewarm,
        Self::PsoRegistrationWarm,
        Self::Tier2Optimize,
        Self::HotSpecialize,
    ];

    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::HotSpecialize => 0,
            Self::Tier2Optimize => 1,
            Self::PsoRegistrationWarm => 2,
            Self::ObservedPrewarm => 3,
            Self::UrgentAsyncDraw => 4,
        }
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
        match regime {
            HeadroomRegime::Boot => {
                if self.allowed_during_boot() {
                    worker_count
                } else {
                    0
                }
            }
            HeadroomRegime::Open { concurrency } => match self {
                Self::UrgentAsyncDraw => worker_count,
                Self::ObservedPrewarm
                | Self::PsoRegistrationWarm
                | Self::Tier2Optimize
                | Self::HotSpecialize => {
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
            },
            HeadroomRegime::Tight => match self {
                Self::UrgentAsyncDraw => {
                    if worker_count > 0 {
                        1
                    } else {
                        0
                    }
                }
                Self::ObservedPrewarm
                | Self::PsoRegistrationWarm
                | Self::Tier2Optimize
                | Self::HotSpecialize => 0,
            },
        }
    }
}

impl Ord for CompilePriority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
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

pub type CompileWorkResult = Option<Result<CompletedTier2, ContentDigest>>;
pub type CompileWorkFn = Box<dyn FnOnce() -> CompileWorkResult + Send + 'static>;

pub struct CompileJob {
    pub key: CompileKey,
    pub priority: CompilePriority,
    pub secondary_rank: u64,
    pub tertiary_rank: u64,
    pub tier2_key: Option<ContentDigest>,
    pub work: CompileWorkFn,
}
