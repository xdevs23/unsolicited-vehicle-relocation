// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicU32;

use uvr_actor::{default_parallelism, fork_join_indexed};
use uvr_gfx_core::PipelineResolver;

use crate::pso_resolve::{
    JobOutcome, SubmittedPipelineJob, execute_pipeline_job, is_compilable_unresolved,
};
use crate::state::D3D12XInner;

pub(crate) struct PipelineJobBatch<'a> {
    pub(crate) inner: &'a D3D12XInner,
    pub(crate) resolver: &'a dyn PipelineResolver,
    pub(crate) jobs: &'a [SubmittedPipelineJob],
    pub(crate) track_activity: bool,
    pub(crate) batch_total: u32,
    pub(crate) next_batch_index: &'a AtomicU32,
}

impl PipelineJobBatch<'_> {
    fn run_job(&self, job_idx: usize) -> JobOutcome {
        let outcome = execute_pipeline_job(
            self.inner,
            self.resolver,
            &self.jobs[job_idx],
            self.track_activity,
            self.batch_total,
            self.next_batch_index,
        );
        (job_idx, outcome)
    }

    fn estimated_cost(&self, job_idx: usize) -> Option<u64> {
        let job = &self.jobs[job_idx];
        if is_compilable_unresolved(job) {
            self.resolver.estimate_compile_cost(&job.stages)
        } else {
            None
        }
    }

    fn sort_longest_first(&self, job_indices: &mut Vec<usize>, workers: NonZeroUsize) {
        let costs = fork_join_indexed(job_indices.len(), workers, |pos| {
            self.estimated_cost(job_indices[pos])
        });
        match costs {
            Ok(costs) => {
                let mut ordered: Vec<(Reverse<Option<u64>>, usize)> = costs
                    .into_iter()
                    .map(Reverse)
                    .zip(job_indices.iter().copied())
                    .collect();
                ordered.sort_unstable();
                *job_indices = ordered.into_iter().map(|(_, job_idx)| job_idx).collect();
            }
            Err(err) => {
                eprintln!(
                    "uvr-hle-d3d12x: pipeline compile cost estimate failed, keeping submission order: {err}"
                );
            }
        }
    }
}

pub(crate) fn run_pipeline_jobs(
    batch: &PipelineJobBatch<'_>,
    mut job_indices: Vec<usize>,
    unresolved_jobs: usize,
) -> Vec<JobOutcome> {
    let workers = NonZeroUsize::new(unresolved_jobs)
        .map_or(NonZeroUsize::MIN, |jobs| jobs.min(default_parallelism()));
    if workers > NonZeroUsize::MIN {
        batch.sort_longest_first(&mut job_indices, workers);
    } else if unresolved_jobs == 1 {
        for &job_idx in &job_indices {
            if batch.estimated_cost(job_idx).is_some() {
                break;
            }
        }
    }
    match fork_join_indexed(job_indices.len(), workers, |pos| {
        batch.run_job(job_indices[pos])
    }) {
        Ok(outcomes) => outcomes,
        Err(err) => {
            eprintln!(
                "uvr-hle-d3d12x: parallel pipeline compile spawn failed, running sequentially: {err}"
            );
            job_indices
                .into_iter()
                .map(|job_idx| batch.run_job(job_idx))
                .collect()
        }
    }
}

#[cfg(test)]
#[path = "tests_pso_resolve_batch.rs"]
mod tests;
