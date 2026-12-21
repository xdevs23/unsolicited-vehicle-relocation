// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;

use uvr_actor::{default_parallelism, fork_join_all};

use crate::error::D3D12XError;

pub(crate) fn worker_count() -> NonZeroUsize {
    default_parallelism()
}

pub(crate) fn run_indexed_parallel<T, R, F>(items: &[T], work: F) -> Result<Vec<R>, D3D12XError>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R, D3D12XError> + Sync,
{
    run_indexed_parallel_with_workers(items, worker_count(), work)
}

pub(crate) fn run_indexed_parallel_with_workers<T, R, F>(
    items: &[T],
    workers: NonZeroUsize,
    work: F,
) -> Result<Vec<R>, D3D12XError>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R, D3D12XError> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if items.len() <= 1 || workers.get() <= 1 {
        return items.iter().map(work).collect();
    }
    let refs: Vec<&T> = items.iter().collect();
    match fork_join_all(refs, workers, &work) {
        Ok(results) => results.into_iter().collect(),
        Err(_) => items.iter().map(work).collect(),
    }
}
