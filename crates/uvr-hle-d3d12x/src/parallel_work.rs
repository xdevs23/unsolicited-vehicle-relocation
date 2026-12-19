// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::D3D12XError;

pub(crate) fn worker_count() -> NonZeroUsize {
    std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

pub(crate) fn run_indexed_parallel<T, R, F>(items: &[T], work: F) -> Result<Vec<R>, D3D12XError>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R, D3D12XError> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = worker_count().get().min(items.len());
    if items.len() <= 1 || workers <= 1 {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(work(item)?);
        }
        return Ok(out);
    }
    let next_idx = AtomicUsize::new(0);
    let mut indexed = Vec::with_capacity(items.len());
    let mut worker_panicked = false;
    let work_ref = &work;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(idx) else {
                        break;
                    };
                    local.push((idx, work_ref(item)));
                }
                local
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(local) => indexed.extend(local),
                Err(_) => worker_panicked = true,
            }
        }
    });
    if worker_panicked {
        return Err(D3D12XError::StatePoisoned);
    }
    indexed.sort_unstable_by_key(|&(idx, _)| idx);
    let mut results = Vec::with_capacity(indexed.len());
    for (_, res) in indexed {
        results.push(res?);
    }
    Ok(results)
}
