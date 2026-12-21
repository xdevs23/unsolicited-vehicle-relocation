// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::panic;
use std::thread;

use crate::error::SpawnError;

#[must_use]
pub fn default_parallelism() -> NonZeroUsize {
    thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

pub fn fork_join<A, B, FA, FB>(left: FA, right: FB) -> Result<(A, B), SpawnError>
where
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B,
    A: Send,
{
    thread::scope(|scope| {
        let left_handle = thread::Builder::new()
            .spawn_scoped(scope, left)
            .map_err(|source| SpawnError::ThreadSpawn { source })?;
        let right_value = right();
        match left_handle.join() {
            Ok(left_value) => Ok((left_value, right_value)),
            Err(payload) => panic::resume_unwind(payload),
        }
    })
}

pub fn fork_join_all<T, R, F>(
    items: Vec<T>,
    worker_count: NonZeroUsize,
    operation: F,
) -> Result<Vec<R>, SpawnError>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let lane_count = worker_count.get().min(items.len());
    if lane_count <= 1 {
        return Ok(items.into_iter().map(operation).collect());
    }

    let mut buckets: Vec<Vec<(usize, T)>> = (0..lane_count).map(|_| Vec::new()).collect();
    for (index, item) in items.into_iter().enumerate() {
        buckets[index % lane_count].push((index, item));
    }

    let mut bucket_iter = buckets.into_iter();
    let local_bucket = bucket_iter.next().unwrap_or_default();
    let remote_buckets: Vec<Vec<(usize, T)>> = bucket_iter.collect();

    let mut indexed_results: Vec<(usize, R)> = thread::scope(|scope| {
        let op = &operation;
        let mut handles = Vec::with_capacity(remote_buckets.len());
        for bucket in remote_buckets {
            let handle = thread::Builder::new()
                .spawn_scoped(scope, move || {
                    bucket
                        .into_iter()
                        .map(|(index, item)| (index, op(item)))
                        .collect::<Vec<(usize, R)>>()
                })
                .map_err(|source| SpawnError::ThreadSpawn { source })?;
            handles.push(handle);
        }

        let mut combined: Vec<(usize, R)> = local_bucket
            .into_iter()
            .map(|(index, item)| (index, op(item)))
            .collect();

        for handle in handles {
            match handle.join() {
                Ok(mut part) => combined.append(&mut part),
                Err(payload) => panic::resume_unwind(payload),
            }
        }
        Ok(combined)
    })?;

    indexed_results.sort_by_key(|(index, _)| *index);
    Ok(indexed_results
        .into_iter()
        .map(|(_, value)| value)
        .collect())
}
