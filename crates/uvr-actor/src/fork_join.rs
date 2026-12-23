// SPDX-License-Identifier: MIT

use std::io;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::affinity::host_parallelism;
use crate::error::SpawnError;
use crate::fork_join_workers::run_lanes;
use crate::sync::lock_unpoisoned;

#[must_use]
pub fn default_parallelism() -> NonZeroUsize {
    host_parallelism()
}

fn in_index_order<R>(mut indexed_results: Vec<(usize, R)>) -> Vec<R> {
    indexed_results.sort_unstable_by_key(|&(index, _)| index);
    indexed_results
        .into_iter()
        .map(|(_, value)| value)
        .collect()
}

pub fn fork_join<A, B, FA, FB>(left: FA, right: FB) -> Result<(A, B), SpawnError>
where
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B,
    A: Send,
{
    let left_job = Mutex::new(Some(left));
    let left_value = Mutex::new(None);
    let run_left = |_lane: usize| {
        let job = lock_unpoisoned(&left_job).take();
        if let Some(job) = job {
            let value = job();
            *lock_unpoisoned(&left_value) = Some(value);
        }
    };
    let right_value = run_lanes(1, &run_left, |dispatch| {
        if let Some(err) = dispatch.refusal {
            eprintln!("uvr-actor: fork_join spawn failed, running serially: {err}");
            run_left(0);
        }
        right()
    });
    let left_value = lock_unpoisoned(&left_value).take();
    left_value
        .map(|left_value| (left_value, right_value))
        .ok_or_else(|| SpawnError::ThreadSpawn {
            source: io::Error::other("fork_join worker dropped its job"),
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
    let run_bucket = |bucket: Vec<(usize, T)>| -> Vec<(usize, R)> {
        bucket
            .into_iter()
            .map(|(index, item)| (index, operation(item)))
            .collect()
    };

    let mut buckets = buckets.into_iter();
    let local_bucket = buckets.next().unwrap_or_default();
    let remote_buckets: Vec<Mutex<Vec<(usize, T)>>> = buckets.map(Mutex::new).collect();
    let remote_results = Mutex::new(Vec::new());
    let run_remote = |lane: usize| {
        let bucket = std::mem::take(&mut *lock_unpoisoned(&remote_buckets[lane]));
        let mut part = run_bucket(bucket);
        lock_unpoisoned(&remote_results).append(&mut part);
    };
    let mut combined = run_lanes(remote_buckets.len(), &run_remote, |dispatch| {
        dispatch
            .refusal
            .map_or_else(|| Ok(run_bucket(local_bucket)), Err)
    })?;
    combined.append(&mut lock_unpoisoned(&remote_results));
    Ok(in_index_order(combined))
}

fn drain_indexed<R, F>(cursor: &AtomicUsize, count: usize, op: &F) -> Vec<(usize, R)>
where
    F: Fn(usize) -> R,
{
    let mut local = Vec::new();
    loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= count {
            break;
        }
        local.push((idx, op(idx)));
    }
    local
}

pub fn fork_join_indexed<R, F>(
    count: usize,
    worker_count: NonZeroUsize,
    operation: F,
) -> Result<Vec<R>, SpawnError>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if count == 0 {
        return Ok(Vec::new());
    }
    let lane_count = worker_count.get().min(count);
    if lane_count <= 1 {
        return Ok((0..count).map(operation).collect());
    }

    let next_index = AtomicUsize::new(0);
    let remote_results = Mutex::new(Vec::new());
    let drain_remote = |_lane: usize| {
        let mut part = drain_indexed(&next_index, count, &operation);
        lock_unpoisoned(&remote_results).append(&mut part);
    };
    let mut combined = run_lanes(lane_count - 1, &drain_remote, |dispatch| {
        if let Some(err) = dispatch.refusal {
            eprintln!(
                "uvr-actor: fork_join_indexed helper spawn failed ({} of {lane_count} lanes active): {err}",
                dispatch.helper_lanes + 1,
            );
        }
        drain_indexed(&next_index, count, &operation)
    });
    combined.append(&mut lock_unpoisoned(&remote_results));
    Ok(in_index_order(combined))
}
