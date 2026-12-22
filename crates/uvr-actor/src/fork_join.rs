// SPDX-License-Identifier: MIT

use std::io;
use std::num::NonZeroUsize;
use std::panic;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use crate::affinity::{host_parallelism, restore_host_affinity};
use crate::error::SpawnError;

#[must_use]
pub fn default_parallelism() -> NonZeroUsize {
    host_parallelism()
}

pub fn fork_join<A, B, FA, FB>(left: FA, right: FB) -> Result<(A, B), SpawnError>
where
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B,
    A: Send,
{
    thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel::<FA>(1);
        match thread::Builder::new().spawn_scoped(scope, move || {
            restore_host_affinity();
            rx.recv().map(|job| job())
        }) {
            Ok(left_handle) => {
                let unsent = match tx.send(left) {
                    Ok(()) => None,
                    Err(mpsc::SendError(job)) => Some(job),
                };
                let right_value = right();
                match left_handle.join() {
                    Ok(Ok(left_value)) => Ok((left_value, right_value)),
                    Ok(Err(_)) => match unsent {
                        Some(job) => Ok((job(), right_value)),
                        None => Err(SpawnError::ThreadSpawn {
                            source: io::Error::other("fork_join worker dropped job channel"),
                        }),
                    },
                    Err(payload) => panic::resume_unwind(payload),
                }
            }
            Err(err) => {
                drop(tx);
                eprintln!("uvr-actor: fork_join spawn failed, running serially: {err}");
                let left_value = left();
                let right_value = right();
                Ok((left_value, right_value))
            }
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
                    restore_host_affinity();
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
    let mut indexed_results: Vec<(usize, R)> = thread::scope(|scope| {
        let op = &operation;
        let cursor = &next_index;
        let mut handles = Vec::with_capacity(lane_count - 1);
        for _ in 1..lane_count {
            match thread::Builder::new().spawn_scoped(scope, move || {
                restore_host_affinity();
                drain_indexed(cursor, count, op)
            }) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    eprintln!(
                        "uvr-actor: fork_join_indexed helper spawn failed ({} of {} lanes active): {err}",
                        handles.len() + 1,
                        lane_count,
                    );
                    break;
                }
            }
        }

        let mut combined = drain_indexed(cursor, count, op);
        for handle in handles {
            match handle.join() {
                Ok(mut part) => combined.append(&mut part),
                Err(payload) => panic::resume_unwind(payload),
            }
        }
        combined
    });

    indexed_results.sort_by_key(|(index, _)| *index);
    Ok(indexed_results
        .into_iter()
        .map(|(_, value)| value)
        .collect())
}
