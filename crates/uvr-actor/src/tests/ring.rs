// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::sync::{lock_unpoisoned, wait_unpoisoned};
use crate::{DrainPushError, DrainQueue, OnceInit, SpscRing};

use super::non_zero;

struct DropCounter {
    drops: Arc<AtomicUsize>,
}

impl Drop for DropCounter {
    fn drop(&mut self) {
        let prev = self.drops.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
    }
}

struct TurnSignal {
    epoch: Mutex<u64>,
    cv: Condvar,
}

impl TurnSignal {
    fn new() -> Self {
        Self {
            epoch: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn current(&self) -> u64 {
        *lock_unpoisoned(&self.epoch)
    }

    fn notify(&self) {
        let mut guard = lock_unpoisoned(&self.epoch);
        *guard = guard.wrapping_add(1);
        drop(guard);
        self.cv.notify_all();
    }

    fn wait_since(&self, seen: u64) {
        let mut guard = lock_unpoisoned(&self.epoch);
        while *guard == seen {
            guard = wait_unpoisoned(&self.cv, guard);
        }
    }
}

#[test]
fn spsc_ring_bounds_single_snapshot_drain_and_drop() {
    let (mut producer, mut consumer) = SpscRing::<u64>::new(non_zero(3)).split();
    assert_eq!(producer.capacity(), 3);
    assert_eq!(consumer.capacity(), 3);
    assert!(producer.is_empty());
    assert!(consumer.is_empty());

    assert_eq!(producer.push(10), Ok(()));
    assert_eq!(producer.push(20), Ok(()));
    assert_eq!(producer.push(30), Ok(()));
    assert!(producer.is_full());
    assert_eq!(producer.push(40), Err(40));

    let mut out = Vec::new();
    let drained = consumer.drain(|item| {
        out.push(item);
        if item == 10 {
            assert_eq!(producer.push(40), Ok(()));
        }
    });
    assert_eq!(drained, 3);
    assert_eq!(out, vec![10, 20, 30]);
    assert_eq!(consumer.pop(), Some(40));
    assert!(consumer.is_empty());
    assert_eq!(consumer.pop(), None);

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let (mut drop_tx, mut drop_rx) = SpscRing::<DropCounter>::channel(non_zero(4));
        for _ in 0..3 {
            assert!(
                drop_tx
                    .push(DropCounter {
                        drops: Arc::clone(&drops),
                    })
                    .is_ok()
            );
        }
        assert!(drop_rx.pop().is_some());
        assert_eq!(drops.load(Ordering::Acquire), 1);
    }
    assert_eq!(drops.load(Ordering::Acquire), 3);
}

#[test]
fn spsc_ring_concurrent_producer_consumer_fifo_stress() {
    let (mut producer, mut consumer) = SpscRing::<u64>::channel(non_zero(7));
    let total = 20_000_u64;
    let progress = Arc::new(TurnSignal::new());

    thread::scope(|scope| {
        let prod_signal = Arc::clone(&progress);
        let prod_handle = scope.spawn(move || {
            let mut next = 0_u64;
            while next < total {
                let epoch = prod_signal.current();
                if producer.push(next).is_ok() {
                    next += 1;
                    prod_signal.notify();
                } else {
                    prod_signal.wait_since(epoch);
                }
            }
        });

        let mut received = 0_u64;
        while received < total {
            let epoch = progress.current();
            if let Some(value) = consumer.pop() {
                assert_eq!(value, received);
                received += 1;
                progress.notify();
            } else {
                progress.wait_since(epoch);
            }
        }

        assert!(prod_handle.join().is_ok());
    });
}

#[test]
fn drain_queue_single_capacity_and_drop_remaining() {
    let (one_tx, mut one_rx) = DrainQueue::<u32>::channel(non_zero(1));
    assert_eq!(one_tx.push(1), Ok(()));
    assert_eq!(one_tx.push(2), Err(DrainPushError::Full(2)));
    let mut single_batch = Vec::new();
    assert_eq!(one_rx.drain(|v| single_batch.push(v)), 1);
    assert_eq!(single_batch, vec![1]);
    assert_eq!(one_tx.try_push(3), Ok(()));
    assert_eq!(one_rx.try_drain(|v| single_batch.push(v)), Some(1));
    assert_eq!(single_batch, vec![1, 3]);

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let (drop_tx, mut drop_rx) = DrainQueue::<DropCounter>::channel(non_zero(4));
        for _ in 0..3 {
            assert!(
                drop_tx
                    .push(DropCounter {
                        drops: Arc::clone(&drops),
                    })
                    .is_ok()
            );
        }
        let mut drained_one = 0_usize;
        let count = drop_rx.drain(|item| {
            drop(item);
            drained_one += 1;
        });
        assert_eq!(count, 3);
        assert_eq!(drained_one, 3);
        assert_eq!(drops.load(Ordering::Acquire), 3);

        for _ in 0..2 {
            assert!(
                drop_tx
                    .push(DropCounter {
                        drops: Arc::clone(&drops),
                    })
                    .is_ok()
            );
        }
    }
    assert_eq!(drops.load(Ordering::Acquire), 5);
}

#[test]
fn drain_queue_multi_producer_exercises_drain_and_try_drain() {
    let (sender, mut receiver) = DrainQueue::<u64>::new(non_zero(64)).split();
    assert_eq!(sender.capacity(), 64);
    assert_eq!(receiver.capacity(), 64);

    let producer_count = 4_u64;
    let items_per_producer = 1_500_u64;
    let total_items = usize::try_from(producer_count * items_per_producer).unwrap_or(0);
    let progress = Arc::new(TurnSignal::new());

    let mut collected = Vec::with_capacity(total_items);
    let mut drained_via_try = 0_usize;
    let mut drained_via_drain = 0_usize;

    thread::scope(|scope| {
        let mut producers = Vec::new();
        for id in 0..producer_count {
            let tx = sender.clone();
            let signal = Arc::clone(&progress);
            producers.push(scope.spawn(move || {
                let mut sent = 0_u64;
                while sent < items_per_producer {
                    let epoch = signal.current();
                    let value = id * items_per_producer + sent;
                    let pushed = if sent.is_multiple_of(2) {
                        tx.push(value)
                    } else {
                        tx.try_push(value)
                    };
                    if pushed.is_ok() {
                        sent += 1;
                        signal.notify();
                    } else {
                        signal.wait_since(epoch);
                    }
                }
            }));
        }

        let mut use_try = true;
        while collected.len() < total_items {
            let epoch = progress.current();
            let count = if use_try {
                match receiver.try_drain(|item| collected.push(item)) {
                    Some(n) => {
                        drained_via_try += n;
                        n
                    }
                    None => 0,
                }
            } else {
                let n = receiver.drain(|item| collected.push(item));
                drained_via_drain += n;
                n
            };
            use_try = !use_try;
            if count > 0 {
                assert!(count <= 64);
                progress.notify();
            } else {
                progress.wait_since(epoch);
            }
        }

        for handle in producers {
            assert!(handle.join().is_ok());
        }
    });

    assert!(drained_via_try > 0);
    assert!(drained_via_drain > 0);
    collected.sort_unstable();
    let expected: Vec<u64> = (0..(producer_count * items_per_producer)).collect();
    assert_eq!(collected, expected);
}

#[test]
fn drain_queue_distinguishes_full_from_disconnected_receiver() {
    let (tx, rx) = DrainQueue::<u32>::channel(non_zero(1));
    assert_eq!(tx.push(10), Ok(()));
    assert_eq!(tx.push(20), Err(DrainPushError::Full(20)));
    assert_eq!(tx.try_push(21), Err(DrainPushError::Full(21)));

    drop(rx);
    assert_eq!(tx.push(30), Err(DrainPushError::Disconnected(30)));
    assert_eq!(tx.try_push(31), Err(DrainPushError::Disconnected(31)));

    let (empty_tx, empty_rx) = DrainQueue::<u32>::channel(non_zero(2));
    drop(empty_rx);
    assert_eq!(empty_tx.push(40), Err(DrainPushError::Disconnected(40)));
    assert_eq!(empty_tx.try_push(41), Err(DrainPushError::Disconnected(41)));
}

#[test]
fn once_init_get_or_try_init_retries_after_failure() {
    let cell: OnceInit<u32> = OnceInit::new();
    let first: Result<&u32, &'static str> = cell.get_or_try_init(|| Err("transient"));
    assert_eq!(first, Err("transient"));
    assert_eq!(cell.get(), None);

    let second: Result<&u32, &'static str> = cell.get_or_try_init(|| Ok(42));
    assert_eq!(second, Ok(&42));
    assert_eq!(cell.get(), Some(&42));

    let third: Result<&u32, &'static str> = cell.get_or_try_init(|| Err("should not run"));
    assert_eq!(third, Ok(&42));
}
