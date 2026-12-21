// SPDX-License-Identifier: MIT

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::error::DrainPushError;
use crate::ring::CachePadded;

struct DrainSlot<T> {
    sequence: AtomicUsize,
    value: UnsafeCell<MaybeUninit<T>>,
}

struct DrainShared<T> {
    slots: Box<[DrainSlot<T>]>,
    capacity: usize,
    stride: usize,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
    receiver_closed: AtomicBool,
}

// SAFETY: UnsafeCell is required for lock-free MPSC slot storage; safe Mutex-based queues
// require locking or try_lock polling on the drain side. DrainShared only transfers T across
// threads when T: Send, and per-slot sequence numbers enforce exclusive ownership between
// the claiming producer and the single consumer.
unsafe impl<T: Send> Send for DrainShared<T> {}

// SAFETY: UnsafeCell is required for wait-free zero-allocation draining without locks.
// Multiple DrainSenders coordinate via CAS on enqueue_pos so at most one producer claims
// each (slot, generation) pair, and the single DrainReceiver only reads slots whose
// sequence was published with Release ordering by the claiming producer.
unsafe impl<T: Send> Sync for DrainShared<T> {}

impl<T> Drop for DrainShared<T> {
    fn drop(&mut self) {
        let mut pos = *self.dequeue_pos.0.get_mut();
        let cap = self.capacity;
        for _ in 0..cap {
            let slot = &mut self.slots[pos % cap];
            let expected_full = pos.wrapping_mul(2).wrapping_add(1);
            if *slot.sequence.get_mut() == expected_full {
                // SAFETY: Unavoidable because MaybeUninit<T> does not automatically drop
                // initialized entries. Drop holds exclusive &mut self after all senders and
                // the receiver have dropped, and sequence == pos * 2 + 1 holds iff a producer
                // initialized this slot and the consumer never read it.
                unsafe {
                    slot.value.get_mut().assume_init_drop();
                }
                *slot.sequence.get_mut() = pos.wrapping_add(cap).wrapping_mul(2);
                pos = pos.wrapping_add(1);
            } else {
                break;
            }
        }
    }
}

pub struct DrainQueue<T> {
    sender: DrainSender<T>,
    receiver: DrainReceiver<T>,
}

impl<T> DrainQueue<T> {
    #[must_use]
    pub fn new(capacity: NonZeroUsize) -> Self {
        let cap = capacity.get();
        let Some(stride) = cap.checked_mul(2) else {
            panic!("drain queue capacity exceeds addressable range");
        };
        assert!(
            cap <= usize::MAX / 4,
            "drain queue capacity exceeds addressable range"
        );
        let mut slots = Vec::with_capacity(cap);
        for index in 0..cap {
            slots.push(DrainSlot {
                sequence: AtomicUsize::new(index.wrapping_mul(2)),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        let shared = Arc::new(DrainShared {
            slots: slots.into_boxed_slice(),
            capacity: cap,
            stride,
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
            receiver_closed: AtomicBool::new(false),
        });
        let sender = DrainSender {
            shared: Arc::clone(&shared),
        };
        let receiver = DrainReceiver {
            shared,
            dequeue_pos: 0,
            not_sync: PhantomData,
        };
        Self { sender, receiver }
    }

    #[must_use]
    pub fn split(self) -> (DrainSender<T>, DrainReceiver<T>) {
        (self.sender, self.receiver)
    }

    #[must_use]
    pub fn channel(capacity: NonZeroUsize) -> (DrainSender<T>, DrainReceiver<T>) {
        Self::new(capacity).split()
    }
}

pub struct DrainSender<T> {
    shared: Arc<DrainShared<T>>,
}

impl<T> Clone for DrainSender<T> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> DrainSender<T> {
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    fn push_error(&self, value: T) -> DrainPushError<T> {
        if self.shared.receiver_closed.load(Ordering::Acquire) {
            DrainPushError::Disconnected(value)
        } else {
            DrainPushError::Full(value)
        }
    }

    pub fn push(&self, value: T) -> Result<(), DrainPushError<T>> {
        let cap = self.shared.capacity;
        let stride = self.shared.stride;
        let mut pos = self.shared.enqueue_pos.0.load(Ordering::Relaxed);
        loop {
            if self.shared.receiver_closed.load(Ordering::Acquire) {
                return Err(DrainPushError::Disconnected(value));
            }
            let slot = &self.shared.slots[pos % cap];
            let expected = pos.wrapping_mul(2);
            let seq = slot.sequence.load(Ordering::Acquire);
            if seq == expected {
                match self.shared.enqueue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: Unavoidable for lock-free zero-allocation MPSC enqueue;
                        // safe Mutex queues block producers and consumers. Winning the CAS
                        // on enqueue_pos while slot.sequence == pos * 2 (loaded Acquire)
                        // gives exclusive write access until sequence is stored Release below.
                        unsafe {
                            std::ptr::write((*slot.value.get()).as_mut_ptr(), value);
                        }
                        slot.sequence
                            .store(expected.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(next_pos) => pos = next_pos,
                }
            } else if expected.wrapping_sub(seq) <= stride {
                return Err(self.push_error(value));
            } else {
                pos = self.shared.enqueue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    pub fn try_push(&self, value: T) -> Result<(), DrainPushError<T>> {
        if self.shared.receiver_closed.load(Ordering::Acquire) {
            return Err(DrainPushError::Disconnected(value));
        }
        let cap = self.shared.capacity;
        let pos = self.shared.enqueue_pos.0.load(Ordering::Relaxed);
        let slot = &self.shared.slots[pos % cap];
        let expected = pos.wrapping_mul(2);
        let seq = slot.sequence.load(Ordering::Acquire);
        if seq != expected {
            return Err(self.push_error(value));
        }
        if self
            .shared
            .enqueue_pos
            .0
            .compare_exchange(
                pos,
                pos.wrapping_add(1),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return Err(self.push_error(value));
        }
        // SAFETY: Unavoidable for wait-free zero-allocation MPSC enqueue without locks.
        // Winning the strong CAS on enqueue_pos while slot.sequence == pos * 2 (loaded
        // Acquire) guarantees exclusive access to this slot until sequence is stored Release.
        unsafe {
            std::ptr::write((*slot.value.get()).as_mut_ptr(), value);
        }
        slot.sequence
            .store(expected.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

pub struct DrainReceiver<T> {
    shared: Arc<DrainShared<T>>,
    dequeue_pos: usize,
    not_sync: PhantomData<UnsafeCell<()>>,
}

impl<T> DrainReceiver<T> {
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    pub fn drain<F>(&mut self, mut visit: F) -> usize
    where
        F: FnMut(T),
    {
        let cap = self.shared.capacity;
        let mut pos = self.dequeue_pos;
        let mut count = 0;
        while count < cap {
            let slot = &self.shared.slots[pos % cap];
            let expected_full = pos.wrapping_mul(2).wrapping_add(1);
            let seq = slot.sequence.load(Ordering::Acquire);
            if seq != expected_full {
                break;
            }
            // SAFETY: Unavoidable for wait-free zero-allocation MPSC draining without locks.
            // DrainReceiver is !Sync and requires &mut self, and seq == pos * 2 + 1 (loaded
            // Acquire) guarantees the claiming producer finished writing slot.value with
            // Release ordering; updating dequeue_pos and slot.sequence before calling `visit`
            // prevents double-drop if `visit` unwinds.
            let value = unsafe { (*slot.value.get()).assume_init_read() };
            let next_pos = pos.wrapping_add(1);
            self.dequeue_pos = next_pos;
            self.shared.dequeue_pos.0.store(next_pos, Ordering::Relaxed);
            slot.sequence
                .store(pos.wrapping_add(cap).wrapping_mul(2), Ordering::Release);
            pos = next_pos;
            count += 1;
            visit(value);
        }
        count
    }

    pub fn try_drain<F>(&mut self, visit: F) -> Option<usize>
    where
        F: FnMut(T),
    {
        Some(self.drain(visit))
    }
}

impl<T> Drop for DrainReceiver<T> {
    fn drop(&mut self) {
        self.shared.receiver_closed.store(true, Ordering::Release);
    }
}
