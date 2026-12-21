// SPDX-License-Identifier: MIT

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

fn ring_distance(head: usize, tail: usize, limit: usize) -> usize {
    if tail >= head {
        tail - head
    } else {
        limit - head + tail
    }
}

struct SpscShared<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    capacity: usize,
    limit: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

// SAFETY: UnsafeCell is required for wait-free zero-lock slot access; per-slot Mutexes
// add lock contention and fail real-time wait-freedom. SpscShared only transfers T across
// threads when T: Send, and the single producer and single consumer never access the same
// slot concurrently because head and tail acquire/release handoffs partition the ring.
unsafe impl<T: Send> Send for SpscShared<T> {}

// SAFETY: UnsafeCell is required for wait-free zero-lock slot access; safe Mutex-based
// slots violate wait-freedom. Concurrent access to SpscShared is restricted to one
// SpscProducer writing slots in [tail, head + capacity) and one SpscConsumer reading
// slots in [head, tail), synchronized by Acquire/Release operations on head and tail.
unsafe impl<T: Send> Sync for SpscShared<T> {}

impl<T> SpscShared<T> {
    fn slot_index(&self, cursor: usize) -> usize {
        if cursor >= self.capacity {
            cursor - self.capacity
        } else {
            cursor
        }
    }

    fn advance(&self, cursor: usize) -> usize {
        let next = cursor + 1;
        if next == self.limit { 0 } else { next }
    }
}

impl<T> Drop for SpscShared<T> {
    fn drop(&mut self) {
        let mut cursor = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        while cursor != tail {
            let slot = self.slot_index(cursor);
            // SAFETY: Unavoidable because MaybeUninit<T> does not drop initialized elements
            // automatically; using Option<T> inside UnsafeCell adds tag overhead and still
            // requires unsafe access. Drop has exclusive &mut self after both producer and
            // consumer are gone, and every slot in [head, tail) was initialized by push and
            // not yet consumed by pop/drain.
            unsafe {
                self.slots[slot].get_mut().assume_init_drop();
            }
            cursor = self.advance(cursor);
        }
    }
}

pub struct SpscRing<T> {
    producer: SpscProducer<T>,
    consumer: SpscConsumer<T>,
}

impl<T> SpscRing<T> {
    #[must_use]
    pub fn new(capacity: NonZeroUsize) -> Self {
        let cap = capacity.get();
        let Some(limit) = cap.checked_mul(2) else {
            panic!("ring capacity exceeds addressable range");
        };
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        let shared = Arc::new(SpscShared {
            slots: slots.into_boxed_slice(),
            capacity: cap,
            limit,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
        });
        let producer = SpscProducer {
            shared: Arc::clone(&shared),
            tail: 0,
            cached_head: 0,
            not_sync: PhantomData,
        };
        let consumer = SpscConsumer {
            shared,
            head: 0,
            cached_tail: 0,
            not_sync: PhantomData,
        };
        Self { producer, consumer }
    }

    #[must_use]
    pub fn split(self) -> (SpscProducer<T>, SpscConsumer<T>) {
        (self.producer, self.consumer)
    }

    #[must_use]
    pub fn channel(capacity: NonZeroUsize) -> (SpscProducer<T>, SpscConsumer<T>) {
        Self::new(capacity).split()
    }
}

pub struct SpscProducer<T> {
    shared: Arc<SpscShared<T>>,
    tail: usize,
    cached_head: usize,
    not_sync: PhantomData<UnsafeCell<()>>,
}

impl<T> SpscProducer<T> {
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        let head = self.shared.head.0.load(Ordering::Acquire);
        ring_distance(head, self.tail, self.shared.limit)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() == self.shared.capacity
    }

    pub fn push(&mut self, value: T) -> Result<(), T> {
        if ring_distance(self.cached_head, self.tail, self.shared.limit) == self.shared.capacity {
            self.cached_head = self.shared.head.0.load(Ordering::Acquire);
            if ring_distance(self.cached_head, self.tail, self.shared.limit) == self.shared.capacity
            {
                return Err(value);
            }
        }
        let slot = self.shared.slot_index(self.tail);
        // SAFETY: Unavoidable for lock-free zero-allocation ring writes; safe Mutex slots
        // introduce blocking locks incompatible with real-time wait-free SPSC queues.
        // SpscProducer is !Sync and requires &mut self, and ring_distance(cached_head, tail)
        // < capacity (synchronized via Acquire load of head) guarantees the consumer has
        // already finished reading and released this slot.
        unsafe {
            std::ptr::write((*self.shared.slots[slot].get()).as_mut_ptr(), value);
        }
        self.tail = self.shared.advance(self.tail);
        self.shared.tail.0.store(self.tail, Ordering::Release);
        Ok(())
    }
}

pub struct SpscConsumer<T> {
    shared: Arc<SpscShared<T>>,
    head: usize,
    cached_tail: usize,
    not_sync: PhantomData<UnsafeCell<()>>,
}

impl<T> SpscConsumer<T> {
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.shared.tail.0.load(Ordering::Acquire);
        ring_distance(self.head, tail, self.shared.limit)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.cached_tail == self.head {
            self.cached_tail = self.shared.tail.0.load(Ordering::Acquire);
            if self.cached_tail == self.head {
                return None;
            }
        }
        let slot = self.shared.slot_index(self.head);
        // SAFETY: Unavoidable for lock-free zero-allocation ring reads; safe Mutex slots
        // introduce blocking locks incompatible with real-time wait-free SPSC queues.
        // SpscConsumer is !Sync and requires &mut self, and head != cached_tail (loaded with
        // Acquire on tail) guarantees the producer initialized this slot with Release ordering
        // and will not overwrite it until head is stored with Release below.
        let value = unsafe { (*self.shared.slots[slot].get()).assume_init_read() };
        self.head = self.shared.advance(self.head);
        self.shared.head.0.store(self.head, Ordering::Release);
        Some(value)
    }

    pub fn drain<F>(&mut self, mut visit: F) -> usize
    where
        F: FnMut(T),
    {
        let tail = self.shared.tail.0.load(Ordering::Acquire);
        self.cached_tail = tail;
        let available = ring_distance(self.head, tail, self.shared.limit);
        let mut count = 0;
        while count < available {
            let slot = self.shared.slot_index(self.head);
            // SAFETY: Unavoidable for wait-free bounded batch draining without locks.
            // The Acquire load of tail above synchronizes-with every producer Release store
            // covering the `available` slots starting at self.head, and advancing/storing
            // head before invoking `visit` prevents double-drop if `visit` unwinds.
            let value = unsafe { (*self.shared.slots[slot].get()).assume_init_read() };
            self.head = self.shared.advance(self.head);
            self.shared.head.0.store(self.head, Ordering::Release);
            count += 1;
            visit(value);
        }
        count
    }
}
