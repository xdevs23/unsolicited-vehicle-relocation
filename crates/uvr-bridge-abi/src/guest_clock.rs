// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

pub const GUEST_CLOCK_TICKS_PER_SECOND: u64 = 10_000_000;
pub const GUEST_CLOCK_TICKS_PER_MILLISECOND: u64 = GUEST_CLOCK_TICKS_PER_SECOND / 1_000;
pub const GUEST_CLOCK_STALL_GRACE_TICKS: u64 = 50 * GUEST_CLOCK_TICKS_PER_MILLISECOND;
pub const GUEST_CLOCK_STALL_SLOWDOWN: u64 = 16;
pub const GUEST_CLOCK_EPOCH_SLOTS: usize = 4;

const MAX_READ_ATTEMPTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GuestClockRegisterArgs {
    pub block_ptr: u64,
    pub dilation_enabled: u32,
    pub status: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestClockStall {
    pub elapsed_ticks: u64,
    pub withheld_ticks: u64,
}

impl GuestClockStall {
    #[must_use]
    pub const fn from_elapsed(elapsed_ticks: u64) -> Self {
        let overrun = elapsed_ticks.saturating_sub(GUEST_CLOCK_STALL_GRACE_TICKS);
        Self {
            elapsed_ticks,
            withheld_ticks: overrun - overrun / GUEST_CLOCK_STALL_SLOWDOWN,
        }
    }

    #[must_use]
    pub const fn guest_ticks(self) -> u64 {
        self.elapsed_ticks - self.withheld_ticks
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestClockSegment {
    pub base_raw: u64,
    pub base_guest: u64,
    pub stall_active: bool,
}

impl GuestClockSegment {
    #[must_use]
    pub const fn guest_ticks_at(self, raw_ticks: u64) -> u64 {
        let elapsed = raw_ticks.saturating_sub(self.base_raw);
        let advanced = if self.stall_active {
            GuestClockStall::from_elapsed(elapsed).guest_ticks()
        } else {
            elapsed
        };
        self.base_guest.saturating_add(advanced)
    }
}

const fn slot_index(epoch: u64) -> usize {
    match epoch & 3 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 3,
    }
}

#[derive(Debug, Default)]
#[repr(C)]
pub struct GuestClockEpochSlot {
    pub slot_gen: AtomicU64,
    pub base_raw: AtomicU64,
    pub base_guest: AtomicU64,
    pub stall_active: AtomicU32,
    pub reserved: AtomicU32,
}

impl GuestClockEpochSlot {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slot_gen: AtomicU64::new(0),
            base_raw: AtomicU64::new(0),
            base_guest: AtomicU64::new(0),
            stall_active: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
        }
    }
}

#[derive(Debug)]
#[repr(C, align(64))]
pub struct GuestClockBlock {
    pub active_gen: AtomicU64,
    pub last_guest: AtomicU64,
    pub scope_depth: AtomicU32,
    pub writer_lock: AtomicU32,
    pub slots: [GuestClockEpochSlot; GUEST_CLOCK_EPOCH_SLOTS],
}

impl Default for GuestClockBlock {
    fn default() -> Self {
        Self::new()
    }
}

struct GuestClockWriteWindow<'a> {
    block: &'a GuestClockBlock,
}

impl<'a> GuestClockWriteWindow<'a> {
    fn open(block: &'a GuestClockBlock) -> Self {
        while block
            .writer_lock
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {}
        Self { block }
    }

    fn current_epoch(&self) -> u64 {
        self.block.active_gen.load(Ordering::Relaxed)
    }

    fn segment(&self) -> GuestClockSegment {
        let epoch = self.current_epoch();
        let slot = &self.block.slots[slot_index(epoch)];
        GuestClockSegment {
            base_raw: slot.base_raw.load(Ordering::Relaxed),
            base_guest: slot.base_guest.load(Ordering::Relaxed),
            stall_active: slot.stall_active.load(Ordering::Relaxed) != 0,
        }
    }

    fn publish(&self, base_raw: u64, previous: GuestClockSegment, stall_active: bool) {
        let base_guest = previous.guest_ticks_at(base_raw);
        let next_epoch = self.current_epoch().wrapping_add(1);
        let slot = &self.block.slots[slot_index(next_epoch)];
        slot.slot_gen.store(next_epoch, Ordering::Release);
        fence(Ordering::SeqCst);
        slot.base_raw.store(base_raw, Ordering::Relaxed);
        slot.base_guest.store(base_guest, Ordering::Relaxed);
        slot.stall_active
            .store(u32::from(stall_active), Ordering::Relaxed);
        self.block.active_gen.store(next_epoch, Ordering::Release);
    }
}

impl Drop for GuestClockWriteWindow<'_> {
    fn drop(&mut self) {
        self.block.writer_lock.store(0, Ordering::Release);
    }
}

fn publish_monotonic_guest(last_guest: &AtomicU64, candidate: u64) -> u64 {
    let mut prev = last_guest.load(Ordering::Acquire);
    while candidate > prev {
        match last_guest.compare_exchange_weak(prev, candidate, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => return candidate,
            Err(observed) => prev = observed,
        }
    }
    prev
}

impl GuestClockBlock {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active_gen: AtomicU64::new(0),
            last_guest: AtomicU64::new(0),
            scope_depth: AtomicU32::new(0),
            writer_lock: AtomicU32::new(0),
            slots: [
                GuestClockEpochSlot::new(),
                GuestClockEpochSlot::new(),
                GuestClockEpochSlot::new(),
                GuestClockEpochSlot::new(),
            ],
        }
    }

    #[must_use]
    pub fn current_segment(&self) -> GuestClockSegment {
        for _ in 0..MAX_READ_ATTEMPTS {
            let epoch = self.active_gen.load(Ordering::Acquire);
            let slot = &self.slots[slot_index(epoch)];
            if slot.slot_gen.load(Ordering::Acquire) != epoch {
                continue;
            }
            let segment = GuestClockSegment {
                base_raw: slot.base_raw.load(Ordering::Relaxed),
                base_guest: slot.base_guest.load(Ordering::Relaxed),
                stall_active: slot.stall_active.load(Ordering::Relaxed) != 0,
            };
            fence(Ordering::Acquire);
            if slot.slot_gen.load(Ordering::Acquire) == epoch
                && self.active_gen.load(Ordering::Acquire) == epoch
            {
                return segment;
            }
        }
        let epoch = self.active_gen.load(Ordering::Acquire);
        let slot = &self.slots[slot_index(epoch)];
        GuestClockSegment {
            base_raw: slot.base_raw.load(Ordering::Relaxed),
            base_guest: slot.base_guest.load(Ordering::Relaxed),
            stall_active: slot.stall_active.load(Ordering::Relaxed) != 0,
        }
    }

    #[must_use]
    pub fn is_stall_active(&self) -> bool {
        self.current_segment().stall_active
    }

    #[must_use]
    pub fn read_guest_ticks(&self, sample_raw_ticks: impl Fn() -> u64) -> u64 {
        for _ in 0..MAX_READ_ATTEMPTS {
            let epoch = self.active_gen.load(Ordering::Acquire);
            let slot = &self.slots[slot_index(epoch)];
            if slot.slot_gen.load(Ordering::Acquire) != epoch {
                continue;
            }
            let segment = GuestClockSegment {
                base_raw: slot.base_raw.load(Ordering::Relaxed),
                base_guest: slot.base_guest.load(Ordering::Relaxed),
                stall_active: slot.stall_active.load(Ordering::Relaxed) != 0,
            };
            let raw_ticks = sample_raw_ticks();
            fence(Ordering::Acquire);
            if slot.slot_gen.load(Ordering::Acquire) == epoch
                && self.active_gen.load(Ordering::Acquire) == epoch
            {
                let candidate = segment.guest_ticks_at(raw_ticks);
                return publish_monotonic_guest(&self.last_guest, candidate);
            }
        }
        self.last_guest.load(Ordering::Acquire)
    }

    pub fn enter_stall(&self, sample_raw_ticks: impl FnOnce() -> u64) -> Option<u64> {
        let window = GuestClockWriteWindow::open(self);
        let depth = self.scope_depth.load(Ordering::Relaxed);
        let started_raw = if depth == 0 {
            let previous = window.segment();
            let base_raw = sample_raw_ticks().max(previous.base_raw);
            window.publish(base_raw, previous, true);
            Some(base_raw)
        } else {
            None
        };
        self.scope_depth
            .store(depth.saturating_add(1), Ordering::Relaxed);
        started_raw
    }

    #[must_use]
    pub fn exit_stall(&self, sample_raw_ticks: impl FnOnce() -> u64) -> Option<GuestClockStall> {
        let window = GuestClockWriteWindow::open(self);
        let remaining = self.scope_depth.load(Ordering::Relaxed).checked_sub(1)?;
        self.scope_depth.store(remaining, Ordering::Relaxed);
        if remaining > 0 {
            return None;
        }
        let previous = window.segment();
        let base_raw = sample_raw_ticks().max(previous.base_raw);
        let stall = GuestClockStall::from_elapsed(base_raw.saturating_sub(previous.base_raw));
        window.publish(base_raw, previous, false);
        Some(stall)
    }
}
