// SPDX-License-Identifier: MIT

use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use crate::{
    GUEST_CLOCK_EPOCH_SLOTS, GUEST_CLOCK_TICKS_PER_MILLISECOND, GuestClockBlock,
    GuestClockEpochSlot, GuestClockRegisterArgs, GuestClockStall,
};

const GRACE: u64 = 500_000;

#[test]
fn shared_layout_is_fixed() {
    assert_eq!(GUEST_CLOCK_EPOCH_SLOTS, 4);
    assert_eq!(size_of::<GuestClockEpochSlot>(), 32);
    assert_eq!(align_of::<GuestClockEpochSlot>(), 8);
    assert_eq!(offset_of!(GuestClockEpochSlot, slot_gen), 0);
    assert_eq!(offset_of!(GuestClockEpochSlot, base_raw), 8);
    assert_eq!(offset_of!(GuestClockEpochSlot, base_guest), 16);
    assert_eq!(offset_of!(GuestClockEpochSlot, stall_active), 24);
    assert_eq!(offset_of!(GuestClockEpochSlot, reserved), 28);

    assert_eq!(size_of::<GuestClockBlock>(), 192);
    assert_eq!(align_of::<GuestClockBlock>(), 64);
    assert_eq!(offset_of!(GuestClockBlock, active_gen), 0);
    assert_eq!(offset_of!(GuestClockBlock, last_guest), 8);
    assert_eq!(offset_of!(GuestClockBlock, scope_depth), 16);
    assert_eq!(offset_of!(GuestClockBlock, writer_lock), 20);
    assert_eq!(offset_of!(GuestClockBlock, slots), 24);

    assert_eq!(size_of::<GuestClockRegisterArgs>(), 16);
    assert_eq!(offset_of!(GuestClockRegisterArgs, block_ptr), 0);
    assert_eq!(offset_of!(GuestClockRegisterArgs, dilation_enabled), 8);
    assert_eq!(offset_of!(GuestClockRegisterArgs, status), 12);
}

#[test]
fn unstalled_clock_is_the_raw_clock() {
    let block = GuestClockBlock::new();
    for raw in [0, 1, GRACE, 100 * GRACE, u64::MAX] {
        assert_eq!(block.read_guest_ticks(|| raw), raw);
    }
}

#[test]
fn stall_runs_at_full_speed_through_the_grace_period_then_at_a_sixteenth() {
    let block = GuestClockBlock::new();
    let start = 7_000_003;
    assert_eq!(block.enter_stall(|| start), Some(start));
    assert_eq!(block.read_guest_ticks(|| start - 1), start);
    for (elapsed, guest_elapsed) in [
        (0, 0),
        (1, 1),
        (GRACE - 1, GRACE - 1),
        (GRACE, GRACE),
        (GRACE + 15, GRACE),
        (GRACE + 16, GRACE + 1),
        (GRACE + 1_600_000, GRACE + 100_000),
    ] {
        assert_eq!(
            block.read_guest_ticks(|| start + elapsed),
            start + guest_elapsed
        );
    }
    assert_eq!(
        block.read_guest_ticks(|| start - 1),
        start + GRACE + 100_000
    );
}

#[test]
fn stall_shorter_than_the_grace_period_leaves_no_trace() {
    let block = GuestClockBlock::new();
    assert_eq!(block.enter_stall(|| 1_000), Some(1_000));
    assert_eq!(
        block.exit_stall(|| 1_000 + GRACE),
        Some(GuestClockStall {
            elapsed_ticks: GRACE,
            withheld_ticks: 0,
        })
    );
    assert_eq!(block.read_guest_ticks(|| 9_000_000), 9_000_000);
}

#[test]
fn withheld_time_is_exact_and_never_paid_back() {
    let block = GuestClockBlock::new();
    let mut raw = 1_000;
    let mut withheld_total = 0;
    for overrun in [16_000, 17, 1_600_000] {
        assert_eq!(block.enter_stall(|| raw), Some(raw));
        raw += GRACE + overrun;
        let before_exit = block.read_guest_ticks(|| raw);
        let withheld = overrun - overrun / 16;
        assert_eq!(
            block.exit_stall(|| raw),
            Some(GuestClockStall {
                elapsed_ticks: GRACE + overrun,
                withheld_ticks: withheld,
            })
        );
        withheld_total += withheld;
        assert_eq!(block.read_guest_ticks(|| raw), before_exit);
        assert_eq!(block.read_guest_ticks(|| raw), raw - withheld_total);
        raw += 123_456;
        assert_eq!(block.read_guest_ticks(|| raw), raw - withheld_total);
    }
}

#[test]
fn overlapping_scopes_form_one_stall_with_one_grace_period() {
    let block = GuestClockBlock::new();
    let unsampled = || panic!("only the outermost scope reads the clock");
    assert_eq!(block.enter_stall(|| 0), Some(0));
    assert_eq!(block.enter_stall(unsampled), None);
    assert_eq!(block.scope_depth.load(Ordering::Relaxed), 2);
    assert_eq!(block.exit_stall(unsampled), None);
    assert!(block.is_stall_active());
    assert_eq!(block.read_guest_ticks(|| GRACE + 160), GRACE + 10);
    assert_eq!(
        block.exit_stall(|| GRACE + 160),
        Some(GuestClockStall {
            elapsed_ticks: GRACE + 160,
            withheld_ticks: 150,
        })
    );
    assert!(!block.is_stall_active());
    assert_eq!(block.exit_stall(unsampled), None);
    assert_eq!(block.scope_depth.load(Ordering::Relaxed), 0);
    assert_eq!(block.read_guest_ticks(|| GRACE + 161), GRACE + 11);
}

#[test]
fn reader_remains_wait_free_when_writer_is_suspended_mid_update() {
    let block = GuestClockBlock::new();
    let start = 5_000_000;
    assert_eq!(block.enter_stall(|| start), Some(start));
    assert_eq!(
        block.read_guest_ticks(|| start + GRACE + 320),
        start + GRACE + 20
    );

    block.writer_lock.store(1, Ordering::Release);
    let next_slot = &block.slots[2];
    next_slot.slot_gen.store(2, Ordering::Release);
    next_slot.base_raw.store(u64::MAX, Ordering::Relaxed);
    next_slot.base_guest.store(0, Ordering::Relaxed);
    next_slot.stall_active.store(0, Ordering::Relaxed);

    assert_eq!(
        block.read_guest_ticks(|| start + GRACE + 480),
        start + GRACE + 30
    );
    assert_eq!(
        block.read_guest_ticks(|| start + GRACE + 160),
        start + GRACE + 30
    );
    block.writer_lock.store(0, Ordering::Release);
}

#[derive(Clone, Copy, Default)]
struct StallCounts {
    ended: u32,
    dilated: u32,
}

struct ClockStress {
    block: GuestClockBlock,
    raw_clock: AtomicU64,
    latest_guest: AtomicU64,
    readers_done: AtomicBool,
}

impl ClockStress {
    fn sample_raw_ticks(&self) -> u64 {
        self.raw_clock.fetch_add(40_009, Ordering::SeqCst)
    }

    fn toggle_stalls_until_readers_finish(&self) -> StallCounts {
        let mut counts = StallCounts::default();
        while !self.readers_done.load(Ordering::Acquire) {
            let started = self.block.enter_stall(|| self.sample_raw_ticks());
            assert!(started.is_some() || self.block.scope_depth.load(Ordering::Relaxed) >= 1);
            let dilated_from = self.sample_raw_ticks() + 2 * GRACE;
            while self.sample_raw_ticks() < dilated_from {}
            if let Some(stall) = self.block.exit_stall(|| self.sample_raw_ticks()) {
                counts.ended += 1;
                counts.dilated += u32::from(stall.withheld_ticks > 0);
            }
        }
        counts
    }

    fn count_backward_steps(&self, reads: usize) -> usize {
        let mut backward_steps = 0;
        let mut previous_milliseconds = 0;
        for _ in 0..reads {
            let floor = self.latest_guest.load(Ordering::SeqCst);
            let guest = self.block.read_guest_ticks(|| self.sample_raw_ticks());
            let published = self.latest_guest.fetch_max(guest, Ordering::SeqCst);
            let milliseconds = self.block.read_guest_ticks(|| self.sample_raw_ticks())
                / GUEST_CLOCK_TICKS_PER_MILLISECOND;
            backward_steps += usize::from(
                guest < floor
                    || published < floor
                    || milliseconds < previous_milliseconds
                    || milliseconds < guest / GUEST_CLOCK_TICKS_PER_MILLISECOND,
            );
            previous_milliseconds = milliseconds;
        }
        backward_steps
    }
}

fn joined<T>(handle: thread::ScopedJoinHandle<'_, T>) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

#[test]
fn concurrent_reads_never_step_backwards_across_stall_transitions() {
    const READERS: usize = 6;
    const READS_PER_READER: usize = 20_000;

    let stress = ClockStress {
        block: GuestClockBlock::new(),
        raw_clock: AtomicU64::new(1),
        latest_guest: AtomicU64::new(0),
        readers_done: AtomicBool::new(false),
    };
    let counts = thread::scope(|scope| {
        let writers = [(); 2].map(|()| scope.spawn(|| stress.toggle_stalls_until_readers_finish()));
        let readers =
            [(); READERS].map(|()| scope.spawn(|| stress.count_backward_steps(READS_PER_READER)));
        assert_eq!(readers.map(joined), [0; READERS]);
        stress.readers_done.store(true, Ordering::Release);
        writers.map(joined)
    });

    assert_eq!(stress.block.scope_depth.load(Ordering::Relaxed), 0);
    assert!(!stress.block.is_stall_active());
    assert!(counts.iter().map(|count| count.ended).sum::<u32>() > 100);
    assert!(counts.iter().map(|count| count.dilated).sum::<u32>() > 100);
}
