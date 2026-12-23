// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{GfxError, SubmissionTicket};

use crate::memory_select::align_up;

static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);

struct InFlightBatch {
    ticket: SubmissionTicket,
    end_virtual: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotAttempt {
    Reserved { phys_offset: u64 },
    WaitRequired(SubmissionTicket),
    BatchFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RingBatchBuilder {
    ring_id: u64,
    batch_tail: u64,
    pending_head: u64,
    has_items: bool,
}

impl RingBatchBuilder {
    #[must_use]
    pub(crate) const fn ring_id(&self) -> u64 {
        self.ring_id
    }
}

pub struct RingCursor {
    ring_id: u64,
    capacity: u64,
    head: u64,
    tail: u64,
    in_flight: VecDeque<InFlightBatch>,
    high_water_in_flight: u64,
}

impl RingCursor {
    #[must_use]
    pub fn new(capacity: u64) -> Self {
        Self {
            ring_id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            capacity,
            head: 0,
            tail: 0,
            in_flight: VecDeque::new(),
            high_water_in_flight: 0,
        }
    }

    #[must_use]
    pub(crate) const fn ring_id(&self) -> u64 {
        self.ring_id
    }

    #[must_use]
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    #[must_use]
    pub const fn in_flight_bytes(&self) -> u64 {
        self.head.saturating_sub(self.tail)
    }

    #[must_use]
    pub(crate) fn growth_target(
        &self,
        desired_bytes: u64,
        max_capacity: u64,
        grow_when_idle: bool,
    ) -> Option<u64> {
        if self.capacity >= max_capacity {
            return None;
        }
        let in_flight = self.in_flight_bytes();
        if in_flight == 0 {
            return (grow_when_idle && desired_bytes > self.capacity)
                .then(|| desired_bytes.min(max_capacity));
        }
        let wrap_safe_bytes = desired_bytes.saturating_mul(2);
        (self.capacity.saturating_sub(in_flight) < wrap_safe_bytes).then(|| {
            in_flight
                .saturating_add(wrap_safe_bytes)
                .max(self.capacity.saturating_mul(2))
                .min(max_capacity)
        })
    }

    #[must_use]
    pub fn last_ticket(&self) -> Option<SubmissionTicket> {
        self.in_flight.back().map(|batch| batch.ticket)
    }

    pub fn reclaim_completed<F, E>(&mut self, mut is_completed: F) -> Result<(), E>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, E>,
    {
        while let Some(front) = self.in_flight.front() {
            if is_completed(front.ticket)? {
                self.tail = front.end_virtual;
                if self.in_flight.pop_front().is_none() {
                    break;
                }
            } else {
                break;
            }
        }
        if self.in_flight.is_empty() {
            self.tail = self.head;
        }
        Ok(())
    }

    #[must_use]
    pub(crate) const fn begin_batch(&self) -> RingBatchBuilder {
        RingBatchBuilder {
            ring_id: self.ring_id,
            batch_tail: self.tail,
            pending_head: self.head,
            has_items: false,
        }
    }

    pub(crate) fn reserve_in_batch(
        &self,
        batch: &mut RingBatchBuilder,
        len: u64,
        copy_align: u64,
        atom_size: u64,
    ) -> Result<SlotAttempt, GfxError> {
        if batch.ring_id != self.ring_id {
            return Err(GfxError::AllocatorStateCorrupted);
        }
        let aligned_head =
            align_up(batch.pending_head, copy_align).ok_or(GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: Some(self.capacity),
            })?;
        let phys = aligned_head % self.capacity;
        let start_virtual = if phys.saturating_add(len) > self.capacity {
            aligned_head.saturating_add(self.capacity.saturating_sub(phys))
        } else {
            aligned_head
        };
        let effective_tail = if self.in_flight.is_empty() && !batch.has_items {
            start_virtual
        } else {
            batch.batch_tail
        };
        let phys_offset = start_virtual % self.capacity;
        let batch_end = align_up(start_virtual.saturating_add(len), atom_size).ok_or(
            GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: Some(self.capacity),
            },
        )?;

        if batch_end.saturating_sub(effective_tail) <= self.capacity {
            batch.batch_tail = effective_tail;
            batch.pending_head = batch_end;
            batch.has_items = true;
            return Ok(SlotAttempt::Reserved { phys_offset });
        }

        if let Some(oldest) = self.in_flight.front().map(|b| b.ticket) {
            return Ok(SlotAttempt::WaitRequired(oldest));
        }
        if batch.has_items {
            return Ok(SlotAttempt::BatchFull);
        }
        Err(GfxError::OutOfDeviceMemory {
            requested_bytes: len,
            available_bytes: Some(self.capacity),
        })
    }

    pub(crate) fn commit_built_batch(
        &mut self,
        ticket: SubmissionTicket,
        batch: RingBatchBuilder,
    ) -> Result<(), GfxError> {
        if batch.ring_id != self.ring_id {
            return Err(GfxError::AllocatorStateCorrupted);
        }
        if !batch.has_items {
            return Ok(());
        }
        if self.in_flight.is_empty() {
            self.tail = batch.batch_tail;
        }
        self.commit_batch(ticket, batch.pending_head);
        Ok(())
    }

    fn commit_batch(&mut self, ticket: SubmissionTicket, batch_end: u64) {
        self.head = batch_end;
        self.in_flight.push_back(InFlightBatch {
            ticket,
            end_virtual: batch_end,
        });
        let in_flight_now = self.in_flight_bytes();
        self.high_water_in_flight = self.high_water_in_flight.max(in_flight_now);
    }

    pub fn should_retire_on_reclaim(&mut self, atom_size: u64) -> bool {
        let in_flight_bytes = self.in_flight_bytes();
        if in_flight_bytes == 0 {
            return true;
        }
        let floor = self
            .high_water_in_flight
            .max(in_flight_bytes)
            .checked_next_power_of_two()
            .unwrap_or(self.capacity);
        let target = align_up(floor, atom_size).unwrap_or(self.capacity);
        self.high_water_in_flight = in_flight_bytes;
        target < self.capacity
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::{GfxError, QueueRole, SubmissionTicket, TimelinePoint};

    use super::{RingCursor, SlotAttempt};

    fn ticket(raw: u64) -> SubmissionTicket {
        let Some(nz) = NonZeroU64::new(raw) else {
            panic!("test ticket must be non-zero");
        };
        SubmissionTicket {
            role: QueueRole::Transfer,
            point: TimelinePoint::new(nz),
        }
    }

    #[test]
    fn wraps_around_ring_boundary_and_blocks_until_oldest_batch_completes() {
        let mut cursor = RingCursor::new(1024);

        let mut b1 = cursor.begin_batch();
        let Ok(SlotAttempt::Reserved { phys_offset: off1 }) =
            cursor.reserve_in_batch(&mut b1, 600, 64, 64)
        else {
            panic!("first reservation must succeed");
        };
        assert_eq!(off1, 0);
        assert_eq!(cursor.commit_built_batch(ticket(1), b1), Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 640);

        let mut b_wait = cursor.begin_batch();
        let Ok(SlotAttempt::WaitRequired(wait_on)) =
            cursor.reserve_in_batch(&mut b_wait, 512, 64, 64)
        else {
            panic!("wrap-around overlapping active tail must request wait on oldest ticket");
        };
        assert_eq!(wait_on, ticket(1));

        let reclaim_res: Result<(), ()> = cursor.reclaim_completed(|t| Ok(t == ticket(1)));
        assert_eq!(reclaim_res, Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 0);

        let mut b2 = cursor.begin_batch();
        let Ok(SlotAttempt::Reserved { phys_offset: off2 }) =
            cursor.reserve_in_batch(&mut b2, 512, 64, 64)
        else {
            panic!("wrap-around reservation must succeed after oldest batch completes");
        };
        assert_eq!(off2, 0);
        assert_eq!(cursor.commit_built_batch(ticket(2), b2), Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 512);
    }

    #[test]
    fn reclaim_decays_high_water_mark_and_retires_oversized_or_idle_rings() {
        let mut cursor = RingCursor::new(8192);

        let mut b1 = cursor.begin_batch();
        let Ok(SlotAttempt::Reserved { .. }) = cursor.reserve_in_batch(&mut b1, 4096, 64, 64)
        else {
            panic!("first batch must fit");
        };
        assert_eq!(cursor.commit_built_batch(ticket(1), b1), Ok(()));
        let mut b2 = cursor.begin_batch();
        let Ok(SlotAttempt::Reserved { .. }) = cursor.reserve_in_batch(&mut b2, 1024, 64, 64)
        else {
            panic!("second batch must fit");
        };
        assert_eq!(cursor.commit_built_batch(ticket(2), b2), Ok(()));

        let reclaim_one: Result<(), ()> = cursor.reclaim_completed(|t| Ok(t == ticket(1)));
        assert_eq!(reclaim_one, Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 1024);

        assert!(!cursor.should_retire_on_reclaim(64));
        assert!(cursor.should_retire_on_reclaim(64));

        let reclaim_two: Result<(), ()> = cursor.reclaim_completed(|_| Ok(true));
        assert_eq!(reclaim_two, Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 0);
        assert!(cursor.should_retire_on_reclaim(64));
    }

    #[test]
    fn batch_builder_accumulates_slots_reports_batch_full_and_wraps_after_reclaim() {
        let mut cursor = RingCursor::new(1024);
        let mut batch = cursor.begin_batch();

        assert_eq!(
            cursor.reserve_in_batch(&mut batch, 400, 64, 64),
            Ok(SlotAttempt::Reserved { phys_offset: 0 })
        );
        assert_eq!(
            cursor.reserve_in_batch(&mut batch, 400, 64, 64),
            Ok(SlotAttempt::Reserved { phys_offset: 448 })
        );
        assert_eq!(
            cursor.reserve_in_batch(&mut batch, 400, 64, 64),
            Ok(SlotAttempt::BatchFull)
        );

        assert_eq!(cursor.commit_built_batch(ticket(1), batch), Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 896);

        let mut next = cursor.begin_batch();
        assert_eq!(
            cursor.reserve_in_batch(&mut next, 400, 64, 64),
            Ok(SlotAttempt::WaitRequired(ticket(1)))
        );

        let reclaimed: Result<(), ()> = cursor.reclaim_completed(|t| Ok(t == ticket(1)));
        assert_eq!(reclaimed, Ok(()));

        let mut after = cursor.begin_batch();
        assert_eq!(
            cursor.reserve_in_batch(&mut after, 400, 64, 64),
            Ok(SlotAttempt::Reserved { phys_offset: 0 })
        );
        assert_eq!(cursor.commit_built_batch(ticket(2), after), Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 448);
    }

    #[test]
    fn rejects_batch_builder_from_retired_or_different_ring() {
        let old_ring = RingCursor::new(1024);
        let mut new_ring = RingCursor::new(1024);

        let mut stale_batch = old_ring.begin_batch();
        assert_eq!(
            old_ring.reserve_in_batch(&mut stale_batch, 128, 64, 64),
            Ok(SlotAttempt::Reserved { phys_offset: 0 })
        );
        assert_eq!(
            new_ring.reserve_in_batch(&mut stale_batch, 128, 64, 64),
            Err(GfxError::AllocatorStateCorrupted)
        );
        assert_eq!(
            new_ring.commit_built_batch(ticket(1), stale_batch),
            Err(GfxError::AllocatorStateCorrupted)
        );
        assert_eq!(new_ring.in_flight_bytes(), 0);
    }

    #[test]
    fn grows_past_in_flight_batches_instead_of_waiting_until_capacity_limit() {
        let mut cursor = RingCursor::new(1024);
        assert_eq!(cursor.growth_target(1024, 8192, true), None);
        assert_eq!(cursor.growth_target(2048, 8192, true), Some(2048));
        assert_eq!(cursor.growth_target(2048, 8192, false), None);

        let mut batch = cursor.begin_batch();
        assert_eq!(
            cursor.reserve_in_batch(&mut batch, 512, 64, 64),
            Ok(SlotAttempt::Reserved { phys_offset: 0 })
        );
        assert_eq!(cursor.commit_built_batch(ticket(1), batch), Ok(()));

        assert_eq!(cursor.growth_target(256, 8192, false), None);
        assert_eq!(cursor.growth_target(257, 8192, false), Some(2048));
        assert_eq!(cursor.growth_target(2048, 8192, true), Some(4608));
        assert_eq!(cursor.growth_target(8192, 8192, true), Some(8192));
        assert_eq!(cursor.growth_target(8192, 1024, true), None);
    }
}
