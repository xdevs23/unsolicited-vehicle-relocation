// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use uvr_gfx_core::{GfxError, SubmissionTicket};

use crate::memory_select::align_up;

struct InFlightBatch {
    ticket: SubmissionTicket,
    end_virtual: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotAttempt {
    Reserved { phys_offset: u64, batch_end: u64 },
    WaitRequired(SubmissionTicket),
}

pub struct RingCursor {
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
            capacity,
            head: 0,
            tail: 0,
            in_flight: VecDeque::new(),
            high_water_in_flight: 0,
        }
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

    pub fn reserve_slot(
        &mut self,
        len: u64,
        copy_align: u64,
        atom_size: u64,
    ) -> Result<SlotAttempt, GfxError> {
        let aligned_head = align_up(self.head, copy_align).ok_or(GfxError::OutOfDeviceMemory {
            requested_bytes: len,
            available_bytes: Some(self.capacity),
        })?;
        let phys = aligned_head % self.capacity;
        let start_virtual = if phys.saturating_add(len) > self.capacity {
            aligned_head.saturating_add(self.capacity.saturating_sub(phys))
        } else {
            aligned_head
        };
        if self.in_flight.is_empty() {
            self.tail = start_virtual;
        }
        let phys_offset = start_virtual % self.capacity;
        let batch_end = align_up(start_virtual.saturating_add(len), atom_size).ok_or(
            GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: Some(self.capacity),
            },
        )?;

        if batch_end.saturating_sub(self.tail) <= self.capacity {
            return Ok(SlotAttempt::Reserved {
                phys_offset,
                batch_end,
            });
        }

        let Some(oldest) = self.in_flight.front().map(|batch| batch.ticket) else {
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: Some(self.capacity),
            });
        };
        Ok(SlotAttempt::WaitRequired(oldest))
    }

    pub fn commit_batch(&mut self, ticket: SubmissionTicket, batch_end: u64) {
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

    use uvr_gfx_core::{QueueRole, SubmissionTicket, TimelinePoint};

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

        let Ok(SlotAttempt::Reserved {
            phys_offset: off1,
            batch_end: end1,
        }) = cursor.reserve_slot(600, 64, 64)
        else {
            panic!("first reservation must succeed");
        };
        assert_eq!(off1, 0);
        assert_eq!(end1, 640);
        cursor.commit_batch(ticket(1), end1);

        let Ok(SlotAttempt::WaitRequired(wait_on)) = cursor.reserve_slot(512, 64, 64) else {
            panic!("wrap-around overlapping active tail must request wait on oldest ticket");
        };
        assert_eq!(wait_on, ticket(1));

        let reclaim_res: Result<(), ()> = cursor.reclaim_completed(|t| Ok(t == ticket(1)));
        assert_eq!(reclaim_res, Ok(()));
        assert_eq!(cursor.in_flight_bytes(), 0);

        let Ok(SlotAttempt::Reserved {
            phys_offset: off2,
            batch_end: end2,
        }) = cursor.reserve_slot(512, 64, 64)
        else {
            panic!("wrap-around reservation must succeed after oldest batch completes");
        };
        assert_eq!(off2, 0);
        assert_eq!(end2, 1024 + 512);
        cursor.commit_batch(ticket(2), end2);
        assert_eq!(cursor.in_flight_bytes(), 512);
    }

    #[test]
    fn reclaim_decays_high_water_mark_and_retires_oversized_or_idle_rings() {
        let mut cursor = RingCursor::new(8192);

        let Ok(SlotAttempt::Reserved { batch_end: e1, .. }) = cursor.reserve_slot(4096, 64, 64)
        else {
            panic!("first batch must fit");
        };
        cursor.commit_batch(ticket(1), e1);
        let Ok(SlotAttempt::Reserved { batch_end: e2, .. }) = cursor.reserve_slot(1024, 64, 64)
        else {
            panic!("second batch must fit");
        };
        cursor.commit_batch(ticket(2), e2);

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
}
