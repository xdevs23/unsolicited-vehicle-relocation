// SPDX-License-Identifier: MIT

use std::array;
use std::iter::Flatten;

use uvr_gfx_core::{QueueRole, SubmissionTicket};

use crate::error::VulkanError;
use crate::sync::CompletionEngine;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueTicketSet {
    slots: [Option<SubmissionTicket>; 3],
}

impl QueueTicketSet {
    const fn slot_index(role: QueueRole) -> usize {
        match role {
            QueueRole::Graphics => 0,
            QueueRole::Compute => 1,
            QueueRole::Transfer => 2,
        }
    }

    #[must_use]
    pub fn from_slice(tickets: &[SubmissionTicket]) -> Self {
        let mut out = Self::default();
        for &ticket in tickets {
            out.record(ticket);
        }
        out
    }

    pub fn record(&mut self, ticket: SubmissionTicket) {
        let slot = &mut self.slots[Self::slot_index(ticket.role)];
        *slot = Some(match *slot {
            Some(cur) if cur.point >= ticket.point => cur,
            _ => ticket,
        });
    }

    pub fn merge(&mut self, other: Self) {
        for ticket in other {
            self.record(ticket);
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub fn pending_tickets_with<F>(&self, mut is_completed: F) -> Result<Self, VulkanError>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        let mut pending = Self::default();
        for ticket in *self {
            if !is_completed(ticket)? {
                pending.record(ticket);
            }
        }
        Ok(pending)
    }

    pub fn pending_tickets(&self, completion: &CompletionEngine) -> Result<Self, VulkanError> {
        self.pending_tickets_with(|ticket| completion.is_completed(ticket))
    }

    pub fn first_pending_with<F>(
        &self,
        mut is_completed: F,
    ) -> Result<Option<SubmissionTicket>, VulkanError>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        for ticket in *self {
            if !is_completed(ticket)? {
                return Ok(Some(ticket));
            }
        }
        Ok(None)
    }

    pub fn first_pending(
        &self,
        completion: &CompletionEngine,
    ) -> Result<Option<SubmissionTicket>, VulkanError> {
        self.first_pending_with(|ticket| completion.is_completed(ticket))
    }

    pub fn all_completed_with<F>(&self, is_completed: F) -> Result<bool, VulkanError>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        Ok(self.first_pending_with(is_completed)?.is_none())
    }

    pub fn clear_completed_with<F>(&mut self, is_completed: F) -> Result<(), VulkanError>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        *self = self.pending_tickets_with(is_completed)?;
        Ok(())
    }

    pub fn clear_completed(&mut self, completion: &CompletionEngine) -> Result<(), VulkanError> {
        self.clear_completed_with(|ticket| completion.is_completed(ticket))
    }
}

impl IntoIterator for QueueTicketSet {
    type Item = SubmissionTicket;
    type IntoIter = Flatten<array::IntoIter<Option<SubmissionTicket>, 3>>;

    fn into_iter(self) -> Self::IntoIter {
        self.slots.into_iter().flatten()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::{GfxError, QueueRole, SubmissionTicket, TimelinePoint};

    use super::QueueTicketSet;
    use crate::sync_tracker::CompletionTracker;

    fn point(raw: u64) -> TimelinePoint {
        let Some(nz) = NonZeroU64::new(raw) else {
            panic!("timeline point must be non-zero");
        };
        TimelinePoint::new(nz)
    }

    fn ticket(role: QueueRole, raw: u64) -> SubmissionTicket {
        SubmissionTicket {
            role,
            point: point(raw),
        }
    }

    #[test]
    fn preserves_all_three_roles_and_advances_monotonically_per_role() {
        let mut tickets = QueueTicketSet::default();
        assert!(tickets.is_empty());

        tickets.record(ticket(QueueRole::Graphics, 5));
        tickets.record(ticket(QueueRole::Graphics, 2));
        tickets.record(ticket(QueueRole::Compute, 7));
        tickets.record(ticket(QueueRole::Compute, 4));
        tickets.record(ticket(QueueRole::Transfer, 3));
        tickets.record(ticket(QueueRole::Transfer, 1));
        assert!(!tickets.is_empty());

        let Ok(pending) = tickets.pending_tickets_with(|_| Ok(false)) else {
            panic!("pending_tickets_with must succeed");
        };
        let collected: Vec<SubmissionTicket> = pending.into_iter().collect();
        assert_eq!(
            collected,
            vec![
                ticket(QueueRole::Graphics, 5),
                ticket(QueueRole::Compute, 7),
                ticket(QueueRole::Transfer, 3),
            ]
        );

        let mut extra = QueueTicketSet::default();
        extra.record(ticket(QueueRole::Graphics, 3));
        extra.record(ticket(QueueRole::Compute, 9));
        extra.record(ticket(QueueRole::Transfer, 6));
        tickets.merge(extra);

        let merged: Vec<SubmissionTicket> = tickets.into_iter().collect();
        assert_eq!(
            merged,
            vec![
                ticket(QueueRole::Graphics, 5),
                ticket(QueueRole::Compute, 9),
                ticket(QueueRole::Transfer, 6),
            ]
        );
    }

    #[test]
    fn clears_only_completed_queue_slots_and_preserves_uncompleted_queues() {
        let mut tickets = QueueTicketSet::from_slice(&[
            ticket(QueueRole::Graphics, 5),
            ticket(QueueRole::Compute, 4),
            ticket(QueueRole::Transfer, 3),
        ]);

        let is_done = |g: u64, c: u64, tr: u64| {
            move |t: SubmissionTicket| {
                let done = match t.role {
                    QueueRole::Graphics => t.point.get() <= g,
                    QueueRole::Compute => t.point.get() <= c,
                    QueueRole::Transfer => t.point.get() <= tr,
                };
                Ok(done)
            }
        };

        assert_eq!(
            tickets.all_completed_with(is_done(0, 0, 3)).ok(),
            Some(false)
        );
        assert_eq!(
            tickets.first_pending_with(is_done(0, 0, 3)).ok(),
            Some(Some(ticket(QueueRole::Graphics, 5)))
        );

        let Ok(()) = tickets.clear_completed_with(is_done(0, 0, 3)) else {
            panic!("clear_completed_with must succeed");
        };
        assert_eq!(
            tickets.into_iter().collect::<Vec<_>>(),
            vec![
                ticket(QueueRole::Graphics, 5),
                ticket(QueueRole::Compute, 4)
            ]
        );

        tickets.record(ticket(QueueRole::Transfer, 8));
        let Ok(()) = tickets.clear_completed_with(is_done(5, 4, 3)) else {
            panic!("clear_completed_with must succeed");
        };
        assert_eq!(
            tickets.first_pending_with(is_done(5, 4, 3)).ok(),
            Some(Some(ticket(QueueRole::Transfer, 8)))
        );

        assert_eq!(
            tickets.all_completed_with(is_done(5, 4, 8)).ok(),
            Some(true)
        );
        let Ok(()) = tickets.clear_completed_with(is_done(5, 4, 8)) else {
            panic!("clear_completed_with must succeed");
        };
        assert!(tickets.is_empty());
    }

    #[test]
    fn clear_completed_leaves_state_unchanged_when_completion_fails() {
        let Ok(tracker) = CompletionTracker::new() else {
            panic!("completion tracker must spawn");
        };
        let mut tickets = QueueTicketSet::from_slice(&[
            ticket(QueueRole::Graphics, 2),
            ticket(QueueRole::Transfer, 4),
        ]);
        tracker.mark_completed(QueueRole::Graphics, point(2));
        tracker.mark_failed();

        let err = tickets
            .clear_completed_with(|t| tracker.is_completed(t.role, t.point))
            .map_err(GfxError::from);
        assert_eq!(err, Err(GfxError::CompletionActorStopped));
        assert_eq!(
            tickets,
            QueueTicketSet::from_slice(&[
                ticket(QueueRole::Graphics, 2),
                ticket(QueueRole::Transfer, 4),
            ])
        );
    }
}
