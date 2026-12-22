// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::SubmissionTicket;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotIndex {
    Front,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DoubleBufferSlot {
    Unallocated,
    Idle,
    InFlight(SubmissionTicket),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotAcquisition {
    Reuse(SlotIndex),
    Allocate(SlotIndex),
    Wait(SubmissionTicket),
}

enum PendingSlot {
    Unallocated,
    Busy(SubmissionTicket),
}

fn check_double_buffer_slot<F, E>(
    slot: DoubleBufferSlot,
    is_completed: &mut F,
) -> Result<Option<PendingSlot>, E>
where
    F: FnMut(SubmissionTicket) -> Result<bool, E>,
{
    match slot {
        DoubleBufferSlot::Unallocated => Ok(Some(PendingSlot::Unallocated)),
        DoubleBufferSlot::Idle => Ok(None),
        DoubleBufferSlot::InFlight(ticket) => {
            if is_completed(ticket)? {
                Ok(None)
            } else {
                Ok(Some(PendingSlot::Busy(ticket)))
            }
        }
    }
}

pub(crate) fn select_double_buffer_slot<F, E>(
    slots: [DoubleBufferSlot; 2],
    mut is_completed: F,
) -> Result<SlotAcquisition, E>
where
    F: FnMut(SubmissionTicket) -> Result<bool, E>,
{
    let [front, back] = slots;
    let Some(front_pending) = check_double_buffer_slot(front, &mut is_completed)? else {
        return Ok(SlotAcquisition::Reuse(SlotIndex::Front));
    };
    let Some(back_pending) = check_double_buffer_slot(back, &mut is_completed)? else {
        return Ok(SlotAcquisition::Reuse(SlotIndex::Back));
    };
    Ok(match (front_pending, back_pending) {
        (PendingSlot::Unallocated, _) => SlotAcquisition::Allocate(SlotIndex::Front),
        (_, PendingSlot::Unallocated) => SlotAcquisition::Allocate(SlotIndex::Back),
        (PendingSlot::Busy(t0), PendingSlot::Busy(t1)) => {
            SlotAcquisition::Wait(if t0.point <= t1.point { t0 } else { t1 })
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotTimestampAction {
    None,
    Harvest,
    Reset,
}

#[must_use]
pub(crate) const fn slot_timestamp_action(
    has_recorded_spans: bool,
    timestamps_enabled: bool,
    has_in_flight_ticket: bool,
) -> SlotTimestampAction {
    if !has_recorded_spans {
        SlotTimestampAction::None
    } else if timestamps_enabled && has_in_flight_ticket {
        SlotTimestampAction::Harvest
    } else {
        SlotTimestampAction::Reset
    }
}

#[cfg(test)]
#[path = "command_pool_tests.rs"]
mod tests;
