// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{GfxError, QueueRole, SubmissionTicket, TimelinePoint};

use super::DoubleBufferSlot::{Idle, InFlight, Unallocated};
use super::SlotIndex::{Back, Front};
use super::{
    SlotAcquisition, SlotTimestampAction, select_double_buffer_slot, slot_timestamp_action,
};

fn ticket(raw: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("test ticket must be non-zero");
    };
    SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(nz),
    }
}

#[test]
fn allocates_front_then_back_then_waits_for_oldest_ticket() {
    let never_done = |_: SubmissionTicket| -> Result<bool, GfxError> { Ok(false) };

    assert_eq!(
        select_double_buffer_slot([Unallocated, Unallocated], never_done),
        Ok(SlotAcquisition::Allocate(Front))
    );
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(1)), Unallocated], never_done),
        Ok(SlotAcquisition::Allocate(Back))
    );
    assert_eq!(
        select_double_buffer_slot([Unallocated, InFlight(ticket(1))], never_done),
        Ok(SlotAcquisition::Allocate(Front))
    );
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(1)), InFlight(ticket(2))], never_done),
        Ok(SlotAcquisition::Wait(ticket(1)))
    );
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(3)), InFlight(ticket(2))], never_done),
        Ok(SlotAcquisition::Wait(ticket(2)))
    );
}

#[test]
fn reuses_completed_slot_immediately_without_waiting_or_allocating() {
    let completed_at_1 = |t: SubmissionTicket| -> Result<bool, GfxError> { Ok(t == ticket(1)) };
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(1)), InFlight(ticket(2))], completed_at_1),
        Ok(SlotAcquisition::Reuse(Front))
    );
    assert_eq!(
        select_double_buffer_slot([Unallocated, InFlight(ticket(1))], completed_at_1),
        Ok(SlotAcquisition::Reuse(Back))
    );

    let completed_at_2 = |t: SubmissionTicket| -> Result<bool, GfxError> { Ok(t == ticket(2)) };
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(3)), InFlight(ticket(2))], completed_at_2),
        Ok(SlotAcquisition::Reuse(Back))
    );
}

#[test]
fn reuses_idle_slot_before_allocating_and_propagates_completion_errors() {
    let never_done = |_: SubmissionTicket| -> Result<bool, GfxError> { Ok(false) };
    assert_eq!(
        select_double_buffer_slot([Idle, Unallocated], never_done),
        Ok(SlotAcquisition::Reuse(Front))
    );
    assert_eq!(
        select_double_buffer_slot([Unallocated, Idle], never_done),
        Ok(SlotAcquisition::Reuse(Back))
    );
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(1)), Idle], never_done),
        Ok(SlotAcquisition::Reuse(Back))
    );

    let failed =
        |_: SubmissionTicket| -> Result<bool, GfxError> { Err(GfxError::CompletionActorStopped) };
    assert_eq!(
        select_double_buffer_slot([InFlight(ticket(1)), InFlight(ticket(2))], failed),
        Err(GfxError::CompletionActorStopped)
    );
}

#[test]
fn slot_timestamp_action_resets_stale_spans_after_disable_or_without_ticket() {
    assert_eq!(
        slot_timestamp_action(false, true, true),
        SlotTimestampAction::None
    );
    assert_eq!(
        slot_timestamp_action(false, false, false),
        SlotTimestampAction::None
    );
    assert_eq!(
        slot_timestamp_action(true, true, true),
        SlotTimestampAction::Harvest
    );
    assert_eq!(
        slot_timestamp_action(true, false, true),
        SlotTimestampAction::Reset
    );
    assert_eq!(
        slot_timestamp_action(true, true, false),
        SlotTimestampAction::Reset
    );
    assert_eq!(
        slot_timestamp_action(true, false, false),
        SlotTimestampAction::Reset
    );
}
