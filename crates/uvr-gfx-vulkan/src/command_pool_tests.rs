// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{GfxError, QueueRole, SubmissionTicket, TimelinePoint};

use super::{
    SlotAcquisition, SlotTimestampAction, acquire_or_grow_slot, select_command_slot,
    slot_timestamp_action,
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
fn grows_by_doubling_until_the_cap_then_waits_for_the_oldest_ticket() {
    let never_done = |_: SubmissionTicket| -> Result<bool, GfxError> { Ok(false) };
    let mut in_flight: Vec<Option<SubmissionTicket>> = Vec::new();
    let mut grown_to = Vec::new();
    let mut next_ticket = 1u64;
    loop {
        match select_command_slot(in_flight.iter().copied(), never_done) {
            Ok(SlotAcquisition::Grow { additional, .. }) => {
                for _ in 0..additional {
                    in_flight.push(Some(ticket(next_ticket)));
                    next_ticket += 1;
                }
                grown_to.push(in_flight.len());
            }
            other => {
                assert_eq!(other, Ok(SlotAcquisition::Wait(ticket(1))));
                break;
            }
        }
    }
    assert_eq!(grown_to, [4, 8, 16, 32, 64]);
    in_flight[0] = Some(ticket(900));
    in_flight[17] = Some(ticket(901));
    assert_eq!(
        select_command_slot(in_flight, never_done),
        Ok(SlotAcquisition::Wait(ticket(2)))
    );
}

#[test]
fn reuses_the_oldest_completed_slot_instead_of_growing() {
    let completed_through_3 =
        |t: SubmissionTicket| -> Result<bool, GfxError> { Ok(t.point <= ticket(3).point) };
    assert_eq!(
        select_command_slot(
            [5, 3, 4, 2].map(|raw| Some(ticket(raw))),
            completed_through_3
        ),
        Ok(SlotAcquisition::Reuse(3))
    );
    assert_eq!(
        select_command_slot(
            [5, 6, 4, 7].map(|raw| Some(ticket(raw))),
            completed_through_3
        ),
        Ok(SlotAcquisition::Grow {
            additional: 4,
            fallback_wait: Some(ticket(4)),
        })
    );
}

#[test]
fn growth_oom_falls_back_to_waiting_for_oldest_ticket_unless_no_slots_exist() {
    let never_done = |_: SubmissionTicket| -> Result<bool, GfxError> { Ok(false) };
    let oom = GfxError::OutOfDeviceMemory {
        requested_bytes: 4096,
        available_bytes: Some(0),
    };
    let selection = select_command_slot([5, 6, 4, 7].map(|raw| Some(ticket(raw))), never_done)
        .unwrap_or_else(|err| panic!("selection failed: {err}"));
    let fallback = acquire_or_grow_slot(selection, |_| Err(oom.clone()));
    assert_eq!(fallback, Ok(Err(ticket(4))));

    let empty_selection = select_command_slot(std::iter::empty(), never_done)
        .unwrap_or_else(|err| panic!("empty selection failed: {err}"));
    let empty_oom = acquire_or_grow_slot(empty_selection, |_| Err(oom.clone()));
    assert_eq!(empty_oom, Err(oom));
}

#[test]
fn reuses_an_idle_slot_without_asking_for_completion_and_propagates_errors() {
    let failed =
        |_: SubmissionTicket| -> Result<bool, GfxError> { Err(GfxError::CompletionActorStopped) };
    assert_eq!(
        select_command_slot([Some(ticket(1)), None], failed),
        Ok(SlotAcquisition::Reuse(1))
    );
    assert_eq!(
        select_command_slot([Some(ticket(1)), Some(ticket(2))], failed),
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
