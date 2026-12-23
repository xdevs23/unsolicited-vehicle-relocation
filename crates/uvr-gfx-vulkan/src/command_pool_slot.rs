// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::SubmissionTicket;

pub(crate) const INITIAL_COMMAND_SLOTS: u32 = 4;
pub(crate) const MAX_COMMAND_SLOTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotAcquisition {
    Reuse(usize),
    Grow {
        additional: u32,
        fallback_wait: Option<SubmissionTicket>,
    },
    Wait(SubmissionTicket),
}

fn growth_step(slot_count: usize) -> Option<u32> {
    let headroom = MAX_COMMAND_SLOTS.saturating_sub(slot_count);
    u32::try_from(slot_count.min(headroom))
        .ok()
        .filter(|&additional| additional > 0)
}

pub(crate) fn select_command_slot<F, E>(
    in_flight_tickets: impl IntoIterator<Item = Option<SubmissionTicket>>,
    is_completed: F,
) -> Result<SlotAcquisition, E>
where
    F: FnOnce(SubmissionTicket) -> Result<bool, E>,
{
    let mut slot_count = 0usize;
    let mut oldest: Option<(usize, SubmissionTicket)> = None;
    for (idx, in_flight) in in_flight_tickets.into_iter().enumerate() {
        let Some(ticket) = in_flight else {
            return Ok(SlotAcquisition::Reuse(idx));
        };
        if oldest.is_none_or(|(_, earliest)| ticket.point < earliest.point) {
            oldest = Some((idx, ticket));
        }
        slot_count += 1;
    }
    let Some((idx, ticket)) = oldest else {
        return Ok(SlotAcquisition::Grow {
            additional: INITIAL_COMMAND_SLOTS,
            fallback_wait: None,
        });
    };
    if is_completed(ticket)? {
        return Ok(SlotAcquisition::Reuse(idx));
    }
    Ok(
        growth_step(slot_count).map_or(SlotAcquisition::Wait(ticket), |additional| {
            SlotAcquisition::Grow {
                additional,
                fallback_wait: Some(ticket),
            }
        }),
    )
}

pub(crate) fn acquire_or_grow_slot<G, E>(
    selection: SlotAcquisition,
    grow: G,
) -> Result<Result<usize, SubmissionTicket>, E>
where
    G: FnOnce(u32) -> Result<usize, E>,
{
    match selection {
        SlotAcquisition::Reuse(idx) => Ok(Ok(idx)),
        SlotAcquisition::Wait(ticket) => Ok(Err(ticket)),
        SlotAcquisition::Grow {
            additional,
            fallback_wait,
        } => match grow(additional) {
            Ok(idx) => Ok(Ok(idx)),
            Err(err) => match fallback_wait {
                Some(ticket) => Ok(Err(ticket)),
                None => Err(err),
            },
        },
    }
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
