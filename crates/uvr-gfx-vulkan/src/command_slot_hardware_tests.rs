// SPDX-License-Identifier: MIT

use uvr_gfx_core::SubmissionTicket;

use super::{BUFFER_BYTES, BufferHandle, GatedDevice, NEW, PAGE_BYTES, upload};
use crate::command_pool_slot::MAX_COMMAND_SLOTS;
use crate::sync::QueueStep;

fn fill_every_slot(
    rig: &mut GatedDevice,
    source: BufferHandle,
    sink: BufferHandle,
) -> Vec<SubmissionTicket> {
    (0..MAX_COMMAND_SLOTS)
        .map(|_| rig.submit_copy(source, sink, &[]))
        .collect()
}

#[test]
#[ignore = "requires a Vulkan device"]
fn blocked_queue_takes_a_full_ring_without_cpu_waits_and_completed_slots_are_reused() {
    let mut rig = GatedDevice::open();
    let timing = rig.memory.commands.timing();
    let source = rig.create_dynamic();
    let sink = rig.create_readback();
    let written = rig.upload_without_wait(vec![upload(source, 0, BUFFER_BYTES / PAGE_BYTES, NEW)]);
    assert!(written.iter().all(|result| result.ticket.is_none()));

    for gate in 1..=3 {
        rig.block_graphics_queue_until_gate(gate);
        let tickets = fill_every_slot(&mut rig, source, sink);
        assert!(tickets.iter().all(|&ticket| !rig.is_completed(ticket)));
        let QueueStep::Wait(oldest) = rig.submit_copy_step(source, sink, &[]) else {
            panic!("a full ring must report the ticket that frees its next slot");
        };
        assert_eq!(oldest, tickets[0]);
        rig.open_gate(gate);
        for ticket in tickets {
            rig.wait(ticket);
        }
        assert!(
            rig.memory
                .commands
                .harvest_completed_busy_timings(&rig.ctx.device, &rig.ctx.completion)
                .is_ok()
        );
        let busy_us = timing.take().gpu_busy_us;
        assert!(busy_us > 0, "round {gate} measured {busy_us} us");
    }
    assert_eq!(rig.read(sink), vec![NEW; BUFFER_BYTES]);
}

#[test]
#[ignore = "requires a Vulkan device"]
fn gpu_busy_time_is_harvested_on_next_submit_without_cycling_all_slots() {
    let mut rig = GatedDevice::open();
    let timing = rig.memory.commands.timing();
    let source = rig.create_dynamic();
    let sink = rig.create_readback();
    let written = rig.upload_without_wait(vec![upload(source, 0, BUFFER_BYTES / PAGE_BYTES, NEW)]);
    assert!(written.iter().all(|result| result.ticket.is_none()));

    let first = rig.submit_copy(source, sink, &[]);
    rig.wait(first);
    let second = rig.submit_copy(source, sink, &[]);
    let busy_after_second_submit = timing.take().gpu_busy_us;
    assert!(busy_after_second_submit > 0);
    rig.wait(second);
    assert_eq!(rig.read(sink), vec![NEW; BUFFER_BYTES]);
}
