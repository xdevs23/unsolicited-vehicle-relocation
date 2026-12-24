// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BarrierStage, MemoryBarrierOp, QueueRole, RecordedGpuOp, SubmissionTicket, TimelinePoint,
};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome};

use crate::cmdlist_com::invoke_command_list;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_views::FastTableViews;
use crate::in_flight_writes::{
    InFlightWrites, PublishedWrite, WriteLanding, WritePublication, WritePublicationId,
};
use crate::memory_value::{MemoryWait, MemoryWaitCompare, RecordedWriteValue};
use crate::state::{CommandListState, ObjectTables, RecordedCmdOp, insert_unique};
use crate::state_services::D3D12XServices;
use crate::tests_memory_wait_fixture::{ListOp, MemoryWaitRig};

const WAITING_QUEUE: u64 = 1;
const WRITING_QUEUE: u64 = 2;

fn recorded_wait(
    address: u64,
    compare: MemoryWaitCompare,
    value: u64,
    is_64bit: bool,
) -> RecordedCmdOp {
    RecordedCmdOp::WaitMemory {
        address,
        compare,
        value,
        is_64bit,
    }
}

fn expected_waits() -> Vec<RecordedCmdOp> {
    vec![
        recorded_wait(0x2004, MemoryWaitCompare::GreaterEqual, 5, false),
        recorded_wait(0x2008, MemoryWaitCompare::Equal, 0x1_0000_0005, true),
    ]
}

const WAIT_CALLS: [(u16, [u64; 3]); 4] = [
    (73, [0x2004, 0xFFFF_FFFF_0000_0007, 0x1_0000_0005]),
    (74, [0x2008, 3, 0x1_0000_0005]),
    (73, [0, 7, 1]),
    (74, [0, 7, 1]),
];

const INVALID_WAIT_CALLS: [(u16, &[u64]); 7] = [
    (73, &[]),
    (74, &[0x2008, 7]),
    (73, &[0x2002, 7, 1]),
    (74, &[0x2004, 7, 1]),
    (73, &[0x2004, 0, 1]),
    (73, &[0x2004, 9, 1]),
    (74, &[0x2008, 9, 1]),
];

#[test]
fn direct_command_list_path_records_typed_waits_and_rejects_invalid_arguments() {
    let services = D3D12XServices::new();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let list = 10u64;
    assert!(
        insert_unique(
            &mut tables.command_lists,
            list,
            CommandListState::new(1, 0, 2, None, false)
        )
        .is_ok()
    );
    let mut invoke = |slot: u16, args: &[u64]| {
        let ctx = ComInvokeContext::default();
        match invoke_command_list(&services, &mut tables, list, slot, args, ctx) {
            ComInvokeOutcome::Completed(outcome) => outcome.return_value,
            ComInvokeOutcome::Callback(_) => panic!("wait slot {slot} requested a callback"),
        }
    };
    for (slot, args) in WAIT_CALLS {
        assert_eq!(invoke(slot, &args), HRESULT_S_OK);
    }
    for (slot, args) in INVALID_WAIT_CALLS {
        assert_eq!(invoke(slot, args), HRESULT_E_INVALIDARG);
    }
    let recorded = tables.command_lists.get(&list).map(|cmd| &cmd.recorded_ops);
    assert_eq!(recorded, Some(&expected_waits()));
}

#[test]
fn pipelined_command_list_path_records_the_same_waits_as_the_direct_path() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let queue = rig.queue(0);
    let list = rig.open_list();
    let invoke = |slot: u16, args: &[u64]| {
        rig.module
            .invoke_com(list.iface_id, list.handle, slot, args)
            .return_value
    };
    for (slot, args) in WAIT_CALLS {
        assert_eq!(invoke(slot, &args), HRESULT_S_OK);
    }
    for (slot, args) in INVALID_WAIT_CALLS {
        assert_eq!(invoke(slot, args), HRESULT_E_INVALIDARG);
    }
    assert_eq!(invoke(9, &[]), HRESULT_S_OK);
    assert_eq!(invoke(73, &[0x2004, 7, 1]), HRESULT_E_INVALIDARG);
    match rig
        .module
        .inner
        .tables
        .collect_execute_command_lists(queue.handle, vec![list.handle])
    {
        Ok(collected) => assert_eq!(collected.recorded_ops, expected_waits()),
        Err(err) => panic!("collecting recorded waits failed: {err}"),
    }
    rig.module.shutdown();
}

#[test]
fn comparison_functions_follow_unsigned_order_and_slot_73_ignores_the_upper_half() {
    let below_equal_above = [
        (1, MemoryWaitCompare::Never, [false, false, false]),
        (2, MemoryWaitCompare::Less, [true, false, false]),
        (3, MemoryWaitCompare::Equal, [false, true, false]),
        (4, MemoryWaitCompare::LessEqual, [true, true, false]),
        (5, MemoryWaitCompare::Greater, [false, false, true]),
        (6, MemoryWaitCompare::NotEqual, [true, false, true]),
        (7, MemoryWaitCompare::GreaterEqual, [false, true, true]),
        (8, MemoryWaitCompare::Always, [true, true, true]),
    ];
    let target = 0x8000_0000u64;
    for (raw, compare, expected) in below_equal_above {
        assert_eq!(MemoryWaitCompare::decode(raw).ok(), Some(compare));
        let currents = [target - 1, target, target + 1];
        assert_eq!(currents.map(|now| compare.evaluate(now, target)), expected);
        let dword_wait = MemoryWait {
            address: 0x2000,
            compare,
            value: 0x7_0000_0000 | target,
            is_64bit: false,
        };
        assert_eq!(
            currents.map(|now| dword_wait.is_satisfied_by(0x3_0000_0000 | now)),
            expected
        );
    }
    let wrapped = MemoryWait {
        address: 0x2000,
        compare: MemoryWaitCompare::GreaterEqual,
        value: 1,
        is_64bit: false,
    };
    assert!(!wrapped.is_satisfied_by(0x1_0000_0000));
    assert!(
        MemoryWait {
            is_64bit: true,
            ..wrapped
        }
        .is_satisfied_by(0x1_0000_0000)
    );
}

#[test]
fn executed_waits_become_full_memory_barriers_ahead_of_dependent_work() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let queue = rig.queue(0);
    rig.execute(
        queue,
        false,
        &[
            ListOp::Dispatch(1),
            ListOp::Wait32(0x2000, 8, 0),
            ListOp::Dispatch(2),
        ],
    );
    let ops: Vec<RecordedGpuOp> = rig
        .mock
        .take_submitted_ops()
        .into_iter()
        .filter(|op| {
            matches!(
                op,
                RecordedGpuOp::Dispatch(_) | RecordedGpuOp::MemoryBarrier(_)
            )
        })
        .collect();
    assert!(matches!(
        ops.as_slice(),
        [
            RecordedGpuOp::Dispatch(_),
            RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            }),
            RecordedGpuOp::Dispatch(_),
        ]
    ));
    rig.module.shutdown();
}

fn ticket(role: QueueRole, point: u64) -> SubmissionTicket {
    let Some(point) = std::num::NonZeroU64::new(point) else {
        panic!("test ticket point must be non-zero");
    };
    SubmissionTicket {
        role,
        point: TimelinePoint::new(point),
    }
}

fn publish(
    writes: &mut InFlightWrites,
    id: u64,
    queue: u64,
    from: SubmissionTicket,
    stored: &[(u64, RecordedWriteValue)],
) {
    writes.publish(WritePublication {
        queue,
        ticket: Some(from),
        landing: WriteLanding::GuestMemory(WritePublicationId(id)),
        writes: stored
            .iter()
            .map(|&(address, kind)| PublishedWrite::Value { address, kind })
            .collect(),
    });
}

const fn at_least(address: u64, value: u64, is_64bit: bool) -> MemoryWait {
    MemoryWait {
        address,
        compare: MemoryWaitCompare::GreaterEqual,
        value,
        is_64bit,
    }
}

#[test]
fn in_flight_writes_compose_partial_dwords_and_attach_every_contributing_ticket() {
    let mut writes = InFlightWrites::default();
    let low = ticket(QueueRole::Graphics, 1);
    let high = ticket(QueueRole::Compute, 2);
    let quad = at_least(0x3000, 0x9_0000_0004, true);
    publish(
        &mut writes,
        1,
        WRITING_QUEUE,
        low,
        &[(0x3000, RecordedWriteValue::Value32(4))],
    );
    assert_eq!(writes.resolve(WAITING_QUEUE, &quad, Some(0)), None);
    publish(
        &mut writes,
        2,
        WRITING_QUEUE,
        high,
        &[(0x3004, RecordedWriteValue::Value32(9))],
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &quad, Some(0)),
        Some(vec![low, high])
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &at_least(0x3004, 9, false), Some(0)),
        Some(vec![high])
    );
    writes.retire(WritePublicationId(2));
    assert_eq!(writes.resolve(WAITING_QUEUE, &quad, Some(0)), None);
}

#[test]
fn already_visible_values_need_no_ticket_while_in_flight_timestamps_stay_unknown() {
    let mut writes = InFlightWrites::default();
    let newer = ticket(QueueRole::Graphics, 3);
    let wait = at_least(0x3000, 5, true);
    publish(
        &mut writes,
        1,
        WRITING_QUEUE,
        newer,
        &[(0x3000, RecordedWriteValue::Value64(6))],
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &wait, Some(5)),
        Some(Vec::new())
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &wait, Some(4)),
        Some(vec![newer])
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &wait, None),
        Some(vec![newer])
    );

    let stamped = at_least(0x4000, 1, true);
    publish(
        &mut writes,
        2,
        WAITING_QUEUE,
        newer,
        &[(0x4000, RecordedWriteValue::GpuTimestamp)],
    );
    assert_eq!(writes.resolve(WAITING_QUEUE, &stamped, Some(9)), None);
}

#[test]
fn in_flight_unknown_ranges_interleave_in_submission_order_with_value_writes() {
    let mut writes = InFlightWrites::default();
    let t1 = ticket(QueueRole::Graphics, 1);
    let t2 = ticket(QueueRole::Compute, 2);
    let wait = at_least(0x5000, 1, false);

    writes.publish(WritePublication {
        queue: WAITING_QUEUE,
        ticket: Some(t1),
        landing: WriteLanding::GuestMemory(WritePublicationId(10)),
        writes: vec![PublishedWrite::UnknownRange {
            start: 0x4FF0,
            end: 0x5100,
        }],
    });
    assert_eq!(writes.resolve(WAITING_QUEUE, &wait, Some(0x11)), None);

    publish(
        &mut writes,
        11,
        WRITING_QUEUE,
        t2,
        &[(0x5000, RecordedWriteValue::Value32(1))],
    );
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &wait, Some(0x11)),
        Some(vec![t2])
    );

    writes.publish(WritePublication {
        queue: WAITING_QUEUE,
        ticket: Some(t1),
        landing: WriteLanding::GuestMemory(WritePublicationId(12)),
        writes: vec![PublishedWrite::UnknownRange {
            start: 0x5000,
            end: 0x5004,
        }],
    });
    assert_eq!(writes.resolve(WAITING_QUEUE, &wait, Some(0x11)), None);

    writes.retire(WritePublicationId(10));
    writes.retire(WritePublicationId(12));
    assert_eq!(
        writes.resolve(WAITING_QUEUE, &wait, Some(0)),
        Some(vec![t2])
    );
}

#[test]
fn read_guest_value_reports_error_on_unmapped_address() {
    let wait = at_least(0x1000, 1, false);
    assert!(wait.read_guest_value().is_err());
}
