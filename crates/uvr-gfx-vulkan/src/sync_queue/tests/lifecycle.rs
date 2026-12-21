// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use ash::vk::{self, Handle};
use uvr_actor::{Intake, reply_channel, spawn};
use uvr_gfx_core::{GfxError, GfxOperation, QueueRole};

use super::super::{QueueActor, QueueCommand, QueueOps, take_and_stop_queue_actor};
use super::{FakeQueueOps, GateCommand, make_state, spawn_gate, submit_and_finish};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

#[test]
fn independent_graphics_and_transfer_wait_idle_do_not_cross_block_actors() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let (xfer_gate, xfer_arrived) = spawn_gate();
    let gfx_ops = FakeQueueOps::new(false);
    let mut xfer_ops = FakeQueueOps::new(false);
    xfer_ops.idle_gate = Some(xfer_gate.clone());
    let gfx_idle_calls = Arc::clone(&gfx_ops.wait_queue_idle_calls);
    let xfer_idle_calls = Arc::clone(&xfer_ops.wait_queue_idle_calls);

    let Ok(gfx_handle) = spawn(
        "uvr-test-gfx",
        Intake::unbounded(),
        QueueActor::new(
            gfx_ops.clone(),
            QueueRole::Graphics,
            true,
            make_state(1, None),
            Arc::clone(&tracker),
            Arc::new(AtomicU64::new(0)),
        ),
    ) else {
        panic!("graphics queue actor must spawn");
    };
    let Ok(xfer_handle) = spawn(
        "uvr-test-xfer",
        Intake::unbounded(),
        QueueActor::new(
            xfer_ops,
            QueueRole::Transfer,
            true,
            make_state(2, None),
            Arc::clone(&tracker),
            Arc::new(AtomicU64::new(0)),
        ),
    ) else {
        panic!("transfer queue actor must spawn");
    };

    thread::scope(|scope| {
        let xh = xfer_handle.clone();
        let xfer_wait = scope.spawn(move || xh.ask(|reply| QueueCommand::WaitIdle { reply }));

        assert_eq!(xfer_arrived.recv(), Ok(()));

        let gfx_submit = submit_and_finish(&gfx_handle, &gfx_ops, &tracker);
        assert!(gfx_submit.is_ok());
        assert!(matches!(
            gfx_handle.ask(|reply| QueueCommand::WaitIdle { reply }),
            Ok(Ok(()))
        ));

        assert!(xfer_gate.tell(GateCommand::Release).is_ok());
        let Ok(xfer_res) = xfer_wait.join() else {
            panic!("transfer wait thread must join");
        };
        assert!(matches!(xfer_res, Ok(Ok(()))));
    });
    assert_eq!(gfx_idle_calls.load(Ordering::Acquire), 1);
    assert_eq!(xfer_idle_calls.load(Ordering::Acquire), 1);

    assert!(take_and_stop_queue_actor(&gfx_handle, QueueRole::Graphics).is_some());
    assert!(take_and_stop_queue_actor(&xfer_handle, QueueRole::Transfer).is_some());
    assert_eq!(xfer_gate.stop_and_wait(), Ok(()));
    tracker.shutdown();
}

#[test]
fn take_state_waits_for_inflight_fallback_wait_and_rejects_new_submits() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let (gate, gate_arrived) = spawn_gate();
    let mut ops = FakeQueueOps::new(true);
    ops.timeline_gate = Some(gate.clone());
    assert!(
        ops.export_result
            .store(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            > 0
    );
    let off_actor_ops = ops.clone();
    let waited_reader = ops.waited_timelines.reader();

    let Ok(handle) = spawn(
        "uvr-test-queue-shutdown-drain",
        Intake::unbounded(),
        QueueActor::new(
            ops,
            QueueRole::Graphics,
            true,
            make_state(77, Some(88)),
            Arc::clone(&tracker),
            Arc::new(AtomicU64::new(0)),
        ),
    ) else {
        panic!("queue actor must spawn");
    };

    thread::scope(|scope| {
        let h1 = handle.clone();
        let o1 = off_actor_ops.clone();
        let t1 = Arc::clone(&tracker);
        let fallback_thread = scope.spawn(move || submit_and_finish(&h1, &o1, &t1));

        assert_eq!(gate_arrived.recv(), Ok(()));

        let (take_tx, take_rx) = reply_channel();
        assert!(
            handle
                .tell(QueueCommand::TakeState { reply: take_tx })
                .is_ok()
        );

        let rejected = submit_and_finish(&handle, &off_actor_ops, &tracker);
        assert!(gate.tell(GateCommand::Release).is_ok());
        assert_eq!(
            rejected.err().map(GfxError::from),
            Some(GfxError::CompletionActorStopped)
        );
        let Ok(fallback_res) = fallback_thread.join() else {
            panic!("fallback thread must join");
        };
        assert!(matches!(
            fallback_res,
            Err(VulkanError::Driver {
                operation: GfxOperation::ExportSemaphoreFd,
                result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            })
        ));

        let Ok(Some(state)) = take_rx.recv() else {
            panic!("take_state must complete once fallback wait finishes");
        };
        off_actor_ops.destroy_semaphore(state.timeline_sem);
    });

    assert_eq!(*waited_reader.read(), vec![(77, 1)]);
    assert_eq!(handle.stop_and_wait(), Ok(()));
    assert_eq!(gate.stop_and_wait(), Ok(()));
    tracker.shutdown();
}

#[test]
fn failed_fallback_wait_retires_binary_sem_while_actor_alive() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let ops = FakeQueueOps::new(true);
    assert!(
        ops.export_result
            .store(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            > 0
    );
    assert!(
        ops.wait_timeline_result
            .store(Err(vk::Result::ERROR_DEVICE_LOST))
            > 0
    );
    let off_actor_ops = ops.clone();
    let destroyed_reader = ops.destroyed.reader();

    let Ok(handle) = spawn(
        "uvr-test-queue-retire-alive",
        Intake::unbounded(),
        QueueActor::new(
            ops,
            QueueRole::Graphics,
            true,
            make_state(51, Some(61)),
            Arc::clone(&tracker),
            Arc::new(AtomicU64::new(0)),
        ),
    ) else {
        panic!("queue actor must spawn");
    };

    let failed = submit_and_finish(&handle, &off_actor_ops, &tracker);
    assert!(matches!(
        failed,
        Err(VulkanError::Driver {
            operation: GfxOperation::WaitIdle,
            result: vk::Result::ERROR_DEVICE_LOST,
        })
    ));
    assert_eq!(*destroyed_reader.read(), Vec::<u64>::new());

    let Some(state) = take_and_stop_queue_actor(&handle, QueueRole::Graphics) else {
        panic!("take_and_stop_queue_actor must return state");
    };
    assert_eq!(
        state
            .retired_binary_sems
            .iter()
            .map(|s| s.as_raw())
            .collect::<Vec<_>>(),
        vec![61]
    );
    tracker.shutdown();
}

#[test]
fn failed_fallback_wait_destroys_binary_sem_when_actor_stopped() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("second tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let (gate, gate_arrived) = spawn_gate();
    let mut ops = FakeQueueOps::new(true);
    ops.timeline_gate = Some(gate.clone());
    assert!(
        ops.export_result
            .store(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            > 0
    );
    assert!(
        ops.wait_timeline_result
            .store(Err(vk::Result::ERROR_DEVICE_LOST))
            > 0
    );
    let off_actor_ops = ops.clone();
    let destroyed_reader = ops.destroyed.reader();

    let Ok(handle) = spawn(
        "uvr-test-queue-retire-stopped",
        Intake::unbounded(),
        QueueActor::new(
            ops,
            QueueRole::Graphics,
            true,
            make_state(52, Some(62)),
            Arc::clone(&tracker),
            Arc::new(AtomicU64::new(0)),
        ),
    ) else {
        panic!("second queue actor must spawn");
    };

    thread::scope(|scope| {
        let h = handle.clone();
        let o = off_actor_ops.clone();
        let t = Arc::clone(&tracker);
        let fallback_thread = scope.spawn(move || submit_and_finish(&h, &o, &t));

        assert_eq!(gate_arrived.recv(), Ok(()));
        assert_eq!(handle.stop_and_wait(), Ok(()));
        assert!(gate.tell(GateCommand::Release).is_ok());

        let Ok(res) = fallback_thread.join() else {
            panic!("fallback thread must join");
        };
        assert!(matches!(
            res,
            Err(VulkanError::Driver {
                operation: GfxOperation::WaitIdle,
                result: vk::Result::ERROR_DEVICE_LOST,
            })
        ));
    });

    assert!(destroyed_reader.read().contains(&62));
    assert_eq!(gate.stop_and_wait(), Ok(()));
    tracker.shutdown();
}
