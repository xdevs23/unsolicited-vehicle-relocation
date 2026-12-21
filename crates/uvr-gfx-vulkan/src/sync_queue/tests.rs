// SPDX-License-Identifier: MIT

mod lifecycle;

use std::num::NonZeroU64;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;

use ash::vk::{self, Handle};
use uvr_actor::{
    Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplyReceiver, ReplySender, reply_channel,
    spawn,
};
use uvr_gfx_core::{GfxError, GfxOperation, QueueRole, SubmissionTicket, TimelinePoint};

use super::fallback::finish_submit_outcome;
use super::{
    QueueActor, QueueCommand, QueueOps, QueuePresentRequest, QueueSyncState, SyncFdExportResult,
    take_and_stop_queue_actor,
};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;
use crate::sync_waiter::RawQueueSubmit;

enum GateCommand {
    Arrive { reply: ReplySender<()> },
    Release,
}

struct GateActor {
    arrived: Option<ReplySender<()>>,
    released: bool,
    waiter: Option<ReplySender<()>>,
}

impl Actor for GateActor {
    type Message = GateCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            GateCommand::Arrive { reply } => {
                if let Some(tx) = self.arrived.take() {
                    tx.send(());
                }
                if self.released {
                    reply.send(());
                } else {
                    self.waiter = Some(reply);
                }
            }
            GateCommand::Release => {
                self.released = true;
                if let Some(waiter) = self.waiter.take() {
                    waiter.send(());
                }
            }
        }
        Flow::Continue
    }
}

fn spawn_gate() -> (ActorHandle<GateCommand>, ReplyReceiver<()>) {
    let (arrived_tx, arrived_rx) = reply_channel();
    let Ok(handle) = spawn(
        "uvr-test-gate",
        Intake::unbounded(),
        GateActor {
            arrived: Some(arrived_tx),
            released: false,
            waiter: None,
        },
    ) else {
        panic!("gate actor must spawn");
    };
    (handle, arrived_rx)
}

#[derive(Clone)]
struct FakeQueueOps {
    has_sync_fd: bool,
    export_result: ConsistentCell<Result<(), vk::Result>>,
    recreate_result: ConsistentCell<Result<u64, vk::Result>>,
    wait_timeline_result: ConsistentCell<Result<(), vk::Result>>,
    destroyed: ConsistentCell<Vec<u64>>,
    waited_timelines: ConsistentCell<Vec<(u64, u64)>>,
    wait_queue_idle_calls: Arc<AtomicUsize>,
    panic_on_submit: Arc<AtomicBool>,
    timeline_gate: Option<ActorHandle<GateCommand>>,
    idle_gate: Option<ActorHandle<GateCommand>>,
}

impl FakeQueueOps {
    fn new(has_sync_fd: bool) -> Self {
        Self {
            has_sync_fd,
            export_result: ConsistentCell::new(Ok(())),
            recreate_result: ConsistentCell::new(Ok(99)),
            wait_timeline_result: ConsistentCell::new(Ok(())),
            destroyed: ConsistentCell::new(Vec::new()),
            waited_timelines: ConsistentCell::new(Vec::new()),
            wait_queue_idle_calls: Arc::new(AtomicUsize::new(0)),
            panic_on_submit: Arc::new(AtomicBool::new(false)),
            timeline_gate: None,
            idle_gate: None,
        }
    }
}

impl QueueOps for FakeQueueOps {
    fn submit(&self, use_sync2: bool, raw: &RawQueueSubmit) -> Result<(), VulkanError> {
        assert!(use_sync2);
        assert_ne!(raw.queue, vk::Queue::null());
        assert_ne!(raw.timeline_sem, vk::Semaphore::null());
        assert!(
            !self.panic_on_submit.load(Ordering::Acquire),
            "simulated queue submit panic"
        );
        Ok(())
    }

    fn present(
        &self,
        swapchain_loader: &ash::khr::swapchain::Device,
        queue: vk::Queue,
        request: QueuePresentRequest,
    ) -> Result<bool, VulkanError> {
        assert_ne!(queue, vk::Queue::null());
        assert_ne!(request.swapchain, vk::SwapchainKHR::null());
        assert_ne!(
            swapchain_loader.fp().queue_present_khr as usize,
            0,
            "swapchain loader must expose queue_present_khr"
        );
        Ok(false)
    }

    fn wait_queue_idle(&self, queue: vk::Queue) -> Result<(), VulkanError> {
        assert_ne!(queue, vk::Queue::null());
        if let Some(gate) = &self.idle_gate {
            assert_eq!(gate.ask(|reply| GateCommand::Arrive { reply }), Ok(()));
        }
        let prev = self.wait_queue_idle_calls.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        Ok(())
    }

    fn wait_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Result<(), VulkanError> {
        assert_ne!(timeline_sem, vk::Semaphore::null());
        if let Some(gate) = &self.timeline_gate {
            assert_eq!(gate.ask(|reply| GateCommand::Arrive { reply }), Ok(()));
        }
        assert!(
            !self.destroyed.read().contains(&timeline_sem.as_raw()),
            "timeline semaphore must remain live during fallback wait"
        );
        self.waited_timelines.modify(|cur| {
            let mut next = cur.clone();
            next.push((timeline_sem.as_raw(), point.get()));
            (next, ())
        });
        (*self.wait_timeline_result.read())
            .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))
    }

    fn try_confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint> {
        assert_ne!(timeline_sem, vk::Semaphore::null());
        assert!(!self.destroyed.read().contains(&timeline_sem.as_raw()));
        Some(point)
    }

    fn confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint> {
        assert_ne!(timeline_sem, vk::Semaphore::null());
        assert!(!self.destroyed.read().contains(&timeline_sem.as_raw()));
        Some(point)
    }

    fn export_sync_fd(&self, binary_sem: vk::Semaphore) -> Result<SyncFdExportResult, VulkanError> {
        assert_ne!(binary_sem, vk::Semaphore::null());
        assert!(!self.destroyed.read().contains(&binary_sem.as_raw()));
        match *self.export_result.read() {
            Ok(()) => Ok(SyncFdExportResult::AlreadySignaled),
            Err(err) => Err(VulkanError::driver(GfxOperation::ExportSemaphoreFd, err)),
        }
    }

    fn enqueue_uring(
        &self,
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
    ) -> Result<(), VulkanError> {
        assert!(matches!(role, QueueRole::Graphics | QueueRole::Transfer));
        assert!(point.get() > 0);
        drop(fd);
        Ok(())
    }

    fn has_sync_fd(&self) -> bool {
        self.has_sync_fd
    }

    fn create_export_binary_sem(&self) -> Result<vk::Semaphore, VulkanError> {
        match *self.recreate_result.read() {
            Ok(raw) => Ok(vk::Semaphore::from_raw(raw)),
            Err(err) => Err(VulkanError::driver(GfxOperation::CreateSemaphore, err)),
        }
    }

    fn destroy_semaphore(&self, sem: vk::Semaphore) {
        self.destroyed.modify(|cur| {
            let mut next = cur.clone();
            next.push(sem.as_raw());
            (next, ())
        });
    }
}

fn make_state(timeline: u64, export_binary: Option<u64>) -> QueueSyncState {
    QueueSyncState {
        queue: vk::Queue::from_raw(1),
        timeline_sem: vk::Semaphore::from_raw(timeline),
        export_binary_sem: export_binary.map(vk::Semaphore::from_raw),
        retired_binary_sems: Vec::new(),
        next_point: Some(NonZeroU64::MIN),
    }
}

fn submit_and_finish(
    handle: &ActorHandle<QueueCommand>,
    ops: &FakeQueueOps,
    tracker: &CompletionTracker,
) -> Result<SubmissionTicket, VulkanError> {
    let outcome = handle
        .ask(|reply| QueueCommand::Submit {
            cmd_buf: vk::CommandBuffer::null(),
            wait_deps: [None, None],
            extra_wait_binary_sem: None,
            extra_signal_binary_sem: None,
            reply,
        })
        .map_err(|source| {
            VulkanError::actor_ask(
                uvr_gfx_core::GfxActorRole::Queue(QueueRole::Graphics),
                source,
            )
        })??;
    finish_submit_outcome(ops, handle, tracker, outcome)
}

#[test]
fn queue_actor_propagates_export_and_recreate_errors_and_cleans_up_on_panic() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let ops = FakeQueueOps::new(true);
    let off_actor_ops = ops.clone();
    let destroyed_reader = ops.destroyed.reader();
    let idle_calls = Arc::clone(&ops.wait_queue_idle_calls);
    let panic_flag = Arc::clone(&ops.panic_on_submit);
    let export_cell = ops.export_result.clone();
    let recreate_cell = ops.recreate_result.clone();

    let actor = QueueActor::new(
        ops,
        QueueRole::Graphics,
        true,
        make_state(10, Some(20)),
        Arc::clone(&tracker),
        Arc::new(AtomicU64::new(0)),
    );
    let Ok(handle) = spawn("uvr-test-queue", Intake::unbounded(), actor) else {
        panic!("queue actor must spawn");
    };

    assert!(export_cell.store(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)) > 0);
    let first = submit_and_finish(&handle, &off_actor_ops, &tracker);
    assert!(matches!(
        first,
        Err(VulkanError::Driver {
            operation: GfxOperation::ExportSemaphoreFd,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));
    assert_eq!(*destroyed_reader.read(), vec![20]);

    assert!(recreate_cell.store(Err(vk::Result::ERROR_TOO_MANY_OBJECTS)) > 0);
    let second = submit_and_finish(&handle, &off_actor_ops, &tracker);
    assert!(matches!(
        second,
        Err(VulkanError::Driver {
            operation: GfxOperation::CreateSemaphore,
            result: vk::Result::ERROR_TOO_MANY_OBJECTS,
        })
    ));
    assert_eq!(*destroyed_reader.read(), vec![20, 99]);

    panic_flag.store(true, Ordering::Release);
    let panicked = handle.ask(|reply| QueueCommand::Submit {
        cmd_buf: vk::CommandBuffer::null(),
        wait_deps: [None, None],
        extra_wait_binary_sem: None,
        extra_signal_binary_sem: None,
        reply,
    });
    assert!(panicked.is_err());
    assert_eq!(handle.wait_stopped(), Ok(()));
    assert_eq!(idle_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        tracker
            .is_completed(QueueRole::Graphics, TimelinePoint::new(NonZeroU64::MIN))
            .ok(),
        Some(true)
    );
    let Some(five) = NonZeroU64::new(5) else {
        panic!("5 is non-zero");
    };
    assert_eq!(
        tracker
            .is_completed(QueueRole::Graphics, TimelinePoint::new(five))
            .map_err(GfxError::from),
        Err(GfxError::CompletionActorStopped)
    );
}

#[test]
fn queue_actor_unwinds_and_destroys_owned_binary_semaphores_on_panic() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let ops = FakeQueueOps::new(true);
    let destroyed_reader = ops.destroyed.reader();
    let idle_calls = Arc::clone(&ops.wait_queue_idle_calls);
    ops.panic_on_submit.store(true, Ordering::Release);

    let mut state = make_state(10, Some(30));
    state.retired_binary_sems.push(vk::Semaphore::from_raw(31));

    let actor = QueueActor::new(
        ops,
        QueueRole::Graphics,
        true,
        state,
        tracker,
        Arc::new(AtomicU64::new(0)),
    );
    let Ok(handle) = spawn("uvr-test-queue-panic", Intake::unbounded(), actor) else {
        panic!("queue actor must spawn");
    };

    let res = handle.ask(|reply| QueueCommand::Submit {
        cmd_buf: vk::CommandBuffer::null(),
        wait_deps: [None, None],
        extra_wait_binary_sem: None,
        extra_signal_binary_sem: None,
        reply,
    });
    assert!(res.is_err());
    assert_eq!(handle.wait_stopped(), Ok(()));
    assert_eq!(idle_calls.load(Ordering::Acquire), 1);
    assert_eq!(*destroyed_reader.read(), vec![30, 31]);
}

#[test]
fn fallback_timeline_wait_runs_off_actor_without_blocking_subsequent_submits() {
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
    let export_cell = ops.export_result.clone();
    let destroyed_reader = ops.destroyed.reader();
    let last_submitted = Arc::new(AtomicU64::new(0));

    let actor = QueueActor::new(
        ops,
        QueueRole::Graphics,
        true,
        make_state(10, Some(40)),
        Arc::clone(&tracker),
        Arc::clone(&last_submitted),
    );
    let Ok(handle) = spawn("uvr-test-queue-off-actor", Intake::unbounded(), actor) else {
        panic!("queue actor must spawn");
    };

    thread::scope(|scope| {
        let h1 = handle.clone();
        let o1 = off_actor_ops.clone();
        let t1 = Arc::clone(&tracker);
        let first_thread = scope.spawn(move || submit_and_finish(&h1, &o1, &t1));

        assert_eq!(gate_arrived.recv(), Ok(()));

        assert!(export_cell.store(Ok(())) > 0);
        let second = submit_and_finish(&handle, &off_actor_ops, &tracker);
        assert!(matches!(second, Ok(ticket) if ticket.point.get() == 2));
        assert_eq!(last_submitted.load(Ordering::Acquire), 2);
        assert!(matches!(
            handle.ask(|reply| QueueCommand::WaitIdle { reply }),
            Ok(Ok(()))
        ));

        assert!(gate.tell(GateCommand::Release).is_ok());
        let Ok(first_res) = first_thread.join() else {
            panic!("first submit thread must join");
        };
        assert!(matches!(
            first_res,
            Err(VulkanError::Driver {
                operation: GfxOperation::ExportSemaphoreFd,
                result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            })
        ));
    });
    assert_eq!(*destroyed_reader.read(), vec![40]);
    assert!(take_and_stop_queue_actor(&handle, QueueRole::Graphics).is_some());
    assert_eq!(gate.stop_and_wait(), Ok(()));
    tracker.shutdown();
}
