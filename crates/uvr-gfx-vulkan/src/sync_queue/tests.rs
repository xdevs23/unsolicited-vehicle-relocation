// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ash::vk::{self, Handle};
use uvr_actor::{ConsistentCell, Intake, spawn};
use uvr_gfx_core::{GfxError, GfxOperation, QueueRole, TimelinePoint};

use super::{
    QueueActor, QueueCommand, QueueOps, QueuePresentRequest, QueueSyncState, SyncFdExportResult,
    take_and_stop_queue_actor,
};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;
use crate::sync_waiter::RawQueueSubmit;

struct FakeQueueOps {
    has_sync_fd: bool,
    export_result: ConsistentCell<Result<(), vk::Result>>,
    recreate_result: ConsistentCell<Result<u64, vk::Result>>,
    wait_timeline_result: ConsistentCell<Result<(), vk::Result>>,
    destroyed: ConsistentCell<Vec<u64>>,
    wait_queue_idle_calls: Arc<AtomicUsize>,
    wait_device_idle_calls: Arc<AtomicUsize>,
    panic_on_submit: Arc<AtomicBool>,
}

impl FakeQueueOps {
    fn new(has_sync_fd: bool) -> Self {
        Self {
            has_sync_fd,
            export_result: ConsistentCell::new(Ok(())),
            recreate_result: ConsistentCell::new(Ok(99)),
            wait_timeline_result: ConsistentCell::new(Ok(())),
            destroyed: ConsistentCell::new(Vec::new()),
            wait_queue_idle_calls: Arc::new(AtomicUsize::new(0)),
            wait_device_idle_calls: Arc::new(AtomicUsize::new(0)),
            panic_on_submit: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl QueueOps for FakeQueueOps {
    fn submit(&self, _use_sync2: bool, _raw: &RawQueueSubmit) -> Result<(), VulkanError> {
        assert!(
            !self.panic_on_submit.load(Ordering::Acquire),
            "simulated queue submit panic"
        );
        Ok(())
    }

    fn present(
        &self,
        _swapchain_loader: &ash::khr::swapchain::Device,
        _queue: vk::Queue,
        _request: QueuePresentRequest,
    ) -> Result<bool, VulkanError> {
        Ok(false)
    }

    fn wait_queue_idle(&self, _queue: vk::Queue) -> Result<(), VulkanError> {
        let prev = self.wait_queue_idle_calls.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        Ok(())
    }

    fn wait_device_idle(&self) -> Result<(), VulkanError> {
        let prev = self.wait_device_idle_calls.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
        Ok(())
    }

    fn wait_timeline(
        &self,
        _timeline_sem: vk::Semaphore,
        _point: TimelinePoint,
    ) -> Result<(), VulkanError> {
        (*self.wait_timeline_result.read())
            .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))
    }

    fn confirm_timeline(
        &self,
        _timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint> {
        Some(point)
    }

    fn export_sync_fd(
        &self,
        _binary_sem: vk::Semaphore,
    ) -> Result<SyncFdExportResult, VulkanError> {
        match *self.export_result.read() {
            Ok(()) => Ok(SyncFdExportResult::AlreadySignaled),
            Err(err) => Err(VulkanError::driver(GfxOperation::ExportSemaphoreFd, err)),
        }
    }

    fn enqueue_uring(
        &self,
        _role: QueueRole,
        _point: TimelinePoint,
        _fd: OwnedFd,
    ) -> Result<(), VulkanError> {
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

#[test]
fn queue_actor_propagates_export_and_recreate_errors_and_cleans_up_on_panic() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let ops = FakeQueueOps::new(true);
    let destroyed_reader = ops.destroyed.reader();
    let idle_calls = Arc::clone(&ops.wait_queue_idle_calls);
    let panic_flag = Arc::clone(&ops.panic_on_submit);
    let export_cell = ops.export_result.clone();
    let recreate_cell = ops.recreate_result.clone();

    let actor = QueueActor {
        ops,
        role: QueueRole::Graphics,
        use_sync2: true,
        state: Some(make_state(10, Some(20))),
        tracker: Arc::clone(&tracker),
    };
    let Ok(handle) = spawn("uvr-test-queue", Intake::unbounded(), actor) else {
        panic!("queue actor must spawn");
    };

    assert!(export_cell.store(Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)) > 0);
    let first = handle.ask(|reply| QueueCommand::Submit {
        cmd_buf: vk::CommandBuffer::null(),
        wait_deps: [None, None],
        extra_wait_binary_sem: None,
        extra_signal_binary_sem: None,
        reply,
    });
    assert!(matches!(
        first,
        Ok(Err(VulkanError::Driver {
            operation: GfxOperation::ExportSemaphoreFd,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        }))
    ));
    assert_eq!(*destroyed_reader.read(), vec![20]);

    assert!(recreate_cell.store(Err(vk::Result::ERROR_TOO_MANY_OBJECTS)) > 0);
    let second = handle.ask(|reply| QueueCommand::Submit {
        cmd_buf: vk::CommandBuffer::null(),
        wait_deps: [None, None],
        extra_wait_binary_sem: None,
        extra_signal_binary_sem: None,
        reply,
    });
    assert!(matches!(
        second,
        Ok(Err(VulkanError::Driver {
            operation: GfxOperation::CreateSemaphore,
            result: vk::Result::ERROR_TOO_MANY_OBJECTS,
        }))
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

    let actor = QueueActor {
        ops,
        role: QueueRole::Graphics,
        use_sync2: true,
        state: Some(state),
        tracker,
    };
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
fn wait_device_idle_synchronizes_graphics_and_transfer_actors_in_order() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("tracker must spawn");
    };
    let tracker = Arc::new(tracker);

    let gfx_ops = FakeQueueOps::new(false);
    let xfer_ops = FakeQueueOps::new(false);
    let device_idle_calls = Arc::clone(&xfer_ops.wait_device_idle_calls);

    let Ok(gfx_handle) = spawn(
        "uvr-test-gfx",
        Intake::unbounded(),
        QueueActor {
            ops: gfx_ops,
            role: QueueRole::Graphics,
            use_sync2: true,
            state: Some(make_state(1, None)),
            tracker: Arc::clone(&tracker),
        },
    ) else {
        panic!("graphics queue actor must spawn");
    };
    let Ok(xfer_handle) = spawn(
        "uvr-test-xfer",
        Intake::unbounded(),
        QueueActor {
            ops: xfer_ops,
            role: QueueRole::Transfer,
            use_sync2: true,
            state: Some(make_state(2, None)),
            tracker,
        },
    ) else {
        panic!("transfer queue actor must spawn");
    };

    let idle_res = gfx_handle.ask(|reply| QueueCommand::WaitDeviceIdle {
        transfer: xfer_handle.clone(),
        reply,
    });
    assert!(matches!(idle_res, Ok(Ok(()))));
    assert_eq!(device_idle_calls.load(Ordering::Acquire), 1);

    assert!(take_and_stop_queue_actor(&gfx_handle, QueueRole::Graphics).is_some());
    assert!(take_and_stop_queue_actor(&xfer_handle, QueueRole::Transfer).is_some());
}
