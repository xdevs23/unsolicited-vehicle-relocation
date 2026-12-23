// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{ActorHandle, Intake, ReplyReceiver, ReplySender, spawn};
use uvr_gfx_core::{QueueRole, RecordedGpuOp, SubmissionTicket};

use super::{
    BdaSupport, MockControlMsg, MockExecutionMsg, MockGpuActor, MockGpuMsg, MockGpuMutation,
    MockGpuState, MockUpload,
};

struct MockGpuActorGuard {
    handle: ActorHandle<MockGpuMsg>,
}

impl Drop for MockGpuActorGuard {
    fn drop(&mut self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-hle-d3d12x test mock actor shutdown wait failed: {err}");
        }
    }
}

#[derive(Clone)]
pub struct MockGpuHandle {
    actor: Arc<MockGpuActorGuard>,
}

impl MockGpuHandle {
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(MockGpuState::new())
    }

    #[must_use]
    pub fn with_state(state: MockGpuState) -> Self {
        let actor = MockGpuActor::new(state);
        let handle = match spawn("uvr-d3d12-test-gpu", Intake::unbounded(), actor) {
            Ok(handle) => handle,
            Err(err) => panic!("failed spawning test mock GPU actor: {err}"),
        };
        Self {
            actor: Arc::new(MockGpuActorGuard { handle }),
        }
    }

    pub(in super::super) fn ask<R: Send + 'static>(
        &self,
        build: impl FnOnce(ReplySender<R>) -> MockGpuMsg,
    ) -> R {
        match self.actor.handle.ask(build) {
            Ok(value) => value,
            Err(err) => panic!("test mock GPU actor ask failed: {err}"),
        }
    }

    fn mutate(&self, mutation: MockGpuMutation) {
        self.ask(|reply| MockGpuMsg::Control(MockControlMsg::Mutate(mutation, reply)));
    }

    #[must_use]
    pub fn snapshot(&self) -> MockGpuState {
        self.ask(|reply| MockGpuMsg::Control(MockControlMsg::Snapshot(reply)))
    }

    #[must_use]
    pub fn take_submitted_ops(&self) -> Vec<RecordedGpuOp> {
        self.ask(|reply| MockGpuMsg::Control(MockControlMsg::TakeSubmittedOps(reply)))
    }

    #[must_use]
    pub fn take_uploads(&self) -> Vec<MockUpload> {
        self.ask(|reply| MockGpuMsg::Control(MockControlMsg::TakeUploads(reply)))
    }

    #[must_use]
    pub fn take_ops_and_uploads(&self) -> (Vec<RecordedGpuOp>, Vec<MockUpload>) {
        self.ask(|reply| MockGpuMsg::Control(MockControlMsg::TakeOpsAndUploads(reply)))
    }

    pub fn set_bda_support(&self, bda: BdaSupport) {
        self.mutate(MockGpuMutation::SetBdaSupport(bda));
    }

    pub fn set_fail_next_alloc_oom(&self, count: u32) {
        self.mutate(MockGpuMutation::SetFailNextAllocOom(count));
    }

    pub fn set_fail_presentation_open(&self, fail: bool) {
        self.mutate(MockGpuMutation::SetFailPresentationOpen(fail));
    }

    pub fn set_fail_next_upload_count(&self, count: u32) {
        self.mutate(MockGpuMutation::SetFailNextUploadCount(count));
    }

    pub fn set_fail_next_submit(&self, fail: bool) {
        self.mutate(MockGpuMutation::SetFailNextSubmit(fail));
    }

    pub fn set_fail_next_resource_heap_update(&self, count: u32) {
        self.mutate(MockGpuMutation::SetFailNextResourceHeapUpdate(count));
    }

    pub fn set_completed_point(&self, point: u64) {
        self.mutate(MockGpuMutation::SetCompletedPoint(point));
    }

    pub fn stage_next_upload_with(&self, ticket: SubmissionTicket) {
        self.mutate(MockGpuMutation::StageNextUploadWith(ticket));
    }

    pub fn set_role_completed_point(&self, role: QueueRole, point: u64) {
        self.mutate(MockGpuMutation::SetRoleCompletedPoint(role, point));
    }

    pub fn release_held_tickets(&self, point: Option<u64>) {
        self.mutate(MockGpuMutation::ReleaseHeldTickets(point));
    }

    pub fn clear_submitted_ops(&self) {
        self.mutate(MockGpuMutation::ClearSubmittedOps);
    }

    pub fn clear_uploads(&self) {
        self.mutate(MockGpuMutation::ClearUploads);
    }

    fn wait_until<F>(&self, build: F, label: &str)
    where
        F: FnOnce(ReplySender<Option<ReplyReceiver<()>>>) -> MockExecutionMsg,
    {
        if let Some(rx) = self.ask(|reply| MockGpuMsg::Execution(build(reply)))
            && let Err(err) = rx.recv()
        {
            panic!("{label} interrupted: {err}");
        }
    }

    pub fn wait_for_wait_ticket_calls(&self, min_calls: usize) {
        self.wait_until(
            |reply| MockExecutionMsg::WaitForWaitTicketCalls(min_calls, reply),
            "wait_for_wait_ticket_calls",
        );
    }

    pub fn wait_for_completed_point(&self, min_point: u64) {
        self.wait_until(
            |reply| MockExecutionMsg::WaitForCompletedPoint(min_point, reply),
            "wait_for_completed_point",
        );
    }
}
