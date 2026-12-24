// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::Arc;

use uvr_gfx_core::{PipelineResolver, QueueRole, SubmissionTicket};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::memory_value::{MemoryWait, MemoryWaitCompare};
use crate::object_com::{com_err, com_ok};
use crate::pso_resolve::{
    PendingAsyncPipelines, SubmittedPipelineJob, record_and_dispatch_touches,
    resolve_submitted_pipelines,
};
use crate::queue_com::notify_graphics_frame_boundary;
use crate::queue_submit::{dispatch_recorded_value_writes, prepare_and_execute};
use crate::queue_submit_stages::SubmitRequest;
use crate::queue_write_value::collect_recorded_value_writes;
use crate::state::{D3D12XInner, RecordedCmdOp, RecordedTouch};
use crate::submit_profile::SubmitProfile;
use crate::tables_msg::CollectedCommandLists;

struct PendingMemoryWait {
    wait: MemoryWait,
    logged_read_error: bool,
    unreadable: bool,
}

impl PendingMemoryWait {
    const fn new(wait: MemoryWait) -> Self {
        Self {
            wait,
            logged_read_error: false,
            unreadable: false,
        }
    }
}

struct CommandSegment {
    unresolved_waits: VecDeque<PendingMemoryWait>,
    wait_tickets: Vec<SubmissionTicket>,
    recorded_ops: Vec<RecordedCmdOp>,
}

impl CommandSegment {
    const fn new() -> Self {
        Self {
            unresolved_waits: VecDeque::new(),
            wait_tickets: Vec::new(),
            recorded_ops: Vec::new(),
        }
    }

    fn has_work(&self) -> bool {
        self.recorded_ops.len() > self.unresolved_waits.len()
    }
}

fn split_at_memory_waits(recorded_ops: Vec<RecordedCmdOp>) -> VecDeque<CommandSegment> {
    let mut segments = VecDeque::new();
    let mut current = CommandSegment::new();
    if !recorded_ops
        .iter()
        .any(|op| matches!(op, RecordedCmdOp::WaitMemory { .. }))
    {
        current.recorded_ops = recorded_ops;
        segments.push_back(current);
        return segments;
    }
    for op in recorded_ops {
        if let Some(wait) = MemoryWait::from_recorded(&op) {
            if current.has_work() {
                segments.push_back(std::mem::replace(&mut current, CommandSegment::new()));
            }
            current
                .unresolved_waits
                .push_back(PendingMemoryWait::new(wait));
        }
        current.recorded_ops.push(op);
    }
    segments.push_back(current);
    segments
}

struct BatchPipelines {
    resolver: Arc<dyn PipelineResolver>,
    jobs: Vec<SubmittedPipelineJob>,
    pending_async: Option<PendingAsyncPipelines>,
}

impl BatchPipelines {
    fn resolve_for_segment(
        &mut self,
        inner: &D3D12XInner,
        dev_handle: u64,
    ) -> PendingAsyncPipelines {
        if let Some(pending) = &self.pending_async
            && pending.is_empty()
        {
            return pending.clone();
        }
        let resolved =
            resolve_submitted_pipelines(inner, dev_handle, self.resolver.as_ref(), &self.jobs);
        self.jobs
            .retain(|job| resolved.contains(job.descriptor.pipeline_digest, &job.variant));
        self.pending_async = Some(resolved.clone());
        resolved
    }
}

pub(crate) struct CommandBatch {
    dev_handle: u64,
    role: QueueRole,
    live_guest_mem: bool,
    num_lists: u32,
    op_count: usize,
    segments: VecDeque<CommandSegment>,
    submitted_touches: Vec<Vec<RecordedTouch>>,
    pipelines: Option<BatchPipelines>,
    last_ticket: Option<SubmissionTicket>,
    first_error: Option<D3D12XError>,
}

impl CommandBatch {
    pub(crate) fn new(
        collected: CollectedCommandLists,
        num_lists: u32,
        live_guest_mem: bool,
    ) -> Self {
        Self {
            dev_handle: collected.dev_handle,
            role: collected.role,
            live_guest_mem,
            num_lists,
            op_count: collected.recorded_ops.len(),
            segments: split_at_memory_waits(collected.recorded_ops),
            submitted_touches: collected.submitted_touches,
            pipelines: collected
                .pipeline_resolution
                .map(|(resolver, jobs)| BatchPipelines {
                    resolver,
                    jobs,
                    pending_async: None,
                }),
            last_ticket: None,
            first_error: None,
        }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.segments.is_empty()
    }

    pub(crate) fn awaits_memory(&self) -> bool {
        self.segments
            .front()
            .is_some_and(|segment| !segment.unresolved_waits.is_empty())
    }

    pub(crate) fn has_any_memory_wait(&self) -> bool {
        self.segments.len() > 1 || self.awaits_memory()
    }

    pub(crate) fn front_memory_wait(&self) -> Option<&MemoryWait> {
        self.segments
            .front()
            .and_then(|segment| segment.unresolved_waits.front())
            .map(|pending| &pending.wait)
    }

    pub(crate) fn has_readable_live_memory_wait(&self) -> bool {
        self.live_guest_mem
            && self
                .segments
                .front()
                .and_then(|segment| segment.unresolved_waits.front())
                .is_some_and(|pending| {
                    pending.wait.compare != MemoryWaitCompare::Never && !pending.unreadable
                })
    }

    pub(crate) fn resolve_memory_waits<F>(&mut self, mut resolve: F) -> bool
    where
        F: FnMut(&MemoryWait, Option<u64>) -> Option<Vec<SubmissionTicket>>,
    {
        let Some(segment) = self.segments.front_mut() else {
            return true;
        };
        while let Some(mut pending) = segment.unresolved_waits.pop_front() {
            if pending.wait.compare == MemoryWaitCompare::Always {
                continue;
            }
            if pending.wait.compare == MemoryWaitCompare::Never {
                segment.unresolved_waits.push_front(pending);
                return false;
            }
            let guest_value = if self.live_guest_mem {
                match pending.wait.read_guest_value() {
                    Ok(value) => {
                        pending.unreadable = false;
                        Some(value)
                    }
                    Err(err) => {
                        if !pending.logged_read_error {
                            eprintln!(
                                "uvr-hle-d3d12x: WaitMemory read failed at 0x{:x}: {err}",
                                pending.wait.address
                            );
                            pending.logged_read_error = true;
                        }
                        pending.unreadable = true;
                        None
                    }
                }
            } else {
                None
            };
            let Some(tickets) = resolve(&pending.wait, guest_value) else {
                segment.unresolved_waits.push_front(pending);
                return false;
            };
            segment.wait_tickets.extend(tickets);
        }
        true
    }

    fn note_error(&mut self, err: D3D12XError) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }

    pub(crate) fn run_next_segment(&mut self, inner: &Arc<D3D12XInner>, queue_handle: u64) {
        let Some(segment) = self.segments.pop_front() else {
            return;
        };
        if !segment.wait_tickets.is_empty()
            && let Err(err) = inner
                .tables
                .add_queue_pending_waits(queue_handle, segment.wait_tickets)
        {
            self.note_error(err);
        }
        let recorded_ops: Arc<[RecordedCmdOp]> = Arc::from(segment.recorded_ops);
        let pending_async = match self.pipelines.as_mut() {
            Some(pipelines) => pipelines.resolve_for_segment(inner, self.dev_handle),
            None => PendingAsyncPipelines::new(),
        };
        let profile = SubmitProfile::default();
        let executed = match prepare_and_execute(
            inner,
            SubmitRequest {
                queue_handle,
                dev_handle: self.dev_handle,
                role: self.role,
                recorded_ops: Arc::clone(&recorded_ops),
                live_guest_mem: self.live_guest_mem,
                pending_async,
            },
            &profile,
        ) {
            Ok(executed) => {
                profile.record(inner);
                executed
            }
            Err(err) => {
                profile.record(inner);
                self.note_error(err);
                self.segments.clear();
                return;
            }
        };
        self.record_deferred_draws(inner, executed.deferred_draws);

        let ticket = executed.submitted.as_ref().map(|work| work.ticket);
        self.last_ticket = ticket.or(self.last_ticket);
        let mut value_writes = collect_recorded_value_writes(
            &recorded_ops,
            executed.query_value_writes,
            self.live_guest_mem,
            None,
        );
        let publication = if self.live_guest_mem {
            inner.queue_waits.publish_pending_writes(
                inner,
                queue_handle,
                &value_writes.writes,
                ticket,
            )
        } else {
            inner
                .queue_waits
                .publish_tracked_writes(inner, queue_handle, &recorded_ops, ticket);
            None
        };
        value_writes.publication = publication;
        if !value_writes.is_empty()
            && let Err(err) = dispatch_recorded_value_writes(
                inner,
                queue_handle,
                executed.submitted,
                value_writes,
            )
        {
            inner.queue_waits.retire_writes(publication);
            self.note_error(err);
        }
    }

    fn record_deferred_draws(&self, inner: &D3D12XInner, deferred_draws: u64) {
        if deferred_draws == 0 {
            return;
        }
        inner.record_dx_metric(DxMetricKind::DeferredDraw, deferred_draws);
        if let Some(pipelines) = &self.pipelines {
            for _ in 0..deferred_draws {
                pipelines.resolver.record_deferred_draw();
            }
        }
    }

    pub(crate) fn finish(self, inner: &D3D12XInner, queue_handle: u64) -> ComCallOutcome {
        if let Some(err) = self.first_error {
            return com_err(&err);
        }
        if let Err(err) = record_and_dispatch_touches(inner, self.submitted_touches) {
            return com_err(&err);
        }
        if let Some(pipelines) = self.pipelines
            && self.role == QueueRole::Graphics
        {
            notify_graphics_frame_boundary(
                inner,
                self.dev_handle,
                pipelines.resolver.as_ref(),
                self.last_ticket,
            );
        }
        inner.record_dx_metric(DxMetricKind::Submit, 1);
        inner.record_dx_trace(
            "ExecuteCommandLists",
            queue_handle,
            u64::from(self.num_lists),
            u64::try_from(self.op_count).unwrap_or(u64::MAX),
            0,
        );
        com_ok(HRESULT_S_OK)
    }
}
