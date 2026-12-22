// SPDX-License-Identifier: MIT

use uvr_actor::ReplySender;

use crate::coordinator::{QueueCommand, XcrdCoordinator};
use crate::error::HRESULT_E_ABORT;
use crate::factory::log_xcrd_error;
use crate::queue::QueueState;
use crate::queue_barrier::{stage_event, stage_signal, stage_status};
use crate::queue_request::stage_request;

impl XcrdCoordinator {
    fn submit_queue(&mut self, handle: u64) {
        let mut next_request_id = self.next_request_id;
        let weak = self.weak.clone();
        let telemetry = self.telemetry.clone();
        let profile_observer = self.profile_observer.clone();
        let drained = self.queues.get_mut(&handle).map(|queue| {
            let (jobs, staged_barriers) = queue.drain_for_submit(
                handle,
                Some(&weak),
                || {
                    let id = next_request_id;
                    next_request_id = next_request_id.wrapping_add(1);
                    id
                },
                &telemetry,
                &profile_observer,
            );
            queue.barriers.activate_barriers(staged_barriers);
            jobs
        });
        self.next_request_id = next_request_id;
        if let Some(jobs) = drained
            && let Err(err) = self.submit_jobs(jobs)
        {
            log_xcrd_error(&err);
        }
    }

    fn close_queue(&mut self, handle: u64, reply: ReplySender<()>) {
        if let Some(queue) = self.queues.get_mut(&handle) {
            queue.closed = true;
            let seqs = queue.cancel_all();
            for seq in seqs {
                queue.barriers.complete_seq(seq, HRESULT_E_ABORT);
            }
            if queue.in_flight == 0 {
                reply.send(());
            } else {
                queue.drain_waiters.push(reply);
            }
        } else {
            reply.send(());
        }
    }

    fn release_queue(&mut self, handle: u64, reply: ReplySender<()>) {
        if let Some(mut queue) = self.queues.remove(&handle) {
            queue.closed = true;
            let seqs = queue.cancel_all();
            for seq in seqs {
                queue.barriers.complete_seq(seq, HRESULT_E_ABORT);
            }
            if queue.in_flight == 0 {
                reply.send(());
            } else {
                queue.drain_waiters.push(reply);
                drop(self.draining_queues.insert(handle, queue));
            }
        } else {
            reply.send(());
        }
    }

    fn enqueue_request(&mut self, handle: u64, req_ptr: u64) {
        let should_submit = self
            .queues
            .get_mut(&handle)
            .is_some_and(|queue| stage_request(queue, req_ptr, &self.files, &self.page_store));
        if should_submit {
            self.submit_queue(handle);
        }
    }

    fn enqueue_status(&mut self, handle: u64, status_ptr: u64, index: usize) {
        let should_submit = self.queues.get_mut(&handle).is_some_and(|queue| {
            stage_status(queue, status_ptr, index, &self.status_arrays);
            queue.auto_submit
        });
        if should_submit {
            self.submit_queue(handle);
        }
    }

    fn enqueue_signal(&mut self, handle: u64, fence_ptr: u64, value: u64) {
        let sink = self.fence_sink.get();
        let should_submit = self.queues.get_mut(&handle).is_some_and(|queue| {
            stage_signal(queue, fence_ptr, value, sink);
            !queue.closed && queue.auto_submit
        });
        if should_submit {
            self.submit_queue(handle);
        }
    }

    fn enqueue_event(&mut self, handle: u64, event_handle: std::num::NonZeroU64) {
        let host = self.carrier_host.get();
        let should_submit = self.queues.get_mut(&handle).is_some_and(|queue| {
            stage_event(queue, event_handle, host);
            !queue.closed && queue.auto_submit
        });
        if should_submit {
            self.submit_queue(handle);
        }
    }

    pub(crate) fn handle_queue_command(&mut self, command: QueueCommand) {
        match command {
            QueueCommand::EnqueueRequest {
                handle,
                req_ptr,
                reply,
            } => {
                self.enqueue_request(handle, req_ptr);
                reply.send(());
            }
            QueueCommand::EnqueueStatus {
                handle,
                status_ptr,
                index,
                reply,
            } => {
                self.enqueue_status(handle, status_ptr, index);
                reply.send(());
            }
            QueueCommand::EnqueueSignal {
                handle,
                fence_ptr,
                value,
                reply,
            } => {
                self.enqueue_signal(handle, fence_ptr, value);
                reply.send(());
            }
            QueueCommand::EnqueueEvent {
                handle,
                event_handle,
                reply,
            } => {
                self.enqueue_event(handle, event_handle);
                reply.send(());
            }
            QueueCommand::SubmitQueue { handle, reply } => {
                self.submit_queue(handle);
                reply.send(());
            }
            QueueCommand::CancelRequestsWithTag {
                handle,
                mask,
                value,
                reply,
            } => {
                if let Some(queue) = self.queues.get_mut(&handle) {
                    let seqs = queue.cancel_with_tag(mask, value);
                    for seq in seqs {
                        queue.barriers.complete_seq(seq, HRESULT_E_ABORT);
                    }
                }
                reply.send(());
            }
            QueueCommand::CloseQueue { handle, reply } => self.close_queue(handle, reply),
            QueueCommand::ReleaseQueue { handle, reply } => self.release_queue(handle, reply),
            QueueCommand::TakeErrorRecord { handle, reply } => {
                let record = self
                    .queues
                    .get_mut(&handle)
                    .map(|queue| queue.errors.take_record());
                reply.send(record);
            }
            QueueCommand::RestoreErrorRecord { handle, record } => {
                if let Some(queue) = self.queues.get_mut(&handle) {
                    queue.errors.restore_if_empty(record);
                }
            }
            QueueCommand::QueryQueueInfo { handle, reply } => {
                let info = self.queues.get(&handle).map(QueueState::query_info);
                reply.send(info);
            }
            QueueCommand::RecordQueueError {
                handle,
                hresult,
                command_type,
            } => {
                if let Some(queue) = self.queues.get_mut(&handle) {
                    queue.errors.record_failure(hresult, command_type);
                }
            }
        }
    }
}
