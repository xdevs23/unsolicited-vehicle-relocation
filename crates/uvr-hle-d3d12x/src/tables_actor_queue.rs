// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_actor::reply_channel;

use super::{D3D12TablesActor, FenceWaiter};
use crate::error::D3D12XError;
use crate::fence_cascade::{advance_fence_and_cascade, dedup_tickets_by_role};
use crate::fence_com::{
    fence_get_completed_value_on_tables, fence_get_completed_value_ptr_on_tables,
    fence_invoke_object_slot_on_tables, fence_set_event_on_tables,
    poll_or_register_fence_wait_on_tables,
};
use crate::queue_alias_sync::undo_alias_plan;
use crate::queue_com::{
    queue_invoke_object_slot_on_tables, queue_signal_on_tables, queue_wait_on_tables,
};
use crate::queue_page_mappings::invalidate_remapped_uma_resources_on_tables;
use crate::queue_present::prepare_present_on_tables;
use crate::queue_submit::device_submit_gate::SubmitGateOutcome;
use crate::queue_submit::{
    collect_execute_command_lists_on_tables, commit_submitted_state_on_tables,
};
use crate::queue_submit_prepare::{
    snapshot_submit_prep_on_tables, translate_submit_execution_on_tables,
};
use crate::resource_heap_sync::commit_cleared_resource_heap_slots;
use crate::tables_msg::{
    FenceQueryMsg, FenceSyncMsg, FenceTablesMsg, FenceWaitStep, QueueTablesMsg, SubmitTablesMsg,
};
use crate::uma_staging_pool::{
    release_reserved_uma_staging, return_uma_chunk_staging_slots, select_uma_staging_alloc_size,
    take_uma_chunk_staging_slots,
};
use crate::uma_upload_metrics::record_raw_span_activity;

impl D3D12TablesActor {
    fn handle_queue_signal(
        &mut self,
        handle: u64,
        fence_handle: u64,
        value: u64,
        completed_write_seq: u64,
    ) -> Result<crate::fence_cascade::FenceAdvanceEffects, uvr_runtime_core::ComCallOutcome> {
        let res = queue_signal_on_tables(
            &mut self.tables,
            handle,
            fence_handle,
            value,
            completed_write_seq,
        );
        if let Ok(ref effects) = res {
            if effects.advanced_any {
                self.wake_fence_waiters(None);
            } else if !effects.worker_jobs.is_empty() {
                self.wake_fence_waiters(Some(fence_handle));
            }
        }
        res
    }

    fn record_frame_boundary_on_tables(&mut self, dev_handle: u64) -> Option<std::num::NonZeroU64> {
        self.tables.devices.get_mut(&dev_handle).and_then(|dev| {
            let now = Instant::now();
            let prev = dev.last_frame_instant.replace(now)?;
            let elapsed_ns =
                u64::try_from(now.saturating_duration_since(prev).as_nanos()).unwrap_or(u64::MAX);
            std::num::NonZeroU64::new(elapsed_ns)
        })
    }

    fn handle_invalidate_remapped_uma(
        &mut self,
        dev_handle: u64,
        spans: &crate::queue_page_mappings::RemappedVaSpans,
    ) -> Option<crate::queue_page_mappings::EvictedRawUmaBuffers> {
        let evicted =
            invalidate_remapped_uma_resources_on_tables(&mut self.tables, dev_handle, spans);
        if evicted.is_some() {
            record_raw_span_activity(&self.services, &mut self.tables, dev_handle);
        }
        evicted
    }

    pub(crate) fn handle_queue(&mut self, msg: QueueTablesMsg) {
        let completed_write_seq = self.services.fence_sync.completed_write_seq();
        match msg {
            QueueTablesMsg::InvokeObjectSlot {
                handle,
                slot,
                args,
                reply,
            } => reply.send(queue_invoke_object_slot_on_tables(
                &self.services,
                &mut self.tables,
                handle,
                slot,
                args.as_slice(),
            )),
            QueueTablesMsg::Signal {
                handle,
                fence_handle,
                value,
                reply,
            } => reply.send(self.handle_queue_signal(
                handle,
                fence_handle,
                value,
                completed_write_seq,
            )),
            QueueTablesMsg::Wait {
                handle,
                fence_handle,
                value,
                reply,
            } => reply.send(queue_wait_on_tables(
                &mut self.tables,
                handle,
                fence_handle,
                value,
                completed_write_seq,
            )),
            QueueTablesMsg::AddPendingWaits { handle, tickets } => {
                if let Some(queue) = self.tables.command_queues.get_mut(&handle) {
                    queue.pending_waits =
                        dedup_tickets_by_role(queue.pending_waits.iter().copied().chain(tickets));
                }
            }
            QueueTablesMsg::RecordFrameBoundary { dev_handle, reply } => {
                reply.send(self.record_frame_boundary_on_tables(dev_handle));
            }
            QueueTablesMsg::LookupQueueDevice { handle, reply } => {
                let res = self
                    .tables
                    .command_queues
                    .get(&handle)
                    .map(|q| {
                        let dev_handle = q.device_handle;
                        let dirty_tracker = self
                            .tables
                            .devices
                            .get(&dev_handle)
                            .map(|dev| Arc::clone(&dev.uma_dirty_tracker));
                        (dev_handle, dirty_tracker)
                    })
                    .ok_or(D3D12XError::UnknownHandle { handle });
                reply.send(res);
            }
            QueueTablesMsg::InvalidateRemappedUmaResources {
                dev_handle,
                spans,
                reply,
            } => reply.send(self.handle_invalidate_remapped_uma(dev_handle, &spans)),
            QueueTablesMsg::PreparePresent {
                handle,
                present_res_handle,
                reply,
            } => reply.send(prepare_present_on_tables(
                &mut self.tables,
                handle,
                present_res_handle,
                completed_write_seq,
            )),
            QueueTablesMsg::RestorePresentSwapchain {
                dev_handle,
                swapchain,
                swapchain_owner,
                eager_fallback_extent,
                init_failed,
                reply,
            } => {
                let displaced = if let Some(dev) = self.tables.devices.get_mut(&dev_handle) {
                    let previous = std::mem::replace(&mut dev.swapchain, swapchain);
                    dev.swapchain_owner = swapchain_owner;
                    dev.eager_fallback_extent = eager_fallback_extent;
                    if init_failed {
                        dev.swapchain_init_failed = true;
                    }
                    previous
                } else {
                    swapchain
                };
                reply.send(displaced);
            }
        }
    }

    fn handle_submit_release_and_seq(&mut self, msg: SubmitTablesMsg) {
        match msg {
            SubmitTablesMsg::AcquireDeviceSubmit { dev_handle, reply } => {
                if let Some(dev) = self.tables.devices.get_mut(&dev_handle) {
                    dev.submit_gate.acquire(reply);
                } else {
                    reply.send(SubmitGateOutcome::Closed);
                }
            }
            SubmitTablesMsg::ReleaseDeviceSubmit { dev_handle } => {
                if let Some(dev) = self.tables.devices.get_mut(&dev_handle) {
                    dev.submit_gate.release();
                }
            }
            SubmitTablesMsg::CommitSubmittedState { input, reply } => {
                let destroy_raw_uma_now =
                    commit_submitted_state_on_tables(&mut self.tables, &input);
                record_raw_span_activity(&self.services, &mut self.tables, input.dev_handle);
                reply.send(destroy_raw_uma_now);
            }
            SubmitTablesMsg::TakeUmaChunkStagingSlots { dev_handle, reply } => {
                reply.send(take_uma_chunk_staging_slots(&mut self.tables, dev_handle));
            }
            SubmitTablesMsg::ReturnUmaChunkStagingSlots {
                dev_handle,
                slots,
                uploaded_any,
                reply,
            } => {
                reply.send(return_uma_chunk_staging_slots(
                    &mut self.tables,
                    dev_handle,
                    slots,
                    uploaded_any,
                ));
            }
            SubmitTablesMsg::CommitClearedResourceHeapSlots { cleared, reply } => {
                commit_cleared_resource_heap_slots(&mut self.tables, &cleared);
                reply.send(());
            }
            SubmitTablesMsg::UndoAliasPlan { dev_handle, undo } => {
                undo_alias_plan(&mut self.tables, dev_handle, undo);
            }
            SubmitTablesMsg::ReleaseReservedUmaStaging {
                dev_handle,
                buffer,
                reply,
            } => {
                release_reserved_uma_staging(&mut self.tables, dev_handle, buffer);
                reply.send(());
            }
            SubmitTablesMsg::ReleaseGlobalVaTableReservations {
                dev_handle,
                tokens,
                reply,
            } => {
                if let Some(dev) = self.tables.devices.get_mut(&dev_handle) {
                    for token in tokens {
                        dev.global_va_table.release_reservation(token);
                    }
                }
                reply.send(());
            }
            SubmitTablesMsg::ReleaseBufferStrideTableReservation {
                dev_handle,
                token,
                reply,
            } => {
                if let Some(dev) = self.tables.devices.get_mut(&dev_handle) {
                    dev.buffer_stride_table.release_reservation(token);
                }
                reply.send(());
            }
            SubmitTablesMsg::GetQueueWriteSeq { handle, reply } => {
                let seq = self
                    .tables
                    .command_queues
                    .get(&handle)
                    .map_or(0, |q| q.last_write_seq);
                reply.send(seq);
            }
            SubmitTablesMsg::UpdateQueueWriteSeq { handle, seq, reply } => {
                if let Some(queue) = self.tables.command_queues.get_mut(&handle) {
                    queue.last_write_seq = queue.last_write_seq.max(seq);
                }
                reply.send(());
            }
            _ => {}
        }
    }

    pub(crate) fn handle_submit(&mut self, msg: SubmitTablesMsg) {
        match msg {
            SubmitTablesMsg::CollectExecuteCommandLists {
                handle,
                list_handles,
                reply,
            } => {
                reply.send(collect_execute_command_lists_on_tables(
                    &self.tables,
                    handle,
                    &list_handles,
                ));
            }
            SubmitTablesMsg::SnapshotSubmitPrep {
                dev_handle,
                recorded_ops,
                live_guest_mem,
                uncovered_heap_staging,
                title_memory,
                reply,
            } => {
                reply.send(snapshot_submit_prep_on_tables(
                    &self.services,
                    &mut self.tables,
                    dev_handle,
                    &recorded_ops,
                    live_guest_mem,
                    uncovered_heap_staging,
                    title_memory.as_ref(),
                ));
            }
            SubmitTablesMsg::SelectUmaStagingAlloc {
                dev_handle,
                gpu_dev,
                required_size,
                reply,
            } => {
                let res = self
                    .tables
                    .devices
                    .get(&dev_handle)
                    .map_or(Ok(None), |dev| {
                        select_uma_staging_alloc_size(
                            gpu_dev.as_ref(),
                            &dev.uma_staging_slots,
                            required_size,
                        )
                    });
                reply.send(res);
            }
            SubmitTablesMsg::TranslateSubmitExecution { input, reply } => {
                let completed_write_seq = self.services.fence_sync.completed_write_seq();
                let page_store = input.page_store.clone();
                reply.send(translate_submit_execution_on_tables(
                    &self.services,
                    &mut self.tables,
                    *input,
                    completed_write_seq,
                    page_store.as_deref(),
                ));
            }
            other => self.handle_submit_release_and_seq(other),
        }
    }

    pub(super) fn handle_fence(&mut self, msg: FenceTablesMsg) {
        let completed_write_seq = self.services.fence_sync.completed_write_seq();
        match msg {
            FenceTablesMsg::Query(query) => self.handle_fence_query(query, completed_write_seq),
            FenceTablesMsg::Sync(sync) => self.handle_fence_sync(sync, completed_write_seq),
        }
    }

    fn handle_fence_query(&mut self, msg: FenceQueryMsg, completed_write_seq: u64) {
        match msg {
            FenceQueryMsg::InvokeObjectSlot {
                handle,
                slot,
                args,
                reply,
            } => {
                reply.send(fence_invoke_object_slot_on_tables(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args.as_slice(),
                ));
            }
            FenceQueryMsg::GetCompletedValue { handle, reply } => {
                let (completed, effects) = fence_get_completed_value_on_tables(
                    &mut self.tables,
                    handle,
                    completed_write_seq,
                );
                if effects.advanced_any {
                    self.wake_fence_waiters(None);
                }
                reply.send((completed, effects));
            }
            FenceQueryMsg::GetCompletedValuePtr { handle, reply } => {
                let (ptr, effects) = fence_get_completed_value_ptr_on_tables(
                    &mut self.tables,
                    handle,
                    completed_write_seq,
                );
                if effects.advanced_any {
                    self.wake_fence_waiters(None);
                }
                reply.send((ptr, effects));
            }
        }
    }

    fn handle_fence_sync(&mut self, msg: FenceSyncMsg, completed_write_seq: u64) {
        match msg {
            FenceSyncMsg::AdvanceAndCascade {
                handle,
                value,
                require_exists,
                reply,
            } => {
                if require_exists && !self.tables.fences.contains_key(&handle) {
                    reply.send(Err(D3D12XError::UnknownHandle { handle }));
                    return;
                }
                let effects =
                    advance_fence_and_cascade(&mut self.tables, handle, value, completed_write_seq);
                self.wake_fence_waiters(None);
                reply.send(Ok(effects));
            }
            FenceSyncMsg::SetEventOnCompletion {
                handle,
                target_value,
                event_handle,
                reply,
            } => {
                let res = fence_set_event_on_tables(
                    &mut self.tables,
                    &self.services.fence_sync,
                    handle,
                    target_value,
                    event_handle,
                );
                if let Ok(ref effects) = res
                    && effects.advanced_any
                {
                    self.wake_fence_waiters(None);
                }
                reply.send(res);
            }
            FenceSyncMsg::PollOrRegisterWait {
                handle,
                target_value,
                reply,
            } => {
                let fence_waiters = &mut self.fence_waiters;
                let mut register_waiter = |fence_handle: u64| {
                    let (tx, rx) = reply_channel();
                    fence_waiters.push(FenceWaiter {
                        fence_handle,
                        reply: tx,
                    });
                    rx
                };
                let res = poll_or_register_fence_wait_on_tables(
                    &mut self.tables,
                    &self.services.fence_sync,
                    handle,
                    target_value,
                    &mut register_waiter,
                );
                if let Ok(
                    FenceWaitStep::Completed { ref effects }
                    | FenceWaitStep::WaitGpuTickets { ref effects, .. }
                    | FenceWaitStep::RetryAfterEffects { ref effects },
                ) = res
                    && effects.advanced_any
                {
                    self.wake_fence_waiters(None);
                }
                reply.send(res);
            }
            FenceSyncMsg::NotifyAllWaiters { reply } => {
                self.wake_fence_waiters(None);
                reply.send(());
            }
        }
    }

    pub(super) fn handle_release_com(
        &mut self,
        iface_id: u32,
        handle: u64,
    ) -> crate::release::ReleaseOutcome {
        let outcome = crate::release::remove_com_object(&mut self.tables, iface_id, handle);
        if outcome.removed_fence {
            self.wake_fence_waiters(Some(handle));
        }
        if matches!(
            outcome.cleanup,
            Some(crate::release::ReleaseCleanup::Device { .. })
        ) {
            crate::uma_upload_metrics::record_raw_span_resident_bytes(&self.services, &self.tables);
        }
        outcome
    }
}
