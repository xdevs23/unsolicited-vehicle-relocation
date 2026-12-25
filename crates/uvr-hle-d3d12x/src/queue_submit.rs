// SPDX-License-Identifier: MIT

#[path = "device_submit_gate.rs"]
pub(crate) mod device_submit_gate;

use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, GfxError, GraphicsDevice, OwnedBufferUploadSlice, QueueRole, SubmissionTicket,
};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64};
use uvr_runtime_core::{ComCallOutcome, SubmitStage};

use self::device_submit_gate::DeviceSubmitGuard;
use crate::abi::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};
use crate::buffer_stride_table::{
    BufferStrideTableReservation, BufferStrideTableReservationGuard,
    destroy_buffer_stride_table_buffer,
};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fence_cascade::dedup_tickets_by_role;
use crate::global_va_table::{
    GlobalVaTableReservation, GlobalVaTableReservationGuard, destroy_global_va_table_buffers,
};
use crate::object_com::{com_err, com_ok};
use crate::pso_resolve::collect_submitted_pipeline_jobs;
use crate::queue_batch::CommandBatch;
use crate::queue_flush::{
    PersistentFlushJob, commit_uma_buffer_sync_with_store,
    record_gpu_written_buffer_pages_with_store,
};
use crate::queue_op::{QueueOp, submit_queue_op};
use crate::queue_submit_diag::map_submit_ops_error;
use crate::queue_submit_prepare::{
    PreparedExecution, destroy_obsolete_raw_uma_buffers, take_obsolete_raw_uma_buffers,
};
use crate::queue_submit_stages::{
    GpuWorkInflightGuard, SubmitRequest, prepare_execution_submission,
};
use crate::queue_write_value::{PendingValueWrite, ValueWriteBatch};
use crate::raw_uma_heap_buffers::filter_global_va_deferred;
use crate::state::{D3D12XInner, ObjectTables};
use crate::submit_detail::submit_to_gpu;
use crate::submit_profile::SubmitProfile;
use crate::tables_msg::{CollectedCommandLists, SubmitCommitInput};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;
use crate::uma_image_stream::BackgroundImagePacer;
use crate::uma_image_sync::{
    commit_gpu_written_images, commit_uma_image_digests, commit_uma_unreadable_images,
};
use crate::uma_staging_pool::{
    UmaStagingReservationGuard, destroy_uma_staging_buffer, mark_uma_staging_in_flight,
};
use crate::uma_upload_metrics::UmaUploadTally;

fn queue_role_for(queue_type: u32) -> QueueRole {
    match queue_type {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => QueueRole::Compute,
        D3D12_COMMAND_LIST_TYPE_COPY => QueueRole::Transfer,
        _ => QueueRole::Graphics,
    }
}

fn read_command_list_handles(num_lists: u32, lists_ptr: u64) -> Result<Vec<u64>, D3D12XError> {
    let mut list_handles = Vec::new();
    for idx in 0..num_lists {
        let slot_addr = u64::from(idx)
            .checked_mul(8)
            .and_then(|off| lists_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller passed `ppCommandLists` containing `num_lists` `ID3D12CommandList *` pointers.
        let cmd_ptr = unsafe { read_u64(slot_addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
        // SAFETY: Each non-null element of `ppCommandLists` is a guest `ID3D12GraphicsCommandList` COM proxy.
        let cmd_handle =
            unsafe { read_com_proxy_handle(cmd_ptr, ComInterfaceId::D3D12GraphicsCommandList) }
                .map_err(|_| D3D12XError::InvalidArgument)?;
        list_handles
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        list_handles.push(cmd_handle);
    }
    Ok(list_handles)
}

pub(crate) fn commit_submitted_state_on_tables(
    tables: &mut ObjectTables,
    input: &SubmitCommitInput,
) -> Vec<BufferHandle> {
    if let Some(queue) = tables.command_queues.get_mut(&input.queue_handle) {
        queue.last_ticket = Some(input.ticket);
        queue.last_tickets =
            dedup_tickets_by_role(queue.last_tickets.iter().copied().chain([input.ticket]));
        queue.pending_waits.retain(|pending| {
            !input
                .consumed_waits
                .iter()
                .any(|consumed| consumed.role == pending.role && consumed.point >= pending.point)
        });
    }
    if let Some(staging_buf) = input.active_staging {
        mark_uma_staging_in_flight(tables, input.dev_handle, staging_buf, input.ticket);
    }
    if !input.digest_commits.is_empty() {
        commit_uma_image_digests(tables, input.dev_handle, &input.digest_commits);
    }
    if !input.unreadable_image_commits.is_empty() {
        commit_uma_unreadable_images(tables, input.dev_handle, &input.unreadable_image_commits);
    }
    let page_store = input.page_store.as_deref();
    if !input.buffer_sync_commits.is_empty() {
        commit_uma_buffer_sync_with_store(
            tables,
            input.dev_handle,
            &input.buffer_sync_commits,
            page_store,
        );
    }
    for (buf, page_ranges) in &input.gpu_written_buffer_pages {
        record_gpu_written_buffer_pages_with_store(
            tables,
            input.dev_handle,
            *buf,
            page_ranges,
            page_store,
        );
    }
    if !input.gpu_written_images.is_empty()
        || !input.alias_written_images.is_empty()
        || !input.alias_refreshed_images.is_empty()
    {
        commit_gpu_written_images(
            tables,
            input.dev_handle,
            &input.gpu_written_images,
            &input.alias_written_images,
            &input.alias_refreshed_images,
        );
    }
    if let Some(dev) = tables.devices.get_mut(&input.dev_handle)
        && let Some(gpu_dev) = dev.gpu_device.as_ref()
    {
        let max_bytes = BackgroundImagePacer::ceiling_bytes(uma_image_chunk_budget_bytes(
            gpu_dev.capabilities(),
        ));
        dev.background_images
            .note_submit(input.background_images, max_bytes);
    }
    let destroy_raw_uma_now = filter_global_va_deferred(
        tables,
        input.dev_handle,
        input.retired_raw_uma_buffers.clone(),
    );
    if !input.global_va_table_reservations.is_empty()
        && let Some(dev) = tables.devices.get_mut(&input.dev_handle)
    {
        for reservation in &input.global_va_table_reservations {
            dev.global_va_table
                .commit_reservation(reservation, input.ticket);
        }
    }
    if let Some(reservation) = &input.buffer_stride_table_reservation
        && let Some(dev) = tables.devices.get_mut(&input.dev_handle)
    {
        dev.buffer_stride_table
            .commit_reservation(reservation, input.ticket);
    }
    destroy_raw_uma_now
}

fn commit_submitted_state(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    ticket: SubmissionTicket,
    consumed_waits: Vec<SubmissionTicket>,
    retired_raw_uma_buffers: Vec<BufferHandle>,
    prepared: &mut PreparedExecution,
) -> Result<Vec<BufferHandle>, D3D12XError> {
    inner.tables.commit_submitted_state(SubmitCommitInput {
        queue_handle,
        dev_handle,
        ticket,
        consumed_waits,
        active_staging: prepared.active_staging,
        digest_commits: std::mem::take(&mut prepared.digest_commits),
        unreadable_image_commits: std::mem::take(&mut prepared.unreadable_image_commits),
        buffer_sync_commits: std::mem::take(&mut prepared.buffer_sync_commits),
        gpu_written_images: std::mem::take(&mut prepared.gpu_written_images),
        alias_written_images: std::mem::take(&mut prepared.alias_written_images),
        alias_refreshed_images: std::mem::take(&mut prepared.alias_refreshed_images),
        gpu_written_buffer_pages: std::mem::take(&mut prepared.gpu_written_buffer_pages),
        global_va_table_reservations: std::mem::take(&mut prepared.global_va_table_reservations),
        buffer_stride_table_reservation: prepared.buffer_stride_table_reservation.take(),
        retired_raw_uma_buffers,
        background_images: prepared.background_images,
        page_store: inner.physical_page_store(),
    })
}

pub(crate) fn flush_prepared_buffers(
    inner: &D3D12XInner,
    flushes: Vec<PersistentFlushJob>,
) -> Result<Vec<SubmissionTicket>, D3D12XError> {
    let mut flush_tickets = Vec::new();
    let mut iter = flushes.into_iter().peekable();
    while let Some((gdev, dst, dst_offset, data, attribution)) = iter.next() {
        let mut attributions = vec![attribution];
        let mut slices = vec![OwnedBufferUploadSlice {
            dst,
            dst_offset,
            data,
        }];
        while let Some((_, dst, dst_offset, data, attribution)) =
            iter.next_if(|next| Arc::ptr_eq(&gdev, &next.0))
        {
            attributions.push(attribution);
            slices.push(OwnedBufferUploadSlice {
                dst,
                dst_offset,
                data,
            });
        }
        let expected_len = slices.len();
        let uploaded = gdev
            .upload_buffers_owned(slices)
            .map_err(D3D12XError::from)?;
        let len_mismatch = uploaded.len() != expected_len;
        let mut tally = UmaUploadTally::default();
        let mut first_err: Option<GfxError> = None;
        for (result, attribution) in uploaded.into_iter().zip(attributions) {
            match result {
                Ok(res) => {
                    tally.add(attribution, res.bytes_copied);
                    if let Some(ticket) = res.ticket {
                        flush_tickets.push(ticket);
                    }
                }
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        tally.record(inner);
        if let Some(err) = first_err {
            return Err(D3D12XError::from(err));
        }
        if len_mismatch {
            return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
        }
    }
    Ok(dedup_tickets_by_role(flush_tickets))
}

pub(crate) struct SubmittedGpuWork {
    gpu_dev: Arc<dyn GraphicsDevice>,
    pub(crate) ticket: SubmissionTicket,
}

fn execute_prepared_submission(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    mut prepared: PreparedExecution,
    profile: &SubmitProfile,
) -> Result<Option<SubmittedGpuWork>, D3D12XError> {
    let mut staging_guard =
        UmaStagingReservationGuard::new(inner, dev_handle, prepared.active_staging);
    let mut va_table_guard = GlobalVaTableReservationGuard::new(
        inner,
        dev_handle,
        prepared
            .global_va_table_reservations
            .iter()
            .map(GlobalVaTableReservation::release_token)
            .collect(),
    );
    let mut stride_table_guard = BufferStrideTableReservationGuard::new(
        inner,
        dev_handle,
        prepared
            .buffer_stride_table_reservation
            .as_ref()
            .map(BufferStrideTableReservation::release_token),
    );

    if let Some((gdev, old_buf)) = prepared.obsolete_staging.take() {
        destroy_uma_staging_buffer(gdev.as_ref(), old_buf);
    }
    if let Some((gdev, old_bufs)) = prepared.obsolete_global_va_buffers.take() {
        destroy_global_va_table_buffers(gdev.as_ref(), &old_bufs);
    }
    if let Some((gdev, old_buf)) = prepared.obsolete_buffer_stride_buffer.take() {
        destroy_buffer_stride_table_buffer(gdev.as_ref(), old_buf);
    }

    let flushes = std::mem::take(&mut prepared.flushes);
    let total_flush_bytes = flushes.iter().fold(0u64, |acc, (_, _, _, data, _)| {
        acc.saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX))
    });
    let bg_upload_started = (prepared.background_image_staged_bytes > 0).then(Instant::now);
    let flush_tickets = profile.time(SubmitStage::Upload, || {
        flush_prepared_buffers(inner, flushes)
    })?;
    if let Some(started) = bg_upload_started
        && total_flush_bytes > 0
    {
        let scaled = started.elapsed().as_nanos().saturating_mul(u128::from(
            prepared
                .background_image_staged_bytes
                .min(total_flush_bytes),
        )) / u128::from(total_flush_bytes);
        prepared.background_images.elapsed =
            prepared
                .background_images
                .elapsed
                .saturating_add(Duration::from_nanos(
                    u64::try_from(scaled).unwrap_or(u64::MAX),
                ));
    }
    let preupload_tickets = std::mem::take(&mut prepared.preupload_tickets);

    let mut submitted = None;
    if let Some(sub) = prepared.submission.take() {
        let submit_waits: Cow<'_, [SubmissionTicket]> =
            if flush_tickets.is_empty() && preupload_tickets.is_empty() {
                Cow::Borrowed(&sub.waits)
            } else {
                Cow::Owned(dedup_tickets_by_role(
                    sub.waits
                        .iter()
                        .copied()
                        .chain(preupload_tickets)
                        .chain(flush_tickets),
                ))
            };
        let ticket = submit_to_gpu(inner, profile, &sub, &submit_waits)
            .map_err(|e| map_submit_ops_error(inner, dev_handle, sub.role, &sub.gpu_ops, e))?;
        let (obsolete_gdev, retired_raw_uma) =
            take_obsolete_raw_uma_buffers(prepared.obsolete_raw_uma_buffers.take());
        submitted = Some(SubmittedGpuWork {
            gpu_dev: sub.gpu_dev,
            ticket,
        });
        let destroy_raw_uma_now = profile.time(SubmitStage::Commit, || {
            commit_submitted_state(
                inner,
                queue_handle,
                dev_handle,
                ticket,
                sub.waits,
                retired_raw_uma,
                &mut prepared,
            )
        })?;
        destroy_obsolete_raw_uma_buffers(obsolete_gdev, destroy_raw_uma_now);
        staging_guard.disarm();
        va_table_guard.disarm();
        stride_table_guard.disarm();
    }
    drop(stride_table_guard);
    drop(va_table_guard);
    drop(staging_guard);
    Ok(submitted)
}

pub(crate) struct ExecutedSubmission {
    pub(crate) deferred_draws: u64,
    pub(crate) query_value_writes: Vec<(usize, PendingValueWrite)>,
    pub(crate) submitted: Option<SubmittedGpuWork>,
}

pub(crate) fn prepare_and_execute(
    inner: &D3D12XInner,
    request: SubmitRequest,
    profile: &SubmitProfile,
) -> Result<ExecutedSubmission, D3D12XError> {
    let (queue_handle, dev_handle) = (request.queue_handle, request.dev_handle);
    let submit_gate = DeviceSubmitGuard::acquire(inner, dev_handle)?;
    let mut prepared = prepare_execution_submission(inner, request, profile)?;
    let deferred_draws = prepared.deferred_draws;
    let query_value_writes = std::mem::take(&mut prepared.query_value_writes);
    let alias_undo = std::mem::take(&mut prepared.alias_undo);
    let submitted = execute_prepared_submission(inner, queue_handle, dev_handle, prepared, profile)
        .inspect_err(|_| inner.tables.undo_alias_plan(dev_handle, alias_undo))?;
    drop(submit_gate);
    Ok(ExecutedSubmission {
        deferred_draws,
        query_value_writes,
        submitted,
    })
}

pub(crate) fn dispatch_recorded_value_writes(
    inner: &Arc<D3D12XInner>,
    queue_handle: u64,
    submitted: Option<SubmittedGpuWork>,
    value_writes: ValueWriteBatch,
) -> Result<(), D3D12XError> {
    let queue_write_seq = inner.tables.get_queue_write_seq(queue_handle)?;
    let enqueued_seq = if let Some(work) = submitted {
        match work.gpu_dev.is_ticket_completed(work.ticket) {
            Ok(true) if !inner.has_pending_write_values(queue_write_seq) => {
                inner.land_value_writes(&value_writes);
                None
            }
            Ok(true | false) => {
                inner.enqueue_gpu_value_writes(Some(work.gpu_dev), vec![work.ticket], value_writes)
            }
            Err(err) => return Err(D3D12XError::from(err)),
        }
    } else if inner.has_pending_write_values(queue_write_seq) {
        inner.enqueue_gpu_value_writes(None, Vec::new(), value_writes)
    } else {
        inner.land_value_writes(&value_writes);
        None
    };
    if let Some(seq) = enqueued_seq {
        inner.tables.update_queue_write_seq(queue_handle, seq)?;
    }
    Ok(())
}

pub(crate) fn collect_execute_command_lists_on_tables(
    tables: &ObjectTables,
    handle: u64,
    list_handles: &[u64],
) -> Result<CollectedCommandLists, D3D12XError> {
    let Some((dev_handle, queue_type)) = tables
        .command_queues
        .get(&handle)
        .map(|q| (q.device_handle, q.desc.queue_type))
    else {
        return Err(D3D12XError::UnknownHandle { handle });
    };

    let mut recorded_ops = Vec::new();
    let mut per_list_touches = Vec::with_capacity(list_handles.len());
    for &cmd_handle in list_handles {
        let Some(cmd) = tables.command_lists.get(&cmd_handle) else {
            return Err(D3D12XError::UnknownHandle { handle: cmd_handle });
        };
        if !cmd.closed {
            return Err(D3D12XError::InvalidArgument);
        }
        recorded_ops.extend_from_slice(&cmd.recorded_ops);
        per_list_touches.push(cmd.recorded_touches.clone());
    }

    let role = queue_role_for(queue_type);
    let pipeline_resolution = tables.pipeline_resolver_for(dev_handle).map(|resolver| {
        let jobs = collect_submitted_pipeline_jobs(tables, dev_handle, &per_list_touches);
        (resolver, jobs)
    });
    Ok(CollectedCommandLists {
        dev_handle,
        role,
        recorded_ops,
        submitted_touches: per_list_touches,
        pipeline_resolution,
    })
}

pub(crate) fn queue_execute_command_lists(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let num_lists = arg_u32_at(args, 0).unwrap_or(0);
    let lists_ptr = args.get(1).copied().unwrap_or(0);
    if num_lists == 0 || lists_ptr == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let _gpu_work_guard = GpuWorkInflightGuard::enter(inner);

    let list_handles = match read_command_list_handles(num_lists, lists_ptr) {
        Ok(handles) => handles,
        Err(err) => return com_err(&err),
    };
    let collected = match inner
        .tables
        .collect_execute_command_lists(handle, list_handles)
    {
        Ok(collected) => collected,
        Err(err) => return com_err(&err),
    };
    let batch = CommandBatch::new(collected, num_lists, live_guest_mem);
    submit_queue_op(inner, handle, QueueOp::Execute(Box::new(batch)))
}

#[cfg(test)]
#[path = "queue_submit_tests.rs"]
mod tests;
