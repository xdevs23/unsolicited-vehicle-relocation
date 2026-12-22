// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{GfxError, GraphicsDevice, OwnedBufferUploadSlice, QueueRole, SubmissionTicket};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};
use crate::buffer_stride_table::{
    BufferStrideTableReservation, BufferStrideTableReservationGuard,
    destroy_buffer_stride_table_buffer,
};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::global_va_table::{
    GlobalVaTableReservation, GlobalVaTableReservationGuard, destroy_global_va_table_buffers,
};
use crate::object_com::{com_err, com_ok};
use crate::pso_resolve::{
    PendingAsyncPipelines, collect_submitted_pipeline_jobs, record_and_dispatch_touches,
    resolve_submitted_pipelines,
};
use crate::queue_com::notify_graphics_frame_boundary;
use crate::queue_flush::{PersistentFlushJob, commit_uma_buffer_sync};
use crate::queue_submit_diag::map_submit_ops_error;
use crate::queue_submit_prepare::{PreparedExecution, prepare_execution_submission};
use crate::queue_write_value::{
    PendingValueWrite, apply_value_writes, collect_recorded_value_writes,
};
use crate::state::{D3D12XInner, ObjectTables};
use crate::tables_msg::{CollectedCommandLists, SubmitCommitInput};
use crate::uma_image_sync::{
    commit_gpu_written_images, commit_uma_image_digests, commit_uma_unreadable_images,
};
use crate::uma_staging_pool::{
    UmaStagingReservationGuard, destroy_uma_staging_buffer, mark_uma_staging_in_flight,
};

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
) {
    if let Some(queue) = tables.command_queues.get_mut(&input.queue_handle) {
        queue.last_ticket = Some(input.ticket);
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
    if !input.buffer_sync_commits.is_empty() {
        commit_uma_buffer_sync(tables, input.dev_handle, &input.buffer_sync_commits);
    }
    if !input.gpu_written_images.is_empty() {
        commit_gpu_written_images(tables, input.dev_handle, &input.gpu_written_images);
    }
    if let Some(reservation) = &input.global_va_table_reservation
        && let Some(dev) = tables.devices.get_mut(&input.dev_handle)
    {
        dev.global_va_table
            .commit_reservation(reservation, input.ticket);
    }
    if let Some(reservation) = &input.buffer_stride_table_reservation
        && let Some(dev) = tables.devices.get_mut(&input.dev_handle)
    {
        dev.buffer_stride_table
            .commit_reservation(reservation, input.ticket);
    }
}

fn commit_submitted_state(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    ticket: SubmissionTicket,
    consumed_waits: Vec<SubmissionTicket>,
    prepared: &mut PreparedExecution,
) -> Result<(), D3D12XError> {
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
        global_va_table_reservation: prepared.global_va_table_reservation.take(),
        buffer_stride_table_reservation: prepared.buffer_stride_table_reservation.take(),
    })
}

fn flush_prepared_buffers(
    inner: &D3D12XInner,
    flushes: Vec<PersistentFlushJob>,
) -> Result<(), D3D12XError> {
    let mut iter = flushes.into_iter().peekable();
    while let Some((gdev, dst, dst_offset, data)) = iter.next() {
        let mut slices = vec![OwnedBufferUploadSlice {
            dst,
            dst_offset,
            data,
        }];
        while let Some((_, dst, dst_offset, data)) =
            iter.next_if(|next| Arc::ptr_eq(&gdev, &next.0))
        {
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
        let mut upload_count = 0u64;
        let mut total_bytes = 0u64;
        let mut first_err: Option<GfxError> = None;
        for result in uploaded {
            match result {
                Ok(res) => {
                    upload_count = upload_count.saturating_add(1);
                    total_bytes = total_bytes.saturating_add(res.bytes_copied);
                }
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if upload_count > 0 {
            inner.record_dx_metric(DxMetricKind::UmaUpload, upload_count);
            inner.record_dx_metric(DxMetricKind::UmaUploadBytes, total_bytes);
        }
        if let Some(err) = first_err {
            return Err(D3D12XError::from(err));
        }
        if len_mismatch {
            return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
        }
    }
    Ok(())
}

struct SubmittedGpuWork {
    gpu_dev: Arc<dyn GraphicsDevice>,
    ticket: SubmissionTicket,
}

fn execute_prepared_submission(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    mut prepared: PreparedExecution,
) -> Result<Option<SubmittedGpuWork>, D3D12XError> {
    let mut staging_guard =
        UmaStagingReservationGuard::new(inner, dev_handle, prepared.active_staging);
    let mut va_table_guard = GlobalVaTableReservationGuard::new(
        inner,
        dev_handle,
        prepared
            .global_va_table_reservation
            .as_ref()
            .map(GlobalVaTableReservation::release_token),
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

    flush_prepared_buffers(inner, std::mem::take(&mut prepared.flushes))?;

    let mut submitted = None;
    if let Some(sub) = prepared.submission.take() {
        let ticket = sub
            .gpu_dev
            .submit_ops(sub.role, &sub.gpu_ops, &sub.waits)
            .map_err(|e| map_submit_ops_error(inner, dev_handle, sub.role, &sub.gpu_ops, e))?;
        submitted = Some(SubmittedGpuWork {
            gpu_dev: sub.gpu_dev,
            ticket,
        });
        commit_submitted_state(
            inner,
            queue_handle,
            dev_handle,
            ticket,
            sub.waits,
            &mut prepared,
        )?;
        staging_guard.disarm();
        va_table_guard.disarm();
        stride_table_guard.disarm();
    }
    drop(stride_table_guard);
    drop(va_table_guard);
    drop(staging_guard);
    Ok(submitted)
}

fn dispatch_recorded_value_writes(
    inner: &Arc<D3D12XInner>,
    queue_handle: u64,
    submitted: Option<SubmittedGpuWork>,
    value_writes: Vec<PendingValueWrite>,
) -> Result<(), D3D12XError> {
    let queue_write_seq = inner.tables.get_queue_write_seq(queue_handle)?;
    let enqueued_seq = if let Some(work) = submitted {
        match work.gpu_dev.is_ticket_completed(work.ticket) {
            Ok(true) if !inner.has_pending_write_values(queue_write_seq) => {
                apply_value_writes(inner, &value_writes);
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
        apply_value_writes(inner, &value_writes);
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
        recorded_ops: Arc::from(recorded_ops),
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
    let dev_handle = collected.dev_handle;
    let role = collected.role;
    let recorded_ops = collected.recorded_ops;

    let pending_async = match collected.pipeline_resolution {
        Some((ref resolver, ref jobs)) => {
            resolve_submitted_pipelines(inner, dev_handle, resolver.as_ref(), jobs)
        }
        None => PendingAsyncPipelines::new(),
    };

    let prepared = match prepare_execution_submission(
        inner,
        handle,
        dev_handle,
        role,
        Arc::clone(&recorded_ops),
        live_guest_mem,
        pending_async,
    ) {
        Ok(prepared) => prepared,
        Err(err) => return com_err(&err),
    };
    let deferred_draws = prepared.deferred_draws;
    let submitted = match execute_prepared_submission(inner, handle, dev_handle, prepared) {
        Ok(submitted) => submitted,
        Err(err) => return com_err(&err),
    };
    if deferred_draws > 0 {
        inner.record_dx_metric(DxMetricKind::DeferredDraw, deferred_draws);
        if let Some((ref resolver, _)) = collected.pipeline_resolution {
            for _ in 0..deferred_draws {
                resolver.record_deferred_draw();
            }
        }
    }
    let submitted_ticket = submitted.as_ref().map(|work| work.ticket);
    let value_writes = collect_recorded_value_writes(&recorded_ops, live_guest_mem);
    if !value_writes.is_empty()
        && let Err(err) = dispatch_recorded_value_writes(inner, handle, submitted, value_writes)
    {
        return com_err(&err);
    }

    if let Err(err) = record_and_dispatch_touches(inner, collected.submitted_touches) {
        return com_err(&err);
    }
    if let Some((resolver, _)) = collected.pipeline_resolution
        && role == QueueRole::Graphics
    {
        notify_graphics_frame_boundary(inner, dev_handle, resolver.as_ref(), submitted_ticket);
    }

    inner.record_dx_metric(DxMetricKind::Submit, 1);
    inner.record_dx_trace(
        "ExecuteCommandLists",
        handle,
        u64::from(num_lists),
        u64::try_from(recorded_ops.len()).unwrap_or(u64::MAX),
        0,
    );
    com_ok(HRESULT_S_OK)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::{QueueRole, SubmissionTicket, TimelinePoint};

    use crate::abi::D3D12CommandQueueDesc;
    use crate::fence_cascade::dedup_tickets_by_role;
    use crate::queue_submit::commit_submitted_state_on_tables;
    use crate::state::{CommandQueueState, ObjectMeta, ObjectTables, insert_unique};
    use crate::tables_msg::SubmitCommitInput;

    fn make_ticket(role: QueueRole, point: u64) -> SubmissionTicket {
        let Some(nz) = NonZeroU64::new(point) else {
            panic!("test ticket point must be non-zero");
        };
        SubmissionTicket {
            role,
            point: TimelinePoint::new(nz),
        }
    }

    #[test]
    fn commit_submitted_state_preserves_newer_same_role_and_added_role_pending_waits() {
        let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
        let dev_handle = 1;
        let queue_handle = 2;
        let initial_waits = vec![
            make_ticket(QueueRole::Graphics, 5),
            make_ticket(QueueRole::Transfer, 2),
        ];
        let res = insert_unique(
            &mut tables.command_queues,
            queue_handle,
            CommandQueueState {
                meta: ObjectMeta::default(),
                device_handle: dev_handle,
                desc: D3D12CommandQueueDesc::default(),
                last_ticket: None,
                pending_waits: initial_waits.clone(),
                pending_fence_waits: Vec::new(),
                last_write_seq: 0,
            },
        );
        assert!(res.is_ok());

        if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
            queue.pending_waits =
                dedup_tickets_by_role(queue.pending_waits.iter().copied().chain([
                    make_ticket(QueueRole::Graphics, 8),
                    make_ticket(QueueRole::Compute, 3),
                ]));
        }

        let submitted_ticket = make_ticket(QueueRole::Graphics, 9);
        commit_submitted_state_on_tables(
            &mut tables,
            &SubmitCommitInput {
                queue_handle,
                dev_handle,
                ticket: submitted_ticket,
                consumed_waits: initial_waits,
                active_staging: None,
                digest_commits: Vec::new(),
                unreadable_image_commits: Vec::new(),
                buffer_sync_commits: crate::queue_flush::BufferSyncCommits::default(),
                gpu_written_images: Vec::new(),
                global_va_table_reservation: None,
                buffer_stride_table_reservation: None,
            },
        );

        let Some(queue) = tables.command_queues.get(&queue_handle) else {
            panic!("missing queue after commit");
        };
        assert_eq!(queue.last_ticket, Some(submitted_ticket));
        assert_eq!(
            queue.pending_waits,
            vec![
                make_ticket(QueueRole::Graphics, 8),
                make_ticket(QueueRole::Compute, 3),
            ]
        );
    }
}
