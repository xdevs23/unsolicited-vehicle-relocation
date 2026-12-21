// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{GraphicsDevice, QueueRole, SubmissionTicket};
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
    collect_submitted_pipeline_jobs, record_and_dispatch_touches, resolve_submitted_pipelines,
};
use crate::queue_com::notify_graphics_frame_boundary;
use crate::queue_flush::commit_uma_buffer_digests;
use crate::queue_submit_prepare::{
    ExecutionContext, PreparedExecution, prepare_execution_submission,
};
use crate::queue_write_value::{
    PendingValueWrite, apply_value_writes, collect_recorded_value_writes,
};
use crate::state::D3D12XInner;
use crate::uma_image_sync::{commit_gpu_written_images, commit_uma_image_digests};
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

fn commit_submitted_state(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    ticket: SubmissionTicket,
    consumed_waits: &[SubmissionTicket],
    prepared: &PreparedExecution,
) -> Result<(), D3D12XError> {
    let mut tables = inner.lock_tables()?;
    if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
        queue.last_ticket = Some(ticket);
        queue.pending_waits.retain(|pending| {
            !consumed_waits
                .iter()
                .any(|consumed| consumed.role == pending.role && consumed.point >= pending.point)
        });
    }
    if let Some(staging_buf) = prepared.active_staging {
        mark_uma_staging_in_flight(&mut tables, dev_handle, staging_buf, ticket);
    }
    if !prepared.digest_commits.is_empty() {
        commit_uma_image_digests(&mut tables, dev_handle, &prepared.digest_commits);
    }
    if !prepared.buffer_digest_commits.is_empty() {
        commit_uma_buffer_digests(&mut tables, dev_handle, &prepared.buffer_digest_commits);
    }
    if !prepared.gpu_written_images.is_empty() {
        commit_gpu_written_images(&mut tables, dev_handle, &prepared.gpu_written_images);
    }
    if let Some(reservation) = &prepared.global_va_table_reservation
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        dev.global_va_table.commit_reservation(reservation, ticket);
    }
    if let Some(reservation) = &prepared.buffer_stride_table_reservation
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        dev.buffer_stride_table
            .commit_reservation(reservation, ticket);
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

    for (gdev, gbuf, offset, bytes) in std::mem::take(&mut prepared.flushes) {
        let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if let Err(err) = gdev.upload_buffer(gbuf, offset, &bytes) {
            return Err(D3D12XError::from(err));
        }
        inner.record_dx_metric(DxMetricKind::UmaUpload, 1);
        inner.record_dx_metric(DxMetricKind::UmaUploadBytes, byte_len);
    }

    let mut submitted = None;
    if let Some(sub) = prepared.submission.take() {
        let ticket = sub
            .gpu_dev
            .submit_ops(sub.role, &sub.gpu_ops, &sub.waits)
            .map_err(D3D12XError::from)?;
        submitted = Some(SubmittedGpuWork {
            gpu_dev: sub.gpu_dev,
            ticket,
        });
        commit_submitted_state(
            inner,
            queue_handle,
            dev_handle,
            ticket,
            &sub.waits,
            &prepared,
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
    let queue_write_seq = {
        let tables = inner.lock_tables()?;
        tables
            .command_queues
            .get(&queue_handle)
            .map_or(0, |q| q.last_write_seq)
    };
    let enqueued_seq = if let Some(work) = submitted {
        match work.gpu_dev.is_ticket_completed(work.ticket) {
            Ok(true) if !inner.has_pending_write_values(queue_write_seq) => {
                apply_value_writes(&value_writes);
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
        apply_value_writes(&value_writes);
        None
    };
    if let Some(seq) = enqueued_seq {
        let mut tables = inner.lock_tables()?;
        if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
            queue.last_write_seq = queue.last_write_seq.max(seq);
        }
    }
    Ok(())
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

    let (dev_handle, role, recorded_ops, submitted_touches, pipeline_resolution) = {
        let tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_err(&err),
        };
        let Some((dev_handle, queue_type)) = tables
            .command_queues
            .get(&handle)
            .map(|q| (q.device_handle, q.desc.queue_type))
        else {
            return com_err(&D3D12XError::UnknownHandle { handle });
        };

        let mut recorded_ops = Vec::new();
        let mut per_list_touches = Vec::with_capacity(list_handles.len());
        for &cmd_handle in &list_handles {
            let Some(cmd) = tables.command_lists.get(&cmd_handle) else {
                return com_err(&D3D12XError::UnknownHandle { handle: cmd_handle });
            };
            if !cmd.closed {
                return com_err(&D3D12XError::InvalidArgument);
            }
            recorded_ops.extend_from_slice(&cmd.recorded_ops);
            per_list_touches.push(cmd.recorded_touches.clone());
        }

        let role = queue_role_for(queue_type);
        let resolution = tables.pipeline_resolver_for(dev_handle).map(|resolver| {
            let jobs = collect_submitted_pipeline_jobs(&tables, dev_handle, &per_list_touches);
            (resolver, jobs)
        });
        (dev_handle, role, recorded_ops, per_list_touches, resolution)
    };

    if let Some((ref resolver, ref jobs)) = pipeline_resolution {
        resolve_submitted_pipelines(inner, dev_handle, resolver.as_ref(), jobs);
    }

    let exec_ctx = ExecutionContext {
        queue_handle: handle,
        dev_handle,
        role,
        recorded_ops: &recorded_ops,
        live_guest_mem,
    };
    let prepared = match prepare_execution_submission(inner, &exec_ctx) {
        Ok(prepared) => prepared,
        Err(err) => return com_err(&err),
    };
    let submitted = match execute_prepared_submission(inner, handle, dev_handle, prepared) {
        Ok(submitted) => submitted,
        Err(err) => return com_err(&err),
    };
    let submitted_ticket = submitted.as_ref().map(|work| work.ticket);
    let value_writes = collect_recorded_value_writes(&recorded_ops, live_guest_mem);
    if !value_writes.is_empty()
        && let Err(err) = dispatch_recorded_value_writes(inner, handle, submitted, value_writes)
    {
        return com_err(&err);
    }

    if let Err(err) = record_and_dispatch_touches(inner, &submitted_touches) {
        return com_err(&err);
    }
    if let Some((resolver, _)) = pipeline_resolution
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
    use crate::queue_submit::commit_submitted_state;
    use crate::queue_submit_prepare::PreparedExecution;
    use crate::state::{CommandQueueState, D3D12XInner, ObjectMeta, insert_unique};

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
        let inner = D3D12XInner::new();
        let dev_handle = 1;
        let queue_handle = 2;
        let initial_waits = vec![
            make_ticket(QueueRole::Graphics, 5),
            make_ticket(QueueRole::Transfer, 2),
        ];
        {
            let Ok(mut tables) = inner.lock_tables() else {
                panic!("tables lock poisoned");
            };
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
        }

        let submitted_ticket = make_ticket(QueueRole::Graphics, 9);
        let prepared = PreparedExecution {
            active_staging: None,
            obsolete_staging: None,
            flushes: Vec::new(),
            digest_commits: Vec::new(),
            buffer_digest_commits: Vec::new(),
            gpu_written_images: Vec::new(),
            global_va_table_reservation: None,
            obsolete_global_va_buffers: None,
            buffer_stride_table_reservation: None,
            obsolete_buffer_stride_buffer: None,
            submission: None,
        };
        let commit_res = commit_submitted_state(
            &inner,
            queue_handle,
            dev_handle,
            submitted_ticket,
            &initial_waits,
            &prepared,
        );
        assert!(commit_res.is_ok());

        let Ok(tables) = inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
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
