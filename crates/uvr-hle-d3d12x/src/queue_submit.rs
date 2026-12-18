// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, QueueRole, RecordedGpuOp, SubmissionTicket,
};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_resolve::{
    collect_submitted_pipeline_jobs, record_and_dispatch_touches, resolve_submitted_pipelines,
};
use crate::queue_com::notify_graphics_frame_boundary;
use crate::queue_flush::{PersistentFlushJob, collect_mapped_source_flushes};
use crate::queue_ops::translate_recorded_ops;
use crate::queue_write_value::{apply_value_writes, collect_recorded_value_writes};
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::state::{D3D12XInner, RecordedCmdOp};
use crate::uma_image_sync::{
    ImageDigestCommit, commit_gpu_written_images, commit_uma_image_digests,
    emit_uma_image_upload_prefix,
};
use crate::uma_mirror::{
    UmaStagingPrep, UmaStagingView, allocate_new_uma_staging, prepare_uma_staging,
};
use crate::uma_staging_pool::{
    UmaStagingReservationGuard, create_uma_staging_buffer, destroy_uma_staging_buffer,
    has_idle_slot_with_capacity, install_uma_staging_buffer, mark_uma_staging_in_flight,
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

struct GpuSubmission {
    gpu_dev: Arc<dyn GraphicsDevice>,
    role: QueueRole,
    gpu_ops: Vec<RecordedGpuOp>,
    waits: Vec<SubmissionTicket>,
}

struct PreparedExecution {
    active_staging: Option<BufferHandle>,
    obsolete_staging: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
    flushes: Vec<PersistentFlushJob>,
    digest_commits: Vec<ImageDigestCommit>,
    gpu_written_images: Vec<ImageHandle>,
    submission: Option<GpuSubmission>,
}

fn finalize_uma_staging_commits(
    uma_prep: Option<crate::uma_mirror::UmaStagingPrep>,
    active_staging: Option<BufferHandle>,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Vec<ImageDigestCommit> {
    uma_prep.map_or_else(Vec::new, |prep| {
        let commits = if prep.packed.image_uploads.is_empty() || active_staging.is_some() {
            prep.packed.image_digest_commits
        } else {
            Vec::new()
        };
        if let Some(buf) = active_staging
            && !prep.packed.bytes.is_empty()
        {
            flushes.push((prep.gpu_device, buf, 0, prep.packed.bytes));
        }
        commits
    })
}

struct ExecutionContext<'a> {
    queue_handle: u64,
    dev_handle: u64,
    role: QueueRole,
    recorded_ops: &'a [RecordedCmdOp],
    live_guest_mem: bool,
}

fn uma_prep_staging_bytes(uma_prep: Option<&UmaStagingPrep>) -> Option<u64> {
    let prep = uma_prep?;
    let has_refs = !prep.packed.offsets.is_empty()
        || !prep.packed.root_view_offsets.is_empty()
        || !prep.packed.rectlist_draws.is_empty()
        || !prep.packed.image_uploads.is_empty();
    if prep.packed.bytes.is_empty() || !has_refs {
        return None;
    }
    u64::try_from(prep.packed.bytes.len()).ok()
}

fn translate_prepared_execution(
    tables: &mut crate::state::ObjectTables,
    ctx: &ExecutionContext<'_>,
    uma_prep: Option<UmaStagingPrep>,
    new_uma_staging: Option<(BufferHandle, u64)>,
    mut flushes: Vec<PersistentFlushJob>,
    waits: Vec<SubmissionTicket>,
) -> Result<PreparedExecution, D3D12XError> {
    let (active_staging, old_staging) = if let (Some(prep), Some(required_size)) =
        (uma_prep.as_ref(), uma_prep_staging_bytes(uma_prep.as_ref()))
    {
        install_uma_staging_buffer(
            tables,
            ctx.dev_handle,
            prep.gpu_device.as_ref(),
            required_size,
            new_uma_staging,
        )?
    } else {
        (None, new_uma_staging.map(|(buf, _)| buf))
    };
    let obsolete_staging = uma_prep
        .as_ref()
        .zip(old_staging)
        .map(|(prep, buf)| (Arc::clone(&prep.gpu_device), buf));
    let uma_view = active_staging
        .zip(uma_prep.as_ref())
        .map(|(buffer, prep)| UmaStagingView {
            buffer,
            offsets: &prep.packed.offsets,
            root_view_offsets: &prep.packed.root_view_offsets,
            rectlist_draws: &prep.packed.rectlist_draws,
        });
    let mut gpu_ops = Vec::with_capacity(ctx.recorded_ops.len());
    if let Some(prep) = uma_prep.as_ref() {
        emit_uma_image_upload_prefix(active_staging, &prep.packed.image_uploads, &mut gpu_ops);
    }
    let translated = translate_recorded_ops(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        uma_view,
        ctx.live_guest_mem,
    );
    gpu_ops.extend(translated.gpu_ops);
    let digest_commits = finalize_uma_staging_commits(uma_prep, active_staging, &mut flushes);
    let submission = tables
        .gpu_device_for(ctx.dev_handle)
        .map(|gpu_dev| GpuSubmission {
            gpu_dev,
            role: ctx.role,
            gpu_ops,
            waits,
        });
    if submission.is_none()
        && let Some(queue) = tables.command_queues.get_mut(&ctx.queue_handle)
    {
        queue.pending_waits.clear();
    }
    Ok(PreparedExecution {
        active_staging,
        obsolete_staging,
        flushes,
        digest_commits,
        gpu_written_images: translated.gpu_written_images,
        submission,
    })
}

fn lock_tables_with_staging<'a>(
    inner: &'a D3D12XInner,
    dev_handle: u64,
    uma_prep: Option<&UmaStagingPrep>,
    new_uma_staging: &mut Option<(BufferHandle, u64)>,
) -> Result<std::sync::MutexGuard<'a, crate::state::ObjectTables>, D3D12XError> {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => {
            if let (Some(prep), Some((buf, _))) = (uma_prep, *new_uma_staging) {
                destroy_uma_staging_buffer(prep.gpu_device.as_ref(), buf);
            }
            return Err(err);
        }
    };
    if new_uma_staging.is_none()
        && let (Some(prep), Some(required_size)) = (uma_prep, uma_prep_staging_bytes(uma_prep))
        && let Some(dev) = tables.devices.get(&dev_handle)
        && !has_idle_slot_with_capacity(
            prep.gpu_device.as_ref(),
            &dev.uma_staging_slots,
            required_size,
        )?
    {
        let gpu_dev = Arc::clone(&prep.gpu_device);
        drop(tables);
        let buf = create_uma_staging_buffer(gpu_dev.as_ref(), required_size)?;
        *new_uma_staging = Some((buf, required_size));
        tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => {
                destroy_uma_staging_buffer(gpu_dev.as_ref(), buf);
                return Err(err);
            }
        };
    }
    Ok(tables)
}

fn prepare_execution_submission(
    inner: &D3D12XInner,
    ctx: &ExecutionContext<'_>,
) -> Result<PreparedExecution, D3D12XError> {
    materialize_recorded_ops_resources(
        inner,
        ctx.dev_handle,
        ctx.recorded_ops,
        ctx.live_guest_mem,
    )?;
    let page_store = inner.physical_page_store();
    let mut uma_prep = {
        let tables = inner.lock_tables()?;
        prepare_uma_staging(
            inner,
            &tables,
            ctx.dev_handle,
            ctx.recorded_ops,
            ctx.live_guest_mem,
        )?
    };
    let mut new_uma_staging = allocate_new_uma_staging(uma_prep.as_ref())?;
    let mut tables = lock_tables_with_staging(
        inner,
        ctx.dev_handle,
        uma_prep.as_ref(),
        &mut new_uma_staging,
    )?;
    let cleanup_new_staging = |prep: Option<&UmaStagingPrep>| {
        if let (Some(prep), Some((buf, _))) = (prep, new_uma_staging) {
            destroy_uma_staging_buffer(prep.gpu_device.as_ref(), buf);
        }
    };
    let Some(waits) = tables
        .command_queues
        .get(&ctx.queue_handle)
        .map(|q| q.pending_waits.clone())
    else {
        drop(tables);
        cleanup_new_staging(uma_prep.as_ref());
        return Err(D3D12XError::UnknownHandle {
            handle: ctx.queue_handle,
        });
    };
    let Some(dev) = tables.devices.get(&ctx.dev_handle) else {
        drop(tables);
        cleanup_new_staging(uma_prep.as_ref());
        return Err(D3D12XError::UnknownHandle {
            handle: ctx.dev_handle,
        });
    };
    if let Some(prep) = uma_prep.as_mut() {
        prep.packed
            .image_uploads
            .retain(|upload| dev.image_refcounts.contains_key(&upload.image));
        prep.packed
            .image_digest_commits
            .retain(|commit| dev.image_refcounts.contains_key(&commit.image));
    }
    let flushes = match collect_mapped_source_flushes(
        &tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        ctx.live_guest_mem,
        page_store,
    ) {
        Ok(flushes) => flushes,
        Err(err) => {
            drop(tables);
            cleanup_new_staging(uma_prep.as_ref());
            return Err(err);
        }
    };
    let gpu_dev_for_cleanup = uma_prep.as_ref().map(|p| Arc::clone(&p.gpu_device));
    match translate_prepared_execution(&mut tables, ctx, uma_prep, new_uma_staging, flushes, waits)
    {
        Ok(prepared) => Ok(prepared),
        Err(err) => {
            drop(tables);
            if let (Some(gpu_dev), Some((buf, _))) = (gpu_dev_for_cleanup, new_uma_staging) {
                destroy_uma_staging_buffer(gpu_dev.as_ref(), buf);
            }
            Err(err)
        }
    }
}

fn commit_submitted_state(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    ticket: SubmissionTicket,
    wait_count: usize,
    prepared: &PreparedExecution,
) -> Result<(), D3D12XError> {
    let mut tables = inner.lock_tables()?;
    if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
        queue.last_ticket = Some(ticket);
        let drain_n = wait_count.min(queue.pending_waits.len());
        drop(queue.pending_waits.drain(..drain_n));
    }
    if let Some(staging_buf) = prepared.active_staging {
        mark_uma_staging_in_flight(&mut tables, dev_handle, staging_buf, ticket);
    }
    if !prepared.digest_commits.is_empty() {
        commit_uma_image_digests(&mut tables, dev_handle, &prepared.digest_commits);
    }
    if !prepared.gpu_written_images.is_empty() {
        commit_gpu_written_images(&mut tables, dev_handle, &prepared.gpu_written_images);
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

    if let Some((gdev, old_buf)) = prepared.obsolete_staging.take() {
        destroy_uma_staging_buffer(gdev.as_ref(), old_buf);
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
        let wait_count = sub.waits.len();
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
            wait_count,
            &prepared,
        )?;
        staging_guard.disarm();
    }
    drop(staging_guard);
    Ok(submitted)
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
    if !value_writes.is_empty() {
        if let Some(work) = submitted {
            match work.gpu_dev.is_ticket_completed(work.ticket) {
                Ok(true) => apply_value_writes(&value_writes),
                Ok(false) => {
                    inner.enqueue_gpu_value_writes(work.gpu_dev, work.ticket, value_writes);
                }
                Err(err) => return com_err(&D3D12XError::from(err)),
            }
        } else {
            apply_value_writes(&value_writes);
        }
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
