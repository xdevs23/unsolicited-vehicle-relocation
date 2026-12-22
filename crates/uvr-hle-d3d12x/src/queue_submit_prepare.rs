// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, QueueRole, RecordedGpuOp, SubmissionTicket,
};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_stride_table::{
    BufferStrideBatch, BufferStrideTableReservation, sync_buffer_stride_table,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::{
    GlobalVaTableReservation, GlobalVaTableSync, destroy_global_va_table_buffers,
    sync_global_va_table,
};
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_com::resolve_pending_fence_waits;
use crate::queue_flush::{
    BufferSyncCommits, PersistentFlushJob, ResolvedSourceFlushes, resolve_source_flushes,
    snapshot_source_flushes,
};
use crate::queue_ops::{TranslateOpsCtx, translate_recorded_ops};
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::resource_heap_sync::{retire_gpu_handle_from_resource_heaps, sync_bound_resource_heaps};
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::sampler_heap_sync::sync_bound_sampler_heaps;
use crate::state::{D3D12XInner, ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::tables_msg::{SubmitSnapshotOutput, SubmitTranslateInput};
use crate::uma_image_chunks::preupload_overflow_uma_image_chunks;
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, emit_uma_image_upload_prefix,
};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingView, pack_uma_staging, snapshot_uma_staging};
use crate::uma_staging_pool::{
    create_uma_staging_buffer, destroy_uma_staging_buffer, install_uma_staging_buffer,
};

pub(crate) struct GpuSubmission {
    pub gpu_dev: Arc<dyn GraphicsDevice>,
    pub role: QueueRole,
    pub gpu_ops: Vec<RecordedGpuOp>,
    pub waits: Vec<SubmissionTicket>,
}

pub(crate) struct PreparedExecution {
    pub active_staging: Option<BufferHandle>,
    pub obsolete_staging: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
    pub flushes: Vec<PersistentFlushJob>,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_image_commits: Vec<ImageUnreadableCommit>,
    pub buffer_sync_commits: BufferSyncCommits,
    pub gpu_written_images: Vec<ImageHandle>,
    pub global_va_table_reservation: Option<GlobalVaTableReservation>,
    pub obsolete_global_va_buffers: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
    pub buffer_stride_table_reservation: Option<BufferStrideTableReservation>,
    pub obsolete_buffer_stride_buffer: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
    pub deferred_draws: u64,
    pub submission: Option<GpuSubmission>,
}

pub(crate) struct ExecutionContext<'a> {
    pub queue_handle: u64,
    pub dev_handle: u64,
    pub role: QueueRole,
    pub recorded_ops: &'a [RecordedCmdOp],
    pub live_guest_mem: bool,
    pub page_store: Option<&'a dyn PhysicalPageStore>,
    pub pending_async: &'a PendingAsyncPipelines,
}

fn finalize_uma_staging_commits(
    uma_prep: Option<UmaStagingPrep>,
    active_staging: Option<BufferHandle>,
    flushes: &mut Vec<PersistentFlushJob>,
) -> (Vec<ImageDigestCommit>, Vec<ImageUnreadableCommit>) {
    uma_prep.map_or_else(
        || (Vec::new(), Vec::new()),
        |prep| {
            let commits = if prep.packed.image_uploads.is_empty() || active_staging.is_some() {
                prep.packed.image_digest_commits
            } else {
                Vec::new()
            };
            let unreadable = prep.packed.image_unreadable_commits;
            if let Some(buf) = active_staging
                && !prep.packed.bytes.is_empty()
            {
                flushes.push((prep.gpu_device, buf, 0, prep.packed.bytes));
            }
            (commits, unreadable)
        },
    )
}

fn uma_prep_staging_bytes(uma_prep: Option<&UmaStagingPrep>) -> Option<u64> {
    let prep = uma_prep?;
    let has_refs = !prep.packed.offsets.is_empty()
        || !prep.packed.root_view_offsets.is_empty()
        || !prep.packed.global_va_raw_offsets.is_empty()
        || !prep.packed.rectlist_draws.is_empty()
        || !prep.packed.image_uploads.is_empty();
    if prep.packed.bytes.is_empty() || !has_refs {
        return None;
    }
    u64::try_from(prep.packed.bytes.len()).ok()
}

fn abort_global_va_sync(
    tables: &mut ObjectTables,
    dev_handle: u64,
    global_va_sync: GlobalVaTableSync,
) {
    if let Some(reservation) = global_va_sync.reservation
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        dev.global_va_table
            .release_reservation(reservation.release_token());
    }
    if let Some((gdev, old_bufs)) = global_va_sync.retired_buffers {
        destroy_global_va_table_buffers(gdev.as_ref(), &old_bufs);
    }
}

fn translate_ops_and_stride_table(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    uma_view: Option<UmaStagingView<'_>>,
    global_va_binding: Option<(BufferHandle, u64)>,
    desc_cache: &mut DescriptorTableCache,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<
    (
        crate::queue_ops::TranslatedOps,
        crate::buffer_stride_table::BufferStrideTableSync,
    ),
    D3D12XError,
> {
    let min_storage_align = tables.gpu_device_for(ctx.dev_handle).map_or(4, |g| {
        g.capabilities()
            .limits
            .min_storage_buffer_offset_alignment
            .get()
    });
    let mut stride_batch = BufferStrideBatch::new(min_storage_align);
    let mut translated = translate_recorded_ops(
        tables,
        TranslateOpsCtx {
            dev_handle: ctx.dev_handle,
            uma_staging: uma_view,
            global_va_table: global_va_binding,
            live_guest_mem: ctx.live_guest_mem,
            pending_async: ctx.pending_async,
        },
        ctx.recorded_ops,
        desc_cache,
        &mut stride_batch,
    );
    let stride_sync = sync_buffer_stride_table(
        tables,
        ctx.dev_handle,
        stride_batch,
        &mut translated.ops,
        flushes,
    )?;
    Ok((translated, stride_sync))
}

fn sync_descriptor_heaps_for_submit(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    uma_view: Option<UmaStagingView<'_>>,
    obsolete_staging: Option<&(Arc<dyn GraphicsDevice>, BufferHandle)>,
) -> Result<(), D3D12XError> {
    sync_bound_sampler_heaps(tables, ctx.dev_handle, ctx.recorded_ops, ctx.live_guest_mem)?;
    sync_bound_resource_heaps(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        uma_view,
        ctx.live_guest_mem,
        ctx.page_store,
    )?;
    if let Some((gdev, old_buf)) = obsolete_staging {
        retire_gpu_handle_from_resource_heaps(
            tables,
            ctx.dev_handle,
            gdev.as_ref(),
            Some(*old_buf),
            None,
        );
    }
    Ok(())
}

fn translate_prepared_execution(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    desc_cache: &mut DescriptorTableCache,
    uma_prep: Option<UmaStagingPrep>,
    new_uma_staging: Option<(BufferHandle, u64)>,
    resolved_flushes: ResolvedSourceFlushes,
    waits: Vec<SubmissionTicket>,
) -> Result<PreparedExecution, D3D12XError> {
    let mut flushes = resolved_flushes.flushes;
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
    sync_descriptor_heaps_for_submit(tables, ctx, uma_view, obsolete_staging.as_ref())?;
    let global_va_sync = sync_global_va_table(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        active_staging,
        uma_prep.as_ref(),
        &mut flushes,
    )?;
    let global_va_binding = global_va_sync
        .reservation
        .as_ref()
        .map(GlobalVaTableReservation::binding);
    let (translated, stride_sync) = match translate_ops_and_stride_table(
        tables,
        ctx,
        uma_view,
        global_va_binding,
        desc_cache,
        &mut flushes,
    ) {
        Ok(res) => res,
        Err(err) => {
            abort_global_va_sync(tables, ctx.dev_handle, global_va_sync);
            return Err(err);
        }
    };
    gpu_ops.extend(translated.ops);
    let (digest_commits, unreadable_image_commits) =
        finalize_uma_staging_commits(uma_prep, active_staging, &mut flushes);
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
        unreadable_image_commits,
        buffer_sync_commits: BufferSyncCommits {
            digests: resolved_flushes.digest_commits,
            armed: resolved_flushes.armed_commits,
        },
        gpu_written_images: translated.written_images,
        global_va_table_reservation: global_va_sync.reservation,
        obsolete_global_va_buffers: global_va_sync.retired_buffers,
        buffer_stride_table_reservation: stride_sync.reservation,
        obsolete_buffer_stride_buffer: stride_sync.retired_buffer,
        deferred_draws: translated.deferred_draws,
        submission,
    })
}

pub(crate) fn snapshot_submit_prep_on_tables(
    services: &D3D12XServices,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    uncovered_heap_staging: UncoveredHeapStaging,
) -> Result<SubmitSnapshotOutput, D3D12XError> {
    let mut desc_cache = DescriptorTableCache::new(tables, dev_handle);
    let uma_snapshot = snapshot_uma_staging(
        services,
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        uncovered_heap_staging,
        &mut desc_cache,
    )?;
    let flush_snapshot = snapshot_source_flushes(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        &mut desc_cache,
    )?;
    Ok(SubmitSnapshotOutput {
        desc_cache,
        uma_snapshot,
        flush_snapshot,
    })
}

pub(crate) fn translate_submit_execution_on_tables(
    tables: &mut ObjectTables,
    mut input: SubmitTranslateInput,
    completed_write_seq: u64,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<PreparedExecution, D3D12XError> {
    if !tables.command_queues.contains_key(&input.queue_handle) {
        return Err(D3D12XError::UnknownHandle {
            handle: input.queue_handle,
        });
    }
    resolve_pending_fence_waits(tables, input.queue_handle, completed_write_seq);
    let waits = tables
        .command_queues
        .get(&input.queue_handle)
        .map(|q| q.pending_waits.clone())
        .unwrap_or_default();
    let Some(dev) = tables.devices.get(&input.dev_handle) else {
        return Err(D3D12XError::UnknownHandle {
            handle: input.dev_handle,
        });
    };
    if let Some(prep) = input.uma_prep.as_mut() {
        prep.packed
            .image_uploads
            .retain(|upload| dev.image_refcounts.contains_key(&upload.image));
        prep.packed
            .image_digest_commits
            .retain(|commit| dev.image_refcounts.contains_key(&commit.image));
        prep.packed
            .image_unreadable_commits
            .retain(|commit| dev.image_refcounts.contains_key(&commit.image));
    }
    input
        .resolved_flushes
        .flushes
        .retain(|(_, buf, _, _)| dev.buffer_refcounts.contains_key(buf));
    input
        .resolved_flushes
        .digest_commits
        .retain(|commit| dev.buffer_refcounts.contains_key(&commit.buffer));
    input
        .resolved_flushes
        .armed_commits
        .retain(|commit| dev.buffer_refcounts.contains_key(&commit.buffer));
    let ctx = ExecutionContext {
        queue_handle: input.queue_handle,
        dev_handle: input.dev_handle,
        role: input.role,
        recorded_ops: &input.recorded_ops,
        live_guest_mem: input.live_guest_mem,
        page_store,
        pending_async: &input.pending_async,
    };
    translate_prepared_execution(
        tables,
        &ctx,
        &mut input.desc_cache,
        input.uma_prep,
        input.new_uma_staging,
        input.resolved_flushes,
        waits,
    )
}

pub(crate) fn prepare_execution_submission(
    inner: &D3D12XInner,
    queue_handle: u64,
    dev_handle: u64,
    role: QueueRole,
    recorded_ops: Arc<[RecordedCmdOp]>,
    live_guest_mem: bool,
    pending_async: PendingAsyncPipelines,
) -> Result<PreparedExecution, D3D12XError> {
    let uncovered_heap_staging = materialize_recorded_ops_resources(
        inner,
        dev_handle,
        Arc::clone(&recorded_ops),
        live_guest_mem,
    )?;
    let mut snapshot = inner.tables.snapshot_submit_prep(
        dev_handle,
        Arc::clone(&recorded_ops),
        live_guest_mem,
        uncovered_heap_staging,
    )?;
    if let Some(uma_snap) = snapshot.uma_snapshot.as_mut() {
        preupload_overflow_uma_image_chunks(inner, dev_handle, role, uma_snap)?;
    }
    let uma_prep = match snapshot.uma_snapshot {
        Some(snap) => pack_uma_staging(&inner.services, snap)?,
        None => None,
    };
    let page_store = inner.physical_page_store();
    let resolved_flushes = resolve_source_flushes(&snapshot.flush_snapshot, page_store.as_deref())?;
    let mut new_uma_staging = None;
    if let (Some(prep), Some(required_size)) =
        (uma_prep.as_ref(), uma_prep_staging_bytes(uma_prep.as_ref()))
        && let Some(alloc_size) = inner.tables.select_uma_staging_alloc(
            dev_handle,
            Arc::clone(&prep.gpu_device),
            required_size,
        )?
    {
        let buf = create_uma_staging_buffer(prep.gpu_device.as_ref(), alloc_size)?;
        new_uma_staging = Some((buf, alloc_size));
    }
    let gpu_dev_for_cleanup = uma_prep.as_ref().map(|p| Arc::clone(&p.gpu_device));
    let translate_input = SubmitTranslateInput {
        queue_handle,
        dev_handle,
        role,
        recorded_ops,
        live_guest_mem,
        pending_async,
        desc_cache: snapshot.desc_cache,
        uma_prep,
        new_uma_staging,
        resolved_flushes,
    };
    match inner.tables.translate_submit_execution(translate_input) {
        Ok(prepared) => Ok(prepared),
        Err(err) => {
            if let (Some(gpu_dev), Some((buf, _))) = (gpu_dev_for_cleanup, new_uma_staging) {
                destroy_uma_staging_buffer(gpu_dev.as_ref(), buf);
            }
            Err(err)
        }
    }
}
