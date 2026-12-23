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
    BufferSyncCommits, PersistentFlushJob, ResolvedSourceFlushes, snapshot_source_flushes,
};
use crate::queue_ops::{TranslateOpsCtx, translate_recorded_ops};
use crate::queue_ops_query::QueryStagingView;
use crate::queue_write_value::PendingValueWrite;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::resource_heap_sync::{retire_gpu_handle_from_resource_heaps, sync_bound_resource_heaps};
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::sampler_heap_sync::sync_bound_sampler_heaps;
use crate::state::{D3D12XInner, ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::tables_msg::{SubmitSnapshotOutput, SubmitTranslateInput};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageUnreadableCommit, emit_uma_image_upload_prefix,
};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingView, UmaSubmitSnapshot, snapshot_uma_staging};
use crate::uma_staging_pool::{
    create_uma_staging_buffer, destroy_uma_staging_buffer, finalize_uma_staging_commits,
    install_submit_uma_staging, uma_prep_staging_bytes,
};
use crate::uma_upload_metrics::record_dirty_tracker_state;
use crate::uma_upload_pipeline::{UmaImagePreuploadResult, prepare_uma_and_flushes};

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
    pub preupload_tickets: Vec<SubmissionTicket>,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_image_commits: Vec<ImageUnreadableCommit>,
    pub buffer_sync_commits: BufferSyncCommits,
    pub gpu_written_images: Vec<ImageHandle>,
    pub gpu_written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub query_value_writes: Vec<(usize, PendingValueWrite)>,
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
    pub services: &'a D3D12XServices,
    pub page_store: Option<&'a dyn PhysicalPageStore>,
    pub pending_async: &'a PendingAsyncPipelines,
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

#[derive(Clone, Copy)]
struct RawUmaViews<'a> {
    pooled: &'a PooledRawUmaBindings,
    staging: Option<UmaStagingView<'a>>,
    query: Option<QueryStagingView<'a>>,
}

fn translate_ops_and_stride_table(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    raw_uma: RawUmaViews<'_>,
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
            services: ctx.services,
            page_store: ctx.page_store,
            uma_staging: raw_uma.staging,
            pooled_raw_uma: raw_uma.pooled,
            query_staging: raw_uma.query,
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

struct TranslateStageInputs {
    pooled_raw_uma: PooledRawUmaBindings,
    uma_prep: Option<UmaStagingPrep>,
    new_uma_staging: Option<(BufferHandle, u64)>,
    resolved_flushes: ResolvedSourceFlushes,
    preupload: UmaImagePreuploadResult,
    waits: Vec<SubmissionTicket>,
}

fn build_staging_views(
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&UmaStagingPrep>,
) -> (Option<UmaStagingView<'_>>, Option<QueryStagingView<'_>>) {
    let Some((buffer, prep)) = active_staging.zip(uma_prep) else {
        return (None, None);
    };
    let uma_view = UmaStagingView {
        buffer,
        offsets: &prep.packed.offsets,
        root_view_offsets: &prep.packed.root_view_offsets,
        rectlist_draws: &prep.packed.rectlist_draws,
    };
    let query_view = QueryStagingView {
        buffer,
        query_resolves: &prep.packed.query_resolves,
        staging_bytes: &prep.packed.bytes,
        copy_scratch: prep.packed.copy_scratch,
    };
    (Some(uma_view), Some(query_view))
}

fn translate_prepared_execution(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    desc_cache: &mut DescriptorTableCache,
    inputs: TranslateStageInputs,
) -> Result<PreparedExecution, D3D12XError> {
    let TranslateStageInputs {
        pooled_raw_uma,
        uma_prep,
        new_uma_staging,
        resolved_flushes,
        preupload,
        waits,
    } = inputs;
    let mut flushes = resolved_flushes.flushes;
    let installed =
        install_submit_uma_staging(tables, ctx.dev_handle, uma_prep.as_ref(), new_uma_staging)?;
    let (active_staging, obsolete_staging) = (installed.active, installed.obsolete);
    let (uma_view, query_view) = build_staging_views(active_staging, uma_prep.as_ref());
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
        &pooled_raw_uma,
        &mut flushes,
    )?;
    let global_va_binding = global_va_sync
        .reservation
        .as_ref()
        .map(GlobalVaTableReservation::binding);
    let (translated, stride_sync) = match translate_ops_and_stride_table(
        tables,
        ctx,
        RawUmaViews {
            pooled: &pooled_raw_uma,
            staging: uma_view,
            query: query_view,
        },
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
    let (mut digest_commits, mut unreadable_image_commits) =
        finalize_uma_staging_commits(uma_prep, active_staging, &mut flushes);
    digest_commits.extend(preupload.digest_commits);
    unreadable_image_commits.extend(preupload.unreadable_commits);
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
        preupload_tickets: preupload.tickets,
        digest_commits,
        unreadable_image_commits,
        buffer_sync_commits: BufferSyncCommits {
            digests: resolved_flushes.digest_commits,
            armed: resolved_flushes.armed_commits,
        },
        gpu_written_images: translated.written_images,
        gpu_written_buffer_pages: translated.written_buffer_pages,
        query_value_writes: translated.query_value_writes,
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
    let UmaSubmitSnapshot {
        staging: uma_snapshot,
        pooled: pooled_raw_uma,
    } = snapshot_uma_staging(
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
        &pooled_raw_uma,
        &mut desc_cache,
    )?;
    Ok(SubmitSnapshotOutput {
        desc_cache,
        uma_snapshot,
        flush_snapshot,
        pooled_raw_uma,
    })
}

pub(crate) fn translate_submit_execution_on_tables(
    services: &D3D12XServices,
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
        .preupload
        .digest_commits
        .retain(|commit| dev.image_refcounts.contains_key(&commit.image));
    input
        .preupload
        .unreadable_commits
        .retain(|commit| dev.image_refcounts.contains_key(&commit.image));
    input
        .resolved_flushes
        .flushes
        .retain(|(_, buf, ..)| dev.buffer_refcounts.contains_key(buf));
    input
        .resolved_flushes
        .digest_commits
        .retain(|commit| dev.buffer_refcounts.contains_key(&commit.buffer));
    input
        .resolved_flushes
        .armed_commits
        .retain(|commit| dev.buffer_refcounts.contains_key(&commit.buffer));
    input
        .pooled_raw_uma
        .retain_live_buffers(|buf| dev.buffer_refcounts.contains_key(&buf));
    let ctx = ExecutionContext {
        queue_handle: input.queue_handle,
        dev_handle: input.dev_handle,
        role: input.role,
        recorded_ops: &input.recorded_ops,
        live_guest_mem: input.live_guest_mem,
        services,
        page_store,
        pending_async: &input.pending_async,
    };
    translate_prepared_execution(
        tables,
        &ctx,
        &mut input.desc_cache,
        TranslateStageInputs {
            pooled_raw_uma: input.pooled_raw_uma,
            uma_prep: input.uma_prep,
            new_uma_staging: input.new_uma_staging,
            resolved_flushes: input.resolved_flushes,
            preupload: input.preupload,
            waits,
        },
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
    if live_guest_mem && !snapshot.pooled_raw_uma.is_empty() {
        let page_store = inner.physical_page_store();
        snapshot
            .pooled_raw_uma
            .retain_readable(page_store.as_deref())?;
    }
    let (preupload, uma_prep, resolved_flushes) = prepare_uma_and_flushes(
        inner,
        dev_handle,
        role,
        snapshot.uma_snapshot,
        &snapshot.flush_snapshot,
    )?;
    record_dirty_tracker_state(inner, snapshot.flush_snapshot.dirty_tracker.as_deref());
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
        pooled_raw_uma: snapshot.pooled_raw_uma,
        uma_prep,
        new_uma_staging,
        resolved_flushes,
        preupload,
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
