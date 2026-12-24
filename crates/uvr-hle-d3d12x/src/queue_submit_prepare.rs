// SPDX-License-Identifier: MIT

#[path = "queue_submit_types.rs"]
mod types;

use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, QueueRole, RecordedGpuOp, SubmissionTicket,
};
use uvr_runtime_core::PhysicalPageStore;

use self::types::{
    AssemblePreparedArgs, abort_global_va_sync, assemble_prepared_execution, build_staging_views,
};
pub(crate) use self::types::{ExecutionContext, GpuSubmission, PreparedExecution};
use crate::buffer_stride_table::{BufferStrideBatch, sync_buffer_stride_table};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::fence_cascade::dedup_tickets_by_role;
use crate::global_va_table::{GlobalVaTableBindings, sync_global_va_table};
use crate::image_binding_resolve::{ImageWriteOverlay, collect_submit_packed_float_overlay};
use crate::queue_alias_sync::{AliasSyncPlan, insert_alias_exports};
use crate::queue_com::resolve_pending_fence_waits;
use crate::queue_flush::{PersistentFlushJob, ResolvedSourceFlushes, snapshot_source_flushes};
use crate::queue_ops::{TranslateOpsCtx, translate_recorded_ops};
use crate::queue_ops_clear::clear_new_stencil_companions;
use crate::queue_ops_query::QueryStagingView;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::resource_heap_sync::{
    mark_slots_for_reresolve, retire_gpu_handle_from_resource_heaps, sync_bound_resource_heaps,
};
use crate::sampler_heap_sync::sync_bound_sampler_heaps;
use crate::state::{ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::submit_detail::SnapshotTiming;
use crate::tables_msg::{SubmitSnapshotOutput, SubmitTranslateInput};
use crate::uma_image_sync::emit_uma_image_upload_prefix;
use crate::uma_mirror::{UmaStagingPrep, UmaStagingView, UmaSubmitSnapshot, snapshot_uma_staging};
use crate::uma_staging_pool::{finalize_uma_staging_commits, install_submit_uma_staging};
use crate::uma_upload_pipeline::UmaImagePreuploadResult;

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
    global_va_bindings: Option<&GlobalVaTableBindings>,
    uploaded_images: &[ImageHandle],
    desc_cache: &mut DescriptorTableCache,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<
    (
        crate::queue_ops::TranslatedOps,
        crate::buffer_stride_table::BufferStrideTableSync,
        usize,
        Vec<ImageHandle>,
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
            global_va_table: global_va_bindings,
            uploaded_images,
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
    let (companion_clears, claimed_stencil_clears) = match ctx.role {
        QueueRole::Transfer => (Vec::new(), Vec::new()),
        QueueRole::Graphics | QueueRole::Compute => {
            clear_new_stencil_companions(tables, ctx.dev_handle, &translated.ops)
        }
    };
    let stencil_init_clear_count = companion_clears.len();
    drop(translated.ops.splice(0..0, companion_clears));
    Ok((
        translated,
        stride_sync,
        stencil_init_clear_count,
        claimed_stencil_clears,
    ))
}

fn sync_descriptor_heaps_for_submit(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    uma_view: Option<UmaStagingView<'_>>,
    write_overlay: Option<&ImageWriteOverlay>,
    obsolete_staging: Option<&(Arc<dyn GraphicsDevice>, BufferHandle)>,
) -> Result<(), D3D12XError> {
    sync_bound_sampler_heaps(tables, ctx.dev_handle, ctx.recorded_ops, ctx.live_guest_mem)?;
    sync_bound_resource_heaps(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        uma_view,
        write_overlay,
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

fn build_gpu_submission(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    preuploaded_images: &[ImageHandle],
    uma_prefix_op_count: usize,
    stencil_init_clear_count: usize,
    mut gpu_ops: Vec<RecordedGpuOp>,
    waits: Vec<SubmissionTicket>,
) -> (Option<GpuSubmission>, AliasSyncPlan) {
    let Some(gpu_dev) = tables.gpu_device_for(ctx.dev_handle) else {
        if let Some(queue) = tables.command_queues.get_mut(&ctx.queue_handle) {
            queue.pending_waits.clear();
        }
        return (None, AliasSyncPlan::default());
    };
    let alias_plan = insert_alias_exports(
        tables,
        ctx.dev_handle,
        preuploaded_images,
        uma_prefix_op_count,
        stencil_init_clear_count,
        &mut gpu_ops,
    );
    let role = if alias_plan.has_exports && ctx.role == QueueRole::Transfer {
        QueueRole::Graphics
    } else {
        ctx.role
    };
    let prev_ticket = tables
        .command_queues
        .get(&ctx.queue_handle)
        .and_then(|q| q.last_ticket);
    let waits = match prev_ticket {
        Some(prev) if prev.role != role => dedup_tickets_by_role(waits.into_iter().chain([prev])),
        _ => waits,
    };
    let submission = GpuSubmission {
        gpu_dev,
        role,
        gpu_ops,
        waits,
    };
    (Some(submission), alias_plan)
}

fn collect_submit_uploaded_images(
    preupload: &UmaImagePreuploadResult,
    uma_prep: Option<&UmaStagingPrep>,
) -> Vec<ImageHandle> {
    let mut uploaded = preupload.uploaded_images();
    if let Some(prep) = uma_prep {
        uploaded.extend(
            prep.packed
                .image_digest_commits
                .iter()
                .filter(|c| c.uploaded)
                .map(|c| c.image),
        );
    }
    uploaded
}

#[derive(Clone, Copy)]
struct HeapTableSyncArgs<'a> {
    uma_view: Option<UmaStagingView<'a>>,
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&'a UmaStagingPrep>,
    pooled_raw_uma: &'a PooledRawUmaBindings,
    uploaded_images: &'a [ImageHandle],
    obsolete_staging: Option<&'a (Arc<dyn GraphicsDevice>, BufferHandle)>,
}

fn sync_submit_tables_and_heaps(
    tables: &mut ObjectTables,
    ctx: &ExecutionContext<'_>,
    args: HeapTableSyncArgs<'_>,
    desc_cache: &mut DescriptorTableCache,
    flushes: &mut Vec<PersistentFlushJob>,
) -> Result<(crate::global_va_table::GlobalVaTableSync, Vec<u64>), D3D12XError> {
    let (write_overlay, affected_packed_float) = collect_submit_packed_float_overlay(
        tables,
        ctx.dev_handle,
        args.uploaded_images,
        ctx.recorded_ops,
        ctx.live_guest_mem,
        desc_cache,
    );
    sync_descriptor_heaps_for_submit(
        tables,
        ctx,
        args.uma_view,
        Some(&write_overlay),
        args.obsolete_staging,
    )?;
    let global_va_sync = sync_global_va_table(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        args.active_staging,
        args.uma_prep,
        args.pooled_raw_uma,
        flushes,
    )
    .inspect_err(|_| {
        mark_slots_for_reresolve(tables, ctx.dev_handle, &affected_packed_float);
    })?;
    Ok((global_va_sync, affected_packed_float))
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
        mut resolved_flushes,
        mut preupload,
        waits,
    } = inputs;
    let mut flushes = std::mem::take(&mut resolved_flushes.flushes);
    let installed =
        install_submit_uma_staging(tables, ctx.dev_handle, uma_prep.as_ref(), new_uma_staging)?;
    let (active_staging, obsolete_staging) = (installed.active, installed.obsolete);
    let (uma_view, query_view) = build_staging_views(active_staging, uma_prep.as_ref());
    let mut gpu_ops = Vec::with_capacity(ctx.recorded_ops.len());
    if let Some(prep) = uma_prep.as_ref() {
        emit_uma_image_upload_prefix(active_staging, &prep.packed.image_uploads, &mut gpu_ops);
    }
    let uma_prefix_op_count = gpu_ops.len();
    let uploaded_images = collect_submit_uploaded_images(&preupload, uma_prep.as_ref());
    let (global_va_sync, affected_packed_float) = sync_submit_tables_and_heaps(
        tables,
        ctx,
        HeapTableSyncArgs {
            uma_view,
            active_staging,
            uma_prep: uma_prep.as_ref(),
            pooled_raw_uma: &pooled_raw_uma,
            uploaded_images: &uploaded_images,
            obsolete_staging: obsolete_staging.as_ref(),
        },
        desc_cache,
        &mut flushes,
    )?;
    let global_va_bindings = global_va_sync
        .bindings
        .is_active()
        .then_some(&global_va_sync.bindings);
    let (mut translated, stride_sync, stencil_init_clear_count, claimed_stencil_clears) =
        match translate_ops_and_stride_table(
            tables,
            ctx,
            RawUmaViews {
                pooled: &pooled_raw_uma,
                staging: uma_view,
                query: query_view,
            },
            global_va_bindings,
            &uploaded_images,
            desc_cache,
            &mut flushes,
        ) {
            Ok(res) => res,
            Err(err) => {
                abort_global_va_sync(tables, ctx.dev_handle, global_va_sync);
                mark_slots_for_reresolve(tables, ctx.dev_handle, &affected_packed_float);
                return Err(err);
            }
        };
    gpu_ops.extend(std::mem::take(&mut translated.ops));
    let background_image_staged_bytes = uma_prep
        .as_ref()
        .map_or(0, |prep| prep.packed.background_image_staged_bytes);
    let (mut digest_commits, mut unreadable_image_commits) =
        finalize_uma_staging_commits(uma_prep, active_staging, &mut flushes);
    let preuploaded_images = preupload.uploaded_images();
    digest_commits.extend(std::mem::take(&mut preupload.digest_commits));
    unreadable_image_commits.extend(std::mem::take(&mut preupload.unreadable_commits));
    let (submission, mut alias_plan) = build_gpu_submission(
        tables,
        ctx,
        &preuploaded_images,
        uma_prefix_op_count,
        stencil_init_clear_count,
        gpu_ops,
        waits,
    );
    alias_plan.undo.claimed_stencil_clears = claimed_stencil_clears;
    alias_plan.undo.reresolve_packed_float_resources = affected_packed_float;
    Ok(assemble_prepared_execution(AssemblePreparedArgs {
        active_staging,
        obsolete_staging,
        flushes,
        resolved_flushes,
        preupload,
        digest_commits,
        unreadable_image_commits,
        translated,
        global_va_sync,
        stride_sync,
        alias_plan,
        background_image_staged_bytes,
        submission,
    }))
}

pub(crate) fn snapshot_submit_prep_on_tables(
    services: &D3D12XServices,
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    uncovered_heap_staging: UncoveredHeapStaging,
    map_version: Option<u64>,
) -> Result<SubmitSnapshotOutput, D3D12XError> {
    let entered_actor_at = Instant::now();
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
    let staging_done_at = Instant::now();
    let flush_snapshot = snapshot_source_flushes(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        &pooled_raw_uma,
        &mut desc_cache,
        map_version,
    )?;
    Ok(SubmitSnapshotOutput {
        desc_cache,
        uma_snapshot,
        flush_snapshot,
        pooled_raw_uma,
        timing: SnapshotTiming {
            entered_actor_at,
            staging: staging_done_at.saturating_duration_since(entered_actor_at),
            flushes: staging_done_at.elapsed(),
        },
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
    let live_img = |img: &ImageHandle| dev.image_refcounts.contains_key(img);
    let live_buf = |buf: &BufferHandle| dev.buffer_refcounts.contains_key(buf);
    if let Some(prep) = input.uma_prep.as_mut() {
        let p = &mut prep.packed;
        p.image_uploads.retain(|u| live_img(&u.image));
        p.image_digest_commits.retain(|c| live_img(&c.image));
        p.image_unreadable_commits.retain(|c| live_img(&c.image));
    }
    let pre = &mut input.preupload;
    pre.digest_commits.retain(|c| live_img(&c.image));
    pre.unreadable_commits.retain(|c| live_img(&c.image));
    let flushes = &mut input.resolved_flushes;
    flushes.flushes.retain(|(_, buf, ..)| live_buf(buf));
    flushes.digest_commits.retain(|c| live_buf(&c.buffer));
    flushes.armed_commits.retain(|c| live_buf(&c.buffer));
    flushes.unreadable_commits.retain(|c| live_buf(&c.buffer));
    input.pooled_raw_uma.retain_live_buffers(|b| live_buf(&b));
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
