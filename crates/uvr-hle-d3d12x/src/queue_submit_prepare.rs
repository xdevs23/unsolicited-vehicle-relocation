// SPDX-License-Identifier: MIT

use std::sync::{Arc, MutexGuard};

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, QueueRole, RecordedGpuOp, SubmissionTicket,
};

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::{GlobalVaTableReservation, sync_global_va_table};
use crate::queue_com::resolve_pending_fence_waits;
use crate::queue_flush::{
    BufferPageDigestCommit, PersistentFlushJob, ResolvedSourceFlushes, resolve_source_flushes,
    snapshot_source_flushes,
};
use crate::queue_ops::translate_recorded_ops;
use crate::resource_materialize::materialize_recorded_ops_resources;
use crate::sampler_heap_sync::sync_bound_sampler_heaps;
use crate::state::{D3D12XInner, ObjectTables, RecordedCmdOp};
use crate::uma_image_sync::{ImageDigestCommit, emit_uma_image_upload_prefix};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingView, pack_uma_staging, snapshot_uma_staging};
use crate::uma_staging_pool::{
    create_uma_staging_buffer, destroy_uma_staging_buffer, install_uma_staging_buffer,
    select_uma_staging_alloc_size,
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
    pub buffer_digest_commits: Vec<BufferPageDigestCommit>,
    pub gpu_written_images: Vec<ImageHandle>,
    pub global_va_table_reservation: Option<GlobalVaTableReservation>,
    pub obsolete_global_va_buffers: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
    pub submission: Option<GpuSubmission>,
}

pub(crate) struct ExecutionContext<'a> {
    pub queue_handle: u64,
    pub dev_handle: u64,
    pub role: QueueRole,
    pub recorded_ops: &'a [RecordedCmdOp],
    pub live_guest_mem: bool,
}

fn finalize_uma_staging_commits(
    uma_prep: Option<UmaStagingPrep>,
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
    sync_bound_sampler_heaps(tables, ctx.dev_handle, ctx.recorded_ops, ctx.live_guest_mem)?;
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
    let translated = translate_recorded_ops(
        tables,
        ctx.dev_handle,
        ctx.recorded_ops,
        uma_view,
        global_va_binding,
        ctx.live_guest_mem,
        desc_cache,
    );
    gpu_ops.extend(translated.ops);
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
        buffer_digest_commits: resolved_flushes.digest_commits,
        gpu_written_images: translated.written_images,
        global_va_table_reservation: global_va_sync.reservation,
        obsolete_global_va_buffers: global_va_sync.retired_buffers,
        submission,
    })
}

fn lock_tables_with_staging<'a>(
    inner: &'a D3D12XInner,
    dev_handle: u64,
    uma_prep: Option<&UmaStagingPrep>,
    new_uma_staging: &mut Option<(BufferHandle, u64)>,
) -> Result<MutexGuard<'a, ObjectTables>, D3D12XError> {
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
        && let Some(alloc_size) = select_uma_staging_alloc_size(
            prep.gpu_device.as_ref(),
            &dev.uma_staging_slots,
            required_size,
        )?
    {
        let gpu_dev = Arc::clone(&prep.gpu_device);
        drop(tables);
        let buf = create_uma_staging_buffer(gpu_dev.as_ref(), alloc_size)?;
        *new_uma_staging = Some((buf, alloc_size));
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

pub(crate) fn prepare_execution_submission(
    inner: &D3D12XInner,
    ctx: &ExecutionContext<'_>,
) -> Result<PreparedExecution, D3D12XError> {
    materialize_recorded_ops_resources(
        inner,
        ctx.dev_handle,
        ctx.recorded_ops,
        ctx.live_guest_mem,
    )?;
    let (mut desc_cache, uma_snapshot, flush_snapshot) = {
        let tables = inner.lock_tables()?;
        let mut desc_cache = DescriptorTableCache::new(&tables, ctx.dev_handle);
        let uma_snapshot = snapshot_uma_staging(
            inner,
            &tables,
            ctx.dev_handle,
            ctx.recorded_ops,
            ctx.live_guest_mem,
            &mut desc_cache,
        )?;
        let flush_snapshot = snapshot_source_flushes(
            &tables,
            ctx.dev_handle,
            ctx.recorded_ops,
            ctx.live_guest_mem,
            &mut desc_cache,
        )?;
        (desc_cache, uma_snapshot, flush_snapshot)
    };
    let mut uma_prep = match uma_snapshot {
        Some(snap) => pack_uma_staging(inner, snap)?,
        None => None,
    };
    let mut resolved_flushes =
        resolve_source_flushes(&flush_snapshot, inner.physical_page_store())?;
    let mut new_uma_staging = None;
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
    if !tables.command_queues.contains_key(&ctx.queue_handle) {
        drop(tables);
        cleanup_new_staging(uma_prep.as_ref());
        return Err(D3D12XError::UnknownHandle {
            handle: ctx.queue_handle,
        });
    }
    resolve_pending_fence_waits(&mut tables, ctx.queue_handle, inner.completed_write_seq());
    let waits = tables
        .command_queues
        .get(&ctx.queue_handle)
        .map(|q| q.pending_waits.clone())
        .unwrap_or_default();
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
    resolved_flushes
        .flushes
        .retain(|(_, buf, _, _)| dev.buffer_refcounts.contains_key(buf));
    resolved_flushes
        .digest_commits
        .retain(|commit| dev.buffer_refcounts.contains_key(&commit.buffer));
    let gpu_dev_for_cleanup = uma_prep.as_ref().map(|p| Arc::clone(&p.gpu_device));
    match translate_prepared_execution(
        &mut tables,
        ctx,
        &mut desc_cache,
        uma_prep,
        new_uma_staging,
        resolved_flushes,
        waits,
    ) {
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
