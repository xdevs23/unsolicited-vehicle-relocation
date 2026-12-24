// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, QueueRole, RecordedGpuOp, SubmissionTicket,
};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_stride_table::{BufferStrideTableReservation, BufferStrideTableSync};
use crate::global_va_table::{
    GlobalVaTableReservation, GlobalVaTableSync, destroy_global_va_table_buffers,
};
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_alias_sync::{AliasPlanUndo, AliasSyncPlan};
use crate::queue_flush::{BufferSyncCommits, PersistentFlushJob, ResolvedSourceFlushes};
use crate::queue_ops::TranslatedOps;
use crate::queue_ops_query::QueryStagingView;
use crate::queue_write_value::PendingValueWrite;
use crate::state::{ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::uma_image_stream::BackgroundImageReport;
use crate::uma_image_sync::{ImageDigestCommit, ImageUnreadableCommit};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingView};
use crate::uma_upload_pipeline::UmaImagePreuploadResult;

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
    pub alias_written_images: Vec<ImageHandle>,
    pub alias_refreshed_images: Vec<ImageHandle>,
    pub gpu_written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub query_value_writes: Vec<(usize, PendingValueWrite)>,
    pub global_va_table_reservations: Vec<GlobalVaTableReservation>,
    pub obsolete_global_va_buffers: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
    pub buffer_stride_table_reservation: Option<BufferStrideTableReservation>,
    pub obsolete_buffer_stride_buffer: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
    pub deferred_draws: u64,
    pub alias_undo: AliasPlanUndo,
    pub background_images: BackgroundImageReport,
    pub background_image_staged_bytes: u64,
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

pub(super) fn abort_global_va_sync(
    tables: &mut ObjectTables,
    dev_handle: u64,
    global_va_sync: GlobalVaTableSync,
) {
    if !global_va_sync.reservations.is_empty()
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        for reservation in global_va_sync.reservations {
            dev.global_va_table
                .release_reservation(reservation.release_token());
        }
    }
    if let Some((gdev, old_bufs)) = global_va_sync.retired_buffers {
        destroy_global_va_table_buffers(gdev.as_ref(), &old_bufs);
    }
}

pub(super) fn build_staging_views(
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

pub(super) fn merge_alias_written_images(
    mut base: Vec<ImageHandle>,
    extra: Vec<ImageHandle>,
) -> Vec<ImageHandle> {
    let mut seen: HashSet<ImageHandle> = base.iter().copied().collect();
    for img in extra {
        if seen.insert(img) {
            base.push(img);
        }
    }
    base
}

pub(super) struct AssemblePreparedArgs {
    pub active_staging: Option<BufferHandle>,
    pub obsolete_staging: Option<(Arc<dyn GraphicsDevice>, BufferHandle)>,
    pub flushes: Vec<PersistentFlushJob>,
    pub resolved_flushes: ResolvedSourceFlushes,
    pub preupload: UmaImagePreuploadResult,
    pub digest_commits: Vec<ImageDigestCommit>,
    pub unreadable_image_commits: Vec<ImageUnreadableCommit>,
    pub translated: TranslatedOps,
    pub global_va_sync: GlobalVaTableSync,
    pub stride_sync: BufferStrideTableSync,
    pub alias_plan: AliasSyncPlan,
    pub background_image_staged_bytes: u64,
    pub submission: Option<GpuSubmission>,
}

pub(super) fn assemble_prepared_execution(args: AssemblePreparedArgs) -> PreparedExecution {
    let AssemblePreparedArgs {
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
    } = args;
    PreparedExecution {
        active_staging,
        obsolete_staging,
        flushes,
        preupload_tickets: preupload.tickets,
        digest_commits,
        unreadable_image_commits,
        buffer_sync_commits: BufferSyncCommits {
            digests: resolved_flushes.digest_commits,
            armed: resolved_flushes.armed_commits,
            unreadable: resolved_flushes.unreadable_commits,
            possibly_gpu_written: translated.possibly_written_buffer_pages,
            used_global_va_table: translated.used_global_va_table,
        },
        gpu_written_images: translated.written_images,
        alias_written_images: merge_alias_written_images(
            translated.definite_written_images,
            alias_plan.written_images,
        ),
        alias_refreshed_images: alias_plan.refreshed_images,
        gpu_written_buffer_pages: translated.written_buffer_pages,
        query_value_writes: translated.query_value_writes,
        global_va_table_reservations: global_va_sync.reservations,
        obsolete_global_va_buffers: global_va_sync.retired_buffers,
        buffer_stride_table_reservation: stride_sync.reservation,
        obsolete_buffer_stride_buffer: stride_sync.retired_buffer,
        deferred_draws: translated.deferred_draws,
        alias_undo: alias_plan.undo,
        background_images: preupload.background_images,
        background_image_staged_bytes,
        submission,
    }
}
