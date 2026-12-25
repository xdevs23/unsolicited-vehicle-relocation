// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::ReplySender;
use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, PipelineResolver, QueueRole, SubmissionTicket,
};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_stride_table::{BufferStrideTableReleaseToken, BufferStrideTableReservation};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::{GlobalVaTableReleaseToken, GlobalVaTableReservation};
use crate::pso_resolve::{PendingAsyncPipelines, SubmittedPipelineJob};
use crate::queue_alias_sync::AliasPlanUndo;
use crate::queue_flush::{BufferSyncCommits, ResolvedSourceFlushes, SourceFlushSnapshot};
use crate::queue_submit::device_submit_gate::SubmitGateOutcome;
use crate::queue_submit_prepare::PreparedExecution;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::state::{RecordedCmdOp, RecordedTouch};
use crate::submit_detail::SnapshotTiming;
use crate::uma_image_stream::BackgroundImageReport;
use crate::uma_image_sync::{ImageDigestCommit, ImageUnreadableCommit};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingSnapshot};
use crate::uma_readability::TitleMemorySnapshot;
use crate::uma_staging_pool::UmaChunkStagingSlot;
use crate::uma_upload_pipeline::UmaImagePreuploadResult;

pub(crate) struct CollectedCommandLists {
    pub(crate) dev_handle: u64,
    pub(crate) role: QueueRole,
    pub(crate) recorded_ops: Vec<RecordedCmdOp>,
    pub(crate) submitted_touches: Vec<Vec<RecordedTouch>>,
    pub(crate) pipeline_resolution: Option<(Arc<dyn PipelineResolver>, Vec<SubmittedPipelineJob>)>,
}

pub(crate) struct SubmitSnapshotOutput {
    pub(crate) desc_cache: DescriptorTableCache,
    pub(crate) uma_snapshot: Option<UmaStagingSnapshot>,
    pub(crate) flush_snapshot: SourceFlushSnapshot,
    pub(crate) pooled_raw_uma: PooledRawUmaBindings,
    pub(crate) timing: SnapshotTiming,
}

pub(crate) struct SubmitTranslateInput {
    pub(crate) queue_handle: u64,
    pub(crate) dev_handle: u64,
    pub(crate) role: QueueRole,
    pub(crate) recorded_ops: Arc<[RecordedCmdOp]>,
    pub(crate) live_guest_mem: bool,
    pub(crate) pending_async: PendingAsyncPipelines,
    pub(crate) desc_cache: DescriptorTableCache,
    pub(crate) pooled_raw_uma: PooledRawUmaBindings,
    pub(crate) uma_prep: Option<UmaStagingPrep>,
    pub(crate) new_uma_staging: Option<(BufferHandle, u64)>,
    pub(crate) resolved_flushes: ResolvedSourceFlushes,
    pub(crate) preupload: UmaImagePreuploadResult,
    pub(crate) page_store: Option<Arc<dyn PhysicalPageStore>>,
}

pub(crate) struct SubmitCommitInput {
    pub(crate) queue_handle: u64,
    pub(crate) dev_handle: u64,
    pub(crate) ticket: SubmissionTicket,
    pub(crate) consumed_waits: Vec<SubmissionTicket>,
    pub(crate) active_staging: Option<BufferHandle>,
    pub(crate) digest_commits: Vec<ImageDigestCommit>,
    pub(crate) unreadable_image_commits: Vec<ImageUnreadableCommit>,
    pub(crate) buffer_sync_commits: BufferSyncCommits,
    pub(crate) gpu_written_images: Vec<ImageHandle>,
    pub(crate) alias_written_images: Vec<ImageHandle>,
    pub(crate) alias_refreshed_images: Vec<ImageHandle>,
    pub(crate) gpu_written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub(crate) global_va_table_reservations: Vec<GlobalVaTableReservation>,
    pub(crate) buffer_stride_table_reservation: Option<BufferStrideTableReservation>,
    pub(crate) retired_raw_uma_buffers: Vec<BufferHandle>,
    pub(crate) background_images: BackgroundImageReport,
    pub(crate) page_store: Option<Arc<dyn PhysicalPageStore>>,
}

pub(crate) enum SubmitTablesMsg {
    AcquireDeviceSubmit {
        dev_handle: u64,
        reply: ReplySender<SubmitGateOutcome>,
    },
    ReleaseDeviceSubmit {
        dev_handle: u64,
    },
    CollectExecuteCommandLists {
        handle: u64,
        list_handles: Vec<u64>,
        reply: ReplySender<Result<CollectedCommandLists, D3D12XError>>,
    },
    SnapshotSubmitPrep {
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        live_guest_mem: bool,
        uncovered_heap_staging: UncoveredHeapStaging,
        title_memory: Option<TitleMemorySnapshot>,
        reply: ReplySender<Result<SubmitSnapshotOutput, D3D12XError>>,
    },
    SelectUmaStagingAlloc {
        dev_handle: u64,
        gpu_dev: Arc<dyn GraphicsDevice>,
        required_size: u64,
        reply: ReplySender<Result<Option<u64>, D3D12XError>>,
    },
    TranslateSubmitExecution {
        input: Box<SubmitTranslateInput>,
        reply: ReplySender<Result<PreparedExecution, D3D12XError>>,
    },
    CommitSubmittedState {
        input: Box<SubmitCommitInput>,
        reply: ReplySender<Vec<BufferHandle>>,
    },
    TakeUmaChunkStagingSlots {
        dev_handle: u64,
        reply: ReplySender<[Option<UmaChunkStagingSlot>; 2]>,
    },
    ReturnUmaChunkStagingSlots {
        dev_handle: u64,
        slots: [Option<UmaChunkStagingSlot>; 2],
        uploaded_any: bool,
        reply: ReplySender<Vec<BufferHandle>>,
    },
    CommitClearedResourceHeapSlots {
        cleared: Vec<(u64, Vec<u32>)>,
        reply: ReplySender<()>,
    },
    UndoAliasPlan {
        dev_handle: u64,
        undo: AliasPlanUndo,
    },
    ReleaseReservedUmaStaging {
        dev_handle: u64,
        buffer: BufferHandle,
        reply: ReplySender<()>,
    },
    ReleaseGlobalVaTableReservations {
        dev_handle: u64,
        tokens: Vec<GlobalVaTableReleaseToken>,
        reply: ReplySender<()>,
    },
    ReleaseBufferStrideTableReservation {
        dev_handle: u64,
        token: BufferStrideTableReleaseToken,
        reply: ReplySender<()>,
    },
    GetQueueWriteSeq {
        handle: u64,
        reply: ReplySender<u64>,
    },
    UpdateQueueWriteSeq {
        handle: u64,
        seq: u64,
        reply: ReplySender<()>,
    },
}
