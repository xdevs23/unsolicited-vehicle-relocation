// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Weak};

use uvr_actor::{ReplyReceiver, ReplySender};
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, ImageUsageFlags, PipelineResolver, QueueRole,
    SubmissionTicket, SurfaceHandleOwner, Swapchain,
};
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome, PhysicalPageStore};

use crate::abi::{D3D12Box, D3D12Range};
use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::buffer_stride_table::{BufferStrideTableReleaseToken, BufferStrideTableReservation};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::fast_cmd_ops::{PipelinedCmdOp, PipelinedDeviceOp};
use crate::fence_cascade::FenceAdvanceEffects;
use crate::global_va_table::{GlobalVaTableReleaseToken, GlobalVaTableReservation};
use crate::pso_resolve::{PendingAsyncPipelines, ResolvedPipelineEntry, SubmittedPipelineJob};
use crate::queue_alias_sync::AliasPlanUndo;
use crate::queue_flush::{BufferSyncCommits, ResolvedSourceFlushes, SourceFlushSnapshot};
use crate::queue_page_mappings::{EvictedRawUmaBuffers, RemappedVaSpans};
use crate::queue_present::PresentJob;
use crate::queue_submit_prepare::PreparedExecution;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{RawUmaHeapSpanCommit, RawUmaHeapSpanPrep, UncoveredHeapStaging};
use crate::release::ReleaseOutcome;
use crate::resource_image::{BackingCreateOutcome, ImageCommitOutcome, MaterializeStep};
use crate::resource_image_upgrade::ImageUpgradeCommit;
use crate::resource_materialize::MaterializePlan;
use crate::resource_materialize_batch::{
    BufferBatchCommitEntry, BufferBatchCommitOutcome, ImageBatchCommitEntry,
    ImageBatchCommitOutcome,
};
use crate::resource_materialize_ops::UnmaterializedOps;
use crate::state::{
    BlobState, DeserializerState, DeviceState, RecordedCmdOp, RecordedTouch,
    VersionedDeserializerState,
};
use crate::submit_detail::SnapshotTiming;
use crate::uma_image_stream::BackgroundImageReport;
use crate::uma_image_sync::{ImageDigestCommit, ImageUnreadableCommit};
use crate::uma_mirror::{UmaStagingPrep, UmaStagingSnapshot};
use crate::uma_staging_pool::UmaChunkStagingSlot;
use crate::uma_upload_pipeline::UmaImagePreuploadResult;

const COM_ARGS_INLINE_CAPACITY: usize = 10;

pub(crate) enum ComArgs {
    Inline {
        values: [u64; COM_ARGS_INLINE_CAPACITY],
        len: u8,
    },
    Heap(Vec<u64>),
}

impl ComArgs {
    pub(crate) fn from_slice(args: &[u64]) -> Self {
        if let Ok(len) = u8::try_from(args.len())
            && args.len() <= COM_ARGS_INLINE_CAPACITY
        {
            let mut values = [0u64; COM_ARGS_INLINE_CAPACITY];
            values[..args.len()].copy_from_slice(args);
            Self::Inline { values, len }
        } else {
            Self::Heap(args.to_vec())
        }
    }

    pub(crate) fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { values, len } => &values[..usize::from(*len)],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

pub(crate) enum ComTablesMsg {
    Device {
        handle: u64,
        slot: u16,
        args: ComArgs,
        ctx: ComInvokeContext,
        reply: ReplySender<ComInvokeOutcome>,
    },
    CommandList {
        handle: u64,
        slot: u16,
        args: ComArgs,
        ctx: ComInvokeContext,
        reply: ReplySender<ComInvokeOutcome>,
    },
    Simple {
        iface: ComInterfaceId,
        handle: u64,
        slot: u16,
        args: ComArgs,
        reply: ReplySender<ComCallOutcome>,
    },
}

pub(crate) enum ExportTablesMsg {
    ConfigureVirtualMemory {
        reply: ReplySender<()>,
    },
    RegisterDevice {
        device: Box<DeviceState>,
        reply: ReplySender<Result<u64, (D3D12XError, Box<DeviceState>)>>,
    },
    RegisterBlob {
        blob: BlobState,
        reply: ReplySender<Result<u64, D3D12XError>>,
    },
    RegisterDeserializer {
        deserializer: DeserializerState,
        reply: ReplySender<Result<u64, D3D12XError>>,
    },
    RegisterVersionedDeserializer {
        deserializer: VersionedDeserializerState,
        reply: ReplySender<Result<u64, D3D12XError>>,
    },
}

pub(crate) type BufferUploadJob = (Arc<dyn GraphicsDevice>, (BufferHandle, u64, Vec<u8>));
pub(crate) type ResourceBufferBinding = (Option<Arc<dyn GraphicsDevice>>, Option<BufferHandle>);
pub(crate) type QueueDeviceLookup = (u64, Option<Arc<UmaDirtyTracker>>);

pub(crate) enum ResourceWriteSubresourceOutcome {
    Completed(ComCallOutcome),
    BufferWritten {
        data: Vec<u8>,
        gpu_device: Option<Arc<dyn GraphicsDevice>>,
        gpu_buffer: Option<BufferHandle>,
        needs_materialize: bool,
    },
}

pub(crate) enum ResourceTablesMsg {
    InvokePure {
        handle: u64,
        slot: u16,
        args: ComArgs,
        reply: ReplySender<ComCallOutcome>,
    },
    CheckUnmapMaterialize {
        handle: u64,
        written_range: Option<D3D12Range>,
        reply: ReplySender<Result<bool, ComCallOutcome>>,
    },
    CommitUnmap {
        handle: u64,
        written_range: Option<D3D12Range>,
        reply: ReplySender<Result<Option<BufferUploadJob>, ComCallOutcome>>,
    },
    WriteSubresource {
        handle: u64,
        subresource: u32,
        dst_box: Option<D3D12Box>,
        src_ptr: u64,
        src_row_pitch: u32,
        src_depth_pitch: u32,
        reply: ReplySender<ResourceWriteSubresourceOutcome>,
    },
    ReadSubresource {
        handle: u64,
        dst_row_pitch: u32,
        reply: ReplySender<Result<Vec<u8>, ComCallOutcome>>,
    },
    GetResourceBuffer {
        handle: u64,
        reply: ReplySender<ResourceBufferBinding>,
    },
}

pub(crate) enum MaterializeTablesMsg {
    CollectUnmaterializedOps {
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        live_guest_mem: bool,
        page_store: Option<Arc<dyn PhysicalPageStore>>,
        reply: ReplySender<Result<UnmaterializedOps, D3D12XError>>,
    },
    Prepare {
        resource_handle: u64,
        reply: ReplySender<MaterializePlan>,
    },
    PrepareBatch {
        resource_handles: Vec<u64>,
        reply: ReplySender<Vec<(u64, MaterializePlan)>>,
    },
    CommitBacking {
        resource_handle: u64,
        device_handle: u64,
        created_buffer: Option<BackingCreateOutcome<BufferHandle>>,
        created_image: Option<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>>,
        reply: ReplySender<(Option<BufferHandle>, Option<ImageHandle>, MaterializeStep)>,
    },
    CommitBuffersBatch {
        entries: Vec<BufferBatchCommitEntry>,
        reply: ReplySender<BufferBatchCommitOutcome>,
    },
    CommitImagesBatch {
        entries: Vec<ImageBatchCommitEntry>,
        reply: ReplySender<ImageBatchCommitOutcome>,
    },
    CommitImageUpgrade {
        commit: ImageUpgradeCommit,
        outcome: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
        reply: ReplySender<ImageCommitOutcome>,
    },
    ApplyResolvedPipelines {
        dev_handle: u64,
        entries: Vec<ResolvedPipelineEntry>,
        reply: ReplySender<()>,
    },
    PrepareRawUmaHeapSpans {
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        bound_slices: Vec<(u64, u64)>,
        reply: ReplySender<Option<RawUmaHeapSpanPrep>>,
    },
    CommitRawUmaHeapSpans {
        dev_handle: u64,
        commit: RawUmaHeapSpanCommit,
        reply: ReplySender<Vec<BufferHandle>>,
    },
}

pub(crate) struct PreparedPresent {
    pub(crate) dev_handle: u64,
    pub(crate) last_ticket: Option<SubmissionTicket>,
    pub(crate) wait_tickets: Vec<SubmissionTicket>,
    pub(crate) resolver: Option<Arc<dyn PipelineResolver>>,
    pub(crate) present_job: Option<PresentJob>,
    pub(crate) obsolete_chunk_staging: Option<(Arc<dyn GraphicsDevice>, Vec<BufferHandle>)>,
}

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
    pub(crate) background_images: BackgroundImageReport,
    pub(crate) page_store: Option<Arc<dyn PhysicalPageStore>>,
}

pub(crate) enum QueueTablesMsg {
    InvokeObjectSlot {
        handle: u64,
        slot: u16,
        args: ComArgs,
        reply: ReplySender<Option<ComCallOutcome>>,
    },
    Signal {
        handle: u64,
        fence_handle: u64,
        value: u64,
        reply: ReplySender<Result<FenceAdvanceEffects, ComCallOutcome>>,
    },
    Wait {
        handle: u64,
        fence_handle: u64,
        value: u64,
        reply: ReplySender<ComCallOutcome>,
    },
    AddPendingWaits {
        handle: u64,
        tickets: Vec<SubmissionTicket>,
    },
    RecordFrameBoundary {
        dev_handle: u64,
        reply: ReplySender<Option<NonZeroU64>>,
    },
    LookupQueueDevice {
        handle: u64,
        reply: ReplySender<Result<QueueDeviceLookup, D3D12XError>>,
    },
    InvalidateRemappedUmaResources {
        dev_handle: u64,
        spans: RemappedVaSpans,
        reply: ReplySender<Option<EvictedRawUmaBuffers>>,
    },
    PreparePresent {
        handle: u64,
        present_res_handle: Option<u64>,
        reply: ReplySender<Result<PreparedPresent, D3D12XError>>,
    },
    RestorePresentSwapchain {
        dev_handle: u64,
        swapchain: Option<Box<dyn Swapchain>>,
        swapchain_owner: Option<Weak<dyn SurfaceHandleOwner>>,
        eager_fallback_extent: bool,
        init_failed: bool,
        reply: ReplySender<Option<Box<dyn Swapchain>>>,
    },
}

pub(crate) enum SubmitTablesMsg {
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
        map_version: Option<u64>,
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
        reply: ReplySender<()>,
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

pub(crate) enum FenceWaitStep {
    Completed {
        effects: FenceAdvanceEffects,
    },
    WaitGpuTickets {
        gpu_dev: Arc<dyn GraphicsDevice>,
        sig_val: u64,
        tickets: Vec<SubmissionTicket>,
        effects: FenceAdvanceEffects,
    },
    RetryAfterEffects {
        effects: FenceAdvanceEffects,
    },
    WaitForNotification {
        notify: ReplyReceiver<()>,
    },
}

pub(crate) enum FenceQueryMsg {
    InvokeObjectSlot {
        handle: u64,
        slot: u16,
        args: ComArgs,
        reply: ReplySender<Option<ComCallOutcome>>,
    },
    GetCompletedValue {
        handle: u64,
        reply: ReplySender<(u64, FenceAdvanceEffects)>,
    },
    GetCompletedValuePtr {
        handle: u64,
        reply: ReplySender<(u64, FenceAdvanceEffects)>,
    },
}

pub(crate) enum FenceSyncMsg {
    AdvanceAndCascade {
        handle: u64,
        value: u64,
        require_exists: bool,
        reply: ReplySender<Result<FenceAdvanceEffects, D3D12XError>>,
    },
    SetEventOnCompletion {
        handle: u64,
        target_value: u64,
        event_handle: NonZeroU64,
        reply: ReplySender<Result<FenceAdvanceEffects, D3D12XError>>,
    },
    PollOrRegisterWait {
        handle: u64,
        target_value: u64,
        reply: ReplySender<Result<FenceWaitStep, D3D12XError>>,
    },
    NotifyAllWaiters {
        reply: ReplySender<()>,
    },
}

pub(crate) enum FenceTablesMsg {
    Query(FenceQueryMsg),
    Sync(FenceSyncMsg),
}

pub(crate) enum TablesMsg {
    Com(ComTablesMsg),
    PipelinedDevice(PipelinedDeviceOp),
    FlushCommandList {
        handle: u64,
        extra: PipelinedCmdOp,
        reply: ReplySender<ComCallOutcome>,
    },
    Export(ExportTablesMsg),
    Resource(ResourceTablesMsg),
    Materialize(MaterializeTablesMsg),
    Queue(Box<QueueTablesMsg>),
    Submit(Box<SubmitTablesMsg>),
    Fence(FenceTablesMsg),
    ReleaseCom {
        iface_id: u32,
        handle: u64,
        reply: ReplySender<ReleaseOutcome>,
    },
}
