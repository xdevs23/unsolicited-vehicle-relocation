// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Weak};

use uvr_gfx_core::{BufferHandle, GraphicsDevice, SubmissionTicket, SurfaceHandleOwner, Swapchain};
use uvr_runtime_core::ComCallOutcome;

use crate::buffer_stride_table::BufferStrideTableReleaseToken;
use crate::error::D3D12XError;
use crate::fence_cascade::FenceAdvanceEffects;
use crate::global_va_table::GlobalVaTableReleaseToken;
use crate::queue_alias_sync::AliasPlanUndo;
use crate::queue_page_mappings::{EvictedRawUmaBuffers, RemappedVaSpans};
use crate::queue_submit::device_submit_gate::SubmitGateOutcome;
use crate::queue_submit_prepare::PreparedExecution;
use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
use crate::state::RecordedCmdOp;
use crate::tables_handle::D3D12TablesHandle;
use crate::tables_msg::{
    CollectedCommandLists, ComArgs, FenceQueryMsg, FenceSyncMsg, FenceTablesMsg, FenceWaitStep,
    PreparedPresent, QueueDeviceLookup, QueueTablesMsg, SubmitCommitInput, SubmitSnapshotOutput,
    SubmitTablesMsg, SubmitTranslateInput, TablesMsg,
};
use crate::uma_readability::TitleMemorySnapshot;
use crate::uma_staging_pool::UmaChunkStagingSlot;

impl D3D12TablesHandle {
    pub(crate) fn invoke_queue_object_slot(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> Result<Option<ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::InvokeObjectSlot {
                handle,
                slot,
                args: ComArgs::from_slice(args),
                reply,
            }))
        })
    }

    pub(crate) fn queue_signal(
        &self,
        handle: u64,
        fence_handle: u64,
        value: u64,
    ) -> Result<Result<FenceAdvanceEffects, ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::Signal {
                handle,
                fence_handle,
                value,
                reply,
            }))
        })
    }

    pub(crate) fn queue_wait(
        &self,
        handle: u64,
        fence_handle: u64,
        value: u64,
    ) -> Result<ComCallOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::Wait {
                handle,
                fence_handle,
                value,
                reply,
            }))
        })
    }

    pub(crate) fn add_queue_pending_waits(
        &self,
        handle: u64,
        tickets: Vec<SubmissionTicket>,
    ) -> Result<(), D3D12XError> {
        self.tell(TablesMsg::Queue(Box::new(
            QueueTablesMsg::AddPendingWaits { handle, tickets },
        )))
    }

    pub(crate) fn record_frame_boundary(
        &self,
        dev_handle: u64,
    ) -> Result<Option<NonZeroU64>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::RecordFrameBoundary {
                dev_handle,
                reply,
            }))
        })
    }

    pub(crate) fn lookup_queue_device(
        &self,
        handle: u64,
    ) -> Result<QueueDeviceLookup, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::LookupQueueDevice {
                handle,
                reply,
            }))
        })?
    }

    pub(crate) fn invalidate_remapped_uma_resources(
        &self,
        dev_handle: u64,
        spans: RemappedVaSpans,
    ) -> Result<Option<EvictedRawUmaBuffers>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::InvalidateRemappedUmaResources {
                dev_handle,
                spans,
                reply,
            }))
        })
    }

    pub(crate) fn prepare_present(
        &self,
        handle: u64,
        present_res_handle: Option<u64>,
    ) -> Result<PreparedPresent, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::PreparePresent {
                handle,
                present_res_handle,
                reply,
            }))
        })?
    }

    pub(crate) fn restore_present_swapchain(
        &self,
        dev_handle: u64,
        swapchain: Option<Box<dyn Swapchain>>,
        swapchain_owner: Option<Weak<dyn SurfaceHandleOwner>>,
        eager_fallback_extent: bool,
        init_failed: bool,
    ) -> Result<Option<Box<dyn Swapchain>>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Queue(Box::new(QueueTablesMsg::RestorePresentSwapchain {
                dev_handle,
                swapchain,
                swapchain_owner,
                eager_fallback_extent,
                init_failed,
                reply,
            }))
        })
    }

    pub(crate) fn acquire_device_submit(
        &self,
        dev_handle: u64,
    ) -> Result<SubmitGateOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::AcquireDeviceSubmit {
                dev_handle,
                reply,
            }))
        })
    }

    pub(crate) fn release_device_submit(&self, dev_handle: u64) {
        if let Err(err) = self.tell(TablesMsg::Submit(Box::new(
            SubmitTablesMsg::ReleaseDeviceSubmit { dev_handle },
        ))) {
            eprintln!("uvr-hle-d3d12x: failed releasing device submit gate: {err}");
        }
    }

    pub(crate) fn collect_execute_command_lists(
        &self,
        handle: u64,
        list_handles: Vec<u64>,
    ) -> Result<CollectedCommandLists, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::CollectExecuteCommandLists {
                handle,
                list_handles,
                reply,
            }))
        })?
    }

    pub(crate) fn snapshot_submit_prep(
        &self,
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        live_guest_mem: bool,
        uncovered_heap_staging: UncoveredHeapStaging,
        title_memory: Option<TitleMemorySnapshot>,
    ) -> Result<SubmitSnapshotOutput, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::SnapshotSubmitPrep {
                dev_handle,
                recorded_ops,
                live_guest_mem,
                uncovered_heap_staging,
                title_memory,
                reply,
            }))
        })?
    }

    pub(crate) fn select_uma_staging_alloc(
        &self,
        dev_handle: u64,
        gpu_dev: Arc<dyn GraphicsDevice>,
        required_size: u64,
    ) -> Result<Option<u64>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::SelectUmaStagingAlloc {
                dev_handle,
                gpu_dev,
                required_size,
                reply,
            }))
        })?
    }

    pub(crate) fn translate_submit_execution(
        &self,
        input: SubmitTranslateInput,
    ) -> Result<PreparedExecution, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::TranslateSubmitExecution {
                input: Box::new(input),
                reply,
            }))
        })?
    }

    pub(crate) fn commit_submitted_state(
        &self,
        input: SubmitCommitInput,
    ) -> Result<Vec<BufferHandle>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::CommitSubmittedState {
                input: Box::new(input),
                reply,
            }))
        })
    }

    pub(crate) fn take_uma_chunk_staging_slots(
        &self,
        dev_handle: u64,
    ) -> Result<[Option<UmaChunkStagingSlot>; 2], D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::TakeUmaChunkStagingSlots {
                dev_handle,
                reply,
            }))
        })
    }

    pub(crate) fn return_uma_chunk_staging_slots(
        &self,
        dev_handle: u64,
        slots: [Option<UmaChunkStagingSlot>; 2],
        uploaded_any: bool,
    ) -> Result<Vec<BufferHandle>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::ReturnUmaChunkStagingSlots {
                dev_handle,
                slots,
                uploaded_any,
                reply,
            }))
        })
    }

    pub(crate) fn commit_cleared_resource_heap_slots(
        &self,
        cleared: Vec<(u64, Vec<u32>)>,
    ) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::CommitClearedResourceHeapSlots {
                cleared,
                reply,
            }))
        })
    }

    pub(crate) fn undo_alias_plan(&self, dev_handle: u64, undo: AliasPlanUndo) {
        if undo.is_empty() {
            return;
        }
        if let Err(err) = self.tell(TablesMsg::Submit(Box::new(
            SubmitTablesMsg::UndoAliasPlan { dev_handle, undo },
        ))) {
            eprintln!("uvr-hle-d3d12x: failed undoing alias sync plan: {err}");
        }
    }

    pub(crate) fn release_reserved_uma_staging(
        &self,
        dev_handle: u64,
        buffer: BufferHandle,
    ) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::ReleaseReservedUmaStaging {
                dev_handle,
                buffer,
                reply,
            }))
        })
    }

    pub(crate) fn release_global_va_table_reservations(
        &self,
        dev_handle: u64,
        tokens: Vec<GlobalVaTableReleaseToken>,
    ) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(
                SubmitTablesMsg::ReleaseGlobalVaTableReservations {
                    dev_handle,
                    tokens,
                    reply,
                },
            ))
        })
    }

    pub(crate) fn release_buffer_stride_table_reservation(
        &self,
        dev_handle: u64,
        token: BufferStrideTableReleaseToken,
    ) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(
                SubmitTablesMsg::ReleaseBufferStrideTableReservation {
                    dev_handle,
                    token,
                    reply,
                },
            ))
        })
    }

    pub(crate) fn get_queue_write_seq(&self, handle: u64) -> Result<u64, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::GetQueueWriteSeq {
                handle,
                reply,
            }))
        })
    }

    pub(crate) fn update_queue_write_seq(&self, handle: u64, seq: u64) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Submit(Box::new(SubmitTablesMsg::UpdateQueueWriteSeq {
                handle,
                seq,
                reply,
            }))
        })
    }

    pub(crate) fn invoke_fence_object_slot(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> Result<Option<ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Query(FenceQueryMsg::InvokeObjectSlot {
                handle,
                slot,
                args: ComArgs::from_slice(args),
                reply,
            }))
        })
    }

    pub(crate) fn fence_get_completed_value(
        &self,
        handle: u64,
    ) -> Result<(u64, FenceAdvanceEffects), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Query(FenceQueryMsg::GetCompletedValue {
                handle,
                reply,
            }))
        })
    }

    pub(crate) fn fence_get_completed_value_ptr(
        &self,
        handle: u64,
    ) -> Result<(u64, FenceAdvanceEffects), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Query(FenceQueryMsg::GetCompletedValuePtr {
                handle,
                reply,
            }))
        })
    }

    pub(crate) fn advance_fence_and_cascade(
        &self,
        handle: u64,
        value: u64,
        require_exists: bool,
    ) -> Result<FenceAdvanceEffects, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Sync(FenceSyncMsg::AdvanceAndCascade {
                handle,
                value,
                require_exists,
                reply,
            }))
        })?
    }

    pub(crate) fn fence_set_event_on_completion(
        &self,
        handle: u64,
        target_value: u64,
        event_handle: NonZeroU64,
    ) -> Result<FenceAdvanceEffects, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Sync(FenceSyncMsg::SetEventOnCompletion {
                handle,
                target_value,
                event_handle,
                reply,
            }))
        })?
    }

    pub(crate) fn poll_or_register_fence_wait(
        &self,
        handle: u64,
        target_value: u64,
    ) -> Result<FenceWaitStep, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Sync(FenceSyncMsg::PollOrRegisterWait {
                handle,
                target_value,
                reply,
            }))
        })?
    }

    pub(crate) fn notify_all_fence_waiters(&self) -> Result<(), D3D12XError> {
        if !self.is_started() {
            return Ok(());
        }
        self.ask(|reply| {
            TablesMsg::Fence(FenceTablesMsg::Sync(FenceSyncMsg::NotifyAllWaiters {
                reply,
            }))
        })
    }
}
