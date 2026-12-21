// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use uvr_actor::{Actor, Flow, ReplySender};
use uvr_gfx_core::{
    DescriptorBindingSpec, GfxActorRole, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, SubmissionTicket,
};

use super::bundles::PipelineBundleTable;
use super::pin::{AcquiredBuildInputs, PipelineTableState, pipe_err};
use super::scheduler::{ExportCheckout, MergedExportCache, PinScheduler, PinnedSeed, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_layout::PipelineBundle;
use crate::pipeline_retire::{
    PipelineEntry, PipelineLayoutRecord, PipelineLibraryRecord, ReadyPipelineDestroys,
};
use crate::queue_tickets::QueueTicketSet;
use crate::sync::CompletionProbe;

pub(super) enum PipelineTableCommand {
    AcquireImport {
        reply: ReplySender<Result<Option<PinnedSeed>, VulkanError>>,
    },
    FinishImport {
        new_cache: Option<vk::PipelineCache>,
        pinned_prev_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    },
    AcquireBuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
        reply: ReplySender<Result<AcquiredBuildInputs, VulkanError>>,
    },
    ReleaseBuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
        worker_cache: Option<WorkerCache>,
        pinned_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    },
    AcquireCacheExport {
        reply: ReplySender<Result<ExportCheckout, VulkanError>>,
    },
    ReturnExportWorkers {
        workers: Vec<WorkerCache>,
        reply: ReplySender<()>,
    },
    ReleaseCacheExport {
        merged_cache: Option<MergedExportCache>,
        remaining_workers: Vec<WorkerCache>,
        pinned_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    },
    NoteSubmission {
        touched: Vec<PipelineHandle>,
        ticket: SubmissionTicket,
    },
    DrainRetired {
        probe: CompletionProbe,
        reply: ReplySender<Result<ReadyPipelineDestroys, VulkanError>>,
    },
    InsertLayout {
        layout: vk::PipelineLayout,
        set_layouts: Vec<vk::DescriptorSetLayout>,
        bindings: Vec<DescriptorBindingSpec>,
        push_constant_bytes: u32,
        reply: ReplySender<Result<PipelineLayoutHandle, VulkanError>>,
    },
    RetireLayout {
        probe: CompletionProbe,
        handle: PipelineLayoutHandle,
        reply: ReplySender<Result<ReadyPipelineDestroys, VulkanError>>,
    },
    InsertLibrary {
        pipeline: vk::Pipeline,
        reply: ReplySender<Result<PipelineLibraryHandle, VulkanError>>,
    },
    RetireLibrary {
        handle: PipelineLibraryHandle,
        reply: ReplySender<Result<ReadyPipelineDestroys, VulkanError>>,
    },
    RegisterPipeline {
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
        reply: ReplySender<Result<PipelineHandle, VulkanError>>,
    },
    RetirePipeline {
        probe: CompletionProbe,
        handle: PipelineHandle,
        reply: ReplySender<Result<ReadyPipelineDestroys, VulkanError>>,
    },
    DestroyAll {
        reply: ReplySender<ReadyPipelineDestroys>,
    },
}

pub(super) struct PipelineTableActor {
    state: PipelineTableState,
    bundles: PipelineBundleTable,
    retired_count: Arc<AtomicUsize>,
    scheduler: PinScheduler,
    resources_destroyed: bool,
}

impl PipelineTableActor {
    pub(super) fn new(bundles: PipelineBundleTable, retired_count: Arc<AtomicUsize>) -> Self {
        Self {
            state: PipelineTableState::new(),
            bundles,
            retired_count,
            scheduler: PinScheduler::new(),
            resources_destroyed: false,
        }
    }

    fn sync_retired_count(&self) {
        self.retired_count
            .store(self.state.stores.retired.len(), Ordering::Release);
    }

    fn handle_register_pipeline(
        &mut self,
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, VulkanError> {
        if self.scheduler.is_destroying() {
            return Err(VulkanError::actor_stopped(GfxActorRole::PipelineTable));
        }
        let Some(layout_rec) = self.state.stores.layouts.get(&layout_handle) else {
            return Err(pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle {
                handle: layout_handle,
            }));
        };
        let bundle = PipelineBundle {
            pipeline,
            layout: layout_rec.layout,
            set_layouts: layout_rec.set_layouts.clone(),
            bindings: layout_rec.bindings.clone(),
            push_constant_bytes: layout_rec.push_constant_bytes,
        };
        let handle = self.state.alloc_pipeline_handle()?;
        self.state.stores.pipelines.extend([(
            handle,
            PipelineEntry {
                pipeline,
                layout_handle,
                last_tickets: QueueTicketSet::default(),
            },
        )]);
        let replaced = self.bundles.insert(handle, bundle);
        debug_assert!(replaced.is_none());
        Ok(handle)
    }

    fn handle_note_submission(&mut self, touched: Vec<PipelineHandle>, ticket: SubmissionTicket) {
        for handle in touched {
            let layout_handle = if let Some(entry) = self.state.stores.pipelines.get_mut(&handle) {
                entry.last_tickets.record(ticket);
                Some(entry.layout_handle)
            } else {
                None
            };
            if let Some(lh) = layout_handle
                && let Some(layout_rec) = self.state.stores.layouts.get_mut(&lh)
            {
                layout_rec.last_tickets.record(ticket);
            }
        }
    }

    fn handle_drain_retired(
        &mut self,
        probe: &CompletionProbe,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        if self.state.stores.retired.is_empty() {
            self.sync_retired_count();
            return Ok(ReadyPipelineDestroys::default());
        }
        let ready = self
            .state
            .stores
            .retired
            .take_ready(|ticket| probe.is_completed(ticket))?;
        self.sync_retired_count();
        Ok(ready)
    }

    fn handle_insert_layout(
        &mut self,
        layout: vk::PipelineLayout,
        set_layouts: Vec<vk::DescriptorSetLayout>,
        bindings: Vec<DescriptorBindingSpec>,
        push_constant_bytes: u32,
    ) -> Result<PipelineLayoutHandle, VulkanError> {
        if self.scheduler.is_destroying() {
            return Err(VulkanError::actor_stopped(GfxActorRole::PipelineTable));
        }
        self.state.alloc_layout_handle().inspect(|&handle| {
            self.state.stores.layouts.extend([(
                handle,
                PipelineLayoutRecord {
                    layout,
                    set_layouts,
                    bindings,
                    push_constant_bytes,
                    last_tickets: QueueTicketSet::default(),
                    active_builds: 0,
                },
            )]);
        })
    }

    fn handle_insert_library(
        &mut self,
        pipeline: vk::Pipeline,
    ) -> Result<PipelineLibraryHandle, VulkanError> {
        if self.scheduler.is_destroying() {
            return Err(VulkanError::actor_stopped(GfxActorRole::PipelineTable));
        }
        self.state.alloc_library_handle().inspect(|&handle| {
            self.state.stores.libraries.extend([(
                handle,
                PipelineLibraryRecord {
                    pipeline,
                    active_builds: 0,
                },
            )]);
        })
    }

    fn handle_retire_layout(
        &mut self,
        probe: &CompletionProbe,
        handle: PipelineLayoutHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let res = self
            .state
            .stores
            .retire_layout(|ticket| probe.is_completed(ticket), handle);
        self.sync_retired_count();
        res
    }

    fn handle_retire_pipeline(
        &mut self,
        probe: &CompletionProbe,
        handle: PipelineHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let res = self
            .state
            .stores
            .retire_pipeline(|ticket| probe.is_completed(ticket), handle);
        if res.is_ok() {
            let removed = self.bundles.remove(handle);
            debug_assert!(removed.is_some());
        }
        self.sync_retired_count();
        res
    }

    fn finish_release_outcome(
        &mut self,
        outcome: super::scheduler::ReleaseOutcome,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Flow {
        reply.send(outcome.caller_destroys);
        if let Some(destroy_reply) = outcome.ready_destroy_all {
            return self.finish_destroy_all(destroy_reply);
        }
        Flow::Continue
    }

    fn handle_release_build_pin(
        &mut self,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
        worker_cache: Option<WorkerCache>,
        pinned_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Flow {
        let ready = self
            .state
            .stores
            .release_build_pins(layout_handle, library_handles);
        self.sync_retired_count();
        let outcome = self
            .scheduler
            .release_build_pin(worker_cache, pinned_seed_id, ready);
        self.finish_release_outcome(outcome, reply)
    }

    fn handle_release_cache_export(
        &mut self,
        merged_cache: Option<MergedExportCache>,
        remaining_workers: Vec<WorkerCache>,
        pinned_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Flow {
        let outcome =
            self.scheduler
                .release_cache_export(merged_cache, remaining_workers, pinned_seed_id);
        self.finish_release_outcome(outcome, reply)
    }

    fn handle_finish_import(
        &mut self,
        new_cache: Option<vk::PipelineCache>,
        pinned_prev_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Flow {
        let outcome = self.scheduler.finish_import(new_cache, pinned_prev_seed_id);
        self.finish_release_outcome(outcome, reply)
    }

    fn take_all_resources(&mut self) -> ReadyPipelineDestroys {
        if self.resources_destroyed {
            return ReadyPipelineDestroys::default();
        }
        self.resources_destroyed = true;
        self.bundles.clear();
        let mut ready = self.state.stores.take_all_for_destroy();
        self.scheduler.drain_caches_into(&mut ready);
        self.sync_retired_count();
        ready
    }

    fn finish_destroy_all(&mut self, reply: ReplySender<ReadyPipelineDestroys>) -> Flow {
        let ready = self.take_all_resources();
        reply.send(ready);
        Flow::Stop
    }

    fn cleanup_on_abrupt_exit(&mut self) {
        self.scheduler.fail_pending_waiters();
        if let Some(reply) = self.scheduler.take_pending_destroy() {
            reply.send(ReadyPipelineDestroys::default());
        }
        if !self.resources_destroyed {
            self.resources_destroyed = true;
            self.bundles.clear();
            eprintln!(
                "uvr-gfx-vulkan: pipeline table actor stopped without destroy_all (active_pins={})",
                self.scheduler.active_pins()
            );
        }
    }
}

impl Drop for PipelineTableActor {
    fn drop(&mut self) {
        self.cleanup_on_abrupt_exit();
    }
}

impl Actor for PipelineTableActor {
    type Message = PipelineTableCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            PipelineTableCommand::AcquireImport { reply } => {
                self.scheduler.acquire_import(reply);
            }
            PipelineTableCommand::FinishImport {
                new_cache,
                pinned_prev_seed_id,
                reply,
            } => return self.handle_finish_import(new_cache, pinned_prev_seed_id, reply),
            PipelineTableCommand::AcquireBuildPin {
                layout_handle,
                library_handles,
                reply,
            } => reply.send(self.scheduler.acquire_build_pin(
                &mut self.state,
                layout_handle,
                &library_handles,
            )),
            PipelineTableCommand::ReleaseBuildPin {
                layout_handle,
                library_handles,
                worker_cache,
                pinned_seed_id,
                reply,
            } => {
                return self.handle_release_build_pin(
                    layout_handle,
                    &library_handles,
                    worker_cache,
                    pinned_seed_id,
                    reply,
                );
            }
            PipelineTableCommand::AcquireCacheExport { reply } => {
                self.scheduler.acquire_cache_export(reply);
            }
            PipelineTableCommand::ReturnExportWorkers { workers, reply } => {
                self.scheduler.return_export_workers(workers);
                reply.send(());
            }
            PipelineTableCommand::ReleaseCacheExport {
                merged_cache,
                remaining_workers,
                pinned_seed_id,
                reply,
            } => {
                return self.handle_release_cache_export(
                    merged_cache,
                    remaining_workers,
                    pinned_seed_id,
                    reply,
                );
            }
            PipelineTableCommand::NoteSubmission { touched, ticket } => {
                self.handle_note_submission(touched, ticket);
            }
            PipelineTableCommand::DrainRetired { probe, reply } => {
                reply.send(self.handle_drain_retired(&probe));
            }
            PipelineTableCommand::InsertLayout {
                layout,
                set_layouts,
                bindings,
                push_constant_bytes,
                reply,
            } => reply.send(self.handle_insert_layout(
                layout,
                set_layouts,
                bindings,
                push_constant_bytes,
            )),
            PipelineTableCommand::RetireLayout {
                probe,
                handle,
                reply,
            } => reply.send(self.handle_retire_layout(&probe, handle)),
            PipelineTableCommand::InsertLibrary { pipeline, reply } => {
                reply.send(self.handle_insert_library(pipeline));
            }
            PipelineTableCommand::RetireLibrary { handle, reply } => {
                reply.send(self.state.stores.retire_library(handle));
            }
            PipelineTableCommand::RegisterPipeline {
                pipeline,
                layout_handle,
                reply,
            } => reply.send(self.handle_register_pipeline(pipeline, layout_handle)),
            PipelineTableCommand::RetirePipeline {
                probe,
                handle,
                reply,
            } => reply.send(self.handle_retire_pipeline(&probe, handle)),
            PipelineTableCommand::DestroyAll { reply } => {
                if let Some(ready_reply) = self.scheduler.begin_destroy_all(reply) {
                    return self.finish_destroy_all(ready_reply);
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.cleanup_on_abrupt_exit();
    }
}
