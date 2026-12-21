// SPDX-License-Identifier: MIT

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
use super::scheduler::{PendingCacheAcquire, PinScheduler};
use crate::error::VulkanError;
use crate::pipeline_layout::PipelineBundle;
use crate::pipeline_retire::{
    PipelineEntry, PipelineLayoutRecord, PipelineLibraryRecord, ReadyPipelineDestroys,
};
use crate::queue_tickets::QueueTicketSet;
use crate::sync::CompletionProbe;

pub(super) enum PipelineTableCommand {
    AcquireCacheRead {
        reply: ReplySender<Result<vk::PipelineCache, VulkanError>>,
    },
    ReleaseCacheRead,
    AcquireCacheWrite {
        reply: ReplySender<Result<vk::PipelineCache, VulkanError>>,
    },
    ReleaseCacheWrite,
    AcquireBuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
        reply: ReplySender<Result<AcquiredBuildInputs, VulkanError>>,
    },
    ReleaseBuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
    },
    NoteSubmission {
        touched: Vec<PipelineHandle>,
        ticket: SubmissionTicket,
    },
    DrainRetired {
        probe: CompletionProbe,
        reply: ReplySender<Result<(), VulkanError>>,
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
        reply: ReplySender<()>,
    },
}

pub(super) struct PipelineTableActor {
    device: ash::Device,
    state: PipelineTableState,
    pipeline_cache: vk::PipelineCache,
    bundles: PipelineBundleTable,
    retired_count: Arc<AtomicUsize>,
    scheduler: PinScheduler,
    resources_destroyed: bool,
}

impl PipelineTableActor {
    pub(super) fn new(
        device: ash::Device,
        pipeline_cache: vk::PipelineCache,
        bundles: PipelineBundleTable,
        retired_count: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            device,
            state: PipelineTableState::new(),
            pipeline_cache,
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

    fn handle_drain_retired(&mut self, probe: &CompletionProbe) -> Result<(), VulkanError> {
        if self.state.stores.retired.is_empty() {
            self.sync_retired_count();
            return Ok(());
        }
        let ready = self
            .state
            .stores
            .retired
            .take_ready(|ticket| probe.is_completed(ticket))?;
        self.sync_retired_count();
        ready.destroy_all(&self.device);
        Ok(())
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

    fn handle_release_build_pin(
        &mut self,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Flow {
        let ready = self
            .state
            .stores
            .release_build_pins(layout_handle, library_handles);
        self.sync_retired_count();
        ready.destroy_all(&self.device);
        if let Some(reply) = self
            .scheduler
            .release_build_pin(&mut self.state, self.pipeline_cache)
        {
            return self.finish_destroy_all(reply);
        }
        Flow::Continue
    }

    fn finish_destroy_all(&mut self, reply: ReplySender<()>) -> Flow {
        self.destroy_all_resources();
        reply.send(());
        Flow::Stop
    }

    fn destroy_all_resources(&mut self) {
        if self.resources_destroyed {
            return;
        }
        self.resources_destroyed = true;
        self.scheduler.fail_all_queued();
        self.bundles.clear();
        self.state.stores.destroy_all(&self.device);
        self.sync_retired_count();
        if self.pipeline_cache != vk::PipelineCache::null() {
            // SAFETY: Device is idle and all active cache/build pins have been released before destroying the pipeline cache.
            unsafe {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.pipeline_cache = vk::PipelineCache::null();
        }
    }

    fn cleanup_on_abrupt_exit(&mut self) {
        if !self.resources_destroyed {
            // SAFETY: Abrupt exit or unwind must wait for device idle before destroying owned pipeline handles.
            if let Err(err) = unsafe { self.device.device_wait_idle() } {
                eprintln!(
                    "uvr-gfx-vulkan: device_wait_idle failed during pipeline actor teardown: {err}"
                );
            }
            self.destroy_all_resources();
        }
        if let Some(reply) = self.scheduler.take_pending_destroy() {
            reply.send(());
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
            PipelineTableCommand::AcquireCacheRead { reply } => {
                self.scheduler.request_acquire(
                    &mut self.state,
                    self.pipeline_cache,
                    PendingCacheAcquire::ReadOnly(reply),
                );
            }
            PipelineTableCommand::ReleaseCacheRead => {
                if let Some(reply) = self
                    .scheduler
                    .release_cache_read(&mut self.state, self.pipeline_cache)
                {
                    return self.finish_destroy_all(reply);
                }
            }
            PipelineTableCommand::AcquireCacheWrite { reply } => {
                self.scheduler
                    .request_cache_write(self.pipeline_cache, reply);
            }
            PipelineTableCommand::ReleaseCacheWrite => {
                if let Some(reply) = self
                    .scheduler
                    .release_cache_write(&mut self.state, self.pipeline_cache)
                {
                    return self.finish_destroy_all(reply);
                }
            }
            PipelineTableCommand::AcquireBuildPin {
                layout_handle,
                library_handles,
                reply,
            } => {
                self.scheduler.request_acquire(
                    &mut self.state,
                    self.pipeline_cache,
                    PendingCacheAcquire::BuildPin {
                        layout_handle,
                        library_handles,
                        reply,
                    },
                );
            }
            PipelineTableCommand::ReleaseBuildPin {
                layout_handle,
                library_handles,
            } => return self.handle_release_build_pin(layout_handle, &library_handles),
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
