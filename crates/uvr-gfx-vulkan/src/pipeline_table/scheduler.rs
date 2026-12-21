// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use ash::vk;
use uvr_actor::ReplySender;
use uvr_gfx_core::{GfxActorRole, PipelineLayoutHandle, PipelineLibraryHandle};

use super::pin::{AcquiredBuildInputs, PipelineTableState};
use crate::error::VulkanError;

pub(super) enum PendingCacheAcquire {
    ReadOnly(ReplySender<Result<vk::PipelineCache, VulkanError>>),
    BuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
        reply: ReplySender<Result<AcquiredBuildInputs, VulkanError>>,
    },
}

pub(super) struct PinScheduler {
    active_cache_readers: usize,
    active_build_pins: usize,
    active_cache_writer: bool,
    pending_cache_writes: VecDeque<ReplySender<Result<vk::PipelineCache, VulkanError>>>,
    pending_acquires: VecDeque<PendingCacheAcquire>,
    pending_destroy_all: Option<ReplySender<()>>,
}

impl PinScheduler {
    pub(super) fn new() -> Self {
        Self {
            active_cache_readers: 0,
            active_build_pins: 0,
            active_cache_writer: false,
            pending_cache_writes: VecDeque::new(),
            pending_acquires: VecDeque::new(),
            pending_destroy_all: None,
        }
    }

    pub(super) const fn is_destroying(&self) -> bool {
        self.pending_destroy_all.is_some()
    }

    pub(super) const fn has_active_pins(&self) -> bool {
        self.active_cache_readers > 0 || self.active_build_pins > 0 || self.active_cache_writer
    }

    fn stopped_error() -> VulkanError {
        VulkanError::actor_stopped(GfxActorRole::PipelineTable)
    }

    fn grant_acquire(
        &mut self,
        state: &mut PipelineTableState,
        pipeline_cache: vk::PipelineCache,
        acquire: PendingCacheAcquire,
    ) {
        match acquire {
            PendingCacheAcquire::ReadOnly(reply) => {
                self.active_cache_readers = self.active_cache_readers.saturating_add(1);
                reply.send(Ok(pipeline_cache));
            }
            PendingCacheAcquire::BuildPin {
                layout_handle,
                library_handles,
                reply,
            } => {
                let res = state
                    .acquire_build_inputs(layout_handle, &library_handles)
                    .map(|(vk_layout, vk_libraries)| {
                        self.active_cache_readers = self.active_cache_readers.saturating_add(1);
                        self.active_build_pins = self.active_build_pins.saturating_add(1);
                        AcquiredBuildInputs {
                            vk_layout,
                            vk_libraries,
                            cache: pipeline_cache,
                        }
                    });
                reply.send(res);
            }
        }
    }

    pub(super) fn request_acquire(
        &mut self,
        state: &mut PipelineTableState,
        pipeline_cache: vk::PipelineCache,
        acquire: PendingCacheAcquire,
    ) {
        if self.is_destroying() {
            match acquire {
                PendingCacheAcquire::ReadOnly(reply) => reply.send(Err(Self::stopped_error())),
                PendingCacheAcquire::BuildPin { reply, .. } => {
                    reply.send(Err(Self::stopped_error()));
                }
            }
            return;
        }
        if !self.active_cache_writer && self.pending_cache_writes.is_empty() {
            self.grant_acquire(state, pipeline_cache, acquire);
        } else {
            self.pending_acquires.push_back(acquire);
        }
    }

    pub(super) fn request_cache_write(
        &mut self,
        pipeline_cache: vk::PipelineCache,
        reply: ReplySender<Result<vk::PipelineCache, VulkanError>>,
    ) {
        if self.is_destroying() {
            reply.send(Err(Self::stopped_error()));
            return;
        }
        if self.active_cache_readers == 0 && !self.active_cache_writer {
            self.active_cache_writer = true;
            reply.send(Ok(pipeline_cache));
        } else {
            self.pending_cache_writes.push_back(reply);
        }
    }

    fn flush_pending(&mut self, state: &mut PipelineTableState, pipeline_cache: vk::PipelineCache) {
        if self.active_cache_writer || self.active_cache_readers > 0 {
            return;
        }
        if let Some(writer_reply) = self.pending_cache_writes.pop_front() {
            self.active_cache_writer = true;
            writer_reply.send(Ok(pipeline_cache));
            return;
        }
        while let Some(acquire) = self.pending_acquires.pop_front() {
            self.grant_acquire(state, pipeline_cache, acquire);
        }
    }

    fn take_ready_destroy(&mut self) -> Option<ReplySender<()>> {
        if self.has_active_pins() {
            None
        } else {
            self.pending_destroy_all.take()
        }
    }

    pub(super) fn release_cache_read(
        &mut self,
        state: &mut PipelineTableState,
        pipeline_cache: vk::PipelineCache,
    ) -> Option<ReplySender<()>> {
        self.active_cache_readers = self.active_cache_readers.saturating_sub(1);
        if self.is_destroying() {
            return self.take_ready_destroy();
        }
        self.flush_pending(state, pipeline_cache);
        None
    }

    pub(super) fn release_build_pin(
        &mut self,
        state: &mut PipelineTableState,
        pipeline_cache: vk::PipelineCache,
    ) -> Option<ReplySender<()>> {
        self.active_cache_readers = self.active_cache_readers.saturating_sub(1);
        self.active_build_pins = self.active_build_pins.saturating_sub(1);
        if self.is_destroying() {
            return self.take_ready_destroy();
        }
        self.flush_pending(state, pipeline_cache);
        None
    }

    pub(super) fn release_cache_write(
        &mut self,
        state: &mut PipelineTableState,
        pipeline_cache: vk::PipelineCache,
    ) -> Option<ReplySender<()>> {
        self.active_cache_writer = false;
        if self.is_destroying() {
            return self.take_ready_destroy();
        }
        self.flush_pending(state, pipeline_cache);
        None
    }

    pub(super) fn fail_all_queued(&mut self) {
        while let Some(reply) = self.pending_cache_writes.pop_front() {
            reply.send(Err(Self::stopped_error()));
        }
        while let Some(acquire) = self.pending_acquires.pop_front() {
            match acquire {
                PendingCacheAcquire::ReadOnly(reply) => reply.send(Err(Self::stopped_error())),
                PendingCacheAcquire::BuildPin { reply, .. } => {
                    reply.send(Err(Self::stopped_error()));
                }
            }
        }
    }

    pub(super) fn begin_destroy_all(&mut self, reply: ReplySender<()>) -> Option<ReplySender<()>> {
        self.fail_all_queued();
        if !self.has_active_pins() {
            return Some(reply);
        }
        if let Some(previous) = self.pending_destroy_all.replace(reply) {
            previous.send(());
        }
        None
    }

    pub(super) fn take_pending_destroy(&mut self) -> Option<ReplySender<()>> {
        self.pending_destroy_all.take()
    }
}
