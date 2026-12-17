// SPDX-License-Identifier: MIT

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingSpec, GfxError, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, QueueRole, SubmissionTicket,
};

use crate::error::VulkanError;
use crate::pipeline_layout::destroy_set_layouts;

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

#[derive(Clone, Copy, Default)]
pub struct QueueTicketSet {
    slots: [Option<SubmissionTicket>; 3],
}

impl QueueTicketSet {
    const fn slot_index(role: QueueRole) -> usize {
        match role {
            QueueRole::Graphics => 0,
            QueueRole::Compute => 1,
            QueueRole::Transfer => 2,
        }
    }

    pub fn record(&mut self, ticket: SubmissionTicket) {
        let slot = &mut self.slots[Self::slot_index(ticket.role)];
        *slot = Some(match *slot {
            Some(cur) if cur.point >= ticket.point => cur,
            _ => ticket,
        });
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub fn all_completed<F>(&self, is_completed: &F) -> Result<bool, VulkanError>
    where
        F: Fn(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        for ticket in self.slots.into_iter().flatten() {
            if !is_completed(ticket)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

pub(crate) struct PipelineLayoutRecord {
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) set_layouts: Vec<vk::DescriptorSetLayout>,
    pub(crate) bindings: Vec<DescriptorBindingSpec>,
    pub(crate) push_constant_bytes: u32,
    pub(crate) last_tickets: QueueTicketSet,
    pub(crate) active_builds: usize,
}

pub(crate) struct PipelineLibraryRecord {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) active_builds: usize,
}

pub(crate) struct PipelineEntry {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout_handle: PipelineLayoutHandle,
    pub(crate) last_tickets: QueueTicketSet,
}

struct RetiredPipeline {
    pipeline: vk::Pipeline,
    tickets: QueueTicketSet,
}

struct RetiredLayout {
    layout: vk::PipelineLayout,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    tickets: QueueTicketSet,
}

#[derive(Default)]
pub struct ReadyPipelineDestroys {
    pipelines: Vec<vk::Pipeline>,
    layouts: Vec<(vk::PipelineLayout, Vec<vk::DescriptorSetLayout>)>,
}

impl ReadyPipelineDestroys {
    pub fn push_pipeline(&mut self, pipeline: vk::Pipeline) {
        self.pipelines.push(pipeline);
    }

    pub fn push_layout(
        &mut self,
        layout: vk::PipelineLayout,
        set_layouts: Vec<vk::DescriptorSetLayout>,
    ) {
        self.layouts.push((layout, set_layouts));
    }

    pub fn destroy_all(self, device: &ash::Device) {
        for pipeline in self.pipelines {
            // SAFETY: All GPU submissions and active pipeline builds referencing `pipeline` have completed.
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
        for (layout, set_layouts) in self.layouts {
            // SAFETY: All GPU submissions and active pipeline builds referencing `layout` have completed.
            unsafe {
                device.destroy_pipeline_layout(layout, None);
            }
            destroy_set_layouts(device, &set_layouts);
        }
    }
}

pub struct PipelineRetirementQueue {
    pipelines: Vec<RetiredPipeline>,
    layouts: Vec<RetiredLayout>,
}

impl PipelineRetirementQueue {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pipelines: Vec::new(),
            layouts: Vec::new(),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pipelines.is_empty() && self.layouts.is_empty()
    }

    pub fn push_pipeline(&mut self, pipeline: vk::Pipeline, tickets: QueueTicketSet) {
        self.pipelines.push(RetiredPipeline { pipeline, tickets });
    }

    pub fn push_layout(
        &mut self,
        layout: vk::PipelineLayout,
        set_layouts: Vec<vk::DescriptorSetLayout>,
        tickets: QueueTicketSet,
    ) {
        self.layouts.push(RetiredLayout {
            layout,
            set_layouts,
            tickets,
        });
    }

    pub fn take_ready<F>(&mut self, is_completed: F) -> Result<ReadyPipelineDestroys, VulkanError>
    where
        F: Fn(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        let mut ready_pipes = Vec::new();
        for (idx, item) in self.pipelines.iter().enumerate() {
            if item.tickets.all_completed(&is_completed)? {
                ready_pipes.push(idx);
            }
        }
        let mut ready_layouts = Vec::new();
        for (idx, item) in self.layouts.iter().enumerate() {
            if item.tickets.all_completed(&is_completed)? {
                ready_layouts.push(idx);
            }
        }

        let mut ready = ReadyPipelineDestroys::default();
        for idx in ready_pipes.into_iter().rev() {
            ready
                .pipelines
                .push(self.pipelines.swap_remove(idx).pipeline);
        }
        for idx in ready_layouts.into_iter().rev() {
            let item = self.layouts.swap_remove(idx);
            ready.layouts.push((item.layout, item.set_layouts));
        }
        Ok(ready)
    }

    pub fn destroy_all_pipelines(&mut self, device: &ash::Device) {
        for item in self.pipelines.drain(..) {
            // SAFETY: Device is idle during shutdown before destroying retired pipelines.
            unsafe {
                device.destroy_pipeline(item.pipeline, None);
            }
        }
    }

    pub fn destroy_all_layouts(&mut self, device: &ash::Device) {
        for item in self.layouts.drain(..) {
            // SAFETY: Device is idle and all pipelines and libraries were destroyed before retired layouts.
            unsafe {
                device.destroy_pipeline_layout(item.layout, None);
            }
            destroy_set_layouts(device, &item.set_layouts);
        }
    }
}

pub(crate) struct PipelineStores {
    pub(crate) layouts: HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    pub(crate) draining_layouts: HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    pub(crate) libraries: HashMap<PipelineLibraryHandle, PipelineLibraryRecord>,
    pub(crate) draining_libraries: HashMap<PipelineLibraryHandle, PipelineLibraryRecord>,
    pub(crate) pipelines: HashMap<PipelineHandle, PipelineEntry>,
    pub(crate) retired: PipelineRetirementQueue,
}

impl PipelineStores {
    pub(crate) fn new() -> Self {
        Self {
            layouts: HashMap::new(),
            draining_layouts: HashMap::new(),
            libraries: HashMap::new(),
            draining_libraries: HashMap::new(),
            pipelines: HashMap::new(),
            retired: PipelineRetirementQueue::new(),
        }
    }

    pub(crate) fn retire_pipeline<F>(
        &mut self,
        is_completed: F,
        handle: PipelineHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError>
    where
        F: Fn(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        let last_tickets = self
            .pipelines
            .get(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?
            .last_tickets;
        let all_done = last_tickets.all_completed(&is_completed)?;
        let mut ready = self.retired.take_ready(is_completed)?;
        let entry = self
            .pipelines
            .remove(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?;
        if all_done {
            ready.push_pipeline(entry.pipeline);
        } else {
            self.retired
                .push_pipeline(entry.pipeline, entry.last_tickets);
        }
        Ok(ready)
    }

    pub(crate) fn retire_layout<F>(
        &mut self,
        is_completed: F,
        handle: PipelineLayoutHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError>
    where
        F: Fn(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        let last_tickets = self
            .layouts
            .get(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))?
            .last_tickets;
        let all_done = last_tickets.all_completed(&is_completed)?;
        let mut ready = self.retired.take_ready(is_completed)?;
        let mut record = self
            .layouts
            .remove(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))?;
        if all_done {
            record.last_tickets = QueueTicketSet::default();
        }
        if record.active_builds > 0 {
            self.draining_layouts.extend([(handle, record)]);
        } else if all_done {
            ready.push_layout(record.layout, record.set_layouts);
        } else {
            self.retired
                .push_layout(record.layout, record.set_layouts, record.last_tickets);
        }
        Ok(ready)
    }

    pub(crate) fn retire_library(
        &mut self,
        handle: PipelineLibraryHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let record = self
            .libraries
            .remove(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLibraryHandle { handle }))?;
        let mut ready = ReadyPipelineDestroys::default();
        if record.active_builds > 0 {
            self.draining_libraries.extend([(handle, record)]);
        } else {
            ready.push_pipeline(record.pipeline);
        }
        Ok(ready)
    }

    pub(crate) fn release_build_pins(
        &mut self,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> ReadyPipelineDestroys {
        let mut ready = ReadyPipelineDestroys::default();

        if let Some(rec) = self.layouts.get_mut(&layout_handle) {
            rec.active_builds = rec.active_builds.saturating_sub(1);
        } else if let Some(rec) = self.draining_layouts.get_mut(&layout_handle) {
            rec.active_builds = rec.active_builds.saturating_sub(1);
            if rec.active_builds == 0
                && let Some(finished) = self.draining_layouts.remove(&layout_handle)
            {
                if finished.last_tickets.is_empty() {
                    ready.push_layout(finished.layout, finished.set_layouts);
                } else {
                    self.retired.push_layout(
                        finished.layout,
                        finished.set_layouts,
                        finished.last_tickets,
                    );
                }
            }
        }

        for &lib_handle in library_handles {
            if let Some(rec) = self.libraries.get_mut(&lib_handle) {
                rec.active_builds = rec.active_builds.saturating_sub(1);
            } else if let Some(rec) = self.draining_libraries.get_mut(&lib_handle) {
                rec.active_builds = rec.active_builds.saturating_sub(1);
                if rec.active_builds == 0
                    && let Some(finished) = self.draining_libraries.remove(&lib_handle)
                {
                    ready.push_pipeline(finished.pipeline);
                }
            }
        }

        ready
    }

    pub(crate) fn destroy_all(&mut self, device: &ash::Device) {
        for (_, entry) in self.pipelines.drain() {
            // SAFETY: Device is idle during shutdown before destroying remaining pipelines.
            unsafe {
                device.destroy_pipeline(entry.pipeline, None);
            }
        }
        self.retired.destroy_all_pipelines(device);
        for (_, record) in self.libraries.drain() {
            // SAFETY: Device is idle and all linked pipelines were destroyed above.
            unsafe {
                device.destroy_pipeline(record.pipeline, None);
            }
        }
        for (_, record) in self.draining_libraries.drain() {
            // SAFETY: Device is idle and all linked pipelines were destroyed above.
            unsafe {
                device.destroy_pipeline(record.pipeline, None);
            }
        }
        for (_, record) in self.layouts.drain() {
            // SAFETY: Device is idle and all pipelines and libraries referencing this layout were destroyed above.
            unsafe {
                device.destroy_pipeline_layout(record.layout, None);
            }
            destroy_set_layouts(device, &record.set_layouts);
        }
        for (_, record) in self.draining_layouts.drain() {
            // SAFETY: Device is idle and all pipelines and libraries referencing this layout were destroyed above.
            unsafe {
                device.destroy_pipeline_layout(record.layout, None);
            }
            destroy_set_layouts(device, &record.set_layouts);
        }
        self.retired.destroy_all_layouts(device);
    }
}
