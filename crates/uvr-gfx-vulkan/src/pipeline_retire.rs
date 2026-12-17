// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    GfxError, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
    SubmissionTicket,
};

use crate::error::VulkanError;
use crate::pipeline_layout::destroy_set_layouts;
use crate::pipeline_table::{PipelineEntry, PipelineLayoutRecord};
use crate::sync::CompletionEngine;

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

struct RetiredPipeline {
    pipeline: vk::Pipeline,
    ticket: SubmissionTicket,
}

struct RetiredLayout {
    layout: vk::PipelineLayout,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    ticket: SubmissionTicket,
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
            // SAFETY: All GPU submissions referencing `pipeline` have completed.
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
        for (layout, set_layouts) in self.layouts {
            // SAFETY: All GPU submissions referencing `layout` and dependent pipelines have completed.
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

    pub fn push_pipeline(&mut self, pipeline: vk::Pipeline, ticket: SubmissionTicket) {
        self.pipelines.push(RetiredPipeline { pipeline, ticket });
    }

    pub fn push_layout(
        &mut self,
        layout: vk::PipelineLayout,
        set_layouts: Vec<vk::DescriptorSetLayout>,
        ticket: SubmissionTicket,
    ) {
        self.layouts.push(RetiredLayout {
            layout,
            set_layouts,
            ticket,
        });
    }

    pub fn take_ready<F>(&mut self, is_completed: F) -> Result<ReadyPipelineDestroys, VulkanError>
    where
        F: Fn(SubmissionTicket) -> Result<bool, VulkanError>,
    {
        let mut ready_pipes = Vec::new();
        for (idx, item) in self.pipelines.iter().enumerate() {
            if is_completed(item.ticket)? {
                ready_pipes.push(idx);
            }
        }
        let mut ready_layouts = Vec::new();
        for (idx, item) in self.layouts.iter().enumerate() {
            if is_completed(item.ticket)? {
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

fn is_ticket_in_flight(
    completion: &CompletionEngine,
    ticket: Option<SubmissionTicket>,
) -> Result<bool, VulkanError> {
    match ticket {
        Some(t) => Ok(!completion.is_completed(t)?),
        None => Ok(false),
    }
}

pub fn retire_pipeline(
    pipelines: &mut HashMap<PipelineHandle, PipelineEntry>,
    retired: &mut PipelineRetirementQueue,
    completion: &CompletionEngine,
    handle: PipelineHandle,
) -> Result<ReadyPipelineDestroys, VulkanError> {
    let last_ticket = pipelines
        .get(&handle)
        .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?
        .last_ticket;
    let in_flight = is_ticket_in_flight(completion, last_ticket)?;
    let mut ready = retired.take_ready(|t| completion.is_completed(t))?;
    let entry = pipelines
        .remove(&handle)
        .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?;
    if let (true, Some(t)) = (in_flight, entry.last_ticket) {
        retired.push_pipeline(entry.pipeline, t);
    } else {
        ready.push_pipeline(entry.pipeline);
    }
    Ok(ready)
}

pub fn retire_layout(
    layouts: &mut HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    retired: &mut PipelineRetirementQueue,
    completion: &CompletionEngine,
    handle: PipelineLayoutHandle,
) -> Result<ReadyPipelineDestroys, VulkanError> {
    let last_ticket = layouts
        .get(&handle)
        .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))?
        .last_ticket;
    let in_flight = is_ticket_in_flight(completion, last_ticket)?;
    let mut ready = retired.take_ready(|t| completion.is_completed(t))?;
    let record = layouts
        .remove(&handle)
        .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))?;
    if let (true, Some(t)) = (in_flight, record.last_ticket) {
        retired.push_layout(record.layout, record.set_layouts, t);
    } else {
        ready.push_layout(record.layout, record.set_layouts);
    }
    Ok(ready)
}

pub fn destroy_all_handles(
    device: &ash::Device,
    pipelines: &mut HashMap<PipelineHandle, PipelineEntry>,
    libraries: &mut HashMap<PipelineLibraryHandle, vk::Pipeline>,
    layouts: &mut HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    retired: &mut PipelineRetirementQueue,
) {
    for (_, entry) in pipelines.drain() {
        // SAFETY: Device is idle during shutdown before destroying remaining pipelines.
        unsafe {
            device.destroy_pipeline(entry.pipeline, None);
        }
    }
    retired.destroy_all_pipelines(device);
    for (_, library) in libraries.drain() {
        // SAFETY: Device is idle and all linked pipelines were destroyed above.
        unsafe {
            device.destroy_pipeline(library, None);
        }
    }
    for (_, record) in layouts.drain() {
        // SAFETY: Device is idle and all pipelines and libraries referencing this layout were destroyed above.
        unsafe {
            device.destroy_pipeline_layout(record.layout, None);
        }
        destroy_set_layouts(device, &record.set_layouts);
    }
    retired.destroy_all_layouts(device);
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk::{self, Handle};
    use uvr_gfx_core::{GfxError, QueueRole, SubmissionTicket, TimelinePoint};

    use super::PipelineRetirementQueue;
    use crate::error::VulkanError;

    fn ticket(point: u64) -> SubmissionTicket {
        let Some(nz) = NonZeroU64::new(point) else {
            panic!("ticket point must be non-zero");
        };
        SubmissionTicket {
            role: QueueRole::Graphics,
            point: TimelinePoint::new(nz),
        }
    }

    #[test]
    fn take_ready_reaps_completed_items_and_preserves_inflight_or_errored_entries() {
        let mut queue = PipelineRetirementQueue::new();
        queue.push_pipeline(vk::Pipeline::from_raw(1), ticket(1));
        queue.push_pipeline(vk::Pipeline::from_raw(2), ticket(2));
        queue.push_layout(vk::PipelineLayout::from_raw(10), Vec::new(), ticket(1));
        queue.push_layout(vk::PipelineLayout::from_raw(20), Vec::new(), ticket(2));

        let err_res = queue.take_ready(|t| {
            if t.point.get() == 2 {
                Err(VulkanError::from(GfxError::CompletionActorStopped))
            } else {
                Ok(true)
            }
        });
        assert!(err_res.is_err());
        assert_eq!(queue.pipelines.len(), 2);
        assert_eq!(queue.layouts.len(), 2);

        let Ok(ready) = queue.take_ready(|t| Ok(t.point.get() <= 1)) else {
            panic!("take_ready must succeed");
        };
        assert_eq!(ready.pipelines, vec![vk::Pipeline::from_raw(1)]);
        assert_eq!(ready.layouts.len(), 1);
        assert_eq!(ready.layouts[0].0, vk::PipelineLayout::from_raw(10));
        assert_eq!(queue.pipelines.len(), 1);
        assert_eq!(queue.pipelines[0].pipeline, vk::Pipeline::from_raw(2));
        assert_eq!(queue.layouts.len(), 1);
        assert_eq!(queue.layouts[0].layout, vk::PipelineLayout::from_raw(20));
    }
}
