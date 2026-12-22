// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{BarrierStage, MemoryBarrierOp, RecordedGpuOp};

#[must_use]
pub const fn inter_submission_barrier(ops: &[RecordedGpuOp]) -> Option<MemoryBarrierOp> {
    if ops.is_empty() {
        None
    } else {
        Some(MemoryBarrierOp {
            src_stage: BarrierStage::All,
            dst_stage: BarrierStage::All,
        })
    }
}

#[derive(Clone, Copy)]
pub struct ImageTransition {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
}

pub fn map_stage_v2(
    stage: BarrierStage,
    transfer_only: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if transfer_only {
        return match stage {
            BarrierStage::Host => (
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE,
            ),
            BarrierStage::All
            | BarrierStage::Copy
            | BarrierStage::Compute
            | BarrierStage::Graphics => (
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            ),
        };
    }
    match stage {
        BarrierStage::All => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        BarrierStage::Copy => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
        ),
        BarrierStage::Compute => (
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        ),
        BarrierStage::Graphics => (
            vk::PipelineStageFlags2::ALL_GRAPHICS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        BarrierStage::Host => (
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE,
        ),
    }
}

pub fn map_stage_v1(
    stage: BarrierStage,
    transfer_only: bool,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    if transfer_only {
        return match stage {
            BarrierStage::Host => (
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE,
            ),
            BarrierStage::All
            | BarrierStage::Copy
            | BarrierStage::Compute
            | BarrierStage::Graphics => (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            ),
        };
    }
    match stage {
        BarrierStage::All => (
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        BarrierStage::Copy => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
        ),
        BarrierStage::Compute => (
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        ),
        BarrierStage::Graphics => (
            vk::PipelineStageFlags::ALL_GRAPHICS,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
        BarrierStage::Host => (
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE,
        ),
    }
}

pub fn record_memory_barrier(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    use_sync2: bool,
    transfer_only: bool,
    barrier: MemoryBarrierOp,
) {
    if use_sync2 {
        let (src_stage, src_access) = map_stage_v2(barrier.src_stage, transfer_only);
        let (dst_stage, dst_access) = map_stage_v2(barrier.dst_stage, transfer_only);
        let mem = [vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem);
        // SAFETY: `cmd_buf` is recording outside any render pass and `mem` outlives `dep`.
        unsafe { device.cmd_pipeline_barrier2(cmd_buf, &dep) };
    } else {
        let (src_stage, src_access) = map_stage_v1(barrier.src_stage, transfer_only);
        let (dst_stage, dst_access) = map_stage_v1(barrier.dst_stage, transfer_only);
        let mem = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        // SAFETY: `cmd_buf` is recording outside any render pass and `mem` is valid for this call.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd_buf,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &mem,
                &[],
                &[],
            );
        }
    }
}

fn layout_stage_access_v2(
    layout: vk::ImageLayout,
    is_src: bool,
    transfer_only: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if is_src && layout == vk::ImageLayout::UNDEFINED {
        return (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::empty());
    }
    if transfer_only {
        return (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
        );
    }
    match layout {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::ALL_GRAPHICS
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::PRESENT_SRC_KHR if !is_src => {
            (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::empty())
        }
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

fn layout_stage_access_v1(
    layout: vk::ImageLayout,
    is_src: bool,
    transfer_only: bool,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    if is_src && layout == vk::ImageLayout::UNDEFINED {
        return (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        );
    }
    if transfer_only {
        return (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
        );
    }
    match layout {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::SHADER_READ,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ,
        ),
        vk::ImageLayout::PRESENT_SRC_KHR if !is_src => (
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::AccessFlags::empty(),
        ),
        _ => (
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        ),
    }
}

const fn is_noop_readonly_transition(transition: ImageTransition) -> bool {
    matches!(
        (transition.old_layout, transition.new_layout),
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ) | (
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        )
    )
}

pub fn transition_image_layouts(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    use_sync2: bool,
    transfer_only: bool,
    transitions: &[ImageTransition],
) {
    let active: Vec<ImageTransition> = transitions
        .iter()
        .copied()
        .filter(|transition| !is_noop_readonly_transition(*transition))
        .collect();
    if active.is_empty() {
        return;
    }
    if use_sync2 {
        let barriers: Vec<vk::ImageMemoryBarrier2<'_>> = active
            .iter()
            .map(|transition| {
                let (src_stage, src_access) =
                    layout_stage_access_v2(transition.old_layout, true, transfer_only);
                let (dst_stage, dst_access) =
                    layout_stage_access_v2(transition.new_layout, false, transfer_only);
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(transition.aspect)
                    .base_mip_level(0)
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .base_array_layer(0)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS);
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(transition.old_layout)
                    .new_layout(transition.new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(transition.image)
                    .subresource_range(range)
            })
            .collect();
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        // SAFETY: `cmd_buf` is recording outside any render pass and `barriers` outlives `dep`.
        unsafe { device.cmd_pipeline_barrier2(cmd_buf, &dep) };
    } else {
        let mut combined_src = vk::PipelineStageFlags::empty();
        let mut combined_dst = vk::PipelineStageFlags::empty();
        let barriers: Vec<vk::ImageMemoryBarrier<'_>> = active
            .iter()
            .map(|transition| {
                let (src_stage, src_access) =
                    layout_stage_access_v1(transition.old_layout, true, transfer_only);
                let (dst_stage, dst_access) =
                    layout_stage_access_v1(transition.new_layout, false, transfer_only);
                combined_src |= src_stage;
                combined_dst |= dst_stage;
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(transition.aspect)
                    .base_mip_level(0)
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .base_array_layer(0)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS);
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(transition.old_layout)
                    .new_layout(transition.new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(transition.image)
                    .subresource_range(range)
            })
            .collect();
        // SAFETY: `cmd_buf` is recording outside any render pass and `barriers` is valid for this call.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd_buf,
                combined_src,
                combined_dst,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }
}

pub fn transition_image_layout(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    use_sync2: bool,
    transfer_only: bool,
    transition: ImageTransition,
) {
    transition_image_layouts(
        device,
        cmd_buf,
        use_sync2,
        transfer_only,
        slice::from_ref(&transition),
    );
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{BarrierStage, MemoryBarrierOp, RecordedGpuOp};

    use crate::command_barrier::{inter_submission_barrier, map_stage_v1, map_stage_v2};

    #[test]
    fn transfer_only_queue_filters_non_transfer_barrier_stages() {
        for stage in [
            BarrierStage::All,
            BarrierStage::Copy,
            BarrierStage::Compute,
            BarrierStage::Graphics,
        ] {
            let (s2, a2) = map_stage_v2(stage, true);
            assert_eq!(s2, vk::PipelineStageFlags2::COPY);
            assert_eq!(
                a2,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE
            );
            let (s1, a1) = map_stage_v1(stage, true);
            assert_eq!(s1, vk::PipelineStageFlags::TRANSFER);
            assert_eq!(
                a1,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE
            );
        }
        assert_eq!(
            map_stage_v2(BarrierStage::Host, true).0,
            vk::PipelineStageFlags2::HOST
        );
        assert_eq!(
            map_stage_v2(BarrierStage::Graphics, false).0,
            vk::PipelineStageFlags2::ALL_GRAPHICS
        );
        assert_eq!(
            map_stage_v1(BarrierStage::Compute, false).0,
            vk::PipelineStageFlags::COMPUTE_SHADER
        );
    }

    #[test]
    fn inter_submission_barrier_emits_all_stage_barrier_only_for_non_empty_batches() {
        assert_eq!(inter_submission_barrier(&[]), None);
        assert_eq!(
            inter_submission_barrier(&[RecordedGpuOp::EndRendering]),
            Some(MemoryBarrierOp {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            })
        );
        assert_eq!(
            map_stage_v2(BarrierStage::All, false),
            (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            )
        );
        assert_eq!(
            map_stage_v1(BarrierStage::All, false),
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            )
        );
    }
}
