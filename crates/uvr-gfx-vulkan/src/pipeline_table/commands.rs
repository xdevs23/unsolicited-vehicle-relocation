// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use ash::vk;
use uvr_actor::ReplySender;
use uvr_gfx_core::{
    DescriptorBindingSpec, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
    SubmissionTicket,
};

use super::pin::AcquiredBuildInputs;
use super::scheduler::{MergedExportCache, PinnedSeed, WorkerCache};
use super::scheduler_export::{DeltaExportCheckout, ExportCheckout};
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;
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
        pin_caches: bool,
        reply: ReplySender<Result<AcquiredBuildInputs, VulkanError>>,
    },
    CheckoutDeltaWorker {
        reply: ReplySender<Option<WorkerCache>>,
    },
    ReleaseBuildPin {
        layout_handle: PipelineLayoutHandle,
        library_handles: Vec<PipelineLibraryHandle>,
        worker_cache: Option<WorkerCache>,
        pinned_base_seed_id: Option<u64>,
        pinned_session_seed_id: Option<u64>,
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
        pinned_base_seed_id: Option<u64>,
        pinned_session_seed_id: Option<u64>,
        reply: ReplySender<ReadyPipelineDestroys>,
    },
    AcquireDeltaExport {
        reply: ReplySender<Result<Option<DeltaExportCheckout>, VulkanError>>,
    },
    ReleaseDeltaExport {
        new_session_seed: Option<vk::PipelineCache>,
        returned_workers: Vec<WorkerCache>,
        pinned_prev_session_seed_id: Option<u64>,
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
        writes_depth_stencil: bool,
        reply: ReplySender<Result<PipelineLibraryHandle, VulkanError>>,
    },
    RetireLibrary {
        handle: PipelineLibraryHandle,
        reply: ReplySender<Result<ReadyPipelineDestroys, VulkanError>>,
    },
    RegisterPipeline {
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
        writes_depth_stencil: bool,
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
