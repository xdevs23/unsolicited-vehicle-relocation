// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{ActorHandle, Intake, OnceInit, ReplySender, SendError, spawn};
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BufferHandle, ImageHandle, ImageUsageFlags};
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome, PhysicalPageStore};

use crate::abi::{D3D12Box, D3D12Range};
use crate::error::D3D12XError;
use crate::fast_cmd_ops::PipelinedCmdOp;
use crate::fast_cmdlist::try_fast_command_list;
use crate::fast_device::{try_fast_device, try_fast_simple};
use crate::fast_views::FastTableViews;
use crate::pso_resolve::ResolvedPipelineEntry;
use crate::raw_uma_heap_buffers::{RawUmaHeapSpanCommit, RawUmaHeapSpanPrep};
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
    BlobState, DeserializerState, DeviceState, RecordedCmdOp, VersionedDeserializerState,
};
use crate::state_services::D3D12XServices;
use crate::tables_actor::D3D12TablesActor;
use crate::tables_msg::{
    BufferUploadJob, ComArgs, ComTablesMsg, ExportTablesMsg, MaterializeTablesMsg,
    ResourceBufferBinding, ResourceTablesMsg, ResourceWriteSubresourceOutcome, TablesMsg,
};

pub(crate) struct D3D12TablesHandle {
    services: D3D12XServices,
    fast_views: FastTableViews,
    handle: OnceInit<ActorHandle<TablesMsg>>,
}

impl D3D12TablesHandle {
    pub(crate) fn new(services: D3D12XServices) -> Self {
        Self {
            services,
            fast_views: FastTableViews::new(),
            handle: OnceInit::new(),
        }
    }

    pub(crate) fn fast_views(&self) -> &FastTableViews {
        &self.fast_views
    }

    pub(crate) fn services(&self) -> &D3D12XServices {
        &self.services
    }

    pub(crate) fn is_started(&self) -> bool {
        self.handle.get().is_some()
    }

    fn actor_handle(&self) -> Result<&ActorHandle<TablesMsg>, D3D12XError> {
        self.handle
            .get_or_try_init(|| {
                spawn(
                    "uvr-d3d12-tables",
                    Intake::unbounded(),
                    D3D12TablesActor::new(self.services.clone(), self.fast_views.clone()),
                )
            })
            .map_err(D3D12XError::ActorSpawn)
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, D3D12XError>
    where
        F: FnOnce(ReplySender<R>) -> TablesMsg,
        R: Send + 'static,
    {
        self.actor_handle()?.ask(build).map_err(D3D12XError::from)
    }

    pub(crate) fn tell(&self, message: TablesMsg) -> Result<(), D3D12XError> {
        self.actor_handle()?.tell(message).map_err(|err| {
            let stripped = match err {
                SendError::ActorStopped(_) => SendError::ActorStopped(()),
                SendError::Full(_) => SendError::Full(()),
                SendError::SelfCall(_) => SendError::SelfCall(()),
            };
            D3D12XError::ActorSend(stripped)
        })
    }

    pub(crate) fn flush_command_list(
        &self,
        handle: u64,
        extra: PipelinedCmdOp,
    ) -> Result<ComCallOutcome, D3D12XError> {
        self.ask(|reply| TablesMsg::FlushCommandList {
            handle,
            extra,
            reply,
        })
    }

    pub(crate) fn stop_and_wait(&self) {
        if let Some(handle) = self.handle.get()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-hle-d3d12x: tables actor shutdown wait failed: {err}");
        }
    }

    pub(crate) fn invoke_device(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> Result<ComInvokeOutcome, D3D12XError> {
        if let Some(outcome) = try_fast_device(self, handle, slot, args, ctx) {
            return Ok(outcome);
        }
        self.ask(|reply| {
            TablesMsg::Com(ComTablesMsg::Device {
                handle,
                slot,
                args: ComArgs::from_slice(args),
                ctx,
                reply,
            })
        })
    }

    pub(crate) fn invoke_command_list(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> Result<ComInvokeOutcome, D3D12XError> {
        if let Some(outcome) = try_fast_command_list(self, handle, slot, args, ctx) {
            return Ok(outcome);
        }
        self.ask(|reply| {
            TablesMsg::Com(ComTablesMsg::CommandList {
                handle,
                slot,
                args: ComArgs::from_slice(args),
                ctx,
                reply,
            })
        })
    }

    pub(crate) fn invoke_simple(
        &self,
        iface: ComInterfaceId,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> Result<ComCallOutcome, D3D12XError> {
        if let Some(outcome) = try_fast_simple(self, iface, handle, slot, args) {
            return Ok(outcome);
        }
        self.ask(|reply| {
            TablesMsg::Com(ComTablesMsg::Simple {
                iface,
                handle,
                slot,
                args: ComArgs::from_slice(args),
                reply,
            })
        })
    }

    pub(crate) fn configure_virtual_memory(&self) -> Result<(), D3D12XError> {
        self.ask(|reply| TablesMsg::Export(ExportTablesMsg::ConfigureVirtualMemory { reply }))
    }

    pub(crate) fn register_device(&self, device: DeviceState) -> Result<u64, D3D12XError> {
        match self.ask(|reply| {
            TablesMsg::Export(ExportTablesMsg::RegisterDevice {
                device: Box::new(device),
                reply,
            })
        })? {
            Ok(handle) => Ok(handle),
            Err((err, uninserted)) => {
                drop(uninserted);
                Err(err)
            }
        }
    }

    pub(crate) fn register_blob(&self, blob: BlobState) -> Result<u64, D3D12XError> {
        self.ask(|reply| TablesMsg::Export(ExportTablesMsg::RegisterBlob { blob, reply }))?
    }

    pub(crate) fn register_deserializer(
        &self,
        deserializer: DeserializerState,
    ) -> Result<u64, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Export(ExportTablesMsg::RegisterDeserializer {
                deserializer,
                reply,
            })
        })?
    }

    pub(crate) fn register_versioned_deserializer(
        &self,
        deserializer: VersionedDeserializerState,
    ) -> Result<u64, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Export(ExportTablesMsg::RegisterVersionedDeserializer {
                deserializer,
                reply,
            })
        })?
    }

    pub(crate) fn invoke_resource_pure(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> Result<ComCallOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::InvokePure {
                handle,
                slot,
                args: ComArgs::from_slice(args),
                reply,
            })
        })
    }

    pub(crate) fn check_unmap_materialize(
        &self,
        handle: u64,
        written_range: Option<D3D12Range>,
    ) -> Result<Result<bool, ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::CheckUnmapMaterialize {
                handle,
                written_range,
                reply,
            })
        })
    }

    pub(crate) fn commit_unmap(
        &self,
        handle: u64,
        written_range: Option<D3D12Range>,
    ) -> Result<Result<Option<BufferUploadJob>, ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::CommitUnmap {
                handle,
                written_range,
                reply,
            })
        })
    }

    pub(crate) fn write_resource_subresource(
        &self,
        handle: u64,
        subresource: u32,
        dst_box: Option<D3D12Box>,
        src_ptr: u64,
        src_row_pitch: u32,
        src_depth_pitch: u32,
    ) -> Result<ResourceWriteSubresourceOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::WriteSubresource {
                handle,
                subresource,
                dst_box,
                src_ptr,
                src_row_pitch,
                src_depth_pitch,
                reply,
            })
        })
    }

    pub(crate) fn read_resource_subresource(
        &self,
        handle: u64,
        dst_row_pitch: u32,
    ) -> Result<Result<Vec<u8>, ComCallOutcome>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::ReadSubresource {
                handle,
                dst_row_pitch,
                reply,
            })
        })
    }

    pub(crate) fn get_resource_buffer(
        &self,
        handle: u64,
    ) -> Result<ResourceBufferBinding, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Resource(ResourceTablesMsg::GetResourceBuffer { handle, reply })
        })
    }

    pub(crate) fn collect_unmaterialized_ops(
        &self,
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        live_guest_mem: bool,
        page_store: Option<Arc<dyn PhysicalPageStore>>,
        mapped: Option<uvr_guest_mem::ReadableVmaMap>,
    ) -> Result<UnmaterializedOps, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CollectUnmaterializedOps {
                dev_handle,
                recorded_ops,
                live_guest_mem,
                page_store,
                mapped,
                reply,
            })
        })?
    }

    pub(crate) fn prepare_materialization(
        &self,
        resource_handle: u64,
    ) -> Result<MaterializePlan, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::Prepare {
                resource_handle,
                reply,
            })
        })
    }

    pub(crate) fn prepare_materializations(
        &self,
        resource_handles: Vec<u64>,
    ) -> Result<Vec<(u64, MaterializePlan)>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::PrepareBatch {
                resource_handles,
                reply,
            })
        })
    }

    pub(crate) fn commit_materialized_backing(
        &self,
        resource_handle: u64,
        device_handle: u64,
        created_buffer: Option<BackingCreateOutcome<BufferHandle>>,
        created_image: Option<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>>,
    ) -> Result<(Option<BufferHandle>, Option<ImageHandle>, MaterializeStep), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CommitBacking {
                resource_handle,
                device_handle,
                created_buffer,
                created_image,
                reply,
            })
        })
    }

    pub(crate) fn commit_materialized_buffers(
        &self,
        entries: Vec<BufferBatchCommitEntry>,
    ) -> Result<BufferBatchCommitOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CommitBuffersBatch { entries, reply })
        })
    }

    pub(crate) fn commit_materialized_images(
        &self,
        entries: Vec<ImageBatchCommitEntry>,
    ) -> Result<ImageBatchCommitOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CommitImagesBatch { entries, reply })
        })
    }

    pub(crate) fn commit_image_upgrade(
        &self,
        commit: ImageUpgradeCommit,
        outcome: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
    ) -> Result<ImageCommitOutcome, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CommitImageUpgrade {
                commit,
                outcome,
                reply,
            })
        })
    }

    pub(crate) fn apply_resolved_pipelines(
        &self,
        dev_handle: u64,
        entries: Vec<ResolvedPipelineEntry>,
    ) -> Result<(), D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::ApplyResolvedPipelines {
                dev_handle,
                entries,
                reply,
            })
        })
    }

    pub(crate) fn prepare_raw_uma_heap_spans(
        &self,
        dev_handle: u64,
        recorded_ops: Arc<[RecordedCmdOp]>,
        bound_slices: Vec<(u64, u64)>,
    ) -> Result<Option<RawUmaHeapSpanPrep>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::PrepareRawUmaHeapSpans {
                dev_handle,
                recorded_ops,
                bound_slices,
                reply,
            })
        })
    }

    pub(crate) fn commit_raw_uma_heap_spans(
        &self,
        dev_handle: u64,
        commit: RawUmaHeapSpanCommit,
    ) -> Result<Vec<BufferHandle>, D3D12XError> {
        self.ask(|reply| {
            TablesMsg::Materialize(MaterializeTablesMsg::CommitRawUmaHeapSpans {
                dev_handle,
                commit,
                reply,
            })
        })
    }

    pub(crate) fn release_com(
        &self,
        iface_id: u32,
        handle: u64,
    ) -> Result<ReleaseOutcome, D3D12XError> {
        self.ask(|reply| TablesMsg::ReleaseCom {
            iface_id,
            handle,
            reply,
        })
    }
}
