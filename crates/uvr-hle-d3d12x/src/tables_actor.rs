// SPDX-License-Identifier: MIT

#[path = "tables_actor_queue.rs"]
mod queue;

use uvr_actor::{Actor, Flow, ReplySender};
use uvr_bridge_abi::ComInterfaceId;

use crate::blob_com::{
    invoke_blob, invoke_command_signature, invoke_pipeline_state, invoke_query_heap,
    invoke_root_sig_deserializer, invoke_root_signature, invoke_versioned_root_sig_deserializer,
};
use crate::cmdlist_com::invoke_command_list;
use crate::cmdlist_decode::max_push_constant_dwords;
use crate::device_com::invoke_device;
use crate::dxgi_com::{invoke_dxgi_adapter, invoke_dxgi_device, invoke_dxgi_output};
use crate::error::HRESULT_S_OK;
use crate::fast_cmdlist_apply::{apply_pipelined_cmd_op, apply_pipelined_device_op};
use crate::fast_views::{DeviceFastInfo, FastTableViews};
use crate::fence_com::invoke_command_allocator;
use crate::object_com::com_not_impl;
use crate::pso_resolve::apply_resolved_pipelines_on_tables;
use crate::raw_uma_heap_buffers::{
    commit_raw_uma_heap_spans_on_tables, prepare_raw_uma_heap_spans_on_tables,
};
use crate::release::remove_com_object;
use crate::resource_com::{
    check_unmap_materialize_on_tables, commit_unmap_on_tables, invoke_resource_pure_on_tables,
    read_subresource_on_tables, write_subresource_on_tables,
};
use crate::resource_image_upgrade::commit_image_upgrade;
use crate::resource_materialize::{commit_materialized_backing, prepare_materialization};
use crate::resource_materialize_batch::{
    commit_materialized_buffers, commit_materialized_images, prepare_materializations,
};
use crate::resource_materialize_ops::collect_unmaterialized_ops_resources;
use crate::state::{ObjectTables, insert_unique, try_insert_unique};
use crate::state_services::D3D12XServices;
use crate::tables_msg::{
    ComTablesMsg, ExportTablesMsg, MaterializeTablesMsg, ResourceTablesMsg, TablesMsg,
};

struct FenceWaiter {
    fence_handle: u64,
    reply: ReplySender<()>,
}

pub(crate) struct D3D12TablesActor {
    services: D3D12XServices,
    tables: ObjectTables,
    fence_waiters: Vec<FenceWaiter>,
}

impl D3D12TablesActor {
    pub(crate) fn new(services: D3D12XServices, fast_views: FastTableViews) -> Self {
        Self {
            services,
            tables: ObjectTables::with_fast_views(fast_views),
            fence_waiters: Vec::new(),
        }
    }

    fn drain_command_list(&mut self, handle: u64) {
        let Some(mut rx) = self
            .tables
            .command_lists
            .get_mut(&handle)
            .and_then(|cmd| cmd.local_rx.take())
        else {
            return;
        };
        let services = &self.services;
        let tables = &mut self.tables;
        let drained = rx.drain(|op| {
            let outcome = apply_pipelined_cmd_op(services, tables, handle, op);
            if outcome.return_value != HRESULT_S_OK {
                eprintln!(
                    "uvr-hle-d3d12x: local command op failed on handle 0x{handle:x}: hr=0x{:x}",
                    outcome.return_value
                );
            }
        });
        if let Some(cmd) = self.tables.command_lists.get_mut(&handle) {
            cmd.local_rx = Some(rx);
        } else if drained > 0 {
            eprintln!(
                "uvr-hle-d3d12x: command list 0x{handle:x} missing after draining {drained} ops"
            );
        }
    }

    fn wake_fence_waiters(&mut self, target_fence: Option<u64>) {
        match target_fence {
            None => {
                for waiter in self.fence_waiters.drain(..) {
                    waiter.reply.send(());
                }
            }
            Some(fence_handle) => {
                let existing = std::mem::take(&mut self.fence_waiters);
                for waiter in existing {
                    if waiter.fence_handle == fence_handle {
                        waiter.reply.send(());
                    } else {
                        self.fence_waiters.push(waiter);
                    }
                }
            }
        }
    }

    fn invoke_simple_com(
        &mut self,
        iface: ComInterfaceId,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> uvr_runtime_core::ComCallOutcome {
        match iface {
            ComInterfaceId::D3DBlob => {
                invoke_blob(&self.services, &self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12RootSignatureDeserializer => {
                invoke_root_sig_deserializer(&self.services, &self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12VersionedRootSignatureDeserializer => {
                invoke_versioned_root_sig_deserializer(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args,
                )
            }
            ComInterfaceId::D3D12Heap => {
                crate::heap_com::invoke_heap(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12DescriptorHeap => crate::heap_com::invoke_descriptor_heap(
                &self.services,
                &mut self.tables,
                handle,
                slot,
                args,
            ),
            ComInterfaceId::D3D12CommandAllocator => {
                invoke_command_allocator(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12RootSignature => {
                invoke_root_signature(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12PipelineState => {
                invoke_pipeline_state(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12QueryHeap => {
                invoke_query_heap(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::D3D12CommandSignature => {
                invoke_command_signature(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::DxgiDevice => {
                invoke_dxgi_device(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::DxgiAdapter => {
                invoke_dxgi_adapter(&self.services, &mut self.tables, handle, slot, args)
            }
            ComInterfaceId::DxgiOutput => {
                invoke_dxgi_output(&self.services, &mut self.tables, handle, slot, args)
            }
            _ => com_not_impl(),
        }
    }

    fn handle_com(&mut self, msg: ComTablesMsg) {
        match msg {
            ComTablesMsg::Device {
                handle,
                slot,
                args,
                ctx,
                reply,
            } => {
                reply.send(invoke_device(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args.as_slice(),
                    ctx,
                ));
            }
            ComTablesMsg::CommandList {
                handle,
                slot,
                args,
                ctx,
                reply,
            } => {
                if !matches!(slot, 0 | 3..=7) {
                    self.drain_command_list(handle);
                }
                reply.send(invoke_command_list(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args.as_slice(),
                    ctx,
                ));
            }
            ComTablesMsg::Simple {
                iface,
                handle,
                slot,
                args,
                reply,
            } => {
                let outcome = self.invoke_simple_com(iface, handle, slot, args.as_slice());
                reply.send(outcome);
            }
        }
    }

    fn handle_export(&mut self, msg: ExportTablesMsg) {
        match msg {
            ExportTablesMsg::ConfigureVirtualMemory { reply } => {
                self.tables.virtual_memory_configured = true;
                reply.send(());
            }
            ExportTablesMsg::RegisterDevice { device, reply } => {
                let fast_info = DeviceFastInfo {
                    luid: device.luid,
                    max_push_constant_dwords: max_push_constant_dwords(device.gpu_device.as_ref()),
                };
                let res = match self.tables.alloc_handle() {
                    Ok(handle) => {
                        match try_insert_unique(&mut self.tables.devices, handle, *device) {
                            Ok(()) => {
                                self.tables.fast_views.insert_device(handle, fast_info);
                                Ok(handle)
                            }
                            Err((err, uninserted)) => Err((err, Box::new(uninserted))),
                        }
                    }
                    Err(err) => Err((err, device)),
                };
                reply.send(res);
            }
            ExportTablesMsg::RegisterBlob { blob, reply } => {
                let res = self.tables.alloc_handle().and_then(|handle| {
                    insert_unique(&mut self.tables.blobs, handle, blob)?;
                    Ok(handle)
                });
                reply.send(res);
            }
            ExportTablesMsg::RegisterDeserializer {
                deserializer,
                reply,
            } => {
                let res = self.tables.alloc_handle().and_then(|handle| {
                    insert_unique(&mut self.tables.deserializers, handle, deserializer)?;
                    Ok(handle)
                });
                reply.send(res);
            }
            ExportTablesMsg::RegisterVersionedDeserializer {
                deserializer,
                reply,
            } => {
                let res = self.tables.alloc_handle().and_then(|handle| {
                    insert_unique(
                        &mut self.tables.versioned_deserializers,
                        handle,
                        deserializer,
                    )?;
                    Ok(handle)
                });
                reply.send(res);
            }
        }
    }

    fn handle_resource(&mut self, msg: ResourceTablesMsg) {
        match msg {
            ResourceTablesMsg::InvokePure {
                handle,
                slot,
                args,
                reply,
            } => {
                reply.send(invoke_resource_pure_on_tables(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args.as_slice(),
                ));
            }
            ResourceTablesMsg::CheckUnmapMaterialize {
                handle,
                written_range,
                reply,
            } => {
                reply.send(check_unmap_materialize_on_tables(
                    &self.tables,
                    handle,
                    written_range,
                ));
            }
            ResourceTablesMsg::CommitUnmap {
                handle,
                written_range,
                reply,
            } => {
                reply.send(commit_unmap_on_tables(
                    &mut self.tables,
                    handle,
                    written_range,
                ));
            }
            ResourceTablesMsg::WriteSubresource {
                handle,
                subresource,
                dst_box,
                src_ptr,
                src_row_pitch,
                src_depth_pitch,
                reply,
            } => {
                reply.send(write_subresource_on_tables(
                    &mut self.tables,
                    handle,
                    subresource,
                    dst_box,
                    src_ptr,
                    src_row_pitch,
                    src_depth_pitch,
                ));
            }
            ResourceTablesMsg::ReadSubresource {
                handle,
                dst_row_pitch,
                reply,
            } => {
                reply.send(read_subresource_on_tables(
                    &self.tables,
                    handle,
                    dst_row_pitch,
                ));
            }
            ResourceTablesMsg::GetResourceBuffer { handle, reply } => {
                let pair = self
                    .tables
                    .resources
                    .get(&handle)
                    .map_or((None, None), |res| (res.gpu_device.clone(), res.gpu_buffer));
                reply.send(pair);
            }
        }
    }

    fn handle_materialize(&mut self, msg: MaterializeTablesMsg) {
        match msg {
            MaterializeTablesMsg::CollectUnmaterializedOps {
                dev_handle,
                recorded_ops,
                live_guest_mem,
                reply,
            } => {
                let page_store = self.services.physical_page_store();
                reply.send(collect_unmaterialized_ops_resources(
                    &mut self.tables,
                    dev_handle,
                    &recorded_ops,
                    live_guest_mem,
                    page_store.as_deref(),
                ));
            }
            MaterializeTablesMsg::Prepare {
                resource_handle,
                reply,
            } => {
                reply.send(prepare_materialization(&mut self.tables, resource_handle));
            }
            MaterializeTablesMsg::PrepareBatch {
                resource_handles,
                reply,
            } => {
                reply.send(prepare_materializations(
                    &mut self.tables,
                    &resource_handles,
                ));
            }
            MaterializeTablesMsg::CommitBacking {
                resource_handle,
                device_handle,
                created_buffer,
                created_image,
                reply,
            } => {
                reply.send(commit_materialized_backing(
                    &mut self.tables,
                    resource_handle,
                    device_handle,
                    created_buffer,
                    created_image,
                ));
            }
            MaterializeTablesMsg::CommitBuffersBatch { entries, reply } => {
                reply.send(commit_materialized_buffers(&mut self.tables, entries));
            }
            MaterializeTablesMsg::CommitImagesBatch { entries, reply } => {
                reply.send(commit_materialized_images(&mut self.tables, entries));
            }
            MaterializeTablesMsg::CommitImageUpgrade {
                commit,
                outcome,
                reply,
            } => {
                reply.send(commit_image_upgrade(&mut self.tables, commit, outcome));
            }
            MaterializeTablesMsg::ApplyResolvedPipelines {
                dev_handle,
                entries,
                reply,
            } => {
                apply_resolved_pipelines_on_tables(&mut self.tables, dev_handle, entries);
                reply.send(());
            }
            MaterializeTablesMsg::PrepareRawUmaHeapSpans {
                dev_handle,
                recorded_ops,
                bound_slices,
                reply,
            } => {
                reply.send(prepare_raw_uma_heap_spans_on_tables(
                    &self.tables,
                    dev_handle,
                    &recorded_ops,
                    bound_slices,
                ));
            }
            MaterializeTablesMsg::CommitRawUmaHeapSpans {
                dev_handle,
                commit,
                reply,
            } => {
                reply.send(commit_raw_uma_heap_spans_on_tables(
                    &mut self.tables,
                    dev_handle,
                    commit,
                ));
            }
        }
    }
}

impl Actor for D3D12TablesActor {
    type Message = TablesMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            TablesMsg::Com(msg) => self.handle_com(msg),
            TablesMsg::PipelinedDevice(op) => apply_pipelined_device_op(&mut self.tables, op),
            TablesMsg::FlushCommandList {
                handle,
                extra,
                reply,
            } => {
                self.drain_command_list(handle);
                let outcome =
                    apply_pipelined_cmd_op(&self.services, &mut self.tables, handle, extra);
                reply.send(outcome);
            }
            TablesMsg::Export(msg) => self.handle_export(msg),
            TablesMsg::Resource(msg) => self.handle_resource(msg),
            TablesMsg::Materialize(msg) => self.handle_materialize(msg),
            TablesMsg::Queue(msg) => self.handle_queue(*msg),
            TablesMsg::Submit(msg) => self.handle_submit(*msg),
            TablesMsg::Fence(msg) => self.handle_fence(msg),
            TablesMsg::ReleaseCom {
                iface_id,
                handle,
                reply,
            } => {
                let outcome = remove_com_object(&mut self.tables, iface_id, handle);
                if outcome.removed_fence {
                    self.wake_fence_waiters(Some(handle));
                }
                reply.send(outcome);
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.fence_waiters.clear();
    }
}
