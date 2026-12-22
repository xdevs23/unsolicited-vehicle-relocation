// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DeviceOpenRequest, GraphicsBackend, PipelineResolver};
use uvr_guest_mem::{GuestBuffer, arg_u32_at, read_unaligned, write_slice};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::abi::{
    D3D12Box, D3D12DescriptorHeapDesc, D3D12HeapProperties, D3D12Range, D3D12ResourceDesc,
};
use crate::blob_com::{
    invoke_blob, invoke_command_signature, invoke_pipeline_state, invoke_query_heap,
    invoke_root_sig_deserializer, invoke_root_signature, invoke_versioned_root_sig_deserializer,
};
use crate::cmdlist_com::invoke_command_list;
use crate::device_com::invoke_device;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::fast_views::FastTableViews;
use crate::fence_com::invoke_command_allocator;
use crate::heap_com::{invoke_descriptor_heap, invoke_heap};
use crate::object_com::{com_err, com_not_impl, com_ok};
use crate::release::remove_com_object;
use crate::resource_com::{
    commit_unmap_on_tables, invoke_resource_pure_on_tables, read_subresource_on_tables,
    resource_get_protected_session, write_subresource_on_tables,
};
use crate::resource_heap_sync::commit_cleared_resource_heap_slots;
use crate::state::{DeviceState, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;
use crate::tables_msg::ResourceWriteSubresourceOutcome;
use crate::tests::ptr_u64;

pub(crate) struct DirectTables {
    pub(crate) services: D3D12XServices,
    pub(crate) tables: ObjectTables,
}

impl DirectTables {
    pub(crate) fn new() -> Self {
        Self {
            services: D3D12XServices::new(),
            tables: ObjectTables::with_fast_views(FastTableViews::new()),
        }
    }

    pub(crate) fn create_device(
        &mut self,
        backend: Option<&dyn GraphicsBackend>,
        resolver: Option<Arc<dyn PipelineResolver>>,
    ) -> CreatedComObject {
        let gpu_dev = backend.map(|b| {
            match b.open_device(&DeviceOpenRequest {
                preferred_device_uuid: None,
                enable_presentation: false,
                run_pipeline_cache_probe: false,
            }) {
                Ok(dev) => dev,
                Err(err) => panic!("direct open_device failed: {err}"),
            }
        });
        let Ok(handle) = self.tables.alloc_handle() else {
            panic!("direct device handle alloc failed");
        };
        assert!(
            insert_unique(
                &mut self.tables.devices,
                handle,
                DeviceState::new(gpu_dev, resolver),
            )
            .is_ok()
        );
        CreatedComObject {
            iface_id: ComInterfaceId::D3D12Device.as_u32(),
            handle,
            out_arg_index: 3,
            flags: 0,
        }
    }

    pub(crate) fn invoke_com_with_context(
        &mut self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        match ComInterfaceId::from_u32(iface_id) {
            Some(ComInterfaceId::D3D12Device) => {
                invoke_device(&self.services, &mut self.tables, handle, slot, args, ctx)
            }
            Some(ComInterfaceId::D3D12GraphicsCommandList) => {
                invoke_command_list(&self.services, &mut self.tables, handle, slot, args, ctx)
            }
            Some(ComInterfaceId::D3DBlob) => ComInvokeOutcome::Completed(invoke_blob(
                &self.services,
                &self.tables,
                handle,
                slot,
                args,
            )),
            Some(ComInterfaceId::D3D12RootSignatureDeserializer) => ComInvokeOutcome::Completed(
                invoke_root_sig_deserializer(&self.services, &self.tables, handle, slot, args),
            ),
            Some(ComInterfaceId::D3D12VersionedRootSignatureDeserializer) => {
                ComInvokeOutcome::Completed(invoke_versioned_root_sig_deserializer(
                    &self.services,
                    &mut self.tables,
                    handle,
                    slot,
                    args,
                ))
            }
            Some(ComInterfaceId::D3D12Heap) => ComInvokeOutcome::Completed(invoke_heap(
                &self.services,
                &mut self.tables,
                handle,
                slot,
                args,
            )),
            Some(ComInterfaceId::D3D12DescriptorHeap) => ComInvokeOutcome::Completed(
                invoke_descriptor_heap(&self.services, &mut self.tables, handle, slot, args),
            ),
            Some(ComInterfaceId::D3D12CommandAllocator) => ComInvokeOutcome::Completed(
                invoke_command_allocator(&self.services, &mut self.tables, handle, slot, args),
            ),
            Some(ComInterfaceId::D3D12Resource) => {
                ComInvokeOutcome::Completed(self.invoke_resource_direct(handle, slot, args))
            }
            Some(ComInterfaceId::D3D12RootSignature) => ComInvokeOutcome::Completed(
                invoke_root_signature(&self.services, &mut self.tables, handle, slot, args),
            ),
            Some(ComInterfaceId::D3D12PipelineState) => ComInvokeOutcome::Completed(
                invoke_pipeline_state(&self.services, &mut self.tables, handle, slot, args),
            ),
            Some(ComInterfaceId::D3D12QueryHeap) => ComInvokeOutcome::Completed(invoke_query_heap(
                &self.services,
                &mut self.tables,
                handle,
                slot,
                args,
            )),
            Some(ComInterfaceId::D3D12CommandSignature) => ComInvokeOutcome::Completed(
                invoke_command_signature(&self.services, &mut self.tables, handle, slot, args),
            ),
            _ => ComInvokeOutcome::Completed(com_not_impl()),
        }
    }

    fn invoke_resource_direct(&mut self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            9 => {
                let written_range_ptr = args.get(1).copied().unwrap_or(0);
                let written_range = if written_range_ptr != 0 {
                    // SAFETY: Test caller passed optional `const D3D12_RANGE *` for `Unmap`.
                    let Ok(range) = (unsafe { read_unaligned::<D3D12Range>(written_range_ptr) })
                    else {
                        return com_ok(HRESULT_E_INVALIDARG);
                    };
                    Some(range)
                } else {
                    None
                };
                match commit_unmap_on_tables(&mut self.tables, handle, written_range) {
                    Ok(Some((gdev, (gbuf, offset, bytes)))) => {
                        if let Err(err) = gdev.upload_buffer(gbuf, offset, &bytes) {
                            return com_err(&D3D12XError::from(err));
                        }
                        com_ok(HRESULT_S_OK)
                    }
                    Ok(None) => com_ok(HRESULT_S_OK),
                    Err(outcome) => outcome,
                }
            }
            12 => {
                let subresource = arg_u32_at(args, 0).unwrap_or(0);
                let dst_box_ptr = args.get(1).copied().unwrap_or(0);
                let src_ptr = args.get(2).copied().unwrap_or(0);
                let src_row_pitch = arg_u32_at(args, 3).unwrap_or(0);
                let src_depth_pitch = arg_u32_at(args, 4).unwrap_or(0);
                if src_ptr == 0 {
                    return com_ok(HRESULT_E_INVALIDARG);
                }
                let dst_box = if dst_box_ptr != 0 {
                    // SAFETY: Test caller passed optional `const D3D12_BOX *` for `WriteToSubresource`.
                    let Ok(b) = (unsafe { read_unaligned::<D3D12Box>(dst_box_ptr) }) else {
                        return com_ok(HRESULT_E_INVALIDARG);
                    };
                    Some(b)
                } else {
                    None
                };
                match write_subresource_on_tables(
                    &mut self.tables,
                    handle,
                    subresource,
                    dst_box,
                    src_ptr,
                    src_row_pitch,
                    src_depth_pitch,
                ) {
                    ResourceWriteSubresourceOutcome::Completed(outcome) => outcome,
                    ResourceWriteSubresourceOutcome::BufferWritten {
                        data,
                        gpu_device,
                        gpu_buffer,
                        ..
                    } => {
                        if let (Some(gdev), Some(gbuf)) = (gpu_device, gpu_buffer)
                            && !data.is_empty()
                            && let Err(err) = gdev.upload_buffer(gbuf, 0, &data)
                        {
                            return com_err(&D3D12XError::from(err));
                        }
                        com_ok(HRESULT_S_OK)
                    }
                }
            }
            13 => {
                let dst_ptr = args.first().copied().unwrap_or(0);
                let dst_row_pitch = arg_u32_at(args, 1).unwrap_or(0);
                if dst_ptr == 0 {
                    return com_ok(HRESULT_E_INVALIDARG);
                }
                let data = match read_subresource_on_tables(&self.tables, handle, dst_row_pitch) {
                    Ok(data) => data,
                    Err(outcome) => return outcome,
                };
                // SAFETY: Test caller passed `pDstData` with at least `data.len()` writable bytes.
                if unsafe { write_slice(dst_ptr, &data) }.is_err() {
                    return com_ok(HRESULT_E_POINTER);
                }
                com_ok(HRESULT_S_OK)
            }
            15 => resource_get_protected_session(args),
            _ => {
                invoke_resource_pure_on_tables(&self.services, &mut self.tables, handle, slot, args)
            }
        }
    }

    pub(crate) fn invoke_com(
        &mut self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match self.invoke_com_with_context(
            iface_id,
            handle,
            slot,
            args,
            ComInvokeContext::default(),
        ) {
            ComInvokeOutcome::Completed(out) => out,
            ComInvokeOutcome::Callback(_) => com_not_impl(),
        }
    }

    pub(crate) fn create_com_obj(
        &mut self,
        parent: CreatedComObject,
        slot: u16,
        args: &[u64],
    ) -> CreatedComObject {
        let out = self.invoke_com(parent.iface_id, parent.handle, slot, args);
        assert_eq!(out.return_value, HRESULT_S_OK);
        let Some(obj) = out.created_object else {
            panic!("expected COM object from slot {slot}");
        };
        obj
    }

    pub(crate) fn ok_slot(&mut self, obj: CreatedComObject, slot: u16, args: &[u64]) {
        let out = self.invoke_com(obj.iface_id, obj.handle, slot, args);
        assert_eq!(out.status, ApiStatus::Ok);
        assert_eq!(out.return_value, HRESULT_S_OK);
    }

    pub(crate) fn ok_live(&mut self, obj: CreatedComObject, slot: u16, args: &[u64]) {
        let ctx = ComInvokeContext {
            has_host_allocator: true,
            ..ComInvokeContext::default()
        };
        let ComInvokeOutcome::Completed(out) =
            self.invoke_com_with_context(obj.iface_id, obj.handle, slot, args, ctx)
        else {
            panic!("unexpected callback for live slot {slot}");
        };
        assert_eq!(out.return_value, HRESULT_S_OK);
    }

    pub(crate) fn committed_resource(
        &mut self,
        dev: CreatedComObject,
        heap_type: u32,
        desc: &D3D12ResourceDesc,
    ) -> CreatedComObject {
        let props = D3D12HeapProperties {
            heap_type,
            ..D3D12HeapProperties::default()
        };
        let mut out = 0u64;
        self.create_com_obj(
            dev,
            27,
            &[
                ptr_u64(&raw const props),
                0,
                ptr_u64(desc),
                0,
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        )
    }

    pub(crate) fn create_heap(
        &mut self,
        dev: CreatedComObject,
        heap_type: u32,
        num_descriptors: u32,
        flags: u32,
    ) -> (CreatedComObject, u64, u64) {
        let desc = D3D12DescriptorHeapDesc {
            heap_type,
            num_descriptors,
            flags,
            node_mask: 1,
        };
        let mut out = 0u64;
        let obj = self.create_com_obj(
            dev,
            14,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        );
        let cpu = self
            .invoke_com(obj.iface_id, obj.handle, 9, &[])
            .return_value;
        let gpu = self
            .invoke_com(obj.iface_id, obj.handle, 10, &[])
            .return_value;
        (obj, cpu, gpu)
    }

    pub(crate) fn create_live_heap(
        &mut self,
        dev: CreatedComObject,
        heap_type: u32,
        num_descriptors: u32,
        flags: u32,
        backing: &GuestBuffer,
    ) -> (CreatedComObject, u64, u64) {
        let desc = D3D12DescriptorHeapDesc {
            heap_type,
            num_descriptors,
            flags,
            node_mask: 1,
        };
        let mut out = 0u64;
        let ctx = ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            ..ComInvokeContext::default()
        };
        let ComInvokeOutcome::Completed(done) = self.invoke_com_with_context(
            dev.iface_id,
            dev.handle,
            14,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
            ctx,
        ) else {
            panic!("unexpected callback creating live heap");
        };
        assert_eq!(done.return_value, HRESULT_S_OK);
        let Some(obj) = done.created_object else {
            panic!("missing descriptor heap COM object");
        };
        let cpu = self
            .invoke_com(obj.iface_id, obj.handle, 9, &[])
            .return_value;
        let gpu = self
            .invoke_com(obj.iface_id, obj.handle, 10, &[])
            .return_value;
        (obj, cpu, gpu)
    }

    pub(crate) fn release_com(&mut self, iface_id: u32, handle: u64) {
        let outcome = remove_com_object(&mut self.tables, iface_id, handle);
        if let Some(cleanup) = outcome.cleanup {
            let cleared = cleanup.run();
            if !cleared.is_empty() {
                commit_cleared_resource_heap_slots(&mut self.tables, &cleared);
            }
        }
    }
}

struct BarrierActor {
    target: usize,
    waiters: Vec<ReplySender<bool>>,
}

impl Actor for BarrierActor {
    type Message = ReplySender<bool>;

    fn handle(&mut self, reply: ReplySender<bool>) -> Flow {
        self.waiters.push(reply);
        if self.waiters.len() >= self.target {
            for (idx, waiter) in self.waiters.drain(..).enumerate() {
                waiter.send(idx == 0);
            }
        }
        Flow::Continue
    }
}

pub(crate) struct ActorBarrier {
    handle: ActorHandle<ReplySender<bool>>,
}

impl ActorBarrier {
    pub(crate) fn new(target: usize) -> Self {
        let actor = BarrierActor {
            target,
            waiters: Vec::with_capacity(target),
        };
        let handle = match spawn("uvr-d3d12-test-barrier", Intake::unbounded(), actor) {
            Ok(h) => h,
            Err(err) => panic!("test barrier spawn failed: {err}"),
        };
        Self { handle }
    }

    pub(crate) fn wait_is_leader(&self) -> bool {
        match self.handle.ask(|reply| reply) {
            Ok(is_leader) => is_leader,
            Err(err) => panic!("test barrier actor stopped: {err}"),
        }
    }
}

impl Drop for ActorBarrier {
    fn drop(&mut self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-hle-d3d12x test barrier shutdown failed: {err}");
        }
    }
}
