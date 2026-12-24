// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, ComInvokeContext,
    ComInvokeOutcome, HostFreeRequest, SymbolKey,
};

use crate::exports::{
    export_configure_virtual_memory_x, export_console_create_device,
    export_create_root_signature_deserializer, export_serialize_versioned_root_signature,
};
use crate::fence_com::invoke_fence;
use crate::object_com::{com_err, com_not_impl};
use crate::queue_com::invoke_command_queue;
use crate::resource_com::invoke_resource;
use crate::{D3D12X_DLL_NAME, D3D12XModule};

impl ApiModule for D3D12XModule {
    fn dll_name(&self) -> &'static str {
        D3D12X_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: 0,
                created_object: None,
            };
        };
        match name.as_str() {
            "D3D12ConfigureVirtualMemoryX" => export_configure_virtual_memory_x(&self.inner, args),
            "D3D12XboxCreateDevice" => export_console_create_device(&self.inner, args),
            "D3D12SerializeVersionedRootSignature" => {
                export_serialize_versioned_root_signature(&self.inner, args)
            }
            "D3D12CreateRootSignatureDeserializer" => {
                export_create_root_signature_deserializer(&self.inner, args)
            }
            _ => CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: 0,
                created_object: None,
            },
        }
    }
}

impl ComDispatcher for D3D12XModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        matches!(
            ComInterfaceId::from_u32(iface_id),
            Some(
                ComInterfaceId::D3DBlob
                    | ComInterfaceId::D3D12RootSignatureDeserializer
                    | ComInterfaceId::D3D12VersionedRootSignatureDeserializer
                    | ComInterfaceId::D3D12Device
                    | ComInterfaceId::D3D12Heap
                    | ComInterfaceId::D3D12Resource
                    | ComInterfaceId::D3D12DescriptorHeap
                    | ComInterfaceId::D3D12CommandQueue
                    | ComInterfaceId::D3D12CommandAllocator
                    | ComInterfaceId::D3D12GraphicsCommandList
                    | ComInterfaceId::D3D12Fence
                    | ComInterfaceId::D3D12RootSignature
                    | ComInterfaceId::D3D12PipelineState
                    | ComInterfaceId::D3D12QueryHeap
                    | ComInterfaceId::D3D12CommandSignature
                    | ComInterfaceId::DxgiDevice
                    | ComInterfaceId::DxgiAdapter
                    | ComInterfaceId::DxgiOutput
            )
        )
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match self.invoke_com_with_context(
            iface_id,
            handle,
            slot,
            args,
            ComInvokeContext::default(),
        ) {
            ComInvokeOutcome::Completed(outcome) => outcome,
            ComInvokeOutcome::Callback(_) => com_not_impl(),
        }
    }

    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.guest_callback_result.is_some() {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let iface = ComInterfaceId::from_u32(iface_id);
        if iface == Some(ComInterfaceId::D3D12Device) {
            return self
                .inner
                .tables
                .invoke_device(handle, slot, args, ctx)
                .unwrap_or_else(|err| ComInvokeOutcome::Completed(com_err(&err)));
        }
        if iface == Some(ComInterfaceId::D3D12GraphicsCommandList) {
            return self
                .inner
                .tables
                .invoke_command_list(handle, slot, args, ctx)
                .unwrap_or_else(|err| ComInvokeOutcome::Completed(com_err(&err)));
        }
        if ctx.host_alloc_result.is_some() {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match iface {
            Some(
                simple @ (ComInterfaceId::D3DBlob
                | ComInterfaceId::D3D12RootSignatureDeserializer
                | ComInterfaceId::D3D12VersionedRootSignatureDeserializer
                | ComInterfaceId::D3D12Heap
                | ComInterfaceId::D3D12DescriptorHeap
                | ComInterfaceId::D3D12CommandAllocator
                | ComInterfaceId::D3D12RootSignature
                | ComInterfaceId::D3D12PipelineState
                | ComInterfaceId::D3D12QueryHeap
                | ComInterfaceId::D3D12CommandSignature
                | ComInterfaceId::DxgiDevice
                | ComInterfaceId::DxgiAdapter
                | ComInterfaceId::DxgiOutput),
            ) => self
                .inner
                .tables
                .invoke_simple(simple, handle, slot, args)
                .unwrap_or_else(|err| com_err(&err)),
            Some(ComInterfaceId::D3D12Resource) => invoke_resource(&self.inner, handle, slot, args),
            Some(ComInterfaceId::D3D12CommandQueue) => {
                invoke_command_queue(&self.inner, handle, slot, args, ctx.has_host_allocator)
            }
            Some(ComInterfaceId::D3D12Fence) => invoke_fence(&self.inner, handle, slot, args),
            _ => com_not_impl(),
        };
        ComInvokeOutcome::Completed(outcome)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        if let Some(req) = self.release_com_with_free(iface_id, handle) {
            eprintln!(
                "uvr-hle-d3d12x: release_com skipped host free for 0x{:x} (attrs=0x{:x})",
                req.ptr, req.attributes
            );
        }
    }

    fn release_com_with_free(&self, iface_id: u32, handle: u64) -> Option<HostFreeRequest> {
        if ComInterfaceId::from_u32(iface_id) == Some(ComInterfaceId::D3D12CommandQueue) {
            self.inner.queue_waits.release_queue(handle);
        }
        let outcome = match self.inner.tables.release_com(iface_id, handle) {
            Ok(outcome) => outcome,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: release_com failed: {err}");
                return None;
            }
        };
        if let Some(cleanup) = outcome.cleanup {
            let cleared = cleanup.run();
            if !cleared.is_empty()
                && let Err(err) = self
                    .inner
                    .tables
                    .commit_cleared_resource_heap_slots(cleared)
            {
                eprintln!("uvr-hle-d3d12x: commit cleared resource heap slots failed: {err}");
            }
        }
        outcome.host_free
    }

    fn shutdown(&self) {
        self.inner.shutdown_queue_execution();
    }
}
