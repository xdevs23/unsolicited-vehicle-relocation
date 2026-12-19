// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
#[forbid(unsafe_code)]
mod abi_cmd;
mod blob_com;
#[forbid(unsafe_code)]
mod buffer_page_sync;
mod cmdlist_bind;
mod cmdlist_bundle;
mod cmdlist_com;
mod cmdlist_copy;
mod cmdlist_draw;
mod cmdlist_render;
#[forbid(unsafe_code)]
mod cmdlist_upload;
mod descriptor_mem;
#[forbid(unsafe_code)]
mod descriptor_table_cache;
mod device_com;
mod device_descriptors;
mod device_descriptors_copy;
mod device_placed_srv;
mod device_queues;
mod device_resources;
mod device_views;
#[forbid(unsafe_code)]
mod error;
mod exports;
#[forbid(unsafe_code)]
mod fence_cascade;
#[forbid(unsafe_code)]
mod fence_com;
#[forbid(unsafe_code)]
mod fence_worker;
#[forbid(unsafe_code)]
mod guids;
mod heap_com;
mod object_com;
#[forbid(unsafe_code)]
mod parallel_work;
mod pso_abi;
#[forbid(unsafe_code)]
mod pso_abi_types;
#[forbid(unsafe_code)]
mod pso_enums;
#[forbid(unsafe_code)]
mod pso_record;
#[forbid(unsafe_code)]
mod pso_resolve;
mod pso_stream;
#[forbid(unsafe_code)]
mod pso_telemetry;
#[forbid(unsafe_code)]
mod queue_clock;
mod queue_com;
#[forbid(unsafe_code)]
mod queue_flush;
#[forbid(unsafe_code)]
mod queue_ops;
#[forbid(unsafe_code)]
mod queue_ops_copy;
#[forbid(unsafe_code)]
mod queue_ops_descriptors;
#[forbid(unsafe_code)]
mod queue_ops_draw;
mod queue_page_mappings;
mod queue_present;
mod queue_submit;
#[forbid(unsafe_code)]
mod queue_submit_prepare;
mod queue_write_value;
#[forbid(unsafe_code)]
mod rectlist;
#[forbid(unsafe_code)]
mod release;
#[forbid(unsafe_code)]
mod resource_alloc;
mod resource_com;
#[forbid(unsafe_code)]
mod resource_image;
#[forbid(unsafe_code)]
mod resource_image_upgrade;
#[forbid(unsafe_code)]
mod resource_materialize;
#[forbid(unsafe_code)]
mod resource_materialize_ops;
mod resource_subresource;
#[forbid(unsafe_code)]
mod rootsig;
#[forbid(unsafe_code)]
mod rootsig_arena;
#[forbid(unsafe_code)]
mod rootsig_dxbc;
mod rootsig_guest;
#[forbid(unsafe_code)]
mod sampler_decode;
#[forbid(unsafe_code)]
mod srv_decode;
#[forbid(unsafe_code)]
mod state;
#[forbid(unsafe_code)]
mod state_aux;
#[forbid(unsafe_code)]
mod state_inner;
#[forbid(unsafe_code)]
mod state_ops;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_clear_copy_aliasing;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_cmdlist_x;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_copy_resource;
#[cfg(test)]
mod tests_guarded_pages;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_image_aliasing_and_upgrade;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_image_upgrade_hardening;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_inline_samplers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_om_state;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_page_mappings;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_placed_srv;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_pso_metrics;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_queue_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_render_pass_batching;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_root_uma_and_upgrade;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_runtime_invariants;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_sampler_encode;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_sampler_heap;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_samplers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_srv_views;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_state_invariants;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_submit_pipeline;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_image_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_image_sync_state;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_read;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_skip;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_staging_pool;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_write_value;
#[forbid(unsafe_code)]
mod uma_image_pack;
#[forbid(unsafe_code)]
mod uma_image_sync;
#[forbid(unsafe_code)]
mod uma_mirror;
#[forbid(unsafe_code)]
mod uma_raw_pack;
mod uma_read;
#[forbid(unsafe_code)]
mod uma_staging_pool;
#[forbid(unsafe_code)]
mod va_map;

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    GraphicsBackend, GraphicsBackendConsumer, GraphicsBackendConsumerSlot, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineResolverFactoryConsumerSlot, PresentSurfaceProvider,
    PresentSurfaceProviderConsumer, PresentSurfaceProviderConsumerSlot, ShaderTelemetryConsumer,
    ShaderTelemetrySource, ShaderTelemetrySourceSlot,
};
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModule, ApiModuleSlot, ApiStatus, CallOutcome, CarrierHost, CarrierHostConsumer,
    CarrierHostConsumerSlot, ComCallOutcome, ComDispatcher, ComDispatcherSlot, ComInvokeContext,
    ComInvokeOutcome, HostFreeRequest, PhysicalPageStore, PhysicalPageStoreConsumer,
    PhysicalPageStoreConsumerSlot, SurfaceLayoutCalculator, SurfaceLayoutCalculatorConsumer,
    SurfaceLayoutCalculatorConsumerSlot, SymbolKey, TelemetryConsumer, TelemetryConsumerSlot,
    TelemetrySink,
};

use crate::blob_com::{
    invoke_blob, invoke_command_signature, invoke_pipeline_state, invoke_query_heap,
    invoke_root_sig_deserializer, invoke_root_signature, invoke_versioned_root_sig_deserializer,
};
use crate::cmdlist_com::invoke_command_list;
use crate::device_com::invoke_device;
use crate::exports::{
    export_configure_virtual_memory_x, export_console_create_device,
    export_create_root_signature_deserializer, export_serialize_versioned_root_signature,
};
use crate::fence_com::{invoke_command_allocator, invoke_fence};
use crate::heap_com::{invoke_descriptor_heap, invoke_heap};
use crate::object_com::com_not_impl;
use crate::queue_com::invoke_command_queue;
use crate::release::{ReleaseCleanup, remove_com_object};
use crate::resource_com::invoke_resource;
use crate::state::D3D12XInner;

pub const D3D12X_DLL_NAME: &str = "d3d12_xs.dll";

pub use error::{D3D12XError, RootSigErrorKind};

#[derive(Clone)]
pub struct D3D12XModule {
    pub(crate) inner: Arc<D3D12XInner>,
}

impl Default for D3D12XModule {
    fn default() -> Self {
        Self::new()
    }
}

impl D3D12XModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(D3D12XInner::new()),
        }
    }
}

impl GraphicsBackendConsumer for D3D12XModule {
    fn attach_graphics_backend(&self, backend: Arc<dyn GraphicsBackend>) {
        self.inner.attach_backend(backend);
    }
}

impl PresentSurfaceProviderConsumer for D3D12XModule {
    fn attach_present_surface_provider(&self, provider: Arc<dyn PresentSurfaceProvider>) {
        self.inner.attach_present_surface_provider(provider);
    }
}

impl PipelineResolverFactoryConsumer for D3D12XModule {
    fn attach_pipeline_resolver_factory(&self, factory: Arc<dyn PipelineResolverFactory>) {
        self.inner.attach_pipeline_resolver_factory(factory);
    }
}

impl ShaderTelemetrySource for D3D12XModule {
    fn attach_telemetry_consumer(&self, consumer: Arc<dyn ShaderTelemetryConsumer>) {
        self.inner.attach_telemetry_consumer(consumer);
    }
}

impl CarrierHostConsumer for D3D12XModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.inner.attach_carrier_host(host);
    }
}

impl SurfaceLayoutCalculatorConsumer for D3D12XModule {
    fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>) {
        self.inner.attach_surface_layout_calculator(calc);
    }
}

impl PhysicalPageStoreConsumer for D3D12XModule {
    fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        self.inner.attach_physical_page_store(store);
    }
}

impl TelemetryConsumer for D3D12XModule {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        self.inner.attach_runtime_telemetry(sink);
    }
}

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
            return invoke_device(&self.inner, handle, slot, args, ctx);
        }
        if iface == Some(ComInterfaceId::D3D12GraphicsCommandList) {
            return invoke_command_list(&self.inner, handle, slot, args, ctx);
        }
        if ctx.host_alloc_result.is_some() {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match iface {
            Some(ComInterfaceId::D3DBlob) => invoke_blob(&self.inner, handle, slot, args),
            Some(ComInterfaceId::D3D12RootSignatureDeserializer) => {
                invoke_root_sig_deserializer(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12VersionedRootSignatureDeserializer) => {
                invoke_versioned_root_sig_deserializer(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12Heap) => invoke_heap(&self.inner, handle, slot, args),
            Some(ComInterfaceId::D3D12Resource) => invoke_resource(&self.inner, handle, slot, args),
            Some(ComInterfaceId::D3D12DescriptorHeap) => {
                invoke_descriptor_heap(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12CommandQueue) => {
                invoke_command_queue(&self.inner, handle, slot, args, ctx.has_host_allocator)
            }
            Some(ComInterfaceId::D3D12CommandAllocator) => {
                invoke_command_allocator(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12Fence) => invoke_fence(&self.inner, handle, slot, args),
            Some(ComInterfaceId::D3D12RootSignature) => {
                invoke_root_signature(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12PipelineState) => {
                invoke_pipeline_state(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12QueryHeap) => {
                invoke_query_heap(&self.inner, handle, slot, args)
            }
            Some(ComInterfaceId::D3D12CommandSignature) => {
                invoke_command_signature(&self.inner, handle, slot, args)
            }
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
        let outcome = {
            let Ok(mut tables) = self.inner.lock_tables() else {
                return None;
            };
            remove_com_object(&mut tables, iface_id, handle, &self.inner)
        };
        match outcome.cleanup {
            Some(ReleaseCleanup::Resource(cleanup)) => cleanup.destroy(),
            Some(ReleaseCleanup::Device {
                mut dev,
                placed_resources,
            }) => {
                for cleanup in &placed_resources {
                    cleanup.destroy();
                }
                dev.destroy_uma_staging();
                drop(dev);
            }
            None => {}
        }
        outcome.host_free
    }

    fn shutdown(&self) {
        self.inner.shutdown_fence_worker();
    }
}

pub fn register(store: &mut LayerStore) {
    let module = D3D12XModule::new();
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module.clone()));
    store.register::<GraphicsBackendConsumerSlot>(Box::new(module.clone()));
    store.register::<PresentSurfaceProviderConsumerSlot>(Box::new(module.clone()));
    store.register::<PipelineResolverFactoryConsumerSlot>(Box::new(module.clone()));
    store.register::<ShaderTelemetrySourceSlot>(Box::new(module.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(module.clone()));
    store.register::<SurfaceLayoutCalculatorConsumerSlot>(Box::new(module.clone()));
    store.register::<TelemetryConsumerSlot>(Arc::new(module.clone()));
    store.register::<PhysicalPageStoreConsumerSlot>(Box::new(module));
}
