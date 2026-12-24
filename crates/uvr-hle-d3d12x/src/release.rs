// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, ResourceHeapSetHandle, ResourceHeapUpdate,
    SamplerHeapSetHandle,
};
use uvr_runtime_core::HostFreeRequest;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};
use crate::resource_heap_sync::{
    cleanup_removed_descriptor_heap_refs, collect_gpu_handle_heap_clears,
    evict_destroyed_resource_from_heaps,
};
use crate::resource_image::{release_buffer_ref, release_image_ref};
use crate::state::{DeviceState, ObjectTables};

pub(crate) struct ResourceGpuCleanup {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) heap_clears: Vec<(u64, ResourceHeapSetHandle, Vec<ResourceHeapUpdate>)>,
    pub(crate) buffer: Option<BufferHandle>,
    pub(crate) image: Option<ImageHandle>,
}

impl ResourceGpuCleanup {
    pub(crate) fn destroy(&self) -> Vec<(u64, Vec<u32>)> {
        let mut cleared = Vec::new();
        for (heap_handle, set_handle, updates) in &self.heap_clears {
            match self.device.update_resource_heap_set(*set_handle, updates) {
                Ok(()) => {
                    cleared.push((*heap_handle, updates.iter().map(|u| u.index).collect()));
                }
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: clear GPU resource heap slots on Release failed: {err}"
                    );
                }
            }
        }
        if let Some(buf_handle) = self.buffer
            && let Err(err) = self.device.destroy_buffer(buf_handle)
        {
            eprintln!("uvr-hle-d3d12x: destroy GPU buffer on Release failed: {err}");
        }
        if let Some(img_handle) = self.image
            && let Err(err) = self.device.destroy_image(img_handle)
        {
            eprintln!("uvr-hle-d3d12x: destroy GPU image on Release failed: {err}");
        }
        cleared
    }
}

pub(crate) enum ReleaseCleanup {
    Resources(Vec<ResourceGpuCleanup>),
    DescriptorHeapSet {
        device: Arc<dyn GraphicsDevice>,
        sampler_handle: Option<SamplerHeapSetHandle>,
        resource_handle: Option<ResourceHeapSetHandle>,
    },
    Device {
        dev: Box<DeviceState>,
        placed_resources: Vec<ResourceGpuCleanup>,
    },
}

impl ReleaseCleanup {
    pub(crate) fn run(self) -> Vec<(u64, Vec<u32>)> {
        match self {
            Self::Resources(cleanups) => cleanups
                .iter()
                .flat_map(ResourceGpuCleanup::destroy)
                .collect(),
            Self::DescriptorHeapSet {
                device,
                sampler_handle,
                resource_handle,
            } => {
                if let Some(handle) = sampler_handle
                    && let Err(err) = device.destroy_sampler_heap_set(handle)
                {
                    eprintln!(
                        "uvr-hle-d3d12x: destroy GPU sampler heap set on Release failed: {err}"
                    );
                }
                if let Some(handle) = resource_handle
                    && let Err(err) = device.destroy_resource_heap_set(handle)
                {
                    eprintln!(
                        "uvr-hle-d3d12x: destroy GPU resource heap set on Release failed: {err}"
                    );
                }
                drop(device);
                Vec::new()
            }
            Self::Device {
                mut dev,
                placed_resources,
            } => {
                let mut cleared = Vec::new();
                for cleanup in &placed_resources {
                    cleared.extend(cleanup.destroy());
                }
                dev.destroy_uma_staging();
                drop(dev);
                cleared
            }
        }
    }
}

pub(crate) struct ReleaseOutcome {
    pub(crate) cleanup: Option<ReleaseCleanup>,
    pub(crate) host_free: Option<HostFreeRequest>,
    pub(crate) removed_fence: bool,
}

impl ReleaseOutcome {
    const fn empty() -> Self {
        Self {
            cleanup: None,
            host_free: None,
            removed_fence: false,
        }
    }

    const fn with_cleanup(cleanup: Option<ReleaseCleanup>) -> Self {
        Self {
            cleanup,
            host_free: None,
            removed_fence: false,
        }
    }
}

pub(crate) fn remove_resource(tables: &mut ObjectTables, handle: u64) -> ReleaseOutcome {
    let companions = tables
        .resources
        .get(&handle)
        .and_then(|res| tables.devices.get_mut(&res.device_handle))
        .map(|dev| dev.storage_companions.remove_owner(handle))
        .unwrap_or_default();
    let (mut cleanups, host_free) = detach_resource(tables, handle);
    for companion in companions {
        cleanups.extend(detach_resource(tables, companion).0);
    }
    ReleaseOutcome {
        cleanup: (!cleanups.is_empty()).then_some(ReleaseCleanup::Resources(cleanups)),
        host_free,
        removed_fence: false,
    }
}

fn detach_resource(
    tables: &mut ObjectTables,
    handle: u64,
) -> (Vec<ResourceGpuCleanup>, Option<HostFreeRequest>) {
    tables.fast_views.remove_resource(handle);
    let Some(res) = tables.resources.remove(&handle) else {
        return (Vec::new(), None);
    };
    let mut destroy_buffer = res.gpu_buffer;
    let mut destroy_image = res.gpu_image;
    if let Some(dev) = tables.devices.get_mut(&res.device_handle) {
        if res.gpu_va != 0
            && let Some(handles) = dev.resources_by_gpu_va.get_mut(&res.gpu_va)
        {
            handles.retain(|&h| h != handle);
            if handles.is_empty() && dev.resources_by_gpu_va.remove(&res.gpu_va).is_some() {}
        }
        if let Some(key) = dev.placed_srv_image_keys.remove(&handle)
            && dev.placed_srv_images.remove(&key).is_none()
        {
            eprintln!(
                "uvr-hle-d3d12x: removed placed SRV handle {handle} missing forward cache entry"
            );
        }
        let removed = if res.is_placed {
            dev.va_map.remove_placed(res.gpu_va, handle)
        } else {
            dev.va_map.remove(res.gpu_va)
        };
        if removed.is_none() {
            eprintln!(
                "uvr-hle-d3d12x: release_com resource VA 0x{:x} not mapped",
                res.gpu_va
            );
        }
        if let Some(buf) = res.gpu_buffer
            && !release_buffer_ref(dev, buf)
        {
            destroy_buffer = None;
        }
        if let Some(buf) = destroy_buffer
            && let Some(gpu_dev) = res.gpu_device.as_ref()
            && dev
                .global_va_table
                .maybe_defer_destroy(gpu_dev.as_ref(), buf)
        {
            destroy_buffer = None;
        }
        if let Some(img) = res.gpu_image
            && !release_image_ref(dev, img)
        {
            destroy_image = None;
        }
    } else {
        if let Some(buf) = res.gpu_buffer
            && tables.resources.values().any(|r| r.gpu_buffer == Some(buf))
        {
            destroy_buffer = None;
        }
        if let Some(img) = res.gpu_image
            && tables.resources.values().any(|r| r.gpu_image == Some(img))
        {
            destroy_image = None;
        }
    }
    evict_destroyed_resource_from_heaps(tables, handle, &res);
    let heap_clears =
        collect_gpu_handle_heap_clears(tables, res.device_handle, destroy_buffer, destroy_image);
    let cleanups = res
        .gpu_device
        .filter(|_| destroy_buffer.is_some() || destroy_image.is_some())
        .map(|device| ResourceGpuCleanup {
            device,
            heap_clears,
            buffer: destroy_buffer,
            image: destroy_image,
        })
        .into_iter()
        .collect();
    let host_free = res
        .host_alloc
        .map(|(ptr, attributes)| HostFreeRequest { ptr, attributes });
    (cleanups, host_free)
}

fn remove_device(tables: &mut ObjectTables, handle: u64) -> ReleaseOutcome {
    if let Some(dev) = tables.devices.get_mut(&handle)
        && dev.ref_count > 1
    {
        dev.ref_count -= 1;
        return ReleaseOutcome::empty();
    }
    tables.fast_views.remove_device(handle);
    let Some(mut dev) = tables.devices.remove(&handle) else {
        return ReleaseOutcome::empty();
    };
    let placed_handles: Vec<u64> = dev
        .placed_srv_images
        .drain()
        .map(|(_, h)| h)
        .chain(dev.storage_companions.drain_companions())
        .collect();
    dev.placed_srv_image_keys.clear();
    let mut placed_resources = Vec::new();
    for res_handle in placed_handles {
        tables.fast_views.remove_resource(res_handle);
        let Some(res) = tables.resources.remove(&res_handle) else {
            continue;
        };
        let mut destroy_buffer = res.gpu_buffer;
        let mut destroy_image = res.gpu_image;
        if let Some(buf) = res.gpu_buffer
            && !release_buffer_ref(&mut dev, buf)
        {
            destroy_buffer = None;
        }
        if let Some(img) = res.gpu_image
            && !release_image_ref(&mut dev, img)
        {
            destroy_image = None;
        }
        let heap_clears =
            collect_gpu_handle_heap_clears(tables, handle, destroy_buffer, destroy_image);
        if let Some(device) = res
            .gpu_device
            .filter(|_| destroy_buffer.is_some() || destroy_image.is_some())
        {
            placed_resources.push(ResourceGpuCleanup {
                device,
                heap_clears,
                buffer: destroy_buffer,
                image: destroy_image,
            });
        }
    }
    if let Some(gpu_dev) = dev.gpu_device.as_ref() {
        let extra_buffers = dev
            .uma_staging_slots
            .iter()
            .map(|slot| slot.buffer)
            .chain(dev.raw_uma_heap_buffers.spans().map(|span| span.buffer));
        for buf in extra_buffers {
            let heap_clears = collect_gpu_handle_heap_clears(tables, handle, Some(buf), None);
            if !heap_clears.is_empty() {
                placed_resources.push(ResourceGpuCleanup {
                    device: Arc::clone(gpu_dev),
                    heap_clears,
                    buffer: None,
                    image: None,
                });
            }
        }
    }
    ReleaseOutcome::with_cleanup(Some(ReleaseCleanup::Device {
        dev: Box::new(dev),
        placed_resources,
    }))
}

fn remove_descriptor_heap(tables: &mut ObjectTables, handle: u64) -> ReleaseOutcome {
    tables.fast_views.remove_descriptor_heap(handle);
    let Some(mut heap) = tables.descriptor_heaps.remove(&handle) else {
        return ReleaseOutcome::empty();
    };
    if let Some(dev) = tables.devices.get_mut(&heap.device_handle) {
        cleanup_removed_descriptor_heap_refs(dev, handle, &heap);
        match heap.desc.heap_type {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
                dev.cbv_srv_uav_views
                    .retain(|&h, _| h < heap.cpu_start || h >= heap.cpu_end);
                dev.explicit_null_cbv_srv_uav_views
                    .retain(|&h| h < heap.cpu_start || h >= heap.cpu_end);
                dev.cbv_srv_uav_views_generation = dev.cbv_srv_uav_views_generation.wrapping_add(1);
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV => {
                tables.fast_views.retain_rtv_views_outside(
                    heap.device_handle,
                    heap.cpu_start,
                    heap.cpu_end,
                );
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
                tables.fast_views.retain_dsv_views_outside(
                    heap.device_handle,
                    heap.cpu_start,
                    heap.cpu_end,
                );
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
                dev.sampler_views
                    .retain(|&h, _| h < heap.cpu_start || h >= heap.cpu_end);
            }
            _ => {}
        }
    }
    let sampler_handle = heap.gpu_sampler_heap_set.take();
    let resource_handle = heap.gpu_resource_heap_set.take();
    let cleanup = heap
        .gpu_device
        .take()
        .map(|device| ReleaseCleanup::DescriptorHeapSet {
            device,
            sampler_handle,
            resource_handle,
        });
    let host_free = heap
        .host_alloc
        .map(|(ptr, attributes)| HostFreeRequest { ptr, attributes });
    ReleaseOutcome {
        cleanup,
        host_free,
        removed_fence: false,
    }
}

pub(crate) fn remove_com_object(
    tables: &mut ObjectTables,
    iface_id: u32,
    handle: u64,
) -> ReleaseOutcome {
    match ComInterfaceId::from_u32(iface_id) {
        Some(ComInterfaceId::D3D12Device) => return remove_device(tables, handle),
        Some(ComInterfaceId::D3D12Resource) => return remove_resource(tables, handle),
        Some(ComInterfaceId::D3D12DescriptorHeap) => return remove_descriptor_heap(tables, handle),
        Some(ComInterfaceId::D3DBlob) => drop(tables.blobs.remove(&handle)),
        Some(ComInterfaceId::D3D12RootSignatureDeserializer) => {
            drop(tables.deserializers.remove(&handle));
        }
        Some(ComInterfaceId::D3D12VersionedRootSignatureDeserializer) => {
            drop(tables.versioned_deserializers.remove(&handle));
        }
        Some(ComInterfaceId::D3D12Heap) => {
            tables.fast_views.remove_heap(handle);
            if let Some(heap) = tables.heaps.remove(&handle)
                && let Some(dev) = tables.devices.get_mut(&heap.device_handle)
                && dev.va_map.release_va(heap.base_va).is_none()
            {
                eprintln!(
                    "uvr-hle-d3d12x: release_com heap VA 0x{:x} not reserved",
                    heap.base_va
                );
            }
        }
        Some(ComInterfaceId::D3D12CommandQueue) => {
            tables.fast_views.remove_command_queue(handle);
            drop(tables.command_queues.remove(&handle));
        }
        Some(ComInterfaceId::D3D12CommandAllocator) => {
            tables.fast_views.remove_command_allocator(handle);
            drop(tables.command_allocators.remove(&handle));
        }
        Some(ComInterfaceId::D3D12GraphicsCommandList) => {
            tables.fast_views.remove_command_list(handle);
            let host_free = tables
                .command_lists
                .remove(&handle)
                .and_then(|cmd| cmd.upload_arena)
                .map(|arena| HostFreeRequest {
                    ptr: arena.base.get(),
                    attributes: arena.attributes,
                });
            return ReleaseOutcome {
                cleanup: None,
                host_free,
                removed_fence: false,
            };
        }
        Some(ComInterfaceId::D3D12Fence) => {
            tables.fast_views.remove_fence(handle);
            drop(tables.fences.remove(&handle));
            return ReleaseOutcome {
                cleanup: None,
                host_free: None,
                removed_fence: true,
            };
        }
        Some(ComInterfaceId::D3D12RootSignature) => {
            tables.fast_views.remove_root_signature(handle);
            drop(tables.root_signatures.remove(&handle));
        }
        Some(ComInterfaceId::D3D12PipelineState) => {
            tables.fast_views.remove_pipeline_state(handle);
            drop(tables.pipeline_states.remove(&handle));
        }
        Some(ComInterfaceId::D3D12QueryHeap) => drop(tables.query_heaps.remove(&handle)),
        Some(ComInterfaceId::D3D12CommandSignature) => {
            tables.fast_views.remove_command_signature(handle);
            drop(tables.command_signatures.remove(&handle));
        }
        Some(ComInterfaceId::DxgiDevice) => remove_dxgi_device(tables, handle),
        Some(ComInterfaceId::DxgiAdapter) => remove_dxgi_adapter(tables, handle),
        Some(ComInterfaceId::DxgiOutput) => remove_dxgi_output(tables, handle),
        _ => {}
    }
    ReleaseOutcome::empty()
}

fn remove_dxgi_device(tables: &mut ObjectTables, handle: u64) {
    if let Some(state) = tables.dxgi_devices.get_mut(&handle)
        && state.ref_count > 1
    {
        state.ref_count -= 1;
        return;
    }
    if let Some(state) = tables.dxgi_devices.remove(&handle)
        && let Some(dev) = tables.devices.get_mut(&state.device_handle)
        && dev.dxgi_device_handle == Some(handle)
    {
        dev.dxgi_device_handle = None;
    }
}

fn remove_dxgi_adapter(tables: &mut ObjectTables, handle: u64) {
    if let Some(state) = tables.dxgi_adapters.get_mut(&handle)
        && state.ref_count > 1
    {
        state.ref_count -= 1;
        return;
    }
    if let Some(state) = tables.dxgi_adapters.remove(&handle)
        && let Some(dev) = tables.devices.get_mut(&state.device_handle)
        && dev.dxgi_adapter_handle == Some(handle)
    {
        dev.dxgi_adapter_handle = None;
    }
}

fn remove_dxgi_output(tables: &mut ObjectTables, handle: u64) {
    if let Some(state) = tables.dxgi_outputs.get_mut(&handle)
        && state.ref_count > 1
    {
        state.ref_count -= 1;
        return;
    }
    if let Some(state) = tables.dxgi_outputs.remove(&handle)
        && let Some(dev) = tables.devices.get_mut(&state.device_handle)
        && dev.dxgi_output_handle == Some(handle)
    {
        dev.dxgi_output_handle = None;
    }
}
