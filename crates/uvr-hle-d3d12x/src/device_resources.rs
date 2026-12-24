// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::ImageUsageFlags;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_unaligned};
use uvr_runtime_core::{
    ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome, DxMetricKind,
    SurfaceLayoutCalculator,
};

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12HeapProperties, D3D12ResourceAllocationInfo,
    D3D12ResourceDesc, XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
};
use crate::device_com::check_out_slot;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY};
use crate::fast_views::ResourceFastInfo;
use crate::object_com::{com_created, com_err, com_ok};
use crate::resource_alloc::compute_resource_allocation_info_with_layout;
use crate::state::{ObjectMeta, ObjectTables, ResourceBackingFlags, ResourceState, insert_unique};
use crate::state_services::D3D12XServices;
use crate::va_map::GpuVaEntry;

fn resource_byte_size(
    desc: &D3D12ResourceDesc,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Result<D3D12ResourceAllocationInfo, D3D12XError> {
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return Err(D3D12XError::InvalidArgument);
    }
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if desc.width == 0 {
            return Err(D3D12XError::InvalidArgument);
        }
        let alignment = if desc.alignment == 0 {
            D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
        } else {
            desc.alignment
        };
        return Ok(D3D12ResourceAllocationInfo {
            size_in_bytes: desc.width,
            alignment,
        });
    }
    if desc.width == 0 || desc.height == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let alloc_info = compute_resource_allocation_info_with_layout(desc, layout_calc)
        .ok_or(D3D12XError::InvalidArgument)?;
    if alloc_info.size_in_bytes == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    Ok(alloc_info)
}

#[derive(Clone, Copy)]
enum ResourcePlacement {
    Virtual,
    PlacedOnHeap(u64),
    PlacedUma(u64),
    HostAllocated { ptr: u64, attributes: u64 },
}

impl ResourcePlacement {
    const fn placed_va(self) -> Option<u64> {
        match self {
            Self::Virtual => None,
            Self::PlacedOnHeap(va) | Self::PlacedUma(va) => Some(va),
            Self::HostAllocated { ptr, .. } => Some(ptr),
        }
    }

    const fn is_uma_backed(self) -> bool {
        matches!(self, Self::PlacedUma(_) | Self::HostAllocated { .. })
    }

    const fn host_alloc(self) -> Option<(u64, u64)> {
        match self {
            Self::Virtual | Self::PlacedOnHeap(_) | Self::PlacedUma(_) => None,
            Self::HostAllocated { ptr, attributes } => Some((ptr, attributes)),
        }
    }
}

fn register_resource_va(
    va_map: &mut crate::va_map::GpuVaMap,
    handle: u64,
    gpu_buffer: Option<uvr_gfx_core::BufferHandle>,
    byte_size: u64,
    alignment: u64,
    placed_va: Option<u64>,
) -> Result<u64, D3D12XError> {
    if let Some(va) = placed_va {
        va_map.insert_placed(GpuVaEntry {
            resource_handle: handle,
            buffer: gpu_buffer,
            base_va: va,
            size: byte_size,
        })?;
        return Ok(va);
    }
    let va = va_map.allocate_va(byte_size, alignment)?;
    if let Err(err) = va_map.insert(GpuVaEntry {
        resource_handle: handle,
        buffer: gpu_buffer,
        base_va: va,
        size: byte_size,
    }) {
        if va_map.release_va(va).is_none() {
            eprintln!("uvr-hle-d3d12x: VA rollback missed 0x{va:x}");
        }
        return Err(err);
    }
    Ok(va)
}

struct ResourceCreateSpec {
    desc: D3D12ResourceDesc,
    heap_props: D3D12HeapProperties,
    heap_flags: u32,
    alloc: D3D12ResourceAllocationInfo,
    placement: ResourcePlacement,
}

fn register_allocated_resource(
    tables: &mut crate::state::ObjectTables,
    device_handle: u64,
    spec: &ResourceCreateSpec,
) -> Result<u64, D3D12XError> {
    let handle = tables.alloc_handle()?;
    let placed_va = spec.placement.placed_va();
    let is_placed = placed_va.is_some();
    let gpu_device = tables.gpu_device_for(device_handle);
    let dev = tables
        .devices
        .get_mut(&device_handle)
        .ok_or(D3D12XError::UnknownHandle {
            handle: device_handle,
        })?;
    let gpu_va = register_resource_va(
        &mut dev.va_map,
        handle,
        None,
        spec.alloc.size_in_bytes,
        spec.alloc.alignment,
        placed_va,
    )?;
    let state = ResourceState {
        meta: ObjectMeta::default(),
        device_handle,
        desc: spec.desc,
        heap_props: spec.heap_props,
        heap_flags: spec.heap_flags,
        byte_size: spec.alloc.size_in_bytes,
        gpu_va,
        is_placed,
        is_uma_backed: spec.placement.is_uma_backed(),
        gpu_device,
        gpu_buffer: None,
        gpu_image: None,
        gpu_image_usage: ImageUsageFlags::empty(),
        backing_flags: ResourceBackingFlags::default(),
        cpu_backing: None,
        map_count: 0,
        host_alloc: spec.placement.host_alloc(),
    };
    if let Err(err) = insert_unique(&mut tables.resources, handle, state) {
        if let Some(dev) = tables.devices.get_mut(&device_handle) {
            let removed = if is_placed {
                dev.va_map.remove_placed(gpu_va, handle).is_some()
            } else {
                dev.va_map.remove(gpu_va).is_some() || dev.va_map.release_va(gpu_va).is_some()
            };
            if !removed {
                eprintln!("uvr-hle-d3d12x: VA rollback missed 0x{gpu_va:x}");
            }
        }
        return Err(err);
    }
    if gpu_va != 0
        && let Some(dev) = tables.devices.get_mut(&device_handle)
    {
        dev.resources_by_gpu_va
            .entry(gpu_va)
            .or_default()
            .push(handle);
    }
    tables.fast_views.insert_resource(
        handle,
        ResourceFastInfo {
            gpu_va,
            byte_size: spec.alloc.size_in_bytes,
            desc: spec.desc,
            heap_props: spec.heap_props,
            heap_flags: spec.heap_flags,
        },
    );
    Ok(handle)
}

fn allocate_resource_handle(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    desc: D3D12ResourceDesc,
    heap_props: D3D12HeapProperties,
    heap_flags: u32,
    placement: ResourcePlacement,
) -> Result<u64, D3D12XError> {
    let calc = services.surface_layout_calculator();
    let alloc = resource_byte_size(&desc, calc.as_deref())?;
    let spec = ResourceCreateSpec {
        desc,
        heap_props,
        heap_flags,
        alloc,
        placement,
    };
    let handle = register_allocated_resource(tables, device_handle, &spec)?;
    services.record_dx_metric(DxMetricKind::CreateResource, 1);
    Ok(handle)
}

pub(crate) fn create_placed_uma_resource(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    desc: D3D12ResourceDesc,
    gpu_va: u64,
) -> Result<u64, D3D12XError> {
    allocate_resource_handle(
        services,
        tables,
        device_handle,
        desc,
        default_heap_properties(),
        0,
        ResourcePlacement::PlacedUma(gpu_va),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompanionBacking {
    OwnerMemory,
    GpuOnly,
}

pub(crate) fn create_companion_resource(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    owner_handle: u64,
    desc: D3D12ResourceDesc,
    backing: CompanionBacking,
) -> Result<u64, D3D12XError> {
    let owner = tables
        .resources
        .get(&owner_handle)
        .ok_or(D3D12XError::UnknownHandle {
            handle: owner_handle,
        })?;
    let (device_handle, gpu_va, is_uma_backed) =
        (owner.device_handle, owner.gpu_va, owner.is_uma_backed);
    let placement = if is_uma_backed && backing == CompanionBacking::OwnerMemory {
        ResourcePlacement::PlacedUma(gpu_va)
    } else {
        ResourcePlacement::PlacedOnHeap(gpu_va)
    };
    allocate_resource_handle(
        services,
        tables,
        device_handle,
        desc,
        default_heap_properties(),
        0,
        placement,
    )
}

fn finish_resource_outcome(result: Result<u64, D3D12XError>, out_arg: u16) -> ComCallOutcome {
    match result {
        Ok(handle) => com_created(ComInterfaceId::D3D12Resource, handle, out_arg),
        Err(err) => com_err(&err),
    }
}

pub fn create_committed_resource(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    out_idx: usize,
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return ComInvokeOutcome::Completed(outcome),
    };
    let heap_props_ptr = args.first().copied().unwrap_or(0);
    let heap_flags = arg_u32_at(args, 1).unwrap_or(0);
    let desc_ptr = args.get(2).copied().unwrap_or(0);
    // SAFETY: Caller passed `pHeapProperties` as `const D3D12_HEAP_PROPERTIES *`.
    let Ok(heap_props) = (unsafe { read_unaligned::<D3D12HeapProperties>(heap_props_ptr) }) else {
        return ComInvokeOutcome::Completed(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pDesc` as `const D3D12_RESOURCE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(desc_ptr) }) else {
        return ComInvokeOutcome::Completed(com_ok(HRESULT_E_INVALIDARG));
    };
    let calc = services.surface_layout_calculator();
    let alloc = match resource_byte_size(&desc, calc.as_deref()) {
        Ok(info) => info,
        Err(err) => return ComInvokeOutcome::Completed(com_err(&err)),
    };
    if alloc.size_in_bytes > 0 && ctx.has_host_allocator && ctx.host_alloc_result.is_none() {
        return ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory {
            size: alloc.size_in_bytes,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        });
    }
    let placement = match ctx.host_alloc_result {
        Some(0) => return ComInvokeOutcome::Completed(com_ok(HRESULT_E_OUTOFMEMORY)),
        Some(ptr) => ResourcePlacement::HostAllocated {
            ptr,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        },
        None => ResourcePlacement::Virtual,
    };
    let res = allocate_resource_handle(
        services,
        tables,
        device_handle,
        desc,
        heap_props,
        heap_flags,
        placement,
    );
    if let Ok(res_handle) = res {
        services.record_dx_trace(
            "CreateCommittedResource",
            res_handle,
            device_handle,
            u64::from(desc.dimension),
            alloc.size_in_bytes,
        );
    }
    ComInvokeOutcome::Completed(finish_resource_outcome(res, out_arg))
}

pub fn create_placed_resource(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    out_idx: usize,
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let heap_ptr = args.first().copied().unwrap_or(0);
    let heap_offset = args.get(1).copied().unwrap_or(0);
    let desc_ptr = args.get(2).copied().unwrap_or(0);
    // SAFETY: Caller passed `pHeap` as an `ID3D12Heap *` COM proxy.
    let Ok(heap_handle) = (unsafe { read_com_proxy_handle(heap_ptr, ComInterfaceId::D3D12Heap) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pDesc` as `const D3D12_RESOURCE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let calc = services.surface_layout_calculator();
    let alloc = match resource_byte_size(&desc, calc.as_deref()) {
        Ok(info) => info,
        Err(err) => return com_err(&err),
    };
    let byte_size = alloc.size_in_bytes;
    let (heap_props, heap_flags, placed_va) = match tables.heaps.get(&heap_handle) {
        Some(heap) => {
            if heap.device_handle != device_handle {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            let Some(end_offset) = heap_offset.checked_add(byte_size) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if end_offset > heap.desc.size_in_bytes {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            let Some(va) = heap.base_va.checked_add(heap_offset) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if va == 0 {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            (heap.desc.properties, heap.desc.flags, va)
        }
        None => return com_ok(HRESULT_E_INVALIDARG),
    };
    let placement = ResourcePlacement::PlacedOnHeap(placed_va);
    let res = allocate_resource_handle(
        services,
        tables,
        device_handle,
        desc,
        heap_props,
        heap_flags,
        placement,
    );
    if let Ok(res_handle) = res {
        services.record_dx_trace(
            "CreatePlacedResource",
            res_handle,
            device_handle,
            placed_va,
            byte_size,
        );
    }
    finish_resource_outcome(res, out_arg)
}

const fn default_heap_properties() -> D3D12HeapProperties {
    D3D12HeapProperties {
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    }
}

pub fn create_placed_resource_x(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 5) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let gpu_va = args.first().copied().unwrap_or(0);
    if gpu_va == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let desc_ptr = args.get(1).copied().unwrap_or(0);
    // SAFETY: Caller passed `pDesc` as `const D3D12_RESOURCE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let res = create_placed_uma_resource(services, tables, device_handle, desc, gpu_va);
    if let Ok(res_handle) = res {
        services.record_dx_trace(
            "CreatePlacedResource",
            res_handle,
            device_handle,
            gpu_va,
            desc.width,
        );
    }
    finish_resource_outcome(res, out_arg)
}

pub fn create_reserved_resource(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    out_idx: usize,
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `pDesc` as `const D3D12_RESOURCE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let props = default_heap_properties();
    let res = allocate_resource_handle(
        services,
        tables,
        device_handle,
        desc,
        props,
        0,
        ResourcePlacement::Virtual,
    );
    finish_resource_outcome(res, out_arg)
}
