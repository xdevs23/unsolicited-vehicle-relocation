// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_gfx_core::{BufferElement, BufferStrideTableEntry};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome};

use super::{STRUCTURE_VA, TraceDevice, buffer_handle, raw_view};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::descriptor_mem::{
    DescriptorSlotState, DescriptorVaResolver, decode_raw_descriptor_bytes_with_va,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::device_descriptors::handle_create_srv_or_uav;
use crate::error::HRESULT_S_OK;
use crate::fast_device::try_fast_device;
use crate::queue_ops_descriptors::{DescriptorWriteInputs, build_descriptor_writes};
use crate::queue_ops_draw::DrawTranslateCtx;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12ShaderResourceViewDescRaw,
};
use crate::state::{CbvSrvUavDescriptor, FixedImageBindings};
use crate::tests::direct::DirectTables;
use crate::tests::ptr_u64;
use crate::tests_raw_uma_heap_buffers::make_resource_heap;

#[test]
fn fast_device_defers_acceleration_structure_srv_and_completes_regular_srv() {
    let module = D3D12XModule::new();
    let ctx = ComInvokeContext::default();
    let accel_view = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        payload_u64: STRUCTURE_VA,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let deferred = try_fast_device(
        &module.inner.tables,
        1,
        18,
        &[0, ptr_u64(&raw const accel_view), 0x1000],
        ctx,
    );
    assert!(deferred.is_none());

    let buf_view = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let completed = try_fast_device(
        &module.inner.tables,
        1,
        18,
        &[0, ptr_u64(&raw const buf_view), 0x1000],
        ctx,
    );
    assert!(matches!(completed, Some(ComInvokeOutcome::Completed(_))));
    module.shutdown();
}

#[test]
fn acceleration_structure_srv_writes_descriptor_bytes_to_live_guest_heap() {
    let mut direct = DirectTables::new();
    let dev = direct.create_device(None, None);
    let Ok(slot_mem) = GuestBuffer::new_zeroed(32) else {
        panic!("guest descriptor slot must allocate");
    };
    let view = D3D12ShaderResourceViewDescRaw {
        view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        payload_u64: STRUCTURE_VA,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let created = handle_create_srv_or_uav(
        &mut direct.tables,
        dev.handle,
        &[0, ptr_u64(&raw const view), slot_mem.addr()],
        false,
        true,
    );
    assert_eq!(created.return_value, HRESULT_S_OK);
    let Some(bytes) = slot_mem.read_at(0, 32) else {
        panic!("descriptor slot must be readable");
    };
    let Ok(raw) = <[u8; 32]>::try_from(bytes.as_slice()) else {
        panic!("descriptor slot must be 32 bytes");
    };
    assert_ne!(raw, [0u8; 32]);
    let Some(dev_state) = direct.tables.devices.get(&dev.handle) else {
        panic!("device must exist");
    };
    let resolver = DescriptorVaResolver {
        va_map: &dev_state.va_map,
        resources: &direct.tables.resources,
        companions: &dev_state.storage_companions,
    };
    let decoded = decode_raw_descriptor_bytes_with_va(raw, |q| {
        resolver.resolve_with_exactness(q).map(|(target, _)| target)
    });
    assert!(matches!(
        decoded,
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: STRUCTURE_VA,
                ..
            }
        ))
    ));
}

#[test]
fn bound_resource_buffer_views_preserve_guest_address_in_stride_table() {
    let mut fixture = TraceDevice::new();
    let dev_handle = fixture.dev_handle;
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 0x2000,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let dev_obj = fixture.dev;
    let res = fixture
        .direct
        .committed_resource(dev_obj, D3D12_HEAP_TYPE_DEFAULT, &desc);
    let gpu_buf = buffer_handle(404);
    let res_va = match fixture.direct.tables.resources.get_mut(&res.handle) {
        Some(r) => {
            r.gpu_buffer = Some(gpu_buf);
            r.gpu_va
        }
        None => panic!("committed resource must exist"),
    };
    fixture.add_bound_only_span(STRUCTURE_VA, BUFFER_SYNC_PAGE_SIZE, buffer_handle(405));

    let table_heap = 950u64;
    let heap_state = make_resource_heap(dev_handle, 8);
    let gpu_handle_start = heap_state.gpu_start;
    let cpu_handle_start = heap_state.cpu_start;
    fixture
        .direct
        .tables
        .descriptor_heaps
        .extend([(table_heap, heap_state)]);
    {
        let dev = fixture.device();
        dev.set_cbv_srv_uav_view(
            cpu_handle_start,
            Some(CbvSrvUavDescriptor::Buffer {
                resource_handle: res.handle,
                offset: 0x100,
                size: 0x200,
                is_uav: false,
                element: BufferElement::UNSPECIFIED,
            }),
            false,
        );
        dev.set_cbv_srv_uav_view(cpu_handle_start + 32, Some(raw_view(STRUCTURE_VA)), false);
    }

    let mut descriptor_slices = BTreeSet::from([(STRUCTURE_VA, 128)]);
    let pooled = PooledRawUmaBindings::take_from(
        &fixture.device().raw_uma_heap_buffers,
        16,
        &mut descriptor_slices,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
    );
    let mut desc_cache = DescriptorTableCache::new(&fixture.direct.tables, dev_handle);
    let ctx = DrawTranslateCtx {
        tables: &fixture.direct.tables,
        dev_handle,
        uma_staging: None,
        pooled_raw_uma: &pooled,
        global_va_table: None,
        live_guest_mem: false,
        write_overlay: None,
    };
    let (_, strides) = build_descriptor_writes(
        ctx,
        &mut desc_cache,
        &DescriptorWriteInputs {
            inline_samplers: &[],
            root_views: &[],
            root_tables: &[(0, gpu_handle_start)],
            root_signature: None,
            pso_root_layout: None,
            bound_sampler_heap: None,
            resource_slot_limit: Some(2),
            sampler_slot_limit: None,
            table_slot_limits: None,
            sampler_table_slot_limits: None,
            image_bindings: FixedImageBindings::EMPTY,
            uses_sampler_heap: false,
            global_va_table: Some((buffer_handle(1), 64)),
            uses_buffer_stride_table: true,
        },
    );
    assert_eq!(
        strides,
        [
            BufferStrideTableEntry::new(0, BufferElement::UNSPECIFIED)
                .with_guest_address(res_va + 0x100),
            BufferStrideTableEntry::new(1, BufferElement::UNSPECIFIED)
                .with_guest_address(STRUCTURE_VA),
        ]
    );
}
