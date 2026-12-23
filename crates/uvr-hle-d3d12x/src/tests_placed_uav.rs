// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::clear_com_vtables;
use uvr_gfx_core::{
    BufferFormatLayout, BufferNumericFormat, ComponentSwizzle, GraphicsBackendConsumer,
    ImageUsageFlags, ImageViewKind, ImageViewSpec, PixelFormat,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc,
    DxgiSampleDesc, descriptor_increment_size,
};
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12PlacementSrvDescRaw,
    D3D12PlacementUavDescRaw, D3D12ShaderResourceViewDescRaw, D3D12UnorderedAccessViewDescRaw,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::{create_device_with_iid, ptr_u64};
use crate::tests_buffer_element::{raw_element, typed_element};
use crate::tests_srv_views::{create_live_cbv_heap, ok_live};
use crate::tests_uma_image_sync_state::{guest_buf, placed_tex_desc};

const DEFAULT_MAPPING: u32 = 0x1688;

fn buffer_desc(byte_size: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: byte_size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..D3D12ResourceDesc::default()
    }
}

const fn placed_uav_desc(
    format: u32,
    view_dimension: u32,
    payload_u64: u64,
    num_elements: u32,
    structure_byte_stride: u32,
    gpu_va: u64,
) -> D3D12PlacementUavDescRaw {
    D3D12PlacementUavDescRaw {
        uav: D3D12UnorderedAccessViewDescRaw {
            format,
            view_dimension,
            payload_u64,
            payload_w2: num_elements,
            payload_w3: structure_byte_stride,
            payload_w4: 0,
            payload_w5: 0,
            payload_w6: 0,
            pad0: 0,
        },
        gpu_va,
    }
}

fn decode_slot(buf: &GuestBuffer, slot_index: usize) -> Option<DescriptorSlotState> {
    let Some(bytes) = buf.read_at(slot_index * 32, 32) else {
        panic!("failed reading descriptor slot {slot_index}");
    };
    let Ok(arr) = <[u8; 32]>::try_from(bytes.as_slice()) else {
        panic!("descriptor slot length mismatch");
    };
    decode_raw_descriptor_bytes_with_va(arr, |_| None)
}

fn invoke_slot71_dt(dt: &mut DirectTables, dev: CreatedComObject, args: &[u64]) -> u64 {
    let ctx = ComInvokeContext {
        has_host_allocator: true,
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(res) =
        dt.invoke_com_with_context(dev.iface_id, dev.handle, 71, args, ctx)
    else {
        panic!("unexpected callback on slot 71");
    };
    res.return_value
}

struct DirectPlacedUav {
    dt: DirectTables,
    dev: CreatedComObject,
    heap_mem: GuestBuffer,
    heap: CreatedComObject,
    host_base: u64,
}

impl DirectPlacedUav {
    fn new(slots: u32) -> Self {
        let mut dt = DirectTables::new();
        let dev = dt.create_device(None, None);
        let heap_mem = guest_buf(usize::try_from(slots).unwrap_or(1) * 32);
        let (heap, host_base, _) = dt.create_live_heap(
            dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            slots,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            &heap_mem,
        );
        Self {
            dt,
            dev,
            heap_mem,
            heap,
            host_base,
        }
    }

    fn slot_cpu(&self, idx: u64) -> u64 {
        self.host_base
            + idx
                * u64::from(descriptor_increment_size(
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                ))
    }

    fn tracked(&self, idx: u64) -> Option<CbvSrvUavDescriptor> {
        self.dt
            .tables
            .devices
            .get(&self.dev.handle)
            .and_then(|d| d.cbv_srv_uav_views.get(&self.slot_cpu(idx)).copied())
    }

    fn release(mut self) {
        self.dt.release_com(self.heap.iface_id, self.heap.handle);
        self.dt.release_com(self.dev.iface_id, self.dev.handle);
    }
}

#[test]
fn placed_uav_buffer_resolves_existing_buffer_and_raw_uma_va() {
    let mut fx = DirectPlacedUav::new(4);
    let raw_va = 0x0000_0700_0000_2000u64;
    let raw_uav = placed_uav_desc(42, D3D12_SRV_DIMENSION_BUFFER, 2, 16, 0, raw_va);
    let res_desc = buffer_desc(1024);
    let (res_ptr, raw_ptr, s0, s1, s2) = (
        ptr_u64(&raw const res_desc),
        ptr_u64(&raw const raw_uav),
        fx.slot_cpu(0),
        fx.slot_cpu(1),
        fx.slot_cpu(2),
    );
    assert_eq!(
        (
            invoke_slot71_dt(&mut fx.dt, fx.dev, &[res_ptr, raw_ptr, 0]),
            invoke_slot71_dt(&mut fx.dt, fx.dev, &[0, raw_ptr, s0]),
            invoke_slot71_dt(&mut fx.dt, fx.dev, &[res_ptr, 0, s0]),
        ),
        (HRESULT_S_OK, HRESULT_E_INVALIDARG, HRESULT_E_INVALIDARG),
    );

    fx.dt.ok_live(fx.dev, 71, &[res_ptr, raw_ptr, s0]);
    let expected_raw = CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va: raw_va + 8,
        size: 64,
        is_uav: true,
        element: typed_element(4, BufferFormatLayout::R32, BufferNumericFormat::Uint),
    };
    assert_eq!(fx.tracked(0), Some(expected_raw));
    assert_eq!(
        decode_slot(&fx.heap_mem, 0),
        Some(DescriptorSlotState::Valid(expected_raw))
    );

    let ring_desc = buffer_desc(4096);
    let ring_va = 0x0000_0700_0001_0000u64;
    let mut out = 0u64;
    let ring = fx.dt.create_com_obj(
        fx.dev,
        133,
        &[
            ring_va,
            ptr_u64(&raw const ring_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );

    let structured_uav = placed_uav_desc(0, D3D12_SRV_DIMENSION_BUFFER, 0, 1, 32, ring_va + 256);
    let structured_res_desc = buffer_desc(32);
    fx.dt.ok_live(
        fx.dev,
        71,
        &[
            ptr_u64(&raw const structured_res_desc),
            ptr_u64(&raw const structured_uav),
            s1,
        ],
    );
    let expected_structured = CbvSrvUavDescriptor::Buffer {
        resource_handle: ring.handle,
        offset: 256,
        size: 32,
        is_uav: true,
        element: raw_element(32),
    };
    assert_eq!(fx.tracked(1), Some(expected_structured));
    assert_eq!(
        decode_slot(&fx.heap_mem, 1),
        Some(DescriptorSlotState::Valid(expected_structured))
    );

    let typed_uav = placed_uav_desc(42, D3D12_SRV_DIMENSION_BUFFER, 4, 100, 0, ring_va + 512);
    let typed_res_desc = buffer_desc(416);
    fx.dt.ok_live(
        fx.dev,
        71,
        &[
            ptr_u64(&raw const typed_res_desc),
            ptr_u64(&raw const typed_uav),
            s2,
        ],
    );
    let expected_typed = CbvSrvUavDescriptor::Buffer {
        resource_handle: ring.handle,
        offset: 528,
        size: 400,
        is_uav: true,
        element: typed_element(4, BufferFormatLayout::R32, BufferNumericFormat::Uint),
    };
    assert_eq!(fx.tracked(2), Some(expected_typed));
    assert_eq!(
        decode_slot(&fx.heap_mem, 2),
        Some(DescriptorSlotState::Valid(expected_typed))
    );
    fx.dt.release_com(ring.iface_id, ring.handle);
    fx.release();
}

#[test]
fn placed_uav_null_gpu_va_writes_null_descriptor() {
    let mut fx = DirectPlacedUav::new(2);
    let mut uav = placed_uav_desc(
        42,
        D3D12_SRV_DIMENSION_BUFFER,
        0,
        16,
        0,
        0x0000_0700_0000_2000,
    );
    let res_desc = buffer_desc(64);
    let s0 = fx.slot_cpu(0);
    fx.dt.ok_live(
        fx.dev,
        71,
        &[ptr_u64(&raw const res_desc), ptr_u64(&raw const uav), s0],
    );
    assert!(fx.tracked(0).is_some());

    uav.gpu_va = 0;
    fx.dt.ok_live(
        fx.dev,
        71,
        &[ptr_u64(&raw const res_desc), ptr_u64(&raw const uav), s0],
    );
    assert_eq!(fx.tracked(0), None);
    assert_eq!(
        decode_slot(&fx.heap_mem, 0),
        Some(DescriptorSlotState::Null)
    );
    fx.release();
}

#[test]
fn placed_uav_image_reuses_and_upgrades_srv_cached_image_to_storage() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let heap_mem = guest_buf(2 * 32);
    let (heap, host_base, _) = create_live_cbv_heap(&module, dev, 2, &heap_mem);
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let tex_va = 0x0000_0700_0008_0000u64;
    let srv_res_desc = placed_tex_desc(64, 64, 28, 1, 0);
    let placed_srv = D3D12PlacementSrvDescRaw {
        srv: D3D12ShaderResourceViewDescRaw {
            format: 28,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: DEFAULT_MAPPING,
            pad0: 0,
            payload_u64: 1u64 << 32,
            payload_w2: 0,
            payload_w3: 0,
            payload_w4: 0,
            payload_w5: 0,
        },
        gpu_va: tex_va,
    };
    ok_live(
        &module,
        dev,
        70,
        &[
            ptr_u64(&raw const srv_res_desc),
            ptr_u64(&raw const placed_srv),
            host_base,
        ],
    );
    let Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: srv_handle,
        access: ImageDescriptorAccess::Srv,
        ..
    })) = decode_slot(&heap_mem, 0)
    else {
        panic!("expected SRV image descriptor");
    };

    let uav_res_desc = placed_tex_desc(64, 64, 28, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let placed_uav = placed_uav_desc(28, D3D12_SRV_DIMENSION_TEXTURE2D, 0, 0, 0, tex_va);
    ok_live(
        &module,
        dev,
        71,
        &[
            ptr_u64(&raw const uav_res_desc),
            ptr_u64(&raw const placed_uav),
            host_base + inc,
        ],
    );
    let expected_view = ImageViewSpec {
        format: PixelFormat::Rgba8Unorm,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
        view_kind: Some(ImageViewKind::Dim2D),
    };
    let expected_uav = CbvSrvUavDescriptor::Image {
        resource_handle: srv_handle,
        access: ImageDescriptorAccess::Uav,
        view: Some(expected_view),
    };
    assert_eq!(
        decode_slot(&heap_mem, 1),
        Some(DescriptorSlotState::Valid(expected_uav))
    );

    assert!(ensure_resource_backing_gpu(&module.inner, srv_handle).is_ok());
    let snap = mock.snapshot();
    assert!(
        snap.created_image_usages
            .iter()
            .any(|&(_, usage)| usage.contains(ImageUsageFlags::STORAGE)),
        "expected placed UAV image to materialize with STORAGE usage"
    );
    module.release_com(heap.iface_id, heap.handle);
    module.release_com(dev.iface_id, dev.handle);
}
