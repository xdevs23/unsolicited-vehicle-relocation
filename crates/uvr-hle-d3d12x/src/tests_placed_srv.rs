// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BarrierStage, ComponentSwizzle, DescriptorBindingWrite, DescriptorResourceRef,
    GraphicsBackendConsumer, ImageUsageFlags, ImageViewKind, ImageViewSpec, MemoryBarrierOp,
    PixelFormat, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject, PhysicalPageStore,
    PhysicalPageStoreConsumer, SurfaceLayoutCalculator, SurfaceLayoutCalculatorConsumer,
    SwizzleMode,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc, descriptor_increment_size,
};
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12PlacementSrvDescRaw,
    D3D12ShaderResourceViewDescRaw,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_buffer_element::raw_element;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};
use crate::tests_uma_image_sync::{DetileCallRecord, RowReverseDetileCalculator};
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
        ..D3D12ResourceDesc::default()
    }
}

const fn placed_srv_desc(
    format: u32,
    view_dimension: u32,
    mapping: u32,
    payload: (u64, u32, u32),
    gpu_va: u64,
) -> D3D12PlacementSrvDescRaw {
    D3D12PlacementSrvDescRaw {
        srv: D3D12ShaderResourceViewDescRaw {
            format,
            view_dimension,
            shader_4_component_mapping: mapping,
            pad0: 0,
            payload_u64: payload.0,
            payload_w2: payload.1,
            payload_w3: payload.2,
            payload_w4: 0,
            payload_w5: 0,
        },
        gpu_va,
    }
}

fn call_placed_srv(
    module: &D3D12XModule,
    dev: CreatedComObject,
    res_desc: &D3D12ResourceDesc,
    srv: &D3D12PlacementSrvDescRaw,
    cpu: u64,
) {
    ok_live(module, dev, 70, &[ptr_u64(res_desc), ptr_u64(srv), cpu]);
}

fn decode_slot(buf: &GuestBuffer, slot_index: usize) -> Option<DescriptorSlotState> {
    let bytes = buf
        .read_at(slot_index * 32, 32)
        .unwrap_or_else(|| panic!("failed reading descriptor slot {slot_index}"));
    let arr = <[u8; 32]>::try_from(bytes.as_slice())
        .unwrap_or_else(|_| panic!("descriptor slot length mismatch"));
    decode_raw_descriptor_bytes_with_va(arr, |_| None)
}

fn image_counts(mock: &MockGpuHandle) -> (usize, usize) {
    let snap = mock.snapshot();
    (snap.created_images, snap.destroyed_images)
}

fn invoke_slot70_dt(dt: &mut DirectTables, dev: CreatedComObject, args: &[u64]) -> u64 {
    let ctx = ComInvokeContext {
        has_host_allocator: true,
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(res) =
        dt.invoke_com_with_context(dev.iface_id, dev.handle, 70, args, ctx)
    else {
        panic!("unexpected callback on slot 70");
    };
    res.return_value
}

struct DirectPlacedSrv {
    dt: DirectTables,
    dev: CreatedComObject,
    heap_mem: GuestBuffer,
    heap: CreatedComObject,
    host_base: u64,
}

impl DirectPlacedSrv {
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
fn placed_srv_buffer_resolves_raw_uma_va_and_existing_placed_buffer() {
    let mut fx = DirectPlacedSrv::new(4);
    let res_desc = buffer_desc(4096);
    let raw_va = 0x0000_0700_0000_1000u64;
    let raw_srv = placed_srv_desc(
        0,
        D3D12_SRV_DIMENSION_BUFFER,
        DEFAULT_MAPPING,
        (4, 16, 32),
        raw_va,
    );
    let (res_ptr, raw_ptr) = (ptr_u64(&raw const res_desc), ptr_u64(&raw const raw_srv));
    let s0 = fx.slot_cpu(0);
    assert_eq!(
        (
            invoke_slot70_dt(&mut fx.dt, fx.dev, &[res_ptr, raw_ptr, 0]),
            invoke_slot70_dt(&mut fx.dt, fx.dev, &[0, raw_ptr, s0]),
            invoke_slot70_dt(&mut fx.dt, fx.dev, &[res_ptr, 0, s0]),
        ),
        (HRESULT_S_OK, HRESULT_E_INVALIDARG, HRESULT_E_INVALIDARG)
    );
    fx.dt.ok_live(fx.dev, 70, &[res_ptr, raw_ptr, s0]);
    let expected_raw = CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va: raw_va + 128,
        size: 512,
        is_uav: false,
        element: raw_element(32),
    };
    assert_eq!(fx.tracked(0), Some(expected_raw));
    assert_eq!(
        decode_slot(&fx.heap_mem, 0),
        Some(DescriptorSlotState::Valid(expected_raw))
    );
    let placed_va = 0x0000_0800_0000_0000u64;
    let mut out = 0u64;
    let placed_buf = fx.dt.create_com_obj(
        fx.dev,
        133,
        &[placed_va, res_ptr, 0, 0, 0, ptr_u64(&raw mut out)],
    );
    let existing_srv = placed_srv_desc(
        0,
        D3D12_SRV_DIMENSION_BUFFER,
        DEFAULT_MAPPING,
        (4, 16, 32),
        placed_va + 64,
    );
    let s1 = fx.slot_cpu(1);
    fx.dt
        .ok_live(fx.dev, 70, &[res_ptr, ptr_u64(&raw const existing_srv), s1]);
    let expected_buf = CbvSrvUavDescriptor::Buffer {
        resource_handle: placed_buf.handle,
        offset: 64 + 128,
        size: 512,
        is_uav: false,
        element: raw_element(32),
    };
    assert_eq!(fx.tracked(1), Some(expected_buf));
    assert_eq!(
        decode_slot(&fx.heap_mem, 1),
        Some(DescriptorSlotState::Valid(expected_buf))
    );
    fx.dt.release_com(placed_buf.iface_id, placed_buf.handle);
    fx.release();
}

fn assert_direct_placed_srv_cache(
    bc7_desc: &D3D12ResourceDesc,
    bc7_srv: &D3D12PlacementSrvDescRaw,
    tex_va: u64,
) {
    let mut fx = DirectPlacedSrv::new(2);
    let s0 = fx.slot_cpu(0);
    fx.dt
        .ok_live(fx.dev, 70, &[ptr_u64(bc7_desc), ptr_u64(bc7_srv), s0]);
    let Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: dt_res,
        ..
    })) = decode_slot(&fx.heap_mem, 0)
    else {
        panic!("expected direct placed SRV image");
    };
    let Some(res) = fx.dt.tables.resources.get(&dt_res) else {
        panic!("missing internal placed SRV resource");
    };
    assert!(res.is_uma_backed && res.is_placed && res.gpu_va == tex_va && res.gpu_image.is_none());
    assert_eq!(
        fx.dt
            .tables
            .devices
            .get(&fx.dev.handle)
            .map(|d| (d.placed_srv_images.len(), d.placed_srv_image_keys.len())),
        Some((1, 1))
    );
    fx.dt.release_com(fx.heap.iface_id, fx.heap.handle);
    fx.dt.release_com(fx.dev.iface_id, fx.dev.handle);
    assert!(fx.dt.tables.resources.is_empty());
}

#[test]
fn placed_srv_image_caches_reuses_differentiates_and_destroys_on_device_release() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let heap_mem = guest_buf(4 * 32);
    let (heap, host_base, _) = create_live_cbv_heap(&module, dev, 4, &heap_mem);
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let tex_va = 0x0000_0900_0000_0000u64;
    let mut bc7_desc = placed_tex_desc(64, 64, 98, 0x119, 0);
    bc7_desc.mip_levels = 3;
    let bc7_srv = placed_srv_desc(
        99,
        D3D12_SRV_DIMENSION_TEXTURE2D,
        DEFAULT_MAPPING,
        (1u64 | (2u64 << 32), 0, 0),
        tex_va,
    );
    call_placed_srv(&module, dev, &bc7_desc, &bc7_srv, host_base);
    call_placed_srv(&module, dev, &bc7_desc, &bc7_srv, host_base + inc);

    let slot0 = decode_slot(&heap_mem, 0);
    assert_eq!(slot0, decode_slot(&heap_mem, 1));
    let Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: first_res,
        access: ImageDescriptorAccess::Srv,
        view: Some(first_view),
    })) = slot0
    else {
        panic!("expected image descriptor for placed SRV");
    };
    assert_eq!(first_view.format, PixelFormat::Bc7UnormSrgb);
    assert_eq!((first_view.base_mip, first_view.mip_count), (1, 2));
    assert_eq!(image_counts(&mock), (0, 0));

    let mut diff_desc = bc7_desc;
    diff_desc.width = 32;
    diff_desc.layout = 0x100;
    call_placed_srv(&module, dev, &diff_desc, &bc7_srv, host_base + 2 * inc);
    let Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: diff_res,
        ..
    })) = decode_slot(&heap_mem, 2)
    else {
        panic!("expected distinct image descriptor");
    };
    assert_ne!(diff_res, first_res);
    assert_eq!(image_counts(&mock), (0, 0));
    for h in [first_res, diff_res] {
        assert!(crate::resource_materialize::ensure_resource_backing_gpu(&module.inner, h).is_ok());
    }
    let snap = mock.snapshot();
    assert_eq!(snap.created_image_usages.len(), 2);
    assert_ne!(
        snap.created_image_usages[0].0,
        snap.created_image_usages[1].0
    );
    assert_eq!(image_counts(&mock), (2, 0));

    module.release_com(heap.iface_id, heap.handle);
    module.release_com(dev.iface_id, dev.handle);
    assert_eq!(image_counts(&mock), (2, 2));
    assert_direct_placed_srv_cache(&bc7_desc, &bc7_srv, tex_va);
}

fn submit_placed_srv_draw(h: &DrawHarness, srv_shader: u64) -> (Vec<RecordedGpuOp>, Vec<Vec<u8>>) {
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 36, &[0, srv_shader]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let snap = h.mock.snapshot();
    h.mock.clear_submitted_ops();
    h.mock.clear_uploads();
    let uploads = snap.uploads.into_iter().map(|(_, _, b)| b).collect();
    (snap.submitted_ops, uploads)
}

#[test]
fn placed_srv_tiled_texture_syncs_via_page_store_and_emits_copy_buffer_to_image() {
    let h = DrawHarness::new(b"placed_srv_sync_vs");
    let calc = Arc::new(RowReverseDetileCalculator::new());
    let page_store = MockPageStore::new();
    h.module
        .attach_surface_layout_calculator(Arc::clone(&calc) as Arc<dyn SurfaceLayoutCalculator>);
    h.module
        .attach_physical_page_store(Arc::clone(&page_store) as Arc<dyn PhysicalPageStore>);

    let heap_mem = guest_buf(4 * 32);
    let (srv_heap, srv_host, srv_shader) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let tex_va = 0x0000_0A00_0000_0000u64;
    let tex_desc = placed_tex_desc(8, 4, 61, 0x119, 0);
    let mut tiled_pages = vec![0u8; 4096];
    for (idx, byte) in tiled_pages.iter_mut().take(32).enumerate() {
        *byte = u8::try_from(idx + 1).unwrap_or(0);
    }
    page_store.set_virtual_range(tex_va, tiled_pages);

    let placed_srv = placed_srv_desc(
        61,
        D3D12_SRV_DIMENSION_TEXTURE2D,
        (5u32 << 9) | (1 << 12),
        (1u64 << 32, 0, 0),
        tex_va,
    );
    call_placed_srv(&h.module, h.dev, &tex_desc, &placed_srv, srv_host);
    let (ops, uploads) = submit_placed_srv_draw(&h, srv_shader);
    let Some(&(gpu_img, _)) = h
        .mock
        .snapshot()
        .created_image_usages
        .iter()
        .find(|(_, u)| !u.contains(ImageUsageFlags::COLOR_ATTACHMENT))
    else {
        panic!("missing placed SRV GPU image");
    };
    assert_eq!(
        calc.calls(),
        vec![DetileCallRecord {
            swizzle: SwizzleMode::Standard64KXor,
            pipe_bank_xor: 0,
            subresource: 0,
            row_pitch: 8,
            slice_pitch: 32,
        }]
    );
    assert!(matches!(
        ops.first(),
        Some(RecordedGpuOp::CopyBufferToImage(copy))
            if copy.image == gpu_img && copy.image_extent == [8, 4, 1] && copy.mip_level == 0
    ));
    assert_eq!(
        ops.get(1),
        Some(&RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::All,
        }))
    );
    let expected_row0: Vec<u8> = (1u8..=8u8).rev().map(|b| b ^ 0x50).collect();
    assert!(uploads.iter().any(|b| b.starts_with(&expected_row0)));
    let bind_writes = ops
        .iter()
        .find_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.writes.clone()),
            _ => None,
        })
        .unwrap_or_default();
    assert_eq!(
        bind_writes,
        vec![DescriptorBindingWrite {
            set: 1,
            binding: 0,
            resource: DescriptorResourceRef::Image {
                image: gpu_img,
                view: Some(ImageViewSpec {
                    format: PixelFormat::R8Unorm,
                    swizzle: [
                        ComponentSwizzle::R,
                        ComponentSwizzle::R,
                        ComponentSwizzle::R,
                        ComponentSwizzle::One,
                    ],
                    base_mip: 0,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 0,
                    view_kind: Some(ImageViewKind::Dim2D),
                }),
            },
        }]
    );

    h.module.release_com(srv_heap.iface_id, srv_heap.handle);
    h.release();
}

#[test]
fn placed_srv_null_gpu_va_writes_null_descriptor() {
    let mut fx = DirectPlacedSrv::new(2);
    let buf_desc = buffer_desc(1024);
    let mut valid_srv = placed_srv_desc(
        0,
        D3D12_SRV_DIMENSION_BUFFER,
        DEFAULT_MAPPING,
        (0, 16, 16),
        0x0000_0B00_0000_0000,
    );
    let s0 = fx.slot_cpu(0);
    fx.dt.ok_live(
        fx.dev,
        70,
        &[
            ptr_u64(&raw const buf_desc),
            ptr_u64(&raw const valid_srv),
            s0,
        ],
    );
    assert!(fx.tracked(0).is_some());

    valid_srv.gpu_va = 0;
    fx.dt.ok_live(
        fx.dev,
        70,
        &[
            ptr_u64(&raw const buf_desc),
            ptr_u64(&raw const valid_srv),
            s0,
        ],
    );
    assert_eq!(fx.tracked(0), None);
    assert_eq!(
        decode_slot(&fx.heap_mem, 0),
        Some(DescriptorSlotState::Null)
    );
    fx.release();
}
