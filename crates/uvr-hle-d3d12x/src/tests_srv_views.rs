// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    ComponentSwizzle, DescriptorBindingWrite, DescriptorResourceRef, GraphicsBackendConsumer,
    ImageUsageFlags, ImageViewKind, ImageViewSpec, PipelineResolverFactoryConsumer, PixelFormat,
    RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12ResourceDesc, DxgiSampleDesc,
    descriptor_increment_size,
};
use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12ShaderResourceViewDescRaw,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

const DEFAULT_MAPPING: u32 = 0x1688;

pub(crate) struct DrawHarness {
    pub module: D3D12XModule,
    pub mock: MockGpuHandle,
    pub dev: CreatedComObject,
    rt: CreatedComObject,
    rtv_heap: CreatedComObject,
    pub rtv_cpu: u64,
    pub pso: CreatedComObject,
    pub queue: CreatedComObject,
    pub alloc: CreatedComObject,
    pub cmd: CreatedComObject,
}

impl DrawHarness {
    pub(crate) fn new(shader_tag: &[u8]) -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::new();
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

        let rt = committed_resource(
            &module,
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        );
        let mut out = 0u64;
        let rtv_desc = D3D12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 1,
        };
        let rtv_heap = create_com_obj(
            &module,
            dev,
            14,
            &[ptr_u64(&raw const rtv_desc), 0, ptr_u64(&raw mut out)],
        );
        let rtv_cpu = module
            .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
            .return_value;
        let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
        ok_slot(
            &module,
            dev,
            20,
            &[ptr_u64(&raw const rt_proxy), 0, rtv_cpu],
        );

        let vs = make_dummy_dxbc(&[(b"SHEX", shader_tag)]);
        let pso_desc = D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(&vs),
            primitive_topology_type: 3,
            num_render_targets: 1,
            ..D3D12GraphicsPipelineStateDescRaw::default()
        };
        let pso = create_com_obj(
            &module,
            dev,
            10,
            &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
        );
        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
        let cmd = create_com_obj(
            &module,
            dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_p),
                ptr_u64(&raw const pso_p),
                0,
                ptr_u64(&raw mut out),
            ],
        );
        Self {
            module,
            mock,
            dev,
            rt,
            rtv_heap,
            rtv_cpu,
            pso,
            queue,
            alloc,
            cmd,
        }
    }

    pub(crate) fn release(self) {
        for obj in [
            self.cmd,
            self.alloc,
            self.queue,
            self.pso,
            self.rtv_heap,
            self.rt,
            self.dev,
        ] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

pub(crate) fn create_live_cbv_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    count: u32,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: count,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let outcome = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback");
    };
    let Some(heap) = res.created_object else {
        panic!("expected CBV/SRV/UAV descriptor heap");
    };
    let host = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let shader = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    (heap, host, shader)
}

pub(crate) fn ok_live(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = module.invoke_com_with_context(
        obj.iface_id,
        obj.handle,
        slot,
        args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback on slot {slot}");
    };
    assert_eq!(res.return_value, HRESULT_S_OK);
}

fn encode_tsharp(gpu_va: u64, rsrc_type: u32, dst_sel: [u32; 4]) -> [u8; 32] {
    let addr256 = gpu_va >> 8;
    let w0 = u32::try_from(addr256 & 0xFFFF_FFFF).unwrap_or(0);
    let w1 = u32::try_from((addr256 >> 32) & 0xFF).unwrap_or(0);
    let w3 = (dst_sel[0] & 7)
        | ((dst_sel[1] & 7) << 3)
        | ((dst_sel[2] & 7) << 6)
        | ((dst_sel[3] & 7) << 9)
        | ((rsrc_type & 0xF) << 28);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[12..16].copy_from_slice(&w3.to_le_bytes());
    out
}

#[test]
fn decodes_raw_gfx10_tsharp_image_descriptors_and_rejects_buffers() {
    let img_va = 0x0000_2345_6789_0000u64;
    let raw_tsharp = encode_tsharp(img_va, 9, [1, 1, 1, 4]);
    let decoded = decode_raw_descriptor_bytes_with_va(raw_tsharp, |query| {
        assert_eq!(query.gpu_va, img_va);
        Some(ResolvedVaTarget {
            resource_handle: 55,
            offset: 0,
            byte_size: 0,
            is_image: true,
            resource_format: PixelFormat::Unknown,
        })
    });
    assert_eq!(
        decoded,
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 55,
            access: ImageDescriptorAccess::RawTSharp,
            view: Some(ImageViewSpec {
                format: PixelFormat::Unknown,
                swizzle: [
                    ComponentSwizzle::One,
                    ComponentSwizzle::One,
                    ComponentSwizzle::One,
                    ComponentSwizzle::R,
                ],
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 0,
                view_kind: None,
            }),
        }))
    );

    let identity_tsharp = encode_tsharp(img_va, 13, [4, 5, 6, 7]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(identity_tsharp, |_| Some(ResolvedVaTarget {
            resource_handle: 56,
            offset: 0,
            byte_size: 0,
            is_image: true,
            resource_format: PixelFormat::Unknown,
        })),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 56,
            access: ImageDescriptorAccess::RawTSharp,
            view: None,
        }))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(raw_tsharp, |_| Some(ResolvedVaTarget {
            resource_handle: 57,
            offset: 0,
            byte_size: 0,
            is_image: false,
            resource_format: PixelFormat::Unknown,
        })),
        None
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(encode_tsharp(img_va, 3, [4, 5, 6, 7]), |_| {
            Some(ResolvedVaTarget {
                resource_handle: 58,
                offset: 0,
                byte_size: 0,
                is_image: true,
                resource_format: PixelFormat::Unknown,
            })
        }),
        None
    );
}

fn create_srv_test_resources(
    h: &DrawHarness,
    src_host: u64,
    inc: u64,
) -> (CreatedComObject, CreatedComObject) {
    let tex_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 64,
        height: 64,
        depth_or_array_size: 4,
        mip_levels: 5,
        format: 27,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    };
    let tex = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let img_srv = D3D12ShaderResourceViewDescRaw {
        format: 29,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        shader_4_component_mapping: 5u32 | (5u32 << 3) | (5u32 << 6) | (1u32 << 12),
        pad0: 0,
        payload_u64: 1u64 | (3u64 << 32),
        payload_w2: 2,
        payload_w3: 2,
        payload_w4: 0,
        payload_w5: 0,
    };
    ok_live(
        &h.module,
        h.dev,
        18,
        &[
            ptr_u64(&raw const tex_proxy),
            ptr_u64(&raw const img_srv),
            src_host,
        ],
    );

    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096,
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
    let buf = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);
    let buf_proxy = make_proxy(ComInterfaceId::D3D12Resource, buf.handle);
    let buf_srv = D3D12ShaderResourceViewDescRaw {
        format: 0,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: DEFAULT_MAPPING,
        pad0: 0,
        payload_u64: 8,
        payload_w2: 16,
        payload_w3: 32,
        payload_w4: 0,
        payload_w5: 0,
    };
    ok_live(
        &h.module,
        h.dev,
        18,
        &[
            ptr_u64(&raw const buf_proxy),
            ptr_u64(&raw const buf_srv),
            src_host + inc,
        ],
    );
    (tex, buf)
}

fn assert_srv_copy_writes(h: &DrawHarness, buf: CreatedComObject) {
    let Ok((_, Some(gpu_buf))) = h.module.inner.tables.get_resource_buffer(buf.handle) else {
        panic!("missing gpu buffer");
    };
    let snap = h.mock.snapshot();
    let Some(&(gpu_img, _)) = snap
        .created_image_usages
        .iter()
        .find(|(_, u)| !u.contains(ImageUsageFlags::COLOR_ATTACHMENT))
    else {
        panic!("missing gpu image");
    };
    let writes: Vec<DescriptorBindingWrite> = snap
        .submitted_ops
        .into_iter()
        .find_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.writes),
            _ => None,
        })
        .unwrap_or_default();
    assert_eq!(
        writes,
        vec![
            DescriptorBindingWrite {
                set: 1,
                binding: 0,
                resource: DescriptorResourceRef::Image {
                    image: gpu_img,
                    view: Some(ImageViewSpec {
                        format: PixelFormat::Rgba8UnormSrgb,
                        swizzle: [
                            ComponentSwizzle::One,
                            ComponentSwizzle::One,
                            ComponentSwizzle::One,
                            ComponentSwizzle::R,
                        ],
                        base_mip: 1,
                        mip_count: 3,
                        base_layer: 2,
                        layer_count: 2,
                        view_kind: Some(ImageViewKind::Dim2DArray),
                    }),
                },
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 1,
                resource: DescriptorResourceRef::Buffer {
                    buffer: gpu_buf,
                    offset: 256,
                    range: 512,
                },
            },
        ]
    );
}

#[test]
fn create_srv_pdesc_preserves_format_swizzle_mip_slice_and_buffer_range_across_copy() {
    let h = DrawHarness::new(b"srv_view_vs");
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(32);
    let Ok(src_mem) = GuestBuffer::new_zeroed(4 * inc_usize) else {
        panic!("src cbv buf failed");
    };
    let Ok(dst_mem) = GuestBuffer::new_zeroed(4 * inc_usize) else {
        panic!("dst cbv buf failed");
    };
    let (src_heap, src_host, _) = create_live_cbv_heap(&h.module, h.dev, 4, &src_mem);
    let (dst_heap, dst_host, dst_shader) = create_live_cbv_heap(&h.module, h.dev, 4, &dst_mem);
    let (tex, buf) = create_srv_test_resources(&h, src_host, inc);
    ok_live(
        &h.module,
        h.dev,
        24,
        &[
            2,
            dst_host,
            src_host,
            u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
        ],
    );

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 36, &[0, dst_shader]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    assert_srv_copy_writes(&h, buf);

    for obj in [buf, tex, dst_heap, src_heap] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    h.release();
}
