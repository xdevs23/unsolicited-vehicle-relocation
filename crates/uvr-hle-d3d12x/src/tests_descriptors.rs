// SPDX-License-Identifier: MIT

#[path = "tests_descriptor_mem.rs"]
mod guest_mem_tests;
#[path = "tests_root_sig_invalidation.rs"]
mod root_sig_invalidation_tests;
#[path = "tests_descriptor_tables_edge.rs"]
mod table_binding_edge_tests;
#[path = "tests_descriptor_tables.rs"]
mod table_binding_tests;
#[path = "tests_descriptor_vsharp.rs"]
mod vsharp_descriptor_tests;

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, DescriptorBindingWrite, DescriptorResourceRef,
    GraphicsBackendConsumer, ImageHandle, ImageUsageFlags, PipelineResolverFactoryConsumer,
    PresentSurfaceProviderConsumer, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12CommandQueueDesc, D3D12ConstantBufferViewDesc,
    D3D12ResourceDesc, DxgiSampleDesc, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_buffer_element::raw_element;
use crate::tests_root_uma_and_upgrade::create_heap as heap;

fn buf_desc(size: u64, flags: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags,
        ..D3D12ResourceDesc::default()
    }
}

fn buf(
    m: &D3D12XModule,
    dev: CreatedComObject,
    heap: u32,
    size: u64,
    flags: u32,
) -> CreatedComObject {
    committed_resource(m, dev, heap, &buf_desc(size, flags))
}

fn tex(m: &D3D12XModule, dev: CreatedComObject, dim: u32, flags: u32) -> CreatedComObject {
    let desc = tex2d_desc(u64::from(dim), dim, 28, flags);
    committed_resource(m, dev, D3D12_HEAP_TYPE_DEFAULT, &desc)
}

fn setup_mock() -> (D3D12XModule, MockGpuHandle, CreatedComObject) {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    (module, mock, dev)
}

fn create_cbv(
    m: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    off: u64,
    size: u32,
    dst: u64,
) {
    let va = m.invoke_com(res.iface_id, res.handle, 11, &[]).return_value;
    let desc = D3D12ConstantBufferViewDesc {
        buffer_location: va + off,
        size_in_bytes: size,
        pad0: 0,
    };
    ok_slot(m, dev, 17, &[ptr_u64(&raw const desc), dst]);
}

fn create_view(
    m: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    dst: u64,
    uav: bool,
) {
    let p = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
    let (slot, args): (u16, &[u64]) = if uav {
        (19, &[ptr_u64(&raw const p), 0, 0, dst])
    } else {
        (18, &[ptr_u64(&raw const p), 0, dst])
    };
    ok_slot(m, dev, slot, args);
}

fn assert_copied_views(
    dt: &DirectTables,
    dev_h: u64,
    handles: (u64, u64, u64),
    bases: (u64, u64),
    inc: u64,
) {
    let (cb_h, rw_h, tex_h) = handles;
    let (stage_cpu, visible_cpu) = bases;
    let Some(rw_size) = dt.tables.resources.get(&rw_h).map(|r| r.byte_size) else {
        panic!("missing rw_buf resource");
    };
    let Some(dev_state) = dt.tables.devices.get(&dev_h) else {
        panic!("missing device state");
    };
    let expected = [
        CbvSrvUavDescriptor::Buffer {
            resource_handle: cb_h,
            offset: 256,
            size: 512,
            is_uav: false,
            element: raw_element(0),
        },
        CbvSrvUavDescriptor::Image {
            resource_handle: tex_h,
            access: ImageDescriptorAccess::Srv,
            view: None,
        },
        CbvSrvUavDescriptor::Buffer {
            resource_handle: rw_h,
            offset: 0,
            size: rw_size,
            is_uav: false,
            element: raw_element(0),
        },
        CbvSrvUavDescriptor::Image {
            resource_handle: tex_h,
            access: ImageDescriptorAccess::Uav,
            view: None,
        },
        CbvSrvUavDescriptor::Buffer {
            resource_handle: rw_h,
            offset: 0,
            size: rw_size,
            is_uav: true,
            element: raw_element(0),
        },
    ];
    for (idx, exp) in expected.iter().enumerate() {
        let off = u64::try_from(idx).unwrap_or(0) * inc;
        assert_eq!(
            dev_state.cbv_srv_uav_views.get(&(stage_cpu + off)),
            Some(exp)
        );
        assert_eq!(
            dev_state.cbv_srv_uav_views.get(&(visible_cpu + inc + off)),
            Some(exp)
        );
    }
    assert_eq!(
        dev_state.cbv_srv_uav_views.get(&(visible_cpu + 6 * inc)),
        Some(&expected[1])
    );
}

#[test]
fn cbv_srv_uav_views_and_copy_descriptors_track_and_prune_entries() {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let uav_flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let cb_buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(4096, 0));
    let rw_buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc(2048, uav_flag));
    let img = dt.committed_resource(
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, uav_flag),
    );
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (stage_heap, stage_cpu, _) = dt.create_heap(dev, heap_ty, 8, 0);
    let (sv_heap, visible_cpu, _) =
        dt.create_heap(dev, heap_ty, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
    let inc = u64::from(descriptor_increment_size(heap_ty));
    let cb_va = dt
        .invoke_com(cb_buf.iface_id, cb_buf.handle, 11, &[])
        .return_value;
    let cbv = D3D12ConstantBufferViewDesc {
        buffer_location: cb_va + 256,
        size_in_bytes: 512,
        pad0: 0,
    };
    dt.ok_slot(dev, 17, &[ptr_u64(&raw const cbv), stage_cpu]);
    let img_p = make_proxy(ComInterfaceId::D3D12Resource, img.handle);
    let rw_p = make_proxy(ComInterfaceId::D3D12Resource, rw_buf.handle);
    for (slot, args) in [
        (18u16, vec![ptr_u64(&raw const img_p), 0, stage_cpu + inc]),
        (18, vec![ptr_u64(&raw const rw_p), 0, stage_cpu + 2 * inc]),
        (
            19,
            vec![ptr_u64(&raw const img_p), 0, 0, stage_cpu + 3 * inc],
        ),
        (
            19,
            vec![ptr_u64(&raw const rw_p), 0, 0, stage_cpu + 4 * inc],
        ),
        (
            24,
            vec![5, visible_cpu + inc, stage_cpu, u64::from(heap_ty)],
        ),
    ] {
        dt.ok_slot(dev, slot, &args);
    }
    let dst_s = [visible_cpu + 6 * inc];
    let src_s = [stage_cpu + inc];
    let sz = [1u32];
    dt.ok_slot(
        dev,
        23,
        &[
            1,
            ptr_u64(dst_s.as_ptr()),
            ptr_u64(sz.as_ptr()),
            1,
            ptr_u64(src_s.as_ptr()),
            ptr_u64(sz.as_ptr()),
            u64::from(heap_ty),
        ],
    );

    assert_copied_views(
        &dt,
        dev.handle,
        (cb_buf.handle, rw_buf.handle, img.handle),
        (stage_cpu, visible_cpu),
        inc,
    );

    dt.release_com(stage_heap.iface_id, stage_heap.handle);
    let Some(dev_state) = dt.tables.devices.get(&dev.handle) else {
        panic!("missing device state");
    };
    assert!(!dev_state.cbv_srv_uav_views.contains_key(&stage_cpu));
    assert!(
        dev_state
            .cbv_srv_uav_views
            .contains_key(&(visible_cpu + inc))
    );
    for obj in [sv_heap, img, rw_buf, cb_buf, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

fn create_exec_objects(m: &D3D12XModule, dev: CreatedComObject) -> [CreatedComObject; 5] {
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"table_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx = create_com_obj(
        m,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let cs = make_dummy_dxbc(&[(b"SHEX", b"table_cs")]);
    let cs_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let comp = create_com_obj(
        m,
        dev,
        11,
        &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        m,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(m, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx.handle);
    let cmd = create_com_obj(
        m,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const gfx_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    [gfx, comp, queue, alloc, cmd]
}

fn assert_table_bind_ops(
    mock: &MockGpuHandle,
    cb: BufferHandle,
    srv_buf: (BufferHandle, u64),
    srv_tex: ImageHandle,
    uav_tex: ImageHandle,
) {
    let snap = mock.snapshot();
    let binds: Vec<&BindDescriptorsOp> = snap
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(binds.len(), 3);
    assert!(!binds[0].is_compute);
    let srv_img = DescriptorResourceRef::Image {
        image: srv_tex,
        view: None,
    };
    assert_eq!(
        binds[0].writes,
        vec![
            DescriptorBindingWrite {
                set: 0,
                binding: 0,
                resource: DescriptorResourceRef::Buffer {
                    buffer: cb,
                    offset: 256,
                    range: 512,
                },
            },
            DescriptorBindingWrite {
                set: 1,
                binding: 1,
                resource: srv_img
            },
            DescriptorBindingWrite {
                set: 1,
                binding: 0,
                resource: srv_img
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 1,
                resource: DescriptorResourceRef::Buffer {
                    buffer: srv_buf.0,
                    offset: 0,
                    range: srv_buf.1,
                },
            },
        ]
    );
    assert!(binds[1].is_compute);
    assert_eq!(
        binds[1].writes,
        vec![DescriptorBindingWrite {
            set: 3,
            binding: 0,
            resource: DescriptorResourceRef::Image {
                image: uav_tex,
                view: None,
            },
        }]
    );
    assert!(!binds[2].is_compute);
    assert_eq!(binds[2].writes, Vec::new());
}

#[test]
fn root_descriptor_tables_emit_bind_descriptors_and_reset_clears_tables() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srv_tex = tex(&m, dev, 32, 0);
    let uav_tex = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let cb_buf = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let srv_buf = buf(&m, dev, D3D12_HEAP_TYPE_DEFAULT, 1024, 0);

    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (sv_heap, cpu_base, gpu_base) = heap(
        &m,
        dev,
        heap_ty,
        8,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(heap_ty));

    create_cbv(&m, dev, cb_buf, 256, 512, cpu_base);
    create_view(&m, dev, srv_tex, cpu_base + inc, false);
    create_view(&m, dev, srv_tex, cpu_base + 3 * inc, false);
    create_view(&m, dev, srv_buf, cpu_base + 4 * inc, false);
    create_view(&m, dev, uav_tex, cpu_base + 6 * inc, true);

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];

    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, gpu_base]);
    ok_slot(&m, cmd, 36, &[2, gpu_base + 3 * inc]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 25, &[ptr_u64(&raw const comp_p)]);
    ok_slot(&m, cmd, 35, &[0, gpu_base]);
    ok_slot(&m, cmd, 35, &[0, gpu_base + 6 * inc]);
    ok_slot(&m, cmd, 14, &[1, 1, 1]);
    ok_slot(&m, cmd, 9, &[]);
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    ok_slot(
        &m,
        cmd,
        10,
        &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const gfx_p)],
    );
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let (Ok((_, Some(cb_gpu))), Ok((_, Some(sb_gpu)))) = (
        m.inner.tables.get_resource_buffer(cb_buf.handle),
        m.inner.tables.get_resource_buffer(srv_buf.handle),
    ) else {
        panic!("missing cb_buf or srv_buf");
    };
    let snap = mock.snapshot();
    let srv_tex_gpu = snap.created_image_usages.iter().find_map(|&(h, u)| {
        (!u.contains(ImageUsageFlags::COLOR_ATTACHMENT) && !u.contains(ImageUsageFlags::STORAGE))
            .then_some(h)
    });
    let uav_tex_gpu = snap
        .created_image_usages
        .iter()
        .find_map(|&(h, u)| u.contains(ImageUsageFlags::STORAGE).then_some(h));
    let (Some(srv_tex_gpu), Some(uav_tex_gpu)) = (srv_tex_gpu, uav_tex_gpu) else {
        panic!("missing srv_tex or uav_tex");
    };
    assert_table_bind_ops(&mock, cb_gpu, (sb_gpu, 1024), srv_tex_gpu, uav_tex_gpu);

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, sv_heap, rtv_heap, srv_buf, cb_buf, uav_tex, srv_tex,
        rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}
