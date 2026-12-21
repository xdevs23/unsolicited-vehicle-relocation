// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DESCRIPTOR_BINDING_PARAM_STRIDE, DescriptorResourceRef, GraphicsBackendConsumer,
    PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer, RootArgumentKind,
    RootArgumentLayout, SamplerAddressMode, SamplerDesc, SamplerFilter,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::root_sig_invalidation_tests::stub::TableLimitsResolverFactory;
use super::table_binding_tests::{
    buf_write, create_valid_rs, make_sampler_desc, range, submitted_binds,
};
use super::{buf, create_cbv, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12StaticSamplerDescRaw, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    RootParameterKind, RootParameterModel, RootSignatureModel, RootSignatureVersion,
};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::bytecode_ref;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

fn static_sampler(shader_register: u32) -> D3D12StaticSamplerDescRaw {
    D3D12StaticSamplerDescRaw {
        filter: 0,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 1.0f32.to_bits(),
        shader_register,
        register_space: 0,
        shader_visibility: 0,
    }
}

#[test]
fn static_samplers_and_sampler_tables_do_not_collide_in_set_2() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);

    let (samp_heap, samp_host_base, samp_shader_base) = heap(
        &m,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    let linear = make_sampler_desc(0x15, 1);
    ok_slot(&m, dev, 22, &[ptr_u64(&raw const linear), samp_host_base]);
    ok_slot(
        &m,
        dev,
        22,
        &[ptr_u64(&raw const linear), samp_host_base + inc],
    );

    let rs_model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![range(
                D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                2,
                0,
            )]),
        }],
        static_samplers: vec![static_sampler(2)],
        flags: 0,
    };
    let rs = create_valid_rs(&m, dev, &rs_model);
    let root_sig_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const root_sig_proxy)]);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, samp_shader_base]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    let bindings: Vec<(u32, SamplerFilter, SamplerAddressMode)> = binds[0]
        .writes
        .iter()
        .filter_map(|w| match w.resource {
            DescriptorResourceRef::Sampler(SamplerDesc {
                mag_filter,
                address_u,
                ..
            }) if w.set == 2 => Some((w.binding, mag_filter, address_u)),
            _ => None,
        })
        .collect();
    assert_eq!(
        bindings,
        vec![
            (3, SamplerFilter::Linear, SamplerAddressMode::Repeat),
            (
                3 + DESCRIPTOR_BINDING_PARAM_STRIDE,
                SamplerFilter::Linear,
                SamplerAddressMode::Repeat
            ),
            (2, SamplerFilter::Nearest, SamplerAddressMode::ClampToEdge),
        ]
    );

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, rs, samp_heap, rtv_heap, rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn multiple_unbounded_tables_per_namespace_succeed_without_collision() {
    let dup_res = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(0, u32::MAX, 0)]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(1, u32::MAX, 0)]),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(res_layout) = dup_res.to_root_argument_layout() else {
        panic!("multiple unbounded resource tables must succeed");
    };
    assert_eq!(res_layout.table_binding(0, 0), Some(0));
    assert_eq!(res_layout.table_binding(1, 0), Some(1));
    assert_eq!(
        res_layout.table_binding(0, 5),
        Some(5 * DESCRIPTOR_BINDING_PARAM_STRIDE)
    );
    assert_eq!(
        res_layout.table_binding(1, 5),
        Some(5 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1)
    );

    let dup_samp = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    u32::MAX,
                    0,
                )]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    u32::MAX,
                    0,
                )]),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(samp_layout) = dup_samp.to_root_argument_layout() else {
        panic!("multiple unbounded sampler tables must succeed");
    };
    assert_eq!(samp_layout.table_binding(0, 0), Some(0));
    assert_eq!(samp_layout.table_binding(1, 0), Some(1));
    assert_eq!(
        samp_layout.table_binding(1, 2),
        Some(2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1)
    );

    let (m, _mock, dev) = setup_mock();
    let rs_res = create_valid_rs(&m, dev, &dup_res);
    let rs_samp = create_valid_rs(&m, dev, &dup_samp);
    m.release_com(rs_samp.iface_id, rs_samp.handle);
    m.release_com(rs_res.iface_id, rs_res.handle);
    m.release_com(dev.iface_id, dev.handle);
}

#[test]
fn table_slot_limits_allow_slots_beyond_declared_count_and_skip_unused_table() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let m = D3D12XModule::new();
    m.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    m.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    m.attach_pipeline_resolver_factory(Arc::new(TableLimitsResolverFactory {
        descriptor_slots: None,
        table_limits: Some(vec![(0, 3)]),
    }));
    let dev = create_device_with_iid(&m, IID_ID3D12DEVICE);
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);

    let bufs: Vec<CreatedComObject> = (0..6)
        .map(|_| buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 512, 0))
        .collect();
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (sv_heap, cpu_base, gpu_base) = heap(
        &m,
        dev,
        heap_ty,
        6,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(heap_ty));
    for (idx, item) in bufs.iter().enumerate() {
        create_cbv(
            &m,
            dev,
            *item,
            0,
            256,
            cpu_base + u64::try_from(idx).unwrap_or(0) * inc,
        );
    }

    let rs_model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(2, 1, 0)]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(2, 2, 0)]),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let rs = create_valid_rs(&m, dev, &rs_model);
    let root_sig_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const root_sig_proxy)]);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, gpu_base]);
    ok_slot(&m, cmd, 36, &[1, gpu_base + 4 * inc]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![
            buf_write(&m, 0, bufs[0].handle, 256),
            buf_write(&m, DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[1].handle, 256),
            buf_write(&m, 2 * DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[2].handle, 256),
        ]
    );

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, rs, sv_heap, rtv_heap, rt,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
    for obj in bufs {
        m.release_com(obj.iface_id, obj.handle);
    }
    m.release_com(dev.iface_id, dev.handle);
}

fn create_embedded_rts0_pso(
    m: &crate::D3D12XModule,
    dev: CreatedComObject,
    embedded_blob: &[u8],
) -> CreatedComObject {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = 28;
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(embedded_blob),
        num_render_targets: 1,
        rtv_formats,
        sample_desc: crate::abi::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut pso_out = 0u64;
    create_com_obj(
        m,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut pso_out)],
    )
}

fn two_cbv_table_rs(first: u32, second: u32) -> RootSignatureModel {
    RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(2, first, 0)]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(2, second, 0)]),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    }
}

fn assert_direct_embedded_rts0_layout(embedded_blob: &[u8]) {
    let mut dt = DirectTables::new();
    let dt_dev = dt.create_device(None, None);
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = 28;
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(embedded_blob),
        num_render_targets: 1,
        rtv_formats,
        sample_desc: crate::abi::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let dt_pso = dt.create_com_obj(
        dt_dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let Some(pso_state) = dt.tables.pipeline_states.get(&dt_pso.handle) else {
        panic!("missing created PSO");
    };
    assert_eq!(
        pso_state.descriptor.root_argument_layout,
        Some(RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: false,
            },
        ]))
    );
}

#[test]
fn pso_without_root_signature_uses_embedded_rts0_consistently_with_runtime() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);

    let Ok(embedded_blob) = two_cbv_table_rs(2, 2).serialize_dxbc() else {
        panic!("embedded RTS0 serialize failed");
    };
    assert_direct_embedded_rts0_layout(&embedded_blob);
    let embedded_pso = create_embedded_rts0_pso(&m, dev, &embedded_blob);

    let cmd_rs = create_valid_rs(&m, dev, &two_cbv_table_rs(1, 2));
    let cmd_rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, cmd_rs.handle);

    let bufs: Vec<CreatedComObject> = (0..4)
        .map(|_| buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 512, 0))
        .collect();
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (sv_heap, cpu_base, gpu_base) = heap(
        &m,
        dev,
        heap_ty,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(heap_ty));
    for (idx, item) in bufs.iter().enumerate() {
        create_cbv(
            &m,
            dev,
            *item,
            0,
            256,
            cpu_base + u64::try_from(idx).unwrap_or(0) * inc,
        );
    }

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    let embedded_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, embedded_pso.handle);
    ok_slot(&m, cmd, 25, &[ptr_u64(&raw const embedded_pso_proxy)]);
    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const cmd_rs_proxy)]);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, gpu_base]);
    ok_slot(&m, cmd, 36, &[1, gpu_base + 2 * inc]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![
            buf_write(&m, 0, bufs[0].handle, 256),
            buf_write(&m, DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[1].handle, 256),
            buf_write(&m, 1, bufs[2].handle, 256),
            buf_write(&m, DESCRIPTOR_BINDING_PARAM_STRIDE + 1, bufs[3].handle, 256),
        ]
    );

    for obj in [
        cmd,
        alloc,
        queue,
        comp_pso,
        gfx_pso,
        embedded_pso,
        cmd_rs,
        sv_heap,
        rtv_heap,
        rt,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
    for obj in bufs {
        m.release_com(obj.iface_id, obj.handle);
    }
    m.release_com(dev.iface_id, dev.handle);
}
