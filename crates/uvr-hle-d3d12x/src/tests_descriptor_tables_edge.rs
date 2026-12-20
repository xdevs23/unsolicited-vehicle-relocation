// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    DescriptorResourceRef, PipelineHandle, RootArgumentKind, RootArgumentLayout,
    SamplerAddressMode, SamplerDesc, SamplerFilter,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::table_binding_tests::{
    buf_write, create_rs_from_model, create_valid_rs, make_sampler_desc, range, submitted_binds,
};
use super::{buf, create_cbv, create_exec_objects, heap, setup_mock, tex};
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12StaticSamplerDescRaw, descriptor_increment_size,
};
use crate::error::{HRESULT_E_INVALIDARG, RootSigErrorKind};
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    RootParameterKind, RootParameterModel, RootSignatureModel, RootSignatureVersion,
};
use crate::tests::pso_tests::bytecode_ref;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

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
            (4, SamplerFilter::Linear, SamplerAddressMode::Repeat),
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
fn create_root_signature_rejects_duplicate_unbounded_tables_per_namespace() {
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
    assert_eq!(
        dup_res.to_root_argument_layout(),
        Err(RootSigErrorKind::DuplicateUnboundedDescriptorTable)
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
    assert_eq!(
        dup_samp.to_root_argument_layout(),
        Err(RootSigErrorKind::DuplicateUnboundedDescriptorTable)
    );

    let one_each = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(0, u32::MAX, 0)]),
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

    let (m, _mock, dev) = setup_mock();
    let (hr_res, obj_res) = create_rs_from_model(&m, dev, &dup_res);
    assert_eq!(hr_res, HRESULT_E_INVALIDARG);
    assert!(obj_res.is_none());

    let (hr_samp, obj_samp) = create_rs_from_model(&m, dev, &dup_samp);
    assert_eq!(hr_samp, HRESULT_E_INVALIDARG);
    assert!(obj_samp.is_none());

    let valid_rs = create_valid_rs(&m, dev, &one_each);
    m.release_com(valid_rs.iface_id, valid_rs.handle);
    m.release_com(dev.iface_id, dev.handle);
}

#[test]
fn bounded_table_scan_is_clamped_to_resource_slot_limit_and_skips_unused_trailing_table() {
    let (m, mock, dev) = setup_mock();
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
                kind: RootParameterKind::DescriptorTable(vec![range(2, 4, 0)]),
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

    {
        let Ok(mut tables) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(dev_state) = tables.devices.get_mut(&dev.handle) else {
            panic!("missing device");
        };
        dev_state
            .pipeline_descriptor_slots
            .extend([(PipelineHandle::new(NonZeroU64::MIN), 2)]);
    }

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![
            buf_write(&m, 0, bufs[0].handle, 256),
            buf_write(&m, 1, bufs[1].handle, 256),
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
    let embedded_pso = create_embedded_rts0_pso(&m, dev, &embedded_blob);
    {
        let Ok(tables) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(pso_state) = tables.pipeline_states.get(&embedded_pso.handle) else {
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
            buf_write(&m, 1, bufs[1].handle, 256),
            buf_write(&m, 2, bufs[2].handle, 256),
            buf_write(&m, 3, bufs[3].handle, 256),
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
