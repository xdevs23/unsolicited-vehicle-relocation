// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, DESCRIPTOR_BINDING_PARAM_STRIDE, DescriptorBindingWrite,
    DescriptorResourceRef, RecordedGpuOp, RootArgumentKind, RootArgumentLayout, SamplerAddressMode,
    SamplerDesc, SamplerFilter,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::{buf, create_cbv, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12SamplerDesc, descriptor_increment_size,
};
use crate::error::{HRESULT_E_INVALIDARG, RootSigErrorKind};
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};

pub(super) fn create_rs_from_model(
    m: &D3D12XModule,
    dev: CreatedComObject,
    model: &RootSignatureModel,
) -> (u64, Option<CreatedComObject>) {
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out = 0u64;
    let res = m.invoke_com(
        dev.iface_id,
        dev.handle,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (res.return_value, res.created_object)
}

pub(super) fn create_valid_rs(
    m: &D3D12XModule,
    dev: CreatedComObject,
    model: &RootSignatureModel,
) -> CreatedComObject {
    let (hr, obj) = create_rs_from_model(m, dev, model);
    assert_eq!(hr, 0);
    let Some(rs) = obj else {
        panic!("expected root signature object");
    };
    rs
}

pub(super) fn range(range_type: u32, num_descriptors: u32, offset: u32) -> DescriptorRangeModel {
    DescriptorRangeModel {
        range_type,
        num_descriptors,
        base_shader_register: 0,
        register_space: 0,
        flags: 0,
        offset_in_descriptors_from_table_start: offset,
    }
}

fn gpu_buf(m: &D3D12XModule, res_handle: u64) -> BufferHandle {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(b) = t.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
        panic!("missing gpu buffer for {res_handle}");
    };
    b
}

pub(super) fn buf_write(
    m: &D3D12XModule,
    binding: u32,
    res_handle: u64,
    range: u64,
) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set: 0,
        binding,
        resource: DescriptorResourceRef::Buffer {
            buffer: gpu_buf(m, res_handle),
            offset: 0,
            range,
        },
    }
}

pub(super) fn submitted_binds(mock: &Arc<Mutex<MockGpuState>>) -> Vec<BindDescriptorsOp> {
    let Ok(g) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    g.submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn root_sig_to_root_argument_layout_handles_ranges_unbounded_and_rejects_mixed_classes() {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![
                    range(0, 3, u32::MAX),
                    range(2, 2, u32::MAX),
                ]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    4,
                    0,
                )]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(0, u32::MAX, 0)]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(Vec::new()),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    assert_eq!(
        model.to_root_argument_layout(),
        Ok(RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(5),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(4),
                is_sampler: true,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(0),
                is_sampler: false,
            },
        ]))
    );

    let mixed = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![
                range(0, 2, 0),
                range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 2),
            ]),
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    assert_eq!(
        mixed.to_root_argument_layout(),
        Err(RootSigErrorKind::MixedDescriptorTableRangeTypes)
    );

    let append_after_unbounded = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![
                range(0, u32::MAX, 0),
                range(0, 1, u32::MAX),
            ]),
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    assert_eq!(
        append_after_unbounded.to_root_argument_layout(),
        Err(RootSigErrorKind::SizeOverflow)
    );

    let (m, _mock, dev) = setup_mock();
    let (hr, obj) = create_rs_from_model(&m, dev, &mixed);
    assert_eq!(hr, HRESULT_E_INVALIDARG);
    assert!(obj.is_none());
    m.release_com(dev.iface_id, dev.handle);
}

#[test]
fn multi_table_and_root_cbv_bind_to_disjoint_offsets_without_table_overrun() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let bufs: Vec<CreatedComObject> = (0..9)
        .map(|_| buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 512, 0))
        .collect();
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (sv_heap, cpu_base, gpu_base) = heap(
        &m,
        dev,
        heap_ty,
        10,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(heap_ty));

    for (idx, item) in bufs.iter().enumerate().take(8) {
        let off = u64::try_from(idx).unwrap_or(0) * inc;
        create_cbv(&m, dev, *item, 0, 256, cpu_base + off);
    }
    let root_cbv_va = m
        .invoke_com(bufs[8].iface_id, bufs[8].handle, 11, &[])
        .return_value;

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
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 1,
                    flags: 0,
                },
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
    ok_slot(&m, cmd, 44, &[2, root_cbv_va]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    let expected = vec![
        buf_write(&m, 2, bufs[8].handle, 512),
        buf_write(&m, 0, bufs[0].handle, 256),
        buf_write(&m, DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[1].handle, 256),
        buf_write(&m, 2 * DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[2].handle, 256),
        buf_write(&m, 3 * DESCRIPTOR_BINDING_PARAM_STRIDE, bufs[3].handle, 256),
        buf_write(&m, 1, bufs[4].handle, 256),
        buf_write(&m, DESCRIPTOR_BINDING_PARAM_STRIDE + 1, bufs[5].handle, 256),
    ];
    assert_eq!(binds[0].writes, expected);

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

fn sampler_write(
    binding: u32,
    filter: SamplerFilter,
    address: SamplerAddressMode,
) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set: 2,
        binding,
        resource: DescriptorResourceRef::Sampler(SamplerDesc {
            mag_filter: filter,
            min_filter: filter,
            mipmap_mode: filter,
            address_u: address,
            address_v: address,
            address_w: address,
            mip_lod_bias_bits: 0.0f32.to_bits(),
            anisotropy_enable: false,
            max_anisotropy: 1,
            compare_op: None,
            min_lod_bits: 0.0f32.to_bits(),
            max_lod_bits: 1.0f32.to_bits(),
            border_color: uvr_gfx_core::SamplerBorderColor::TransparentBlack,
        }),
    }
}

pub(super) fn make_sampler_desc(filter: u32, address: u32) -> D3D12SamplerDesc {
    D3D12SamplerDesc {
        filter,
        address_u: address,
        address_v: address,
        address_w: address,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0; 4],
        min_lod: 0.0,
        max_lod: 1.0,
    }
}

#[test]
fn sampler_tables_and_resource_tables_use_independent_binding_namespaces() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);

    let cb = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 512, 0);
    let (res_heap, res_host_base, res_shader_base) = heap(
        &m,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    create_cbv(&m, dev, cb, 0, 256, res_host_base);

    let (samp_heap, samp_host_base, samp_shader_base) = heap(
        &m,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let samp_inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    let nearest = make_sampler_desc(0x0, 3);
    let linear = make_sampler_desc(0x15, 1);
    ok_slot(&m, dev, 22, &[ptr_u64(&raw const nearest), samp_host_base]);
    ok_slot(
        &m,
        dev,
        22,
        &[ptr_u64(&raw const linear), samp_host_base + 2 * samp_inc],
    );

    let rs_model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(2, 2, 0)]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    2,
                    0,
                )]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![range(
                    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                    2,
                    0,
                )]),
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
    ok_slot(&m, cmd, 36, &[0, res_shader_base]);
    ok_slot(&m, cmd, 36, &[1, samp_shader_base]);
    ok_slot(&m, cmd, 36, &[2, samp_shader_base + 2 * samp_inc]);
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
            buf_write(&m, 0, cb.handle, 256),
            sampler_write(1, SamplerFilter::Nearest, SamplerAddressMode::ClampToEdge),
            sampler_write(2, SamplerFilter::Linear, SamplerAddressMode::Repeat),
        ]
    );

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, rs, samp_heap, res_heap, rtv_heap, cb, rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn write_collector_deduplicates_sparse_high_bindings_without_shift_overflow() {
    use std::num::NonZeroU64;

    use crate::queue_ops_descriptors::WriteCollector;

    let mut collector = WriteCollector::with_capacity(4, false);
    let buf_res = DescriptorResourceRef::Buffer {
        buffer: BufferHandle::new(NonZeroU64::MIN),
        offset: 0,
        range: 256,
    };
    let samp_res = sampler_write(0, SamplerFilter::Linear, SamplerAddressMode::Repeat).resource;

    collector.push(0, 0, buf_res);
    collector.push(0, 0, buf_res);
    collector.push(0, 64, buf_res);
    collector.push(0, 128, buf_res);
    collector.push(0, 128, buf_res);
    collector.push(1, 11_840, buf_res);
    collector.push(1, 11_840, buf_res);
    collector.push(2, 134, samp_res);
    collector.push(4, 0, samp_res);
    collector.push(4, 0, samp_res);

    assert!(collector.contains(0, 0));
    assert!(collector.contains(0, 64));
    assert!(collector.contains(0, 128));
    assert!(collector.contains(1, 11_840));
    assert!(collector.contains(2, 134));
    assert!(collector.contains(4, 0));
    assert!(!collector.contains(0, 63));
    assert!(!collector.contains(0, 192));
    assert_eq!(
        collector
            .writes
            .iter()
            .map(|w| (w.set, w.binding))
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 64), (0, 128), (1, 11_840), (2, 134), (4, 0)]
    );
}
