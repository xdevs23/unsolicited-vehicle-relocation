// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingWrite, DescriptorResourceRef, RecordedGpuOp,
};
use uvr_runtime_core::ComDispatcher;

use super::{buf, create_cbv, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
};
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::state::{BoundRootView, RootViewSource};
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::pso_tests::create_test_root_sig;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use uvr_runtime_core::CreatedComObject;

fn create_table_root_sig(m: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                range_type: 2,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out_slot = 0u64;
    create_com_obj(
        m,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

struct ExpectedRootState<'a> {
    views: &'a [BoundRootView],
    tables: &'a [(u32, u64)],
    constants: &'a [u32],
}

fn assert_cmd_root_state(
    m: &D3D12XModule,
    cmd_h: u64,
    gfx: &ExpectedRootState<'_>,
    comp: &ExpectedRootState<'_>,
) {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(c) = t.command_lists.get(&cmd_h) else {
        panic!("missing cmdlist");
    };
    assert_eq!(c.graphics_root_views.as_slice(), gfx.views);
    assert_eq!(c.graphics_root_tables.as_slice(), gfx.tables);
    assert_eq!(c.graphics_root_constants.as_slice(), gfx.constants);
    assert_eq!(c.compute_root_views.as_slice(), comp.views);
    assert_eq!(c.compute_root_tables.as_slice(), comp.tables);
    assert_eq!(c.compute_root_constants.as_slice(), comp.constants);
}

fn submitted_binds(mock: &Arc<Mutex<MockGpuState>>) -> Vec<BindDescriptorsOp> {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.clone()),
            _ => None,
        })
        .collect()
}

fn assert_single_buffer_bind(m: &D3D12XModule, mock: &Arc<Mutex<MockGpuState>>, res_handle: u64) {
    let gpu_buf = {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(b) = t.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
            panic!("missing GPU buffer for resource {res_handle}");
        };
        b
    };
    let binds = submitted_binds(mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![DescriptorBindingWrite {
            set: 0,
            binding: 0,
            resource: DescriptorResourceRef::Buffer {
                buffer: gpu_buf,
                offset: 0,
                range: 256,
            },
        }]
    );
}

#[test]
fn switching_root_signature_clears_stale_bindings_and_same_rs_preserves_them() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let buf_a = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let buf_b = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let first_rs = create_test_root_sig(&m, dev);
    let second_rs = create_table_root_sig(&m, dev);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let (sv_heap, host_base, shader_base) = heap(
        &m,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    create_cbv(&m, dev, buf_b, 0, 256, host_base);
    let va_a = m
        .invoke_com(buf_a.iface_id, buf_a.handle, 11, &[])
        .return_value;

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    let first_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, first_rs.handle);
    let second_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, second_rs.handle);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 44, &[0, va_a]);
    ok_slot(&m, cmd, 36, &[1, shader_base]);
    ok_slot(&m, cmd, 38, &[0, 0x1122_3344, 0]);
    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 43, &[0, va_a]);
    ok_slot(&m, cmd, 35, &[1, shader_base]);
    ok_slot(&m, cmd, 37, &[0, 0x5566_7788, 0]);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const first_proxy)]);
    let view_a = BoundRootView {
        param_index: 0,
        source: RootViewSource::Resource {
            handle: buf_a.handle,
            offset: 0,
        },
    };
    let comp_bound = ExpectedRootState {
        views: &[view_a],
        tables: &[(1, shader_base)],
        constants: &[0x5566_7788],
    };
    let empty = ExpectedRootState {
        views: &[],
        tables: &[],
        constants: &[],
    };
    assert_cmd_root_state(
        &m,
        cmd.handle,
        &ExpectedRootState {
            views: &[view_a],
            tables: &[(1, shader_base)],
            constants: &[0x1122_3344],
        },
        &comp_bound,
    );

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const second_proxy)]);
    assert_cmd_root_state(&m, cmd.handle, &empty, &comp_bound);

    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, shader_base]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);

    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const second_proxy)]);
    assert_cmd_root_state(
        &m,
        cmd.handle,
        &ExpectedRootState {
            views: &[],
            tables: &[(0, shader_base)],
            constants: &[],
        },
        &empty,
    );

    ok_slot(&m, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    assert_single_buffer_bind(&m, &mock, buf_b.handle);

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, sv_heap, rtv_heap, second_rs, first_rs, buf_b, buf_a,
        rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}
