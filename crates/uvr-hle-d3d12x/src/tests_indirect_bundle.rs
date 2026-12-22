// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::PrimitiveTopology;
use uvr_runtime_core::CreatedComObject;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandSignatureDesc, D3D12IndirectArgumentDescRaw,
};
use crate::device_queues::tests::indirect_buffer_desc;
use crate::error::HRESULT_S_OK;
use crate::pso_abi::{D3D12GraphicsPipelineStateDescRaw, D3D12PipelineStateStreamDescRaw};
use crate::state::{RecordedCmdOp, RecordedIndirectTarget};
use crate::tests::direct::DirectTables;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, push_stream_shader};
use crate::tests::render_present_tests::tex2d_desc;
use crate::tests::{make_proxy, ptr_u64};

struct BundleDirectFixture {
    dt: DirectTables,
    rtv0: u64,
    gfx_pso: CreatedComObject,
    draw_sig: CreatedComObject,
    arg_buf: CreatedComObject,
    cmd: CreatedComObject,
    bundle: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn create_direct_cmd_list(
    dt: &mut DirectTables,
    dev: CreatedComObject,
    list_type: u64,
    pso: CreatedComObject,
) -> (CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let alloc = dt.create_com_obj(dev, 9, &[list_type, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let list = dt.create_com_obj(
        dev,
        12,
        &[
            0,
            list_type,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (alloc, list)
}

fn setup_bundle_fixture() -> BundleDirectFixture {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let (rtv_heap, rtv0, _) = dt.create_heap(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0);
    let rt = dt.committed_resource(
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    dt.ok_slot(dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv0]);

    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"bundle_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = dt.create_com_obj(
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let ms = make_dummy_dxbc(&[(b"SHEX", b"bundle_ms")]);
    let ps = make_dummy_dxbc(&[(b"SHEX", b"bundle_ps")]);
    let mut stream = Vec::new();
    push_stream_shader(&mut stream, 25, &ms);
    push_stream_shader(&mut stream, 2, &ps);
    let mesh_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: u64::try_from(stream.len()).unwrap_or(0),
        stream_ptr: ptr_u64(stream.as_ptr()),
    };
    let mesh_pso = dt.create_com_obj(
        dev,
        47,
        &[ptr_u64(&raw const mesh_desc), 0, ptr_u64(&raw mut out)],
    );
    let arg = [D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        data: [0; 3],
    }];
    let sig_desc = D3D12CommandSignatureDesc {
        byte_stride: 16,
        num_argument_descs: 1,
        argument_descs_ptr: ptr_u64(arg.as_ptr()),
        node_mask: 1,
    };
    let draw_sig = dt.create_com_obj(
        dev,
        41,
        &[ptr_u64(&raw const sig_desc), 0, 0, ptr_u64(&raw mut out)],
    );
    let arg_buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_UPLOAD, &indirect_buffer_desc(512));
    let (alloc, cmd) = create_direct_cmd_list(&mut dt, dev, 0, gfx_pso);
    let (bundle_alloc, bundle) = create_direct_cmd_list(&mut dt, dev, 1, mesh_pso);
    BundleDirectFixture {
        dt,
        rtv0,
        gfx_pso,
        draw_sig,
        arg_buf,
        cmd,
        bundle,
        owned: vec![
            bundle,
            bundle_alloc,
            cmd,
            alloc,
            arg_buf,
            draw_sig,
            mesh_pso,
            gfx_pso,
            rt,
            rtv_heap,
            dev,
        ],
    }
}

#[test]
fn bundle_inherits_caller_state_into_mesh_and_indirect() {
    let mut fx = setup_bundle_fixture();
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, fx.gfx_pso.handle);
    let sig_p = make_proxy(ComInterfaceId::D3D12CommandSignature, fx.draw_sig.handle);
    let arg_p = make_proxy(ComInterfaceId::D3D12Resource, fx.arg_buf.handle);
    fx.dt.ok_slot(fx.bundle, 129, &[2, 3, 1]);
    fx.dt.ok_slot(fx.bundle, 25, &[ptr_u64(&raw const gfx_p)]);
    fx.dt.ok_slot(
        fx.bundle,
        61,
        &[
            ptr_u64(&raw const sig_p),
            1,
            ptr_u64(&raw const arg_p),
            0,
            0,
            0,
        ],
    );
    fx.dt.ok_slot(fx.bundle, 9, &[]);

    fx.dt
        .ok_slot(fx.cmd, 50, &[1, ptr_u64(&raw const fx.rtv0), 0, 0]);
    fx.dt.ok_slot(fx.cmd, 20, &[4]);
    let bundle_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.bundle.handle);
    let res = fx.dt.invoke_com(
        fx.cmd.iface_id,
        fx.cmd.handle,
        27,
        &[ptr_u64(&raw const bundle_p)],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);

    let Some(cmd_state) = fx.dt.tables.command_lists.get(&fx.cmd.handle) else {
        panic!("missing cmdlist");
    };
    assert_eq!(cmd_state.recorded_ops.len(), 2);
    let RecordedCmdOp::DispatchMesh { state: mesh_st, .. } = &cmd_state.recorded_ops[0] else {
        panic!("expected DispatchMesh");
    };
    assert_eq!(mesh_st.rtv_resources.len(), 1);
    assert_eq!(
        mesh_st.variant.primitive_topology,
        PrimitiveTopology::Undefined
    );
    let RecordedCmdOp::ExecuteIndirect(ind) = &cmd_state.recorded_ops[1] else {
        panic!("expected ExecuteIndirect");
    };
    let RecordedIndirectTarget::Graphics(gfx_st) = &ind.target else {
        panic!("expected Graphics indirect target");
    };
    assert_eq!(gfx_st.rtv_resources.len(), 1);
    assert_eq!(
        gfx_st.variant.primitive_topology,
        PrimitiveTopology::TriangleList
    );

    for obj in fx.owned {
        fx.dt.release_com(obj.iface_id, obj.handle);
    }
}
