// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::PrimitiveTopology;
use uvr_runtime_core::ComDispatcher;

use crate::abi::D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
use crate::device_queues::tests::create_action_cmd_sig;
use crate::error::HRESULT_S_OK;
use crate::queue_ops::indirect::tests::{exec_indirect, release_scene, setup_scene};
use crate::state::{RecordedCmdOp, RecordedIndirectTarget};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

#[test]
fn bundle_inherits_caller_state_into_mesh_and_indirect() {
    let mut scene = setup_scene();
    let draw_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        16,
    );
    let mut out = 0u64;
    let bundle_alloc = create_com_obj(&scene.module, scene.dev, 9, &[1, 0, ptr_u64(&raw mut out)]);
    let bundle_alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, bundle_alloc.handle);
    let mesh_p = make_proxy(ComInterfaceId::D3D12PipelineState, scene.mesh_pso.handle);
    let bundle = create_com_obj(
        &scene.module,
        scene.dev,
        12,
        &[
            0,
            1,
            ptr_u64(&raw const bundle_alloc_p),
            ptr_u64(&raw const mesh_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    scene.owned.extend([draw_sig, bundle, bundle_alloc]);

    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, scene.gfx_pso.handle);
    ok_slot(&scene.module, bundle, 83, &[2, 3, 1]);
    ok_slot(&scene.module, bundle, 25, &[ptr_u64(&raw const gfx_p)]);
    exec_indirect(&scene.module, bundle, draw_sig, 1, scene.arg_buf, 0, None);
    ok_slot(&scene.module, bundle, 9, &[]);

    let rtv0 = scene.rtv0;
    ok_slot(
        &scene.module,
        scene.cmd,
        50,
        &[1, ptr_u64(&raw const rtv0), 0, 0],
    );
    ok_slot(&scene.module, scene.cmd, 20, &[4]);
    let bundle_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    let res = scene.module.invoke_com(
        scene.cmd.iface_id,
        scene.cmd.handle,
        27,
        &[ptr_u64(&raw const bundle_p)],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);

    {
        let Ok(tables) = scene.module.inner.lock_tables() else {
            panic!("tables poisoned");
        };
        let Some(cmd) = tables.command_lists.get(&scene.cmd.handle) else {
            panic!("missing cmdlist");
        };
        assert_eq!(cmd.recorded_ops.len(), 2);
        let RecordedCmdOp::DispatchMesh { state: mesh_st, .. } = &cmd.recorded_ops[0] else {
            panic!("expected DispatchMesh");
        };
        assert_eq!(mesh_st.rtv_resources.len(), 1);
        assert_eq!(
            mesh_st.variant.primitive_topology,
            PrimitiveTopology::Undefined
        );
        let RecordedCmdOp::ExecuteIndirect(ind) = &cmd.recorded_ops[1] else {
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
    }
    release_scene(scene);
}
