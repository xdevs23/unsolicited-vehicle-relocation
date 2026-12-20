// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DESCRIPTOR_BINDING_PARAM_STRIDE, RecordedGpuOp};

use super::fx::{ScanHarness, create_root_sig, table_param};
use crate::abi::D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::state::RecordedCmdOp;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

#[test]
fn dispatch_pso_root_layout_takes_precedence_over_bound_root_signature() {
    let interleaved_limit = 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let mut h = ScanHarness::new(Some(interleaved_limit), Some(vec![(0, 2), (1, 1)]), false);

    let pso_rs = create_root_sig(
        &h.module,
        h.dev,
        vec![
            table_param(2, u32::MAX),
            table_param(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 2),
        ],
    );
    let bound_rs = create_root_sig(
        &h.module,
        h.dev,
        vec![
            table_param(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 2),
            table_param(2, u32::MAX),
        ],
    );

    let pso_rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, pso_rs.handle);
    let cs = make_dummy_dxbc(&[(b"SHEX", b"per_param_scan_cs")]);
    let cs_desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const pso_rs_proxy),
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let comp_pso = create_com_obj(
        &h.module,
        h.dev,
        11,
        &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out)],
    );

    let bufs = h.create_cbv_buffers(5);

    let comp_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    let bound_rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, bound_rs.handle);
    ok_slot(&h.module, h.cmd, 25, &[ptr_u64(&raw const comp_pso_proxy)]);
    ok_slot(&h.module, h.cmd, 33, &[ptr_u64(&raw const bound_rs_proxy)]);
    ok_slot(&h.module, h.cmd, 35, &[0, h.slot_gpu(0)]);
    ok_slot(&h.module, h.cmd, 35, &[1, h.slot_gpu(3)]);
    ok_slot(&h.module, h.cmd, 14, &[1, 1, 1]);

    {
        let Ok(tables) = h.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(cmd_state) = tables.command_lists.get(&h.cmd.handle) else {
            panic!("missing recorded command list");
        };
        let Some(RecordedCmdOp::Dispatch(dispatch)) = cmd_state.recorded_ops.last() else {
            panic!("expected recorded dispatch op");
        };
        let bindings = dispatch.root_bindings();
        assert_eq!(bindings.root_signature, Some(bound_rs.handle));
        assert!(bindings.pso_root_layout.is_some());
        let resolved =
            tables.resolve_root_argument_layout(bindings.root_signature, bindings.pso_root_layout);
        assert_eq!(resolved, bindings.pso_root_layout);
        assert_eq!(resolved.and_then(|l| l.table_is_sampler(0)), Some(false));
        assert_eq!(resolved.and_then(|l| l.table_is_sampler(1)), Some(true));
    }

    ok_slot(&h.module, h.cmd, 9, &[]);
    h.submit_cmd(false);

    assert!(h.gpu_buffer(bufs[0].handle).is_some());
    assert!(h.gpu_buffer(bufs[1].handle).is_some());
    assert!(h.gpu_buffer(bufs[2].handle).is_none());
    assert!(h.gpu_buffer(bufs[3].handle).is_none());
    assert!(h.gpu_buffer(bufs[4].handle).is_none());

    let dispatched = {
        let Ok(guard) = h.mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard
            .submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
    };
    assert!(dispatched);

    h.owned.extend(bufs);
    h.owned.push(comp_pso);
    h.owned.push(bound_rs);
    h.owned.push(pso_rs);
    h.release();
}

#[test]
fn root_layout_without_table_slot_limits_falls_back_to_declared_count() {
    let mut h = ScanHarness::with_root_params(
        Some(8),
        None,
        Some(vec![table_param(2, 2), table_param(2, 1)]),
    );
    let bufs = h.create_cbv_buffers(5);

    h.record_draw_and_submit(&[(0, h.slot_gpu(0)), (1, h.slot_gpu(3))], false);

    assert!(h.gpu_buffer(bufs[0].handle).is_some());
    assert!(h.gpu_buffer(bufs[1].handle).is_some());
    assert!(h.gpu_buffer(bufs[2].handle).is_none());
    assert!(h.gpu_buffer(bufs[3].handle).is_some());
    assert!(h.gpu_buffer(bufs[4].handle).is_none());

    h.owned.extend(bufs);
    h.release();
}
