// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use uvr_actor::reply_channel;
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::RecordedGpuOp;
use uvr_runtime_core::ComDispatcher;

use super::{
    collect_first_push_dwords, create_direct_cmd, create_rtv_heap, create_rtv_tex, ret,
    setup_draw_module,
};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_views::FenceAtomicState;
use crate::guids::{Guid, IID_ID3D12DEVICE};
use crate::state::{FenceState, PendingFenceSignal};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

#[test]
fn concurrent_free_threaded_object_slots_do_not_corrupt_recording() {
    let f = setup_draw_module();
    let (alloc, cmd) = create_direct_cmd(&f.module, f.dev);
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv_slot0],
    );

    let draws = 256u32;
    let (ready_tx, ready_rx) = reply_channel();
    let (go_tx, go_rx) = reply_channel();
    let guid = Guid::new(0x1122_3344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
    let dev_iid = IID_ID3D12DEVICE;
    let payload: [u8; 4] = [0xAA, 0xBB, 0xCC, 0xDD];
    let wide_name: [u16; 5] = [
        u16::from(b'T'),
        u16::from(b'E'),
        u16::from(b'S'),
        u16::from(b'T'),
        0,
    ];

    let module = &f.module;
    let dev_handle = f.dev.handle;
    thread::scope(|scope| {
        let meta_thread = scope.spawn(move || {
            ready_tx.send(());
            assert!(go_rx.recv().is_ok());
            for _ in 0..64 {
                assert_eq!(
                    ret(module, cmd, 6, &[ptr_u64(wide_name.as_ptr())]),
                    HRESULT_S_OK
                );
                assert_eq!(
                    ret(
                        module,
                        cmd,
                        4,
                        &[ptr_u64(&raw const guid), 4, ptr_u64(payload.as_ptr())],
                    ),
                    HRESULT_S_OK
                );
                let mut out_size = 4u32;
                let mut read_buf = [0u8; 4];
                assert_eq!(
                    ret(
                        module,
                        cmd,
                        3,
                        &[
                            ptr_u64(&raw const guid),
                            ptr_u64(&raw mut out_size),
                            ptr_u64(read_buf.as_mut_ptr()),
                        ],
                    ),
                    HRESULT_S_OK
                );
                assert_eq!(out_size, 4);
                assert_eq!(read_buf, payload);
                let mut out_dev = 0u64;
                let dev_out = module.invoke_com(
                    cmd.iface_id,
                    cmd.handle,
                    7,
                    &[ptr_u64(&raw const dev_iid), ptr_u64(&raw mut out_dev)],
                );
                assert_eq!(dev_out.return_value, HRESULT_S_OK);
                assert_eq!(dev_out.created_object.map(|c| c.handle), Some(dev_handle));
            }
        });

        let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, f.rs_h);
        let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, f.pso_h);
        let rtv = [rtv_slot0];
        assert!(ready_rx.recv().is_ok());
        go_tx.send(());
        ok_slot(&f.module, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
        ok_slot(&f.module, cmd, 25, &[ptr_u64(&raw const pso_proxy)]);
        ok_slot(&f.module, cmd, 20, &[4]);
        ok_slot(&f.module, cmd, 50, &[1, ptr_u64(rtv.as_ptr()), 0, 0]);
        for i in 0..draws {
            ok_slot(&f.module, cmd, 38, &[0, u64::from(i + 1), 0]);
            ok_slot(&f.module, cmd, 12, &[3, 1, 0, 0]);
        }
        assert!(meta_thread.join().is_ok());
    });

    ok_slot(&f.module, cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&f.module, f.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let expected: Vec<u32> = (1..=draws).collect();
    assert_eq!(
        collect_first_push_dwords(&f.mock.snapshot().submitted_ops),
        expected
    );

    for obj in [cmd, alloc, tex, rtv_heap] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_base();
}

#[test]
fn fence_fast_path_with_pending_signals_and_poll_error_preserves_pending() {
    let f = setup_draw_module();
    let (alloc, cmd) = create_direct_cmd(&f.module, f.dev);
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, f.rs_h);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, f.pso_h);
    let rtv = [rtv_slot0];

    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv_slot0],
    );
    ok_slot(&f.module, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&f.module, cmd, 25, &[ptr_u64(&raw const pso_proxy)]);
    ok_slot(&f.module, cmd, 20, &[4]);
    ok_slot(&f.module, cmd, 50, &[1, ptr_u64(rtv.as_ptr()), 0, 0]);
    ok_slot(&f.module, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&f.module, cmd, 9, &[]);

    f.mock.set_completed_point(0);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&f.module, f.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let mut out = 0u64;
    let fence = create_com_obj(&f.module, f.dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(
        &f.module,
        f.queue,
        14,
        &[ptr_u64(&raw const fence_proxy), 5],
    );

    assert_eq!(ret(&f.module, fence, 8, &[]), 0);
    assert_ne!(ret(&f.module, fence, 12, &[]), 0);

    f.mock.set_completed_point(10);
    assert_eq!(ret(&f.module, fence, 8, &[]), 5);
    assert_eq!(ret(&f.module, fence, 8, &[]), 5);
    assert_ne!(ret(&f.module, fence, 12, &[]), 0);

    for obj in [fence, cmd, alloc, tex, rtv_heap] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_base();

    let atomic = Arc::new(FenceAtomicState::new(0, 0));
    let mut state = FenceState::new(1, Arc::clone(&atomic));
    state.push_pending_signal(PendingFenceSignal {
        value: 7,
        tickets: Vec::new(),
        required_write_seq: 0,
    });
    state.push_pending_signal(PendingFenceSignal {
        value: 9,
        tickets: Vec::new(),
        required_write_seq: 0,
    });
    assert!(atomic.has_pending_signals());

    let mut seen = 0u32;
    let poll_err = state.poll_pending_signals(|_| {
        seen += 1;
        if seen == 2 {
            Err(D3D12XError::DeviceRemoved)
        } else {
            Ok(true)
        }
    });
    assert!(matches!(poll_err, Err(D3D12XError::DeviceRemoved)));
    assert_eq!(state.pending_signals().len(), 2);
    assert!(atomic.has_pending_signals());

    let polled = state.poll_pending_signals(|_| Ok(true));
    assert!(matches!(polled, Ok((0, 9))));
    state.advance_completed_value(9);
    assert_eq!(atomic.completed_value(), 9);
    assert!(!atomic.has_pending_signals());
}

#[test]
fn clear_rtv_rejects_invalid_color_and_vb_bounds_slot_count() {
    let f = setup_draw_module();
    let (alloc, cmd) = create_direct_cmd(&f.module, f.dev);
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv_slot0],
    );

    assert_eq!(
        ret(&f.module, cmd, 52, &[rtv_slot0, 0, 0, 0]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        ret(&f.module, cmd, 52, &[rtv_slot0, u64::MAX - 4, 0, 0]),
        HRESULT_E_INVALIDARG
    );
    let valid_color = [0.25f32, 0.5, 0.75, 1.0];
    ok_slot(
        &f.module,
        cmd,
        52,
        &[rtv_slot0, ptr_u64(valid_color.as_ptr()), 0, 0],
    );

    assert_eq!(
        ret(&f.module, cmd, 48, &[0, 33, 0x1000]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        ret(&f.module, cmd, 48, &[0, 1, u64::MAX - 4]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(ret(&f.module, cmd, 48, &[30, 4, 0]), HRESULT_E_INVALIDARG);
    assert_eq!(ret(&f.module, cmd, 48, &[31, 1, 0]), HRESULT_S_OK);

    ok_slot(&f.module, cmd, 9, &[]);
    for obj in [cmd, alloc, tex, rtv_heap] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_base();
}

#[test]
fn set_pipeline_state_snapshots_descriptor_before_pso_release() {
    let f = setup_draw_module();
    let (alloc, cmd) = create_direct_cmd(&f.module, f.dev);
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, f.rs_h);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, f.pso_h);
    let rtv = [rtv_slot0];

    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv_slot0],
    );
    ok_slot(&f.module, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&f.module, cmd, 25, &[ptr_u64(&raw const pso_proxy)]);
    ok_slot(&f.module, cmd, 20, &[4]);
    ok_slot(&f.module, cmd, 50, &[1, ptr_u64(rtv.as_ptr()), 0, 0]);

    f.module
        .release_com(ComInterfaceId::D3D12PipelineState.as_u32(), f.pso_h);

    ok_slot(&f.module, cmd, 38, &[0, 0xCAFE, 0]);
    ok_slot(&f.module, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&f.module, cmd, 9, &[]);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&f.module, f.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = f.mock.snapshot();
    let draw_count = snap
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::Draw { .. }))
        .count();
    assert_eq!(draw_count, 1);
    assert_eq!(collect_first_push_dwords(&snap.submitted_ops), vec![0xCAFE]);

    for obj in [cmd, alloc, tex, rtv_heap] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.module.release_com(f.queue.iface_id, f.queue.handle);
    f.module
        .release_com(ComInterfaceId::D3D12RootSignature.as_u32(), f.rs_h);
    f.module.release_com(f.dev.iface_id, f.dev.handle);
}
