// SPDX-License-Identifier: MIT

#[path = "device_submit_gate_test_fx.rs"]
mod fx;

use std::thread;

use uvr_actor::reply_channel;
use uvr_runtime_core::ComDispatcher;

use self::fx::{QueueSubmitKit, setup_coordinated_module, submit_list_live_hr};
use super::{DeviceSubmitGate, SubmitGateOutcome};
use crate::abi::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT};
use crate::error::HRESULT_S_OK;
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_resource_heap_sync::{create_live_resource_heap, new_guest_buf, write_cbv_live};

fn join_checked<T>(handle: thread::JoinHandle<T>, label: &str) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(payload) => panic!("{label} panicked: {payload:?}"),
    }
}

#[test]
fn gate_hands_off_in_strict_fifo_order_across_three_waiters() {
    let mut gate = DeviceSubmitGate::new();
    let (tx0, rx0) = reply_channel();
    gate.acquire(tx0);
    assert_eq!(rx0.recv().ok(), Some(SubmitGateOutcome::Acquired));
    assert!(gate.in_flight);

    let (tx1, rx1) = reply_channel();
    let (tx2, rx2) = reply_channel();
    let (tx3, rx3) = reply_channel();
    gate.acquire(tx1);
    gate.acquire(tx2);
    gate.acquire(tx3);
    assert_eq!(gate.waiters.len(), 3);

    let (ack1_tx, ack1_rx) = reply_channel();
    let (ack2_tx, ack2_rx) = reply_channel();
    let (ack3_tx, ack3_rx) = reply_channel();

    let t1 = thread::spawn(move || {
        assert_eq!(rx1.recv().ok(), Some(SubmitGateOutcome::Acquired));
        ack1_tx.send(1u8);
    });
    let t2 = thread::spawn(move || {
        assert_eq!(rx2.recv().ok(), Some(SubmitGateOutcome::Acquired));
        ack2_tx.send(2u8);
    });
    let t3 = thread::spawn(move || {
        assert_eq!(rx3.recv().ok(), Some(SubmitGateOutcome::Acquired));
        ack3_tx.send(3u8);
    });

    gate.release();
    assert_eq!(ack1_rx.recv().ok(), Some(1));
    assert!(gate.in_flight);
    assert_eq!(gate.waiters.len(), 2);

    gate.release();
    assert_eq!(ack2_rx.recv().ok(), Some(2));
    assert!(gate.in_flight);
    assert_eq!(gate.waiters.len(), 1);

    gate.release();
    assert_eq!(ack3_rx.recv().ok(), Some(3));
    assert!(gate.in_flight);
    assert!(gate.waiters.is_empty());

    gate.release();
    assert!(!gate.in_flight);

    join_checked(t1, "waiter 1");
    join_checked(t2, "waiter 2");
    join_checked(t3, "waiter 3");

    let (tx4, rx4) = reply_channel();
    gate.acquire(tx4);
    assert_eq!(rx4.recv().ok(), Some(SubmitGateOutcome::Acquired));
    assert!(gate.in_flight);
}

#[test]
fn gate_dropped_waiter_receiver_never_leaks_in_flight_state() {
    let mut gate = DeviceSubmitGate::new();

    let (dropped_idle_tx, dropped_idle_rx) = reply_channel();
    drop(dropped_idle_rx);
    gate.acquire(dropped_idle_tx);
    assert!(!gate.in_flight);

    let (tx0, rx0) = reply_channel();
    gate.acquire(tx0);
    assert_eq!(rx0.recv().ok(), Some(SubmitGateOutcome::Acquired));
    assert!(gate.in_flight);

    let (dropped_q1_tx, dropped_q1_rx) = reply_channel();
    let (live_q2_tx, live_q2_rx) = reply_channel();
    gate.acquire(dropped_q1_tx);
    gate.acquire(live_q2_tx);
    drop(dropped_q1_rx);

    gate.release();
    assert!(gate.in_flight);
    assert!(gate.waiters.is_empty());
    assert_eq!(live_q2_rx.recv().ok(), Some(SubmitGateOutcome::Acquired));

    let (dropped_q3_tx, dropped_q3_rx) = reply_channel();
    let (dropped_q4_tx, dropped_q4_rx) = reply_channel();
    gate.acquire(dropped_q3_tx);
    gate.acquire(dropped_q4_tx);
    drop(dropped_q3_rx);
    drop(dropped_q4_rx);

    gate.release();
    assert!(!gate.in_flight);
    assert!(gate.waiters.is_empty());

    let (tx5, rx5) = reply_channel();
    gate.acquire(tx5);
    assert_eq!(rx5.recv().ok(), Some(SubmitGateOutcome::Acquired));
    assert!(gate.in_flight);
}

#[test]
fn gate_close_and_drop_unblock_all_waiters_cleanly() {
    let mut gate = DeviceSubmitGate::new();
    let (tx0, rx0) = reply_channel();
    gate.acquire(tx0);
    assert_eq!(rx0.recv().ok(), Some(SubmitGateOutcome::Acquired));

    let (tx1, rx1) = reply_channel();
    let (tx2, rx2) = reply_channel();
    gate.acquire(tx1);
    gate.acquire(tx2);

    gate.close();
    assert!(!gate.in_flight);
    assert!(gate.waiters.is_empty());
    assert_eq!(rx1.recv().ok(), Some(SubmitGateOutcome::Closed));
    assert_eq!(rx2.recv().ok(), Some(SubmitGateOutcome::Closed));

    let (tx3, rx3) = reply_channel();
    gate.acquire(tx3);
    assert_eq!(rx3.recv().ok(), Some(SubmitGateOutcome::Acquired));

    let (tx4, rx4) = reply_channel();
    gate.acquire(tx4);
    drop(gate);
    assert_eq!(rx4.recv().ok(), Some(SubmitGateOutcome::Closed));
}

#[test]
fn multi_queue_concurrent_submit_materializes_and_uploads_shared_raw_uma_span_once() {
    let (module, mock, coord, dev) = setup_coordinated_module(true, true);
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let raw_mem = PageAlignedGuestBuffer::new(2);
    assert!(raw_mem.write_at(0, &[0x42u8; 4096]));
    write_cbv_live(&module, dev, raw_mem.va(), 4096, heap_cpu);

    let kit0 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        b"use_res_heap_q0",
    );
    let kit1 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        b"use_res_heap_peer_q1",
    );
    let kit2 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        b"use_res_heap_peer_q2",
    );
    let kit3 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        b"use_res_heap_peer_q3",
    );

    let (m0, q0, c0) = (module.clone(), kit0.queue, kit0.cmd);
    let t0 = thread::spawn(move || submit_list_live_hr(&m0, q0, c0));
    coord.wait_create_entered();

    let (m1, q1, c1) = (module.clone(), kit1.queue, kit1.cmd);
    let (m2, q2, c2) = (module.clone(), kit2.queue, kit2.cmd);
    let (m3, q3, c3) = (module.clone(), kit3.queue, kit3.cmd);
    let t1 = thread::spawn(move || submit_list_live_hr(&m1, q1, c1));
    let t2 = thread::spawn(move || submit_list_live_hr(&m2, q2, c2));
    let t3 = thread::spawn(move || submit_list_live_hr(&m3, q3, c3));

    coord.wait_peers_resolved(3);
    coord.release_create();
    coord.wait_upload_entered();

    let mid_stats = coord.stats();
    assert_eq!(mid_stats.create_calls, 1);
    assert_eq!(mid_stats.max_concurrent_gpu_work, 1);

    coord.release_upload();

    assert_eq!(join_checked(t0, "submit 0"), HRESULT_S_OK);
    assert_eq!(join_checked(t1, "submit 1"), HRESULT_S_OK);
    assert_eq!(join_checked(t2, "submit 2"), HRESULT_S_OK);
    assert_eq!(join_checked(t3, "submit 3"), HRESULT_S_OK);

    let stats = coord.stats();
    assert_eq!(stats.create_calls, 1);
    assert_eq!(stats.upload_calls, 1);
    assert_eq!(stats.max_concurrent_gpu_work, 1);
    assert_eq!(stats.peers_resolved, 3);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 1);
    assert_eq!(snap.destroyed_buffers, 0);
    assert_eq!(snap.uploads.len(), 1);
    assert_eq!(snap.uploads[0].2.len(), 4096);
    assert_eq!(snap.submitted_waits.len(), 4);

    for kit in [kit3, kit2, kit1, kit0] {
        kit.release_all(&module);
    }
    module.release_com(res_heap.iface_id, res_heap.handle);
    module.release_com(dev.iface_id, dev.handle);
    module.shutdown();

    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}

#[test]
fn error_during_execute_releases_submit_gate_for_waiting_queue() {
    let (module, mock, coord, dev) = setup_coordinated_module(true, false);
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let raw_mem = PageAlignedGuestBuffer::new(2);
    assert!(raw_mem.write_at(0, &[0x55u8; 4096]));
    write_cbv_live(&module, dev, raw_mem.va(), 4096, heap_cpu);

    let kit0 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        b"use_res_heap_err_exec_q0",
    );
    let kit1 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        b"use_res_heap_peer_q1",
    );

    mock.set_fail_next_upload_count(1);

    let (m0, q0, c0) = (module.clone(), kit0.queue, kit0.cmd);
    let t0 = thread::spawn(move || submit_list_live_hr(&m0, q0, c0));
    coord.wait_create_entered();

    let (m1, q1, c1) = (module.clone(), kit1.queue, kit1.cmd);
    let t1 = thread::spawn(move || submit_list_live_hr(&m1, q1, c1));
    coord.wait_peers_resolved(1);
    coord.release_create();

    assert_ne!(join_checked(t0, "failing execute submit"), HRESULT_S_OK);
    assert_eq!(join_checked(t1, "waiting submit"), HRESULT_S_OK);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 1);
    assert_eq!(snap.destroyed_buffers, 0);
    assert_eq!(snap.submitted_waits.len(), 1);

    kit1.release_all(&module);
    kit0.release_all(&module);
    module.release_com(res_heap.iface_id, res_heap.handle);
    module.release_com(dev.iface_id, dev.handle);
    module.shutdown();

    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}

#[test]
fn error_during_prepare_releases_submit_gate_for_waiting_queue() {
    let (module, mock, coord, dev) = setup_coordinated_module(true, false);
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let raw_mem = PageAlignedGuestBuffer::new(2);
    assert!(raw_mem.write_at(0, &[0x66u8; 4096]));
    write_cbv_live(&module, dev, raw_mem.va(), 4096, heap_cpu);

    let kit0 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        b"use_res_heap_err_prep_q0",
    );
    let kit1 = QueueSubmitKit::new(
        &module,
        dev,
        res_heap,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        b"use_res_heap_peer_q1",
    );

    mock.set_fail_next_resource_heap_update(1);

    let (m0, q0, c0) = (module.clone(), kit0.queue, kit0.cmd);
    let t0 = thread::spawn(move || submit_list_live_hr(&m0, q0, c0));
    coord.wait_create_entered();

    let (m1, q1, c1) = (module.clone(), kit1.queue, kit1.cmd);
    let t1 = thread::spawn(move || submit_list_live_hr(&m1, q1, c1));
    coord.wait_peers_resolved(1);
    coord.release_create();

    assert_ne!(join_checked(t0, "failing prepare submit"), HRESULT_S_OK);
    assert_eq!(join_checked(t1, "waiting submit"), HRESULT_S_OK);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 1);
    assert_eq!(snap.destroyed_buffers, 0);
    assert_eq!(snap.uploads.len(), 1);
    assert_eq!(snap.resource_heap_updates.len(), 1);
    assert_eq!(snap.submitted_waits.len(), 1);

    kit1.release_all(&module);
    kit0.release_all(&module);
    module.release_com(res_heap.iface_id, res_heap.handle);
    module.release_com(dev.iface_id, dev.handle);
    module.shutdown();

    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}
