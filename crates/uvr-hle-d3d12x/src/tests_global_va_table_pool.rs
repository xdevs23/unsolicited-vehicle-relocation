// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use super::fixture::{
    execute_dispatch, find_set5_binding, register_uma_buffer, setup_dispatch_fixture,
    split_u64_dwords,
};
use crate::error::HRESULT_S_OK;

fn alloc_guest_buf(len: usize, first_word: u32) -> GuestBuffer {
    let Ok(buf) = GuestBuffer::new_zeroed(len) else {
        panic!("guest buffer alloc failed");
    };
    assert!(buf.write_at(0, &first_word.to_le_bytes()));
    buf
}

fn last_set5_buffer(ops: &[uvr_gfx_core::RecordedGpuOp]) -> BufferHandle {
    let Some((buf, _, _)) = ops
        .iter()
        .rev()
        .find_map(|op| find_set5_binding(std::slice::from_ref(op)))
    else {
        panic!("expected descriptor set 5 binding in submitted ops");
    };
    buf
}

#[test]
fn slot_pool_rotates_while_in_flight_reuses_read_only_and_grows_only_when_idle() {
    let f = setup_dispatch_fixture(false);
    let buf_a = alloc_guest_buf(4096, 0x1111_1111);
    let res_a = register_uma_buffer(&f.module, f.dev, buf_a.addr(), 4096);
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    let slot0_buf = last_set5_buffer(&snap.submitted_ops);
    let uploads_after_1 = snap.uploads.len();

    let buf_b = alloc_guest_buf(4096, 0x2222_2222);
    let res_b = register_uma_buffer(&f.module, f.dev, buf_b.addr(), 4096);
    let buf_c = alloc_guest_buf(4096, 0x3333_3333);
    let res_c = register_uma_buffer(&f.module, f.dev, buf_c.addr(), 4096);

    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    assert!(
        !snap.destroyed_buffer_handles.contains(&slot0_buf),
        "in-flight slot0 buffer must never be destroyed before its ticket completes"
    );
    assert!(
        !snap.uploads[uploads_after_1..]
            .iter()
            .any(|(b, _, _)| *b == slot0_buf),
        "in-flight slot0 buffer must never be overwritten"
    );
    let slot1_buf = last_set5_buffer(&snap.submitted_ops);
    assert_ne!(slot1_buf, slot0_buf);
    let uploads_after_2 = snap.uploads.len();

    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    assert_eq!(last_set5_buffer(&snap.submitted_ops), slot1_buf);
    assert!(
        !snap.uploads[uploads_after_2..]
            .iter()
            .any(|(b, _, _)| *b == slot1_buf),
        "identical table must reuse in-flight read-only slot with zero upload"
    );

    f.gpu_state.set_completed_point(snap.next_point);

    let mut extra_bufs = Vec::new();
    let mut extra_resources = Vec::new();
    for i in 0..4u32 {
        let gb = alloc_guest_buf(4096, 0x4000 + i);
        let res = register_uma_buffer(&f.module, f.dev, gb.addr(), 4096);
        extra_resources.push(res);
        extra_bufs.push(gb);
    }
    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    let grown = last_set5_buffer(&snap.submitted_ops);
    assert_ne!(grown, slot0_buf);
    assert_ne!(grown, slot1_buf);
    assert!(
        snap.destroyed_buffer_handles.contains(&slot0_buf),
        "idle undersized slot0 buffer should be replaced and destroyed after completion"
    );
    for obj in extra_resources.into_iter().chain([res_c, res_b, res_a]) {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_all();
    drop(extra_bufs);
}

#[test]
fn failed_submit_releases_reservation_without_poisoning_cached_entries() {
    let f = setup_dispatch_fixture(false);
    let buf_a = alloc_guest_buf(4096, 0xAAAA_0001);
    let res_a = register_uma_buffer(&f.module, f.dev, buf_a.addr(), 4096);
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    f.gpu_state.set_completed_point(snap.next_point);
    let slot0_buf = last_set5_buffer(&snap.submitted_ops);

    let buf_b = alloc_guest_buf(4096, 0xAAAA_0002);
    let res_b = register_uma_buffer(&f.module, f.dev, buf_b.addr(), 4096);
    f.gpu_state.set_fail_next_submit(true);
    assert_ne!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);

    let uploads_before_retry = f.gpu_state.snapshot().uploads.len();
    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    let retry_buf = last_set5_buffer(&snap.submitted_ops);
    assert!(
        snap.uploads[uploads_before_retry..]
            .iter()
            .any(|(b, _, _)| *b == retry_buf),
        "retry after failed submit must re-upload table instead of trusting uncommitted bytes"
    );
    assert!(
        retry_buf == slot0_buf || snap.destroyed_buffer_handles.contains(&slot0_buf),
        "released slot must be reusable after failed submit"
    );
    for obj in [res_b, res_a] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_all();
}

#[test]
fn defers_destroy_of_released_va_map_buffer_until_in_flight_global_va_ticket_completes() {
    let f = setup_dispatch_fixture(false);
    let buf_a = alloc_guest_buf(4096, 0x5555_1234);
    let res_obj = register_uma_buffer(&f.module, f.dev, buf_a.addr(), 4096);
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let Ok((_, Some(gpu_buf))) = f.module.inner.tables.get_resource_buffer(res_obj.handle) else {
        panic!("UMA resource must have materialized GPU buffer");
    };

    f.module.release_com(res_obj.iface_id, res_obj.handle);
    assert!(
        !f.gpu_state
            .snapshot()
            .destroyed_buffer_handles
            .contains(&gpu_buf),
        "va_map buffer must not be destroyed while global VA submission is in flight"
    );

    assert_eq!(execute_dispatch(&f, false, &[a0, a1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    assert!(
        !snap.destroyed_buffer_handles.contains(&gpu_buf),
        "va_map buffer must remain deferred while global VA ticket is incomplete"
    );
    f.gpu_state.set_completed_point(snap.next_point);

    assert_eq!(execute_dispatch(&f, false, &[a0, a1]), HRESULT_S_OK);
    assert!(
        f.gpu_state
            .snapshot()
            .destroyed_buffer_handles
            .contains(&gpu_buf),
        "deferred va_map buffer must be destroyed once global VA ticket completes"
    );
    f.release_all();
}

#[test]
fn pointer_chased_uma_buffer_flushes_when_unseeded_or_dirty_and_skips_when_clean() {
    let f = setup_dispatch_fixture(false);
    let root_buf = alloc_guest_buf(4096, 0x1010_2020);
    let chased_buf = alloc_guest_buf(4096, 0xFEED_FACE);
    let res_root = register_uma_buffer(&f.module, f.dev, root_buf.addr(), 4096);
    let h_chased = register_uma_buffer(&f.module, f.dev, chased_buf.addr(), 4096);
    let [r0, r1] = split_u64_dwords(root_buf.addr());

    assert_eq!(execute_dispatch(&f, true, &[r0, r1]), HRESULT_S_OK);
    let Ok((_, Some(chased_gpu))) = f.module.inner.tables.get_resource_buffer(h_chased.handle)
    else {
        panic!("chased UMA buffer must be materialized");
    };
    let snap = f.gpu_state.snapshot();
    assert!(
        snap.uploads
            .iter()
            .any(|(b, _, bytes)| *b == chased_gpu
                && bytes.starts_with(&0xFEED_FACEu32.to_le_bytes())),
        "pointer-chased UMA buffer must flush initial contents"
    );
    f.gpu_state.set_completed_point(snap.next_point);
    let uploads_after_1 = snap.uploads.len();

    assert_eq!(execute_dispatch(&f, true, &[r0, r1]), HRESULT_S_OK);
    let snap = f.gpu_state.snapshot();
    assert!(
        !snap.uploads[uploads_after_1..]
            .iter()
            .any(|(b, _, _)| *b == chased_gpu),
        "clean pointer-chased UMA buffer must skip upload via page digests"
    );
    let uploads_after_2 = snap.uploads.len();

    assert!(chased_buf.write_at(0, &0xBEEF_CAFEu32.to_le_bytes()));
    assert_eq!(execute_dispatch(&f, true, &[r0, r1]), HRESULT_S_OK);
    assert!(
        f.gpu_state.snapshot().uploads[uploads_after_2..]
            .iter()
            .any(|(b, _, bytes)| *b == chased_gpu
                && bytes.starts_with(&0xBEEF_CAFEu32.to_le_bytes())),
        "CPU-dirtied pointer-chased UMA buffer must re-upload changed page"
    );
    for obj in [h_chased, res_root] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_all();
}
