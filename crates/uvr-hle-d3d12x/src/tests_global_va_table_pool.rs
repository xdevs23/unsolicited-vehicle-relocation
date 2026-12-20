// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use super::fixture::{
    execute_recorded_ops, find_set5_binding, make_dispatch_op, register_uma_buffer,
    setup_dispatch_fixture, split_u64_dwords,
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
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, buf_a.addr(), 4096),
        0
    );
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    let hr1 = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_eq!(hr1, HRESULT_S_OK);
    let (slot0_buf, uploads_after_1) = {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        (last_set5_buffer(&guard.submitted_ops), guard.uploads.len())
    };

    let buf_b = alloc_guest_buf(4096, 0x2222_2222);
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, buf_b.addr(), 4096),
        0
    );
    let buf_c = alloc_guest_buf(4096, 0x3333_3333);
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, buf_c.addr(), 4096),
        0
    );

    let hr2 = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_eq!(hr2, HRESULT_S_OK);
    let (slot1_buf, uploads_after_2) = {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert!(
            !guard.destroyed_buffer_handles.contains(&slot0_buf),
            "in-flight slot0 buffer must never be destroyed before its ticket completes"
        );
        assert!(
            !guard.uploads[uploads_after_1..]
                .iter()
                .any(|(b, _, _)| *b == slot0_buf),
            "in-flight slot0 buffer must never be overwritten"
        );
        let b1 = last_set5_buffer(&guard.submitted_ops);
        assert_ne!(b1, slot0_buf);
        (b1, guard.uploads.len())
    };

    let hr3 = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_eq!(hr3, HRESULT_S_OK);
    {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert_eq!(last_set5_buffer(&guard.submitted_ops), slot1_buf);
        assert!(
            !guard.uploads[uploads_after_2..]
                .iter()
                .any(|(b, _, _)| *b == slot1_buf),
            "identical table must reuse in-flight read-only slot with zero upload"
        );
    }

    {
        let Ok(mut guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        guard.completed_point = guard.next_point;
    }

    let extra_bufs: Vec<GuestBuffer> = (0..4)
        .map(|i| {
            let gb = alloc_guest_buf(4096, 0x4000 + i);
            assert_ne!(
                register_uma_buffer(&f.module, f.dev_handle, gb.addr(), 4096),
                0
            );
            gb
        })
        .collect();
    let hr4 = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_eq!(hr4, HRESULT_S_OK);
    {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        let grown = last_set5_buffer(&guard.submitted_ops);
        assert_ne!(grown, slot0_buf);
        assert_ne!(grown, slot1_buf);
        assert!(
            guard.destroyed_buffer_handles.contains(&slot0_buf),
            "idle undersized slot0 buffer should be replaced and destroyed after completion"
        );
    }
    drop(extra_bufs);
}

#[test]
fn failed_submit_releases_reservation_without_poisoning_cached_entries() {
    let f = setup_dispatch_fixture(false);
    let buf_a = alloc_guest_buf(4096, 0xAAAA_0001);
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, buf_a.addr(), 4096),
        0
    );
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]),
        HRESULT_S_OK
    );
    let slot0_buf = {
        let Ok(mut guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        guard.completed_point = guard.next_point;
        last_set5_buffer(&guard.submitted_ops)
    };

    let buf_b = alloc_guest_buf(4096, 0xAAAA_0002);
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, buf_b.addr(), 4096),
        0
    );
    {
        let Ok(mut guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        guard.fail_next_submit = true;
    }
    let failed_hr = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_ne!(failed_hr, HRESULT_S_OK);

    let uploads_before_retry = {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        guard.uploads.len()
    };
    let retry_hr = execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]);
    assert_eq!(retry_hr, HRESULT_S_OK);
    let Ok(guard) = f.gpu_state.lock() else {
        panic!("gpu_state lock poisoned");
    };
    let retry_buf = last_set5_buffer(&guard.submitted_ops);
    assert!(
        guard.uploads[uploads_before_retry..]
            .iter()
            .any(|(b, _, _)| *b == retry_buf),
        "retry after failed submit must re-upload table instead of trusting uncommitted bytes"
    );
    assert!(
        retry_buf == slot0_buf || guard.destroyed_buffer_handles.contains(&slot0_buf),
        "released slot must be reusable after failed submit"
    );
}

#[test]
fn defers_destroy_of_released_va_map_buffer_until_in_flight_global_va_ticket_completes() {
    let f = setup_dispatch_fixture(false);
    let buf_a = alloc_guest_buf(4096, 0x5555_1234);
    let res_handle = register_uma_buffer(&f.module, f.dev_handle, buf_a.addr(), 4096);
    let [a0, a1] = split_u64_dwords(buf_a.addr());

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![a0, a1])]),
        HRESULT_S_OK
    );
    let gpu_buf = {
        let Ok(tables) = f.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(buf) = tables.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
            panic!("UMA resource must have materialized GPU buffer");
        };
        buf
    };

    f.module
        .release_com(ComInterfaceId::D3D12Resource as u32, res_handle);
    {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert!(
            !guard.destroyed_buffer_handles.contains(&gpu_buf),
            "va_map buffer must not be destroyed while global VA submission is in flight"
        );
    }

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.plain_digest, vec![a0, a1])]),
        HRESULT_S_OK
    );
    {
        let Ok(mut guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert!(
            !guard.destroyed_buffer_handles.contains(&gpu_buf),
            "va_map buffer must remain deferred while global VA ticket is incomplete"
        );
        guard.completed_point = guard.next_point;
    }

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.plain_digest, vec![a0, a1])]),
        HRESULT_S_OK
    );
    let Ok(guard) = f.gpu_state.lock() else {
        panic!("gpu_state lock poisoned");
    };
    assert!(
        guard.destroyed_buffer_handles.contains(&gpu_buf),
        "deferred va_map buffer must be destroyed once global VA ticket completes"
    );
}

#[test]
fn pointer_chased_uma_buffer_flushes_when_unseeded_or_dirty_and_skips_when_clean() {
    let f = setup_dispatch_fixture(false);
    let root_buf = alloc_guest_buf(4096, 0x1010_2020);
    let chased_buf = alloc_guest_buf(4096, 0xFEED_FACE);
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, root_buf.addr(), 4096),
        0
    );
    let h_chased = register_uma_buffer(&f.module, f.dev_handle, chased_buf.addr(), 4096);
    let [r0, r1] = split_u64_dwords(root_buf.addr());

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![r0, r1])]),
        HRESULT_S_OK
    );
    let chased_gpu = {
        let Ok(tables) = f.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(buf) = tables.resources.get(&h_chased).and_then(|r| r.gpu_buffer) else {
            panic!("chased UMA buffer must be materialized");
        };
        buf
    };
    let uploads_after_1 = {
        let Ok(mut guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert!(
            guard.uploads.iter().any(|(b, _, bytes)| *b == chased_gpu
                && bytes.starts_with(&0xFEED_FACEu32.to_le_bytes())),
            "pointer-chased UMA buffer must flush initial contents"
        );
        guard.completed_point = guard.next_point;
        guard.uploads.len()
    };

    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![r0, r1])]),
        HRESULT_S_OK
    );
    let uploads_after_2 = {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        assert!(
            !guard.uploads[uploads_after_1..]
                .iter()
                .any(|(b, _, _)| *b == chased_gpu),
            "clean pointer-chased UMA buffer must skip upload via page digests"
        );
        guard.uploads.len()
    };

    assert!(chased_buf.write_at(0, &0xBEEF_CAFEu32.to_le_bytes()));
    assert_eq!(
        execute_recorded_ops(&f, vec![make_dispatch_op(f.va_digest, vec![r0, r1])]),
        HRESULT_S_OK
    );
    let Ok(guard) = f.gpu_state.lock() else {
        panic!("gpu_state lock poisoned");
    };
    assert!(
        guard.uploads[uploads_after_2..]
            .iter()
            .any(|(b, _, bytes)| *b == chased_gpu
                && bytes.starts_with(&0xBEEF_CAFEu32.to_le_bytes())),
        "CPU-dirtied pointer-chased UMA buffer must re-upload changed page"
    );
}
