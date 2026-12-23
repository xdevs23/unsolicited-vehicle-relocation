// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use super::fixture::{
    execute_dispatch, find_set5_binding, register_uma_buffer, setup_dispatch_fixture,
    split_u64_dwords,
};
use crate::abi::D3D12_COMMAND_LIST_TYPE_COMPUTE;
use crate::error::HRESULT_S_OK;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_srv_views::ok_live;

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

#[test]
fn remap_restores_identical_bytes_that_table_addressed_shaders_may_have_overwritten() {
    let f = setup_dispatch_fixture(false);
    f.module
        .attach_physical_page_store(MockPageStore::new() as Arc<dyn PhysicalPageStore>);
    let memory = PageAlignedGuestBuffer::new(32);
    let va = memory.va().next_multiple_of(0x1_0000);
    let offset = usize::try_from(va - memory.va()).unwrap_or(usize::MAX);
    let contents = [0x6Du8; 4096];
    assert!(memory.write_at(offset, &contents));
    let buffer = register_uma_buffer(&f.module, f.dev, va, 4096);
    let uploads = || {
        let snap = f.gpu_state.snapshot();
        snap.uploads
            .iter()
            .filter(|(_, _, bytes)| *bytes == contents)
            .count()
    };
    let constants = split_u64_dwords(va);
    for _ in 0..2 {
        assert_eq!(execute_dispatch(&f, true, &constants), HRESULT_S_OK);
        assert_eq!(uploads(), 1);
    }

    let copy_one_page = D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    };
    let batch = D3D12PageMappingBatchRaw {
        destination: va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(&raw const copy_one_page),
    };
    let remap = [1, ptr_u64(&raw const batch), 0x0000_7000_0000_0000, 1];
    let outcome = f
        .module
        .invoke_com(f.queue.iface_id, f.queue.handle, 31, &remap);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    assert_eq!(execute_dispatch(&f, true, &constants), HRESULT_S_OK);
    assert_eq!(uploads(), 2);

    f.module.release_com(buffer.iface_id, buffer.handle);
    f.release_all();
}

#[test]
fn global_va_epoch_only_invalidates_remapped_digests_after_global_va_submit() {
    let f = setup_dispatch_fixture(false);
    f.module
        .attach_physical_page_store(MockPageStore::new() as Arc<dyn PhysicalPageStore>);
    let memory = PageAlignedGuestBuffer::new(32);
    let va = memory.va().next_multiple_of(0x1_0000);
    let offset = usize::try_from(va - memory.va()).unwrap_or(usize::MAX);
    let contents = [0x5Cu8; 4096];
    assert!(memory.write_at(offset, &contents));
    let src_buf = register_uma_buffer(&f.module, f.dev, va, 4096);
    let dst_mem = alloc_guest_buf(4096, 0);
    let dst_buf = register_uma_buffer(&f.module, f.dev, dst_mem.addr(), 4096);
    let constants = split_u64_dwords(va);
    let uploads = || {
        f.gpu_state
            .snapshot()
            .uploads
            .iter()
            .filter(|(_, _, bytes)| *bytes == contents)
            .count()
    };
    let remap_va = || {
        let copy_one_page = D3D12PageMappingRangeRaw {
            range_type: 0,
            pool_page_start: 0,
            page_count: 1,
        };
        let batch = D3D12PageMappingBatchRaw {
            destination: va,
            range_count: 1,
            pad0: 0,
            ranges_ptr: ptr_u64(&raw const copy_one_page),
        };
        let remap = [1, ptr_u64(&raw const batch), 0x0000_7000_0000_0000, 1];
        assert_eq!(
            f.module
                .invoke_com(f.queue.iface_id, f.queue.handle, 31, &remap)
                .return_value,
            HRESULT_S_OK
        );
    };
    let copy_from_src = || {
        let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, f.alloc.handle);
        let mut out = 0u64;
        let cmd = create_com_obj(
            &f.module,
            f.dev,
            12,
            &[
                0,
                u64::from(D3D12_COMMAND_LIST_TYPE_COMPUTE),
                ptr_u64(&raw const alloc_proxy),
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        );
        let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst_buf.handle);
        let src_p = make_proxy(ComInterfaceId::D3D12Resource, src_buf.handle);
        ok_slot(
            &f.module,
            cmd,
            15,
            &[
                ptr_u64(&raw const dst_p),
                0,
                ptr_u64(&raw const src_p),
                0,
                4096,
            ],
        );
        ok_slot(&f.module, cmd, 9, &[]);
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        ok_live(&f.module, f.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
        f.module.release_com(cmd.iface_id, cmd.handle);
    };

    copy_from_src();
    assert_eq!(uploads(), 1);

    remap_va();
    copy_from_src();
    assert_eq!(uploads(), 1);

    assert_eq!(execute_dispatch(&f, true, &constants), HRESULT_S_OK);
    assert_eq!(uploads(), 1);

    remap_va();
    copy_from_src();
    assert_eq!(uploads(), 2);

    remap_va();
    copy_from_src();
    assert_eq!(uploads(), 2);

    f.module.release_com(dst_buf.iface_id, dst_buf.handle);
    f.module.release_com(src_buf.iface_id, src_buf.handle);
    f.release_all();
}
