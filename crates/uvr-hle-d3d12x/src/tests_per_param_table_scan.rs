// SPDX-License-Identifier: MIT

#[path = "tests_per_param_table_scan_dispatch.rs"]
mod dispatch;
#[path = "tests_per_param_table_scan_fx.rs"]
mod fx;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, DESCRIPTOR_BINDING_PARAM_STRIDE, ImageHandle, RecordedGpuOp, RootArgumentKind,
    RootArgumentLayout,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::CreatedComObject;

use self::fx::{ScanHarness, buf_desc, exact_u64, write_cbv};
use super::{TableScanLimit, resource_table_scan_limit};
use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_uma_image_sync_state::{create_placed_tex, guest_buf, placed_tex_desc};

#[test]
fn per_param_limits_bound_materialization_and_skip_unused_and_sampler_tables() {
    let interleaved_limit = 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let mut h = ScanHarness::new(Some(interleaved_limit), Some(vec![(0, 2), (1, 1)]), true);
    let bufs = h.create_cbv_buffers(7);

    h.record_draw_and_submit(
        &[
            (0, h.slot_gpu(0)),
            (1, h.slot_gpu(3)),
            (2, h.slot_gpu(5)),
            (3, h.slot_gpu(6)),
        ],
        false,
    );

    assert!(h.gpu_buffer(bufs[0].handle).is_some());
    assert!(h.gpu_buffer(bufs[1].handle).is_some());
    assert!(h.gpu_buffer(bufs[2].handle).is_none());
    assert!(h.gpu_buffer(bufs[3].handle).is_some());
    assert!(h.gpu_buffer(bufs[4].handle).is_none());
    assert!(h.gpu_buffer(bufs[5].handle).is_none());
    assert!(h.gpu_buffer(bufs[6].handle).is_none());

    h.owned.extend(bufs);
    h.release();
}

#[test]
fn per_param_limits_bound_buffer_flushes() {
    let interleaved_limit = 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let mut h = ScanHarness::new(Some(interleaved_limit), Some(vec![(0, 2), (1, 1)]), true);

    let placed_mem: Vec<GuestBuffer> = (0..7u8)
        .map(|idx| {
            let mem = guest_buf(256);
            assert!(mem.write_at(0, &[0xA0 + idx; 256]));
            mem
        })
        .collect();
    let placed_bufs: Vec<CreatedComObject> = placed_mem
        .iter()
        .enumerate()
        .map(|(idx, mem)| {
            let mut out = 0u64;
            let desc = buf_desc(256);
            let b = create_com_obj(
                &h.module,
                h.dev,
                133,
                &[
                    mem.addr(),
                    ptr_u64(&raw const desc),
                    0,
                    0,
                    0,
                    ptr_u64(&raw mut out),
                ],
            );
            assert!(ensure_resource_backing_gpu(&h.module.inner, b.handle).is_ok());
            write_cbv(
                &h.module,
                h.dev,
                mem.addr(),
                256,
                h.slot_cpu(exact_u64(idx)),
            );
            b
        })
        .collect();

    h.record_draw_and_submit(
        &[
            (0, h.slot_gpu(0)),
            (1, h.slot_gpu(3)),
            (2, h.slot_gpu(5)),
            (3, h.slot_gpu(6)),
        ],
        true,
    );

    let uploaded_handles: Vec<BufferHandle> = h
        .mock
        .snapshot()
        .uploads
        .into_iter()
        .map(|(buf, _, _)| buf)
        .collect();
    let expected: Vec<BufferHandle> = [0, 1, 3]
        .into_iter()
        .filter_map(|idx| h.gpu_buffer(placed_bufs[idx].handle))
        .collect();
    assert_eq!(expected.len(), 3);
    for buf in &expected {
        assert!(uploaded_handles.contains(buf));
    }
    for skipped_idx in [2, 4, 5, 6] {
        let Some(skipped_buf) = h.gpu_buffer(placed_bufs[skipped_idx].handle) else {
            panic!("expected pre-materialized buffer");
        };
        assert!(!uploaded_handles.contains(&skipped_buf));
    }
    h.owned.extend(placed_bufs);
    h.release();
}

#[test]
fn per_param_limits_bound_raw_uma_staging() {
    let interleaved_limit = 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let h_raw = ScanHarness::new(Some(interleaved_limit), Some(vec![(0, 2), (1, 1)]), true);
    let raw_mem: Vec<PageAlignedGuestBuffer> = (0..7u8)
        .map(|idx| {
            let mem = PageAlignedGuestBuffer::new(1);
            assert!(mem.write_at(0, &[0xB0 + idx; 64]));
            write_cbv(
                &h_raw.module,
                h_raw.dev,
                mem.va(),
                64,
                h_raw.slot_cpu(u64::from(idx)),
            );
            mem
        })
        .collect();
    h_raw.record_draw_and_submit(
        &[
            (0, h_raw.slot_gpu(0)),
            (1, h_raw.slot_gpu(3)),
            (2, h_raw.slot_gpu(5)),
            (3, h_raw.slot_gpu(6)),
        ],
        true,
    );
    let all_staging_bytes: Vec<u8> = h_raw
        .mock
        .snapshot()
        .uploads
        .into_iter()
        .flat_map(|(_, _, bytes)| bytes)
        .collect();
    for expected_idx in [0u8, 1, 3] {
        let marker = [0xB0 + expected_idx; 64];
        assert!(all_staging_bytes.windows(64).any(|w| w == marker));
    }
    for skipped_idx in [2u8, 4, 5, 6] {
        let marker = [0xB0 + skipped_idx; 64];
        assert!(!all_staging_bytes.windows(64).any(|w| w == marker));
    }
    drop(raw_mem);
    h_raw.release();
}

#[test]
fn per_param_limits_bound_uma_image_sync_and_uav_written_tracking() {
    let interleaved_limit = 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let mut h = ScanHarness::new(Some(interleaved_limit), Some(vec![(0, 2), (1, 1)]), true);

    let tex_mem: Vec<GuestBuffer> = (0..7u8)
        .map(|idx| {
            let mem = guest_buf(4096);
            assert!(mem.write_at(0, &[0xC0 + idx; 4096]));
            mem
        })
        .collect();
    let tex_desc = placed_tex_desc(16, 16, 28, 1, 0);
    let uav_desc = placed_tex_desc(16, 16, 28, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let mut tex_imgs = Vec::with_capacity(7);
    let textures: Vec<CreatedComObject> = tex_mem
        .iter()
        .enumerate()
        .map(|(idx, mem)| {
            let is_uav = idx == 1 || idx == 2;
            let desc = if is_uav { &uav_desc } else { &tex_desc };
            let tex = create_placed_tex(&h.module, h.dev, mem.addr(), desc);
            assert!(ensure_resource_backing_gpu(&h.module.inner, tex.handle).is_ok());
            let Some(&(img, _)) = h.mock.snapshot().created_image_usages.last() else {
                panic!("expected pre-materialized image");
            };
            tex_imgs.push(img);
            let tex_p = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
            let slot = h.slot_cpu(exact_u64(idx));
            if is_uav {
                ok_slot(
                    &h.module,
                    h.dev,
                    19,
                    &[ptr_u64(&raw const tex_p), 0, 0, slot],
                );
            } else {
                ok_slot(&h.module, h.dev, 18, &[ptr_u64(&raw const tex_p), 0, slot]);
            }
            tex
        })
        .collect();

    h.record_draw_and_submit(
        &[
            (0, h.slot_gpu(0)),
            (1, h.slot_gpu(3)),
            (2, h.slot_gpu(5)),
            (3, h.slot_gpu(6)),
        ],
        true,
    );

    let copied_images: Vec<ImageHandle> = h
        .mock
        .snapshot()
        .submitted_ops
        .into_iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyBufferToImage(copy) => Some(copy.image),
            _ => None,
        })
        .collect();
    for expected_idx in [0, 3] {
        assert!(copied_images.contains(&tex_imgs[expected_idx]));
    }
    for skipped_idx in [1, 2, 4, 5, 6] {
        assert!(!copied_images.contains(&tex_imgs[skipped_idx]));
    }

    let upgrade_desc = placed_tex_desc(
        16,
        16,
        28,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let mut probe_gpu_written = |idx: usize| -> bool {
        h.mock.clear_submitted_ops();
        let probe = create_placed_tex(&h.module, h.dev, tex_mem[idx].addr(), &upgrade_desc);
        assert!(ensure_resource_backing_gpu(&h.module.inner, probe.handle).is_ok());
        h.owned.push(probe);
        h.mock
            .snapshot()
            .submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
    };
    assert!(probe_gpu_written(1));
    assert!(!probe_gpu_written(2));

    h.owned.extend(textures);
    h.release();
}

#[test]
fn legacy_pipeline_without_root_layout_respects_pipeline_descriptor_slots() {
    let mut h = ScanHarness::new(Some(2), None, false);
    let bufs = h.create_cbv_buffers(4);

    h.record_draw_and_submit(&[(0, h.slot_gpu(0))], false);

    assert!(h.gpu_buffer(bufs[0].handle).is_some());
    assert!(h.gpu_buffer(bufs[1].handle).is_some());
    assert!(h.gpu_buffer(bufs[2].handle).is_none());
    assert!(h.gpu_buffer(bufs[3].handle).is_none());

    assert_eq!(
        resource_table_scan_limit(None, 0, None, Some(2)),
        TableScanLimit::Bounded(2)
    );
    assert_eq!(
        resource_table_scan_limit(None, 0, None, Some(0)),
        TableScanLimit::Skip
    );
    assert_eq!(
        resource_table_scan_limit(None, 0, None, None),
        TableScanLimit::Unbounded
    );

    h.owned.extend(bufs);
    h.release();
}

#[test]
fn resource_table_scan_limit_handles_layout_and_limit_edge_cases() {
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: true,
        },
        RootArgumentKind::RootCbv,
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(3),
            is_sampler: false,
        },
    ]);
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 0, Some(&[(0, 2)]), Some(999)),
        TableScanLimit::Bounded(2)
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 0, Some(&[]), Some(999)),
        TableScanLimit::Skip
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 0, None, Some(999)),
        TableScanLimit::Unbounded
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 3, None, Some(999)),
        TableScanLimit::Bounded(3)
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 1, Some(&[(1, 4)]), Some(999)),
        TableScanLimit::Skip
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 2, Some(&[(2, 1)]), Some(999)),
        TableScanLimit::Skip
    );
    assert_eq!(
        resource_table_scan_limit(Some(&layout), 9, Some(&[(9, 2)]), Some(999)),
        TableScanLimit::Skip
    );
}
