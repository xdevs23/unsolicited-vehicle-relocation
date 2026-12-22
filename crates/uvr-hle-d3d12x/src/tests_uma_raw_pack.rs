// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::RecordedGpuOp;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::PhysicalPageStore;

use super::pack_raw_uma_slices;
use crate::abi::D3D12VertexBufferView;
use crate::parallel_work::worker_count;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_srv_views::{DrawHarness, ok_live};
use crate::tests_uma_dirty_track::CountingLivePageStore;

fn expect_usize(v: u64) -> usize {
    match usize::try_from(v) {
        Ok(n) => n,
        Err(err) => panic!("u64 value {v} out of usize range: {err}"),
    }
}

fn expect_u64(v: usize) -> u64 {
    match u64::try_from(v) {
        Ok(n) => n,
        Err(err) => panic!("usize value {v} out of u64 range: {err}"),
    }
}

fn make_patterned_guest_buffer(len: usize, seed: u8) -> GuestBuffer {
    let buf = match GuestBuffer::new_zeroed(len) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer alloc failed: {err}"),
    };
    let data: Vec<u8> = (0..len)
        .map(|idx| {
            let Ok(byte) = u8::try_from(idx % 251) else {
                panic!("idx % 251 must fit in u8");
            };
            byte.wrapping_add(seed).wrapping_mul(37)
        })
        .collect();
    assert!(buf.write_at(0, &data));
    buf
}

#[test]
fn overlapping_aligned_slices_coalesce_into_single_union_span() {
    let buf_len = 65_536usize;
    let backing = make_patterned_guest_buffer(buf_len, 0x11);
    let base = backing.addr();
    let align = 256usize;
    let align_u64 = 256u64;
    let aligned_base = (base + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - base);
    let usable_len = buf_len - head_pad;
    assert!(usable_len >= 32_768);

    let mut slices = BTreeSet::new();
    let specs: [(u64, u64); 8] = [
        (0, 8_192),
        (256, 4_096),
        (512, 16_384),
        (1_024, 2_048),
        (4_096, 20_480),
        (8_192, 12_288),
        (16_384, 16_384),
        (24_576, 8_192),
    ];
    for (rel, size) in specs {
        slices.extend([(aligned_base + rel, size)]);
    }

    let mut packed_bytes = Vec::new();
    let offsets =
        match pack_raw_uma_slices(&slices, align, Some(134_217_728), None, &mut packed_bytes) {
            Ok(map) => map,
            Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
        };

    let union_size = 32_768usize;
    assert_eq!(packed_bytes.len(), union_size);
    assert_eq!(offsets.len(), specs.len());
    for (rel, size) in specs {
        let va = aligned_base + rel;
        let Some(&staged_off) = offsets.get(&(va, size)) else {
            panic!("missing staged offset for ({va:#x}, {size})");
        };
        assert_eq!(staged_off % align_u64, 0);
        let staged_start = expect_usize(staged_off);
        let size_usize = expect_usize(size);
        let rel_usize = expect_usize(rel);
        let Some(expected) = backing.read_at(head_pad + rel_usize, size_usize) else {
            panic!("backing read failed");
        };
        assert_eq!(
            &packed_bytes[staged_start..staged_start + size_usize],
            expected.as_slice()
        );
    }
}

#[test]
fn unreadable_huge_slice_does_not_poison_overlapping_valid_slice() {
    let valid_len = 4_096usize;
    let backing = make_patterned_guest_buffer(valid_len, 0x42);
    let align = 256usize;
    let align_u64 = 256u64;
    let aligned_base = (backing.addr() + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - backing.addr());
    let valid_size = expect_u64(valid_len - head_pad);
    assert!(valid_size >= 1_024);

    let huge_size = u64::from(u32::MAX) * 64;
    let mut slices = BTreeSet::new();
    slices.extend([
        (aligned_base, huge_size),
        (aligned_base, 1_024),
        (aligned_base + 256, 768),
    ]);

    let mut packed_bytes = Vec::new();
    let offsets = match pack_raw_uma_slices(&slices, align, None, None, &mut packed_bytes) {
        Ok(map) => map,
        Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
    };

    assert!(!offsets.contains_key(&(aligned_base, huge_size)));
    assert_eq!(packed_bytes.len(), 1_024);
    assert_eq!(offsets.len(), 2);
    let Some(&off_a) = offsets.get(&(aligned_base, 1_024)) else {
        panic!("missing valid slice A");
    };
    let Some(&off_b) = offsets.get(&(aligned_base + 256, 768)) else {
        panic!("missing valid slice B");
    };
    assert_eq!(off_a, 0);
    assert_eq!(off_b, 256);
    let Some(expected) = backing.read_at(head_pad, 1_024) else {
        panic!("backing read failed");
    };
    assert_eq!(packed_bytes, expected);
}

#[test]
fn unaligned_slice_receives_entry_aligned_staging_offset() {
    let backing = make_patterned_guest_buffer(8_192, 0x77);
    let align = 256usize;
    let align_u64 = 256u64;
    let aligned_base = (backing.addr() + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - backing.addr());

    let unaligned_va = aligned_base + 12;
    let unaligned_size = 128u64;
    let aligned_size = 512u64;
    let mut slices = BTreeSet::new();
    slices.extend([(aligned_base, aligned_size), (unaligned_va, unaligned_size)]);

    let mut packed_bytes = Vec::new();
    let offsets =
        match pack_raw_uma_slices(&slices, align, Some(134_217_728), None, &mut packed_bytes) {
            Ok(map) => map,
            Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
        };

    assert_eq!(offsets.len(), 2);
    let Some(&aligned_off) = offsets.get(&(aligned_base, aligned_size)) else {
        panic!("missing aligned slice");
    };
    let Some(&unaligned_off) = offsets.get(&(unaligned_va, unaligned_size)) else {
        panic!("missing unaligned slice");
    };
    assert_eq!(aligned_off % align_u64, 0);
    assert_eq!(unaligned_off % align_u64, 0);
    let u_start = expect_usize(unaligned_off);
    let Some(expected_unaligned) = backing.read_at(head_pad + 12, 128) else {
        panic!("backing read failed");
    };
    assert_eq!(
        &packed_bytes[u_start..u_start + 128],
        expected_unaligned.as_slice()
    );
}

#[test]
fn span_with_unmapped_interior_hole_falls_back_to_valid_subslices() {
    let store = MockPageStore::new();
    let va_head = 0x0000_2000_0000_0000u64;
    let va_tail = va_head + 0x2000;
    let head_bytes = vec![0xA5u8; 0x1000];
    let tail_bytes = vec![0x5Au8; 0x1000];
    store.set_virtual_range(va_head, head_bytes.clone());
    store.set_virtual_range(va_tail, tail_bytes.clone());

    let mut slices = BTreeSet::new();
    slices.extend([(va_head, 0x3000), (va_head, 0x1000), (va_tail, 0x1000)]);

    let mut packed_bytes = Vec::new();
    let page_store_ref: &dyn PhysicalPageStore = store.as_ref();
    let offsets = match pack_raw_uma_slices(
        &slices,
        256,
        Some(134_217_728),
        Some(page_store_ref),
        &mut packed_bytes,
    ) {
        Ok(map) => map,
        Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
    };

    assert!(!offsets.contains_key(&(va_head, 0x3000)));
    assert_eq!(offsets.len(), 2);
    let Some(&head_off) = offsets.get(&(va_head, 0x1000)) else {
        panic!("missing valid head sub-slice");
    };
    let Some(&tail_off) = offsets.get(&(va_tail, 0x1000)) else {
        panic!("missing valid tail sub-slice");
    };
    assert_eq!(head_off % 256, 0);
    assert_eq!(tail_off % 256, 0);
    let h = expect_usize(head_off);
    let t = expect_usize(tail_off);
    assert_eq!(&packed_bytes[h..h + 0x1000], head_bytes.as_slice());
    assert_eq!(&packed_bytes[t..t + 0x1000], tail_bytes.as_slice());
}

#[test]
fn execute_command_lists_coalesces_overlapping_raw_uma_vertex_buffers() {
    let h = DrawHarness::new(b"uma_coalesce_e2e_vs");
    let backing = make_patterned_guest_buffer(8_192, 0x29);
    let align_u64 = 256u64;
    let aligned_base = (backing.addr() + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - backing.addr());
    let vbvs = [
        D3D12VertexBufferView {
            buffer_location: aligned_base,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 256,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: aligned_base + 512,
            size_in_bytes: 2_048,
            stride_in_bytes: 16,
        },
    ];

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 3, ptr_u64(vbvs.as_ptr())]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = h.mock.snapshot();
    assert_eq!(snap.uploads.len(), 1);
    let (staging_buf, upload_off, ref uploaded) = snap.uploads[0];
    assert_eq!(upload_off, 0);
    assert_eq!(uploaded.len(), 2_560);
    let Some(expected_union) = backing.read_at(head_pad, 2_560) else {
        panic!("backing read failed");
    };
    assert_eq!(uploaded.as_slice(), expected_union.as_slice());

    let mut bound_offsets = Vec::new();
    for op in &snap.submitted_ops {
        if let RecordedGpuOp::BindVertexBuffers { buffers, .. } = op {
            for b in buffers {
                assert_eq!(b.buffer, staging_buf);
                bound_offsets.push(b.offset);
            }
        }
    }
    assert_eq!(bound_offsets, vec![0, 256, 512]);
    h.release();
}

#[test]
fn raw_uma_pack_skips_slices_over_max_buffer_size_and_coalesces_valid_overlap() {
    let backing = make_patterned_guest_buffer(16_384, 0x63);
    let align = 256usize;
    let align_u64 = 256u64;
    let aligned_base = (backing.addr() + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - backing.addr());
    let max_buffer_size = Some(2_048u64);

    let mut slices = BTreeSet::new();
    slices.extend([
        (aligned_base, 4_096),
        (aligned_base, 1_536),
        (aligned_base + 1_024, 1_536),
        (aligned_base + 4_096, 1_024),
        (aligned_base + 5_120, 1_024),
    ]);

    let mut packed_bytes = Vec::new();
    let offsets =
        match pack_raw_uma_slices(&slices, align, max_buffer_size, None, &mut packed_bytes) {
            Ok(map) => map,
            Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
        };

    assert!(!offsets.contains_key(&(aligned_base, 4_096)));
    assert_eq!(offsets.len(), 4);
    assert_eq!(offsets.get(&(aligned_base, 1_536)), Some(&0));
    assert_eq!(offsets.get(&(aligned_base + 1_024, 1_536)), Some(&1_024));
    assert_eq!(offsets.get(&(aligned_base + 4_096, 1_024)), Some(&2_560));
    assert_eq!(offsets.get(&(aligned_base + 5_120, 1_024)), Some(&3_584));
    assert_eq!(packed_bytes.len(), 4_608);

    let Some(expected_ab) = backing.read_at(head_pad, 2_560) else {
        panic!("backing read AB failed");
    };
    let Some(expected_cd) = backing.read_at(head_pad + 4_096, 2_048) else {
        panic!("backing read CD failed");
    };
    assert_eq!(&packed_bytes[0..2_560], expected_ab.as_slice());
    assert_eq!(&packed_bytes[2_560..4_608], expected_cd.as_slice());
}

#[test]
fn raw_uma_pack_probes_small_batch_without_snapshot_and_large_batch_with_snapshot() {
    let base_va = 0x0000_2900_0000_0000u64;
    let slice_bytes = 256usize;
    let slice_bytes_u64 = expect_u64(slice_bytes);
    let large_count = worker_count().get().saturating_mul(2).max(64) + 1;
    let total_bytes = large_count * slice_bytes;
    let backing: Vec<u8> = (0..total_bytes)
        .map(|idx| u8::try_from((idx * 13 + 7) & 0xFF).unwrap_or(0))
        .collect();
    let store = CountingLivePageStore::new(base_va, backing.clone());
    store.set_mapped_ranges(vec![(base_va, base_va + expect_u64(total_bytes))]);

    let mut small_slices = BTreeSet::new();
    for idx in 0..4usize {
        small_slices.extend([(base_va + expect_u64(idx * slice_bytes), slice_bytes_u64)]);
    }
    let mut small_packed = Vec::new();
    let small_offsets = match pack_raw_uma_slices(
        &small_slices,
        slice_bytes,
        Some(1 << 20),
        Some(&store),
        &mut small_packed,
    ) {
        Ok(map) => map,
        Err(err) => panic!("small pack_raw_uma_slices failed: {err:?}"),
    };
    assert_eq!(small_offsets.len(), 4);
    assert_eq!(small_packed, backing[..4 * slice_bytes]);
    assert_eq!(store.snapshot_calls(), 0);

    let mut large_slices = BTreeSet::new();
    for idx in 0..large_count {
        large_slices.extend([(base_va + expect_u64(idx * slice_bytes), slice_bytes_u64)]);
    }
    let mut large_packed = Vec::new();
    let large_offsets = match pack_raw_uma_slices(
        &large_slices,
        slice_bytes,
        Some(1 << 20),
        Some(&store),
        &mut large_packed,
    ) {
        Ok(map) => map,
        Err(err) => panic!("large pack_raw_uma_slices failed: {err:?}"),
    };
    assert_eq!(large_offsets.len(), large_count);
    assert_eq!(large_packed, backing);
    assert_eq!(store.snapshot_calls(), 1);
}
