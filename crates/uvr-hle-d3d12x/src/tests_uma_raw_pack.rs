// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};

use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::PhysicalPageStore;

use super::pack_raw_uma_slices;
use crate::parallel_work::worker_count;
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_uma_dirty_track::CountingLivePageStore;

pub(super) fn expect_usize(v: u64) -> usize {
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

pub(super) fn make_patterned_guest_buffer(len: usize, seed: u8) -> GuestBuffer {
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

pub(super) fn aligned_base_and_pad(backing: &GuestBuffer, align_u64: u64) -> (u64, usize) {
    let aligned_base = (backing.addr() + align_u64 - 1) & !(align_u64 - 1);
    let head_pad = expect_usize(aligned_base - backing.addr());
    (aligned_base, head_pad)
}

pub(super) fn read_backing(backing: &GuestBuffer, offset: usize, len: usize) -> Vec<u8> {
    let Some(bytes) = backing.read_at(offset, len) else {
        panic!("backing read failed at offset {offset} len {len}");
    };
    bytes
}

fn pack_or_panic(
    raw_slices: &BTreeSet<(u64, u64)>,
    vb_ib_slices: &BTreeSet<(u64, u64)>,
    align: usize,
    max_buffer_size: Option<u64>,
    page_store: Option<&dyn PhysicalPageStore>,
    packed_bytes: &mut Vec<u8>,
) -> HashMap<(u64, u64), u64> {
    match with_readability(page_store, |map| {
        pack_raw_uma_slices(
            raw_slices,
            vb_ib_slices,
            align,
            max_buffer_size,
            map,
            packed_bytes,
        )
    }) {
        Ok(map) => map,
        Err(err) => panic!("pack_raw_uma_slices failed: {err:?}"),
    }
}

#[test]
fn overlapping_aligned_slices_coalesce_into_single_union_span() {
    let buf_len = 65_536usize;
    let backing = make_patterned_guest_buffer(buf_len, 0x11);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);
    assert!(buf_len - head_pad >= 32_768);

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
    let slices: BTreeSet<(u64, u64)> = specs.iter().map(|&(r, s)| (aligned_base + r, s)).collect();
    let empty = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(
        &slices,
        &empty,
        256,
        Some(134_217_728),
        None,
        &mut packed_bytes,
    );

    assert_eq!(packed_bytes.len(), 32_768);
    assert_eq!(offsets.len(), specs.len());
    for (rel, size) in specs {
        let va = aligned_base + rel;
        let Some(&staged_off) = offsets.get(&(va, size)) else {
            panic!("missing staged offset for ({va:#x}, {size})");
        };
        assert_eq!(staged_off % 256, 0);
        let start = expect_usize(staged_off);
        let len = expect_usize(size);
        let expected = read_backing(&backing, head_pad + expect_usize(rel), len);
        assert_eq!(&packed_bytes[start..start + len], expected.as_slice());
    }
}

#[test]
fn unreadable_huge_slice_does_not_poison_overlapping_valid_slice() {
    let valid_len = 4_096usize;
    let backing = make_patterned_guest_buffer(valid_len, 0x42);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);
    assert!(expect_u64(valid_len - head_pad) >= 1_024);

    let huge_size = u64::from(u32::MAX) * 64;
    let slices: BTreeSet<(u64, u64)> = [
        (aligned_base, huge_size),
        (aligned_base, 1_024),
        (aligned_base + 256, 768),
    ]
    .into_iter()
    .collect();
    let empty = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(&slices, &empty, 256, None, None, &mut packed_bytes);

    assert!(!offsets.contains_key(&(aligned_base, huge_size)));
    assert_eq!(packed_bytes.len(), 1_024);
    assert_eq!(offsets.len(), 2);
    assert_eq!(offsets.get(&(aligned_base, 1_024)), Some(&0));
    assert_eq!(offsets.get(&(aligned_base + 256, 768)), Some(&256));
    assert_eq!(packed_bytes, read_backing(&backing, head_pad, 1_024));
}

#[test]
fn unaligned_slice_receives_entry_aligned_staging_offset() {
    let backing = make_patterned_guest_buffer(8_192, 0x77);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let unaligned_va = aligned_base + 12;
    let slices: BTreeSet<(u64, u64)> = [(aligned_base, 512), (unaligned_va, 128)]
        .into_iter()
        .collect();
    let empty = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(
        &slices,
        &empty,
        256,
        Some(134_217_728),
        None,
        &mut packed_bytes,
    );

    assert_eq!(offsets.len(), 2);
    let Some(&aligned_off) = offsets.get(&(aligned_base, 512)) else {
        panic!("missing aligned slice");
    };
    let Some(&unaligned_off) = offsets.get(&(unaligned_va, 128)) else {
        panic!("missing unaligned slice");
    };
    assert_eq!(aligned_off % 256, 0);
    assert_eq!(unaligned_off % 256, 0);
    let u_start = expect_usize(unaligned_off);
    assert_eq!(
        &packed_bytes[u_start..u_start + 128],
        read_backing(&backing, head_pad + 12, 128).as_slice()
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

    let slices: BTreeSet<(u64, u64)> = [(va_head, 0x3000), (va_head, 0x1000), (va_tail, 0x1000)]
        .into_iter()
        .collect();
    let empty = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let page_store_ref: &dyn PhysicalPageStore = store.as_ref();
    let offsets = pack_or_panic(
        &slices,
        &empty,
        256,
        Some(134_217_728),
        Some(page_store_ref),
        &mut packed_bytes,
    );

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
fn raw_uma_pack_skips_slices_over_max_buffer_size_and_coalesces_valid_overlap() {
    let backing = make_patterned_guest_buffer(16_384, 0x63);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let slices: BTreeSet<(u64, u64)> = [
        (aligned_base, 4_096),
        (aligned_base, 1_536),
        (aligned_base + 1_024, 1_536),
        (aligned_base + 4_096, 1_024),
        (aligned_base + 5_120, 1_024),
    ]
    .into_iter()
    .collect();
    let empty = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(&slices, &empty, 256, Some(2_048), None, &mut packed_bytes);

    assert!(!offsets.contains_key(&(aligned_base, 4_096)));
    assert_eq!(offsets.len(), 4);
    assert_eq!(offsets.get(&(aligned_base, 1_536)), Some(&0));
    assert_eq!(offsets.get(&(aligned_base + 1_024, 1_536)), Some(&1_024));
    assert_eq!(offsets.get(&(aligned_base + 4_096, 1_024)), Some(&2_560));
    assert_eq!(offsets.get(&(aligned_base + 5_120, 1_024)), Some(&3_584));
    assert_eq!(packed_bytes.len(), 4_608);
    assert_eq!(
        &packed_bytes[0..2_560],
        read_backing(&backing, head_pad, 2_560).as_slice()
    );
    assert_eq!(
        &packed_bytes[2_560..4_608],
        read_backing(&backing, head_pad + 4_096, 2_048).as_slice()
    );
}

#[test]
fn raw_uma_pack_takes_one_snapshot_for_small_and_large_batches() {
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

    let empty = BTreeSet::new();
    let small_slices: BTreeSet<(u64, u64)> = (0..4usize)
        .map(|i| (base_va + expect_u64(i * slice_bytes), slice_bytes_u64))
        .collect();
    let mut small_packed = Vec::new();
    let small_offsets = pack_or_panic(
        &small_slices,
        &empty,
        slice_bytes,
        Some(1 << 20),
        Some(&store),
        &mut small_packed,
    );
    assert_eq!(small_offsets.len(), 4);
    assert_eq!(small_packed, backing[..4 * slice_bytes]);
    assert_eq!(store.snapshot_calls(), 1);
    store.reset_counts();

    let large_slices: BTreeSet<(u64, u64)> = (0..large_count)
        .map(|i| (base_va + expect_u64(i * slice_bytes), slice_bytes_u64))
        .collect();
    let mut large_packed = Vec::new();
    let large_offsets = pack_or_panic(
        &large_slices,
        &empty,
        slice_bytes,
        Some(1 << 20),
        Some(&store),
        &mut large_packed,
    );
    assert_eq!(large_offsets.len(), large_count);
    assert_eq!(large_packed, backing);
    assert_eq!(store.snapshot_calls(), 1);
}

#[test]
fn overlapping_unaligned_vb_ib_slices_coalesce_preserving_natural_alignment() {
    let backing = make_patterned_guest_buffer(16_384, 0x33);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let specs: [(u64, u64); 5] = [
        (80, 4_096),
        (176, 4_000),
        (272, 3_904),
        (8_198, 256),
        (8_212, 256),
    ];
    let vb_ib_slices: BTreeSet<(u64, u64)> =
        specs.iter().map(|&(r, s)| (aligned_base + r, s)).collect();
    let desc_slices = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(
        &desc_slices,
        &vb_ib_slices,
        256,
        Some(134_217_728),
        None,
        &mut packed_bytes,
    );

    assert_eq!(offsets.len(), specs.len());
    assert!(packed_bytes.len() <= 4_096 + 270 + 16);
    for (rel, size) in specs {
        let va = aligned_base + rel;
        let Some(&staged_off) = offsets.get(&(va, size)) else {
            panic!("missing staged offset for ({va:#x}, {size})");
        };
        assert_eq!(staged_off % 16, va % 16);
        let start = expect_usize(staged_off);
        let len = expect_usize(size);
        assert_eq!(
            &packed_bytes[start..start + len],
            read_backing(&backing, head_pad + expect_usize(rel), len).as_slice()
        );
    }
}

#[test]
fn overlapping_unaligned_descriptor_slices_keep_entry_alignment() {
    let backing = make_patterned_guest_buffer(8_192, 0x55);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let specs: [(u64, u64); 2] = [(80, 512), (176, 512)];
    let desc_slices: BTreeSet<(u64, u64)> =
        specs.iter().map(|&(r, s)| (aligned_base + r, s)).collect();
    let vb_ib_slices = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(
        &desc_slices,
        &vb_ib_slices,
        256,
        Some(134_217_728),
        None,
        &mut packed_bytes,
    );

    assert_eq!(offsets.len(), specs.len());
    for (rel, size) in specs {
        let va = aligned_base + rel;
        let Some(&staged_off) = offsets.get(&(va, size)) else {
            panic!("missing descriptor offset for ({va:#x}, {size})");
        };
        assert_eq!(staged_off % 256, 0);
        let start = expect_usize(staged_off);
        let len = expect_usize(size);
        assert_eq!(
            &packed_bytes[start..start + len],
            read_backing(&backing, head_pad + expect_usize(rel), len).as_slice()
        );
    }
}

#[test]
fn shared_vb_ib_and_descriptor_slice_uses_entry_alignment() {
    let backing = make_patterned_guest_buffer(8_192, 0x91);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let shared = (aligned_base + 80, 512u64);
    let vb_only = (aligned_base + 176, 416u64);
    let desc_slices: BTreeSet<(u64, u64)> = [shared].into_iter().collect();
    let vb_ib_slices: BTreeSet<(u64, u64)> = [shared, vb_only].into_iter().collect();

    let mut packed_bytes = Vec::new();
    let offsets = pack_or_panic(
        &desc_slices,
        &vb_ib_slices,
        256,
        Some(134_217_728),
        None,
        &mut packed_bytes,
    );

    assert_eq!(offsets.len(), 2);
    let Some(&shared_off) = offsets.get(&shared) else {
        panic!("missing shared slice offset");
    };
    let Some(&vb_off) = offsets.get(&vb_only) else {
        panic!("missing vb-only slice offset");
    };
    assert_eq!(shared_off % 256, 0);
    assert_eq!(vb_off % 16, vb_only.0 % 16);
    assert_eq!(
        &packed_bytes[expect_usize(shared_off)..expect_usize(shared_off) + 512],
        read_backing(&backing, head_pad + 80, 512).as_slice()
    );
    assert_eq!(
        &packed_bytes[expect_usize(vb_off)..expect_usize(vb_off) + 416],
        read_backing(&backing, head_pad + 176, 416).as_slice()
    );
}

#[test]
fn vb_ib_span_with_unmapped_interior_hole_falls_back_preserving_natural_alignment() {
    let store = MockPageStore::new();
    let va_head = 0x0000_2100_0000_0000u64;
    let va_tail = va_head + 0x2000;
    let head_bytes: Vec<u8> = (0..0x1000usize)
        .map(|i| u8::try_from(i & 0xFF).unwrap_or(0))
        .collect();
    let tail_bytes: Vec<u8> = (0..0x1000usize)
        .map(|i| u8::try_from((i.wrapping_mul(3) + 5) & 0xFF).unwrap_or(0))
        .collect();
    store.set_virtual_range(va_head, head_bytes.clone());
    store.set_virtual_range(va_tail, tail_bytes.clone());

    let head_slice = (va_head + 6, 0x0800u64);
    let tail_slice = (va_tail + 20, 0x0800u64);
    let vb_ib_slices: BTreeSet<(u64, u64)> = [(va_head + 6, 0x2800), head_slice, tail_slice]
        .into_iter()
        .collect();
    let desc_slices = BTreeSet::new();
    let mut packed_bytes = Vec::new();
    let page_store_ref: &dyn PhysicalPageStore = store.as_ref();
    let offsets = pack_or_panic(
        &desc_slices,
        &vb_ib_slices,
        256,
        Some(134_217_728),
        Some(page_store_ref),
        &mut packed_bytes,
    );

    assert!(!offsets.contains_key(&(va_head + 6, 0x2800)));
    assert_eq!(offsets.len(), 2);
    let Some(&head_off) = offsets.get(&head_slice) else {
        panic!("missing valid head vb/ib sub-slice");
    };
    let Some(&tail_off) = offsets.get(&tail_slice) else {
        panic!("missing valid tail vb/ib sub-slice");
    };
    assert_eq!(head_off % 16, head_slice.0 % 16);
    assert_eq!(tail_off % 16, tail_slice.0 % 16);
    assert_eq!(
        &packed_bytes[expect_usize(head_off)..expect_usize(head_off) + 0x0800],
        &head_bytes[6..6 + 0x0800]
    );
    assert_eq!(
        &packed_bytes[expect_usize(tail_off)..expect_usize(tail_off) + 0x0800],
        &tail_bytes[20..20 + 0x0800]
    );
}
