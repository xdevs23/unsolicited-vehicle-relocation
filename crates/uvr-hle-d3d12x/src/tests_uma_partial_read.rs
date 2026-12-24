// SPDX-License-Identifier: MIT

use uvr_runtime_core::PhysicalPageStore;

use super::read_resident_uma_bytes;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::tests_live_uma_fixture::{UniformPageStore, with_readability};
use crate::tests_page_mappings::MockPageStore;

const BASE_VA: u64 = 0x0000_4000_0000_0000;
const PAGES: usize = 8;
const FILL: u8 = 0x5C;

fn page_va(page: u64) -> u64 {
    BASE_VA + page * BUFFER_SYNC_PAGE_SIZE
}

fn read_all(store: &dyn PhysicalPageStore) -> Option<Vec<u8>> {
    with_readability(Some(store), |map| {
        match read_resident_uma_bytes(BASE_VA, PAGES * BUFFER_SYNC_PAGE_LEN, map) {
            Ok(bytes) => bytes,
            Err(err) => panic!("partial read failed: {err:?}"),
        }
    })
}

fn pages_filled_with(resident: &[usize]) -> Vec<u8> {
    let mut expected = vec![0u8; PAGES * BUFFER_SYNC_PAGE_LEN];
    for &page in resident {
        expected[page * BUFFER_SYNC_PAGE_LEN..][..BUFFER_SYNC_PAGE_LEN].fill(FILL);
    }
    expected
}

#[test]
fn unmapped_pages_read_as_zero_wherever_the_holes_are() {
    for resident in [
        vec![5, 6, 7],
        vec![0, 1],
        vec![3],
        vec![0, 7],
        vec![1, 2, 5],
        (0..PAGES).collect(),
    ] {
        let mapped: Vec<(u64, u64)> = resident
            .iter()
            .map(|&page| {
                let page = u64::try_from(page).unwrap_or(0);
                (page_va(page), page_va(page + 1))
            })
            .collect();
        let mut coalesced = mapped;
        crate::buffer_page_sync::coalesce_page_ranges(&mut coalesced);
        assert_eq!(
            read_all(&UniformPageStore::new(FILL, &coalesced)),
            Some(pages_filled_with(&resident)),
            "resident pages {resident:?}"
        );
    }
}

#[test]
fn a_range_without_any_resident_page_is_unreadable() {
    let elsewhere = [(page_va(64), page_va(65))];
    assert_eq!(read_all(&UniformPageStore::new(FILL, &elsewhere)), None);
}

#[test]
fn a_store_without_a_range_snapshot_still_yields_its_resident_tail() {
    let store = MockPageStore::new();
    store.set_virtual_range(page_va(6), vec![FILL; 2 * BUFFER_SYNC_PAGE_LEN]);
    assert_eq!(read_all(store.as_ref()), Some(pages_filled_with(&[6, 7])));
}

#[test]
fn unaligned_reads_next_to_a_hole_preserve_every_resident_byte() {
    let total_len = 3 * BUFFER_SYNC_PAGE_LEN;
    for offset in [256usize, 2048usize] {
        let addr = page_va(0) + u64::try_from(offset).unwrap_or(0);
        let mapped_ranges = [(page_va(0), page_va(1)), (page_va(2), page_va(4))];
        let expected_at = |byte_idx: usize| {
            let abs_off = offset + byte_idx;
            let page_idx = abs_off / BUFFER_SYNC_PAGE_LEN;
            if page_idx == 1 { 0 } else { FILL }
        };
        let expected: Vec<u8> = (0..total_len).map(expected_at).collect();

        let uniform = UniformPageStore::new(FILL, &mapped_ranges);
        let from_vma = with_readability(Some(&uniform), |map| {
            match read_resident_uma_bytes(addr, total_len, map) {
                Ok(bytes) => bytes,
                Err(err) => panic!("unaligned VMA read failed: {err:?}"),
            }
        });
        assert_eq!(from_vma, Some(expected.clone()), "VMA offset {offset}");

        let mock = MockPageStore::new();
        mock.set_virtual_range(page_va(0), vec![FILL; BUFFER_SYNC_PAGE_LEN]);
        mock.set_virtual_range(page_va(2), vec![FILL; 2 * BUFFER_SYNC_PAGE_LEN]);
        let from_mock =
            with_readability(Some(mock.as_ref()), |map| {
                match read_resident_uma_bytes(addr, total_len, map) {
                    Ok(bytes) => bytes,
                    Err(err) => panic!("unaligned MockPageStore read failed: {err:?}"),
                }
            });
        assert_eq!(from_mock, Some(expected), "mock offset {offset}");
    }
}
