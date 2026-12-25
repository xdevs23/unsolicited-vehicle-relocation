// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;

use super::PageDigestTable;

const DIGEST: [u8; 32] = [7; 32];

fn table_with(pages: impl IntoIterator<Item = u64>) -> PageDigestTable {
    let mut table = PageDigestTable::default();
    table.extend(pages.into_iter().map(|page| (page, DIGEST)));
    table
}

fn runs(table: &PageDigestTable) -> Vec<(u64, u64)> {
    table
        .digested_runs
        .end_by_start
        .iter()
        .map(|(&start, &end)| (start, end))
        .collect()
}

#[test]
fn a_fully_digested_range_is_skipped_through_one_run_whatever_its_page_count() {
    const PAGES: u64 = 250_000;
    let table = table_with(0..PAGES);
    assert_eq!(runs(&table), [(0, PAGES)]);
    assert_eq!(table.undigested_within(&[(0, PAGES), (17, 4_000)]), []);
    assert_eq!(
        table.undigested_within(&[(PAGES - 1, PAGES + 3)]),
        [(PAGES, PAGES + 3)]
    );
}

#[test]
fn out_of_order_pages_join_into_the_runs_around_them() {
    let table = table_with([5, 3, 9, 4, 8, 6, 7]);
    assert_eq!(runs(&table), [(3, 10)]);
    let split = table_with([0, 1, 4, 5, 8]);
    assert_eq!(runs(&split), [(0, 2), (4, 6), (8, 9)]);
    assert_eq!(
        split.undigested_within(&[(1, 10)]),
        [(2, 4), (6, 8), (9, 10)]
    );
}

#[test]
fn evicted_pages_are_undigested_again_and_leave_shared_snapshots_untouched() {
    let mut table = table_with(0..10);
    let held = table.shared();
    table.evict_ranges(&[(2, 4), (9, 20)]);
    assert_eq!(runs(&table), [(0, 2), (4, 9)]);
    table.evict_page(5);
    table.evict_page(5);
    assert_eq!(
        table.undigested_within(&[(0, 10)]),
        [(2, 4), (5, 6), (9, 10)]
    );
    assert_eq!(held.len(), 10);
    assert!(!Arc::ptr_eq(&held, &table.shared()));
    table.evict_ranges(&[(0, u64::MAX)]);
    assert!(table.is_empty());
    assert_eq!(runs(&table), []);
}

#[test]
fn runs_always_describe_exactly_the_pages_that_hold_a_digest() {
    let mut table = PageDigestTable::default();
    let mut model: HashSet<u64> = HashSet::new();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..4_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let start = state % 64;
        let end = start + (state >> 8) % 9;
        match (state >> 16) % 3 {
            0 => {
                table.extend((start..end).rev().map(|page| (page, DIGEST)));
                model.extend(start..end);
            }
            1 => {
                table.evict_ranges(&[(start, end)]);
                model.retain(|page| !(start..end).contains(page));
            }
            _ => {
                table.evict_page(start);
                model.retain(|&page| page != start);
            }
        }
        let missing: Vec<u64> = table
            .undigested_within(&[(0, 80)])
            .into_iter()
            .flat_map(|(s, e)| s..e)
            .collect();
        let expected: Vec<u64> = (0..80).filter(|page| !model.contains(page)).collect();
        assert_eq!(missing, expected);
        assert_eq!(table.shared().len(), model.len());
    }
}

#[test]
fn unsorted_and_overlapping_evict_ranges_keep_digests_and_runs_in_sync() {
    let mut table = table_with(0..16);
    table.evict_ranges(&[(8, 400), (0, 2)]);
    assert_eq!(runs(&table), [(2, 8)]);
    assert_eq!(table.undigested_within(&[(0, 16)]), [(0, 2), (8, 16)]);
    assert_eq!(table.shared().len(), 6);
    for page in 2..8 {
        assert!(table.shared().contains_key(&page));
    }

    let mut overlapping = table_with(0..20);
    overlapping.evict_ranges(&[(10, 500), (4, 12), (0, 5)]);
    assert!(overlapping.is_empty());
    assert_eq!(runs(&overlapping), []);
    assert_eq!(overlapping.undigested_within(&[(0, 20)]), [(0, 20)]);
}
