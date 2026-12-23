// SPDX-License-Identifier: MIT

use super::{ReadableRun, probe_readable_runs, probe_whole_run};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::tests_page_mappings::MockPageStore;
use crate::uma_read::LiveUmaSource;

const BASE_VA: u64 = 0x0000_2A00_0000_0000;

fn narrowed_one(run: Option<ReadableRun>) -> Option<(u64, u64)> {
    run.map(|run| {
        assert_eq!(run.source, LiveUmaSource::PageStore);
        (run.skipped_pages, run.pages)
    })
}

fn narrowed_all(runs: Vec<ReadableRun>) -> Vec<(u64, u64)> {
    runs.into_iter()
        .map(|run| {
            assert_eq!(run.source, LiveUmaSource::PageStore);
            (run.skipped_pages, run.pages)
        })
        .collect()
}

#[test]
fn partially_mapped_run_is_narrowed_to_its_readable_head_or_tail() {
    let store = MockPageStore::new();
    store.set_virtual_range(BASE_VA, vec![1u8; 5 * BUFFER_SYNC_PAGE_LEN]);
    let probe = |first_page: i64, len: usize| {
        let addr = BASE_VA.saturating_add_signed(first_page * 4096);
        narrowed_all(
            probe_readable_runs(addr, len, Some(store.as_ref()))
                .unwrap_or_else(|err| panic!("probe failed: {err:?}")),
        )
    };
    let pages = |count: usize| count * BUFFER_SYNC_PAGE_LEN;

    assert_eq!(probe(0, pages(5)), vec![(0, 5)]);
    assert_eq!(probe(1, pages(3) + 7), vec![(0, 4)]);
    assert_eq!(probe(2, pages(16)), vec![(0, 3)]);
    assert_eq!(probe(4, pages(2)), vec![(0, 1)]);
    assert_eq!(probe(-3, pages(5)), vec![(3, 2)]);
    assert_eq!(probe(-3, pages(4) + 100), vec![(3, 2)]);
    assert_eq!(probe(5, pages(8)), Vec::new());
    assert_eq!(probe(5, pages(1)), Vec::new());
}

#[test]
fn disjoint_mapped_runs_between_unmapped_holes_are_all_returned() {
    let store = MockPageStore::new();
    let pages = |count: usize| count * BUFFER_SYNC_PAGE_LEN;
    store.set_virtual_range(BASE_VA, vec![1u8; pages(4)]);
    store.set_virtual_range(BASE_VA + 6 * BUFFER_SYNC_PAGE_SIZE, vec![2u8; pages(4)]);
    let probe = |first_page: u64, page_count: usize| {
        let addr = BASE_VA + first_page * BUFFER_SYNC_PAGE_SIZE;
        narrowed_all(
            probe_readable_runs(addr, pages(page_count), Some(store.as_ref()))
                .unwrap_or_else(|err| panic!("probe failed: {err:?}")),
        )
    };

    assert_eq!(probe(0, 12), vec![(0, 4), (6, 4)]);
    assert_eq!(probe(0, 10), vec![(0, 4), (6, 4)]);
    assert_eq!(probe(4, 8), vec![(2, 4)]);
    assert_eq!(probe(4, 2), Vec::new());
}

#[test]
fn whole_run_probe_rejects_a_run_with_an_unmapped_tail() {
    let store = MockPageStore::new();
    store.set_virtual_range(BASE_VA, vec![1u8; BUFFER_SYNC_PAGE_LEN]);
    let probe = |len| {
        narrowed_one(
            probe_whole_run(BASE_VA, len, Some(store.as_ref()))
                .unwrap_or_else(|err| panic!("probe failed: {err:?}")),
        )
    };
    assert_eq!(probe(BUFFER_SYNC_PAGE_LEN), Some((0, 1)));
    assert_eq!(probe(2 * BUFFER_SYNC_PAGE_LEN), None);
    assert_eq!(BUFFER_SYNC_PAGE_SIZE, 4096);
}
