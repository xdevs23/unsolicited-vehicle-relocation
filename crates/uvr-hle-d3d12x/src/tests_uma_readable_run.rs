// SPDX-License-Identifier: MIT

use super::{ReadableRun, probe_readable_runs, probe_whole_run};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::{UniformPageStore, with_readability};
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
            with_readability(Some(store.as_ref()), |map| {
                probe_readable_runs(addr, len, map)
            })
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
            with_readability(Some(store.as_ref()), |map| {
                probe_readable_runs(addr, pages(page_count), map)
            })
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
            with_readability(Some(store.as_ref()), |map| {
                probe_whole_run(BASE_VA, len, map)
            })
            .unwrap_or_else(|err| panic!("probe failed: {err:?}")),
        )
    };
    assert_eq!(probe(BUFFER_SYNC_PAGE_LEN), Some((0, 1)));
    assert_eq!(probe(2 * BUFFER_SYNC_PAGE_LEN), None);
    assert_eq!(BUFFER_SYNC_PAGE_SIZE, 4096);
}

#[cfg(target_os = "linux")]
#[test]
fn probe_readable_runs_splits_xmem_host_xmem_into_three_homogeneous_runs() {
    let pages = GuardedPages::new(3);
    let page_len = pages.page_size();
    let page_u64 = u64::try_from(page_len).unwrap_or(0);
    let sync_per_os = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    let base = pages.addr();
    pages.write_page(1, &vec![0xCDu8; page_len]);
    pages.protect_none(0);
    pages.protect_none(2);

    let store = UniformPageStore::new(
        0xAA,
        &[
            (base, base + page_u64),
            (base + 2 * page_u64, base + 3 * page_u64),
        ],
    );
    let runs = with_readability(Some(&store), |map| {
        probe_readable_runs(base, 3 * page_len, map)
    })
    .unwrap_or_else(|err| panic!("probe failed: {err:?}"));
    assert_eq!(
        runs,
        vec![
            ReadableRun {
                source: LiveUmaSource::PageStore,
                skipped_pages: 0,
                pages: sync_per_os,
            },
            ReadableRun {
                source: LiveUmaSource::HostProcess,
                skipped_pages: sync_per_os,
                pages: sync_per_os,
            },
            ReadableRun {
                source: LiveUmaSource::PageStore,
                skipped_pages: 2 * sync_per_os,
                pages: sync_per_os,
            },
        ]
    );
}
