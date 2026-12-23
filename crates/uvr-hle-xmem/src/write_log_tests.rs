// SPDX-License-Identifier: MIT

use super::{EXTERNAL_WRITE_LOG_CAPACITY, ExternalWriteLog};

const TILE: u64 = 64 * 1024;

fn capacity_u64() -> u64 {
    u64::try_from(EXTERNAL_WRITE_LOG_CAPACITY).unwrap_or(u64::MAX)
}

fn isolated_tile(index: u64) -> (u64, u64) {
    let start = TILE * (index * 2 + 1);
    (start, start + TILE)
}

#[test]
fn nested_batches_publish_one_coalesced_update_when_the_outermost_finishes() {
    let mut log = ExternalWriteLog::new();
    log.begin_batch();
    log.record_ranges(&[(TILE, 2 * TILE)]);
    log.begin_batch();
    log.record_ranges(&[(3 * TILE, 4 * TILE), (0, 0)]);
    log.finish_batch();
    assert_eq!(log.ranges_since(0), (0, Some(Vec::new())));
    log.record_ranges(&[(2 * TILE, 3 * TILE)]);
    log.finish_batch();

    assert_eq!(log.ranges_since(0), (1, Some(vec![(TILE, 4 * TILE)])));
    assert_eq!(log.entries.len(), 1);

    log.begin_batch();
    log.finish_batch();
    assert_eq!(log.ranges_since(1), (1, Some(Vec::new())));
}

#[test]
fn separate_remaps_with_three_disjoint_ranges_each_stay_retained() {
    let mut log = ExternalWriteLog::new();
    log.record_ranges(&[isolated_tile(0)]);
    let (before, _) = log.ranges_since(0);
    let remaps = 3500u64;
    for remap in 0..remaps {
        log.record_ranges(&[
            isolated_tile(1 + remap),
            isolated_tile(10_000 + remap),
            isolated_tile(20_000 + remap),
        ]);
    }
    let (after, Some(ranges)) = log.ranges_since(before) else {
        panic!("{remaps} scattered remaps must not overflow the write log");
    };
    assert_eq!(after, before + remaps);
    assert_eq!(ranges.len(), 3 * 3500);
}

#[test]
fn repeated_writes_fold_older_entries_without_losing_lagging_readers() {
    let mut log = ExternalWriteLog::new();
    log.record_ranges(&[isolated_tile(500)]);
    let (lagging, _) = log.ranges_since(0);
    let writes = capacity_u64() + 100;
    for write in 0..writes {
        log.record_ranges(&[isolated_tile(write % 7)]);
    }
    let (now, Some(all)) = log.ranges_since(lagging) else {
        panic!("repeated writes to seven tiles must not overflow");
    };
    let expected: Vec<(u64, u64)> = (0..7).map(isolated_tile).collect();
    for tile in &expected {
        assert!(all.contains(tile));
    }
    assert_eq!(
        log.ranges_since(now - 1),
        (now, Some(vec![isolated_tile((writes - 1) % 7)]))
    );
    assert!(log.entries.len() < EXTERNAL_WRITE_LOG_CAPACITY);
}

#[test]
fn more_distinct_ranges_than_capacity_report_overflow_only_to_lagging_readers() {
    let mut log = ExternalWriteLog::new();
    log.record_ranges(&[isolated_tile(0)]);
    let (lagging, _) = log.ranges_since(0);
    for index in 1..=capacity_u64() {
        log.record_ranges(&[isolated_tile(index)]);
    }
    let (now, overflowed) = log.ranges_since(lagging);
    assert_eq!(overflowed, None);
    assert_eq!(
        log.ranges_since(now - 1),
        (now, Some(vec![isolated_tile(capacity_u64())]))
    );
}
