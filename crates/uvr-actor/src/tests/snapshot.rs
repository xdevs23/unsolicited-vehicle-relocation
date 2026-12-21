// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};
use std::thread;

use crate::sync::lock_unpoisoned;
use crate::{ConsistentCell, Latest, PublishedMap};

use super::TestBarrier;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameStats {
    frame: u64,
    double_frame: u64,
}

#[test]
fn latest_concurrent_readers_never_see_torn_state() {
    let latest = Latest::new(FrameStats {
        frame: 0,
        double_frame: 0,
    });
    let total_updates = 2_000_u64;
    let reader_count = 4_usize;
    let start = Arc::new(TestBarrier::new(reader_count + 1));
    let finish = Arc::new(TestBarrier::new(reader_count + 1));

    thread::scope(|scope| {
        for _ in 0..reader_count {
            let reader = latest.reader();
            let start_ref = Arc::clone(&start);
            let finish_ref = Arc::clone(&finish);
            let handle = scope.spawn(move || {
                start_ref.wait();
                let mut last_frame = 0_u64;
                for _ in 0..total_updates {
                    let snapshot = reader.load();
                    assert_eq!(snapshot.double_frame, snapshot.frame * 2);
                    assert!(snapshot.frame >= last_frame);
                    last_frame = snapshot.frame;
                }
                finish_ref.wait();
                let final_snap = reader.load();
                assert_eq!(final_snap.frame, total_updates);
                assert_eq!(final_snap.double_frame, total_updates * 2);
                assert_eq!(reader.version(), total_updates);
            });
            drop(handle);
        }

        start.wait();
        for frame in 1..=total_updates {
            let version = latest.publish(FrameStats {
                frame,
                double_frame: frame * 2,
            });
            assert_eq!(version, frame);
        }
        finish.wait();
    });

    assert_eq!(latest.version(), total_updates);
    assert_eq!(latest.load().frame, total_updates);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WriteTag {
    writer_id: u64,
    step: u64,
}

#[test]
fn latest_multi_writer_versions_strictly_match_final_published_value() {
    let latest = Latest::new(WriteTag {
        writer_id: 0,
        step: 0,
    });
    let writer_count = 6_u64;
    let updates_per_writer = 400_u64;
    let total = writer_count * updates_per_writer;
    let log: Arc<Mutex<Vec<(u64, WriteTag)>>> = Arc::new(Mutex::new(Vec::new()));
    let start = Arc::new(TestBarrier::new(usize::try_from(writer_count).unwrap_or(1)));

    thread::scope(|scope| {
        for writer_id in 1..=writer_count {
            let latest_ref = latest.clone();
            let log_ref = Arc::clone(&log);
            let start_ref = Arc::clone(&start);
            let handle = scope.spawn(move || {
                let mut local = Vec::new();
                start_ref.wait();
                for step in 1..=updates_per_writer {
                    let value = WriteTag { writer_id, step };
                    let version = latest_ref.publish(value);
                    local.push((version, value));
                }
                lock_unpoisoned(&log_ref).extend(local);
            });
            drop(handle);
        }
    });

    assert_eq!(latest.version(), total);
    let mut records = lock_unpoisoned(&log).clone();
    records.sort_by_key(|(version, _)| *version);
    assert_eq!(records.len(), usize::try_from(total).unwrap_or(0));
    for (idx, (version, _)) in records.iter().enumerate() {
        assert_eq!(*version, u64::try_from(idx + 1).unwrap_or(0));
    }
    let last_value = records.last().map(|(_, value)| *value);
    assert_eq!(last_value, Some(*latest.load()));
}

#[test]
fn consistent_cell_serializes_concurrent_modifications() {
    let cell = ConsistentCell::new(FrameStats {
        frame: 0,
        double_frame: 0,
    });
    let writer_count = 6_u64;
    let updates_per_writer = 300_u64;
    let start = Arc::new(TestBarrier::new(
        usize::try_from(writer_count).unwrap_or(1) + 1,
    ));

    thread::scope(|scope| {
        let reader = cell.reader();
        let reader_start = Arc::clone(&start);
        let reader_handle = scope.spawn(move || {
            reader_start.wait();
            let mut last_gen = 0_u64;
            for _ in 0..(writer_count * updates_per_writer) {
                let snap = reader.read();
                assert_eq!(snap.double_frame, snap.frame * 2);
                assert!(snap.generation() >= last_gen);
                last_gen = snap.generation();
            }
        });

        let mut writers = Vec::new();
        for _ in 0..writer_count {
            let cell_ref = cell.clone();
            let writer_start = Arc::clone(&start);
            writers.push(scope.spawn(move || {
                writer_start.wait();
                for _ in 0..updates_per_writer {
                    let next_frame = cell_ref.modify(|current| {
                        let next = FrameStats {
                            frame: current.frame + 1,
                            double_frame: current.double_frame + 2,
                        };
                        (next, next.frame)
                    });
                    assert!(next_frame > 0);
                }
            }));
        }

        for writer in writers {
            assert!(writer.join().is_ok());
        }
        assert!(reader_handle.join().is_ok());
    });

    let final_snap = cell.read();
    assert_eq!(final_snap.frame, writer_count * updates_per_writer);
    assert_eq!(
        final_snap.double_frame,
        writer_count * updates_per_writer * 2
    );
    assert_eq!(final_snap.generation(), writer_count * updates_per_writer);

    let reset_gen = cell.store(FrameStats {
        frame: 0,
        double_frame: 0,
    });
    assert_eq!(reset_gen, writer_count * updates_per_writer + 1);
    assert_eq!(cell.read().as_arc().frame, 0);
    assert_eq!(cell.read().into_arc().double_frame, 0);
}

#[test]
fn published_map_snapshots_stay_immutable_under_concurrent_writes() {
    let map: PublishedMap<u32, u64> = PublishedMap::new();
    let reader = map.reader();

    assert!(map.is_empty());
    assert!(reader.is_empty());

    let initial_prev = map.insert(1, 100);
    assert!(initial_prev.is_none());
    let pinned_snapshot = reader.snapshot();
    assert_eq!(pinned_snapshot.len(), 1);
    assert_eq!(pinned_snapshot.get(&1).map(|v| **v), Some(100));

    let reader_count = 4_usize;
    let start = Arc::new(TestBarrier::new(reader_count + 1));

    thread::scope(|scope| {
        for _ in 0..reader_count {
            let reader_clone = reader.clone();
            let start_ref = Arc::clone(&start);
            let handle = scope.spawn(move || {
                start_ref.wait();
                for _ in 0..300 {
                    let snap = reader_clone.snapshot();
                    let mut last_key = None;
                    for (key, value) in &snap {
                        if let Some(prev) = last_key {
                            assert!(*key > prev);
                        }
                        assert_eq!(**value, u64::from(*key) * 100);
                        last_key = Some(*key);
                    }
                }
            });
            drop(handle);
        }

        start.wait();
        for key in 2..=300_u32 {
            let replaced = map.insert(key, u64::from(key) * 100);
            assert!(replaced.is_none());
        }
        for key in 2..=150_u32 {
            let removed = map.remove(&key);
            assert_eq!(removed.as_deref(), Some(&(u64::from(key) * 100)));
        }
    });

    assert_eq!(pinned_snapshot.len(), 1);
    assert_eq!(pinned_snapshot.get(&1).map(|v| **v), Some(100));
    assert!(pinned_snapshot.get(&200).is_none());
    assert_eq!(pinned_snapshot.generation(), 1);

    assert_eq!(map.len(), 151);
    assert_eq!(reader.len(), 151);
    assert_eq!(map.get(&300).as_deref(), Some(&30_000));
    assert_eq!(reader.get(&300).as_deref(), Some(&30_000));

    map.clear();
    assert!(map.is_empty());
    assert!(reader.snapshot().is_empty());
    assert_eq!(pinned_snapshot.len(), 1);
}
