// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use crate::{MapEntry, PersistentMap, PublishedMap};

use super::TestBarrier;

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_range(&mut self, upper: u32) -> u32 {
        let upper_u64 = u64::from(upper);
        match u32::try_from(self.next_u64() % upper_u64) {
            Ok(value) => value,
            Err(err) => panic!("range conversion failed for upper {upper}: {err}"),
        }
    }
}

fn assert_maps_equal<K, V>(actual: &PersistentMap<K, V>, expected: &BTreeMap<K, V>)
where
    K: Ord + std::fmt::Debug,
    V: PartialEq + std::fmt::Debug,
{
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.is_empty(), expected.is_empty());
    let iter = actual.iter();
    assert_eq!(iter.len(), expected.len());
    let actual_pairs: Vec<(&K, &V)> = iter.collect();
    let expected_pairs: Vec<(&K, &V)> = expected.iter().collect();
    assert_eq!(actual_pairs, expected_pairs);
    for (k, v) in expected {
        assert!(actual.contains_key(k));
        assert_eq!(actual.get(k), Some(v));
    }
}

#[test]
fn persistent_map_matches_btreemap_across_randomized_sequences() {
    let mut rng = XorShift64::new(0x9E37_79B9_7F4A_7C15);
    let mut actual: PersistentMap<u32, u64> = PersistentMap::new();
    let mut expected: BTreeMap<u32, u64> = BTreeMap::new();
    let mut checkpoints: Vec<(PersistentMap<u32, u64>, BTreeMap<u32, u64>)> = Vec::new();

    for step in 0..4_000_u64 {
        let op = rng.next_range(100);
        let key = rng.next_range(600);
        if op < 52 {
            let value = step.wrapping_mul(31) ^ u64::from(key);
            assert_eq!(actual.insert(key, value), expected.insert(key, value));
        } else if op < 88 {
            assert_eq!(actual.remove(&key), expected.remove(&key));
        } else if op < 94 {
            let value = step + 1;
            match actual.entry(key) {
                MapEntry::Vacant(vacant) => {
                    assert_eq!(*vacant.key(), key);
                    let occupied = vacant.insert_entry(value);
                    assert_eq!(*occupied.key(), key);
                    assert_eq!(expected.insert(key, value), None);
                }
                MapEntry::Occupied(mut occupied) => {
                    assert_eq!(*occupied.key(), key);
                    assert_eq!(occupied.get(), expected.get(&key));
                    let prev = occupied.insert(value);
                    assert_eq!(prev, expected.insert(key, value));
                }
            }
        } else if op < 98 {
            let divisor = u64::from(rng.next_range(5) + 2);
            actual.retain(|_, v| *v % divisor != 0);
            expected.retain(|_, v| *v % divisor != 0);
        } else {
            let batch = [
                (rng.next_range(600), step),
                (rng.next_range(600), step + 7),
                (rng.next_range(600), step + 13),
            ];
            actual.extend(batch);
            expected.extend(batch);
        }

        if step % 250 == 0 {
            assert_maps_equal(&actual, &expected);
            checkpoints.push((actual.clone(), expected.clone()));
        }
    }

    assert_maps_equal(&actual, &expected);

    for key in 0..600_u32 {
        assert_eq!(actual.remove(&key), expected.remove(&key));
        if key % 75 == 0 {
            assert_maps_equal(&actual, &expected);
        }
    }
    assert!(actual.is_empty());
    assert!(expected.is_empty());

    for (snap_actual, snap_expected) in &checkpoints {
        assert_maps_equal(snap_actual, snap_expected);
    }
}

#[test]
fn persistent_map_handles_ascending_descending_and_borrowed_queries() {
    let mut asc: PersistentMap<u32, u32> = PersistentMap::new();
    let mut asc_ref: BTreeMap<u32, u32> = BTreeMap::new();
    for key in 0..1_200_u32 {
        assert_eq!(asc.insert(key, key * 3), asc_ref.insert(key, key * 3));
    }
    assert_maps_equal(&asc, &asc_ref);
    for key in 0..1_200_u32 {
        assert_eq!(asc.remove(&key), asc_ref.remove(&key));
    }
    assert!(asc.is_empty());

    let mut desc: PersistentMap<u32, u32> = PersistentMap::new();
    let mut desc_ref: BTreeMap<u32, u32> = BTreeMap::new();
    for key in (0..1_200_u32).rev() {
        assert_eq!(desc.insert(key, key * 5), desc_ref.insert(key, key * 5));
    }
    assert_maps_equal(&desc, &desc_ref);
    for key in (0..1_200_u32).rev() {
        assert_eq!(desc.remove(&key), desc_ref.remove(&key));
    }
    assert!(desc.is_empty());

    let mut strings: PersistentMap<String, usize> = PersistentMap::new();
    assert_eq!(strings.insert(String::from("alpha"), 1), None);
    assert_eq!(strings.insert(String::from("beta"), 2), None);
    assert_eq!(strings.get("alpha"), Some(&1));
    assert!(strings.contains_key("beta"));
    assert!(!strings.contains_key("gamma"));
    assert_eq!(strings.remove("alpha"), Some(1));
    assert_eq!(strings.get("alpha"), None);
    assert!(format!("{strings:?}").contains("beta"));

    if let MapEntry::Occupied(occupied) = strings.entry(String::from("beta")) {
        assert_eq!(occupied.remove(), Some(2));
    } else {
        panic!("expected occupied entry for beta");
    }
    assert!(strings.is_empty());

    strings.extend([(String::from("x"), 10), (String::from("y"), 20)]);
    strings.retain(|_, _| false);
    assert!(strings.is_empty());
}

#[test]
fn published_map_structural_sharing_avoids_cloning_untouched_subtrees() {
    let map: PublishedMap<u32, u64> = PublishedMap::new();
    let first_value = Arc::new(10_u64);
    assert!(map.insert_arc(0, Arc::clone(&first_value)).is_none());
    for key in 1..2_000_u32 {
        assert!(map.insert(key, u64::from(key) * 10).is_none());
    }

    let mut snapshots = Vec::new();
    snapshots.push(map.snapshot());
    assert_eq!(Arc::strong_count(&first_value), 2);

    for offset in 0..64_u32 {
        let far_key = 100_000 + offset;
        assert!(map.insert(far_key, u64::from(far_key)).is_none());
        snapshots.push(map.snapshot());
    }

    assert_eq!(Arc::strong_count(&first_value), 2);
    assert_eq!(map.len(), 2_064);
    assert_eq!(snapshots.first().map(crate::MapSnapshot::len), Some(2_000));
    assert_eq!(snapshots.last().map(crate::MapSnapshot::len), Some(2_064));

    assert!(map.get(&0).is_some());
    assert!(map.reader().get(&100_063).is_some());
    assert!(map.reader().get(&99_999).is_none());

    drop(snapshots);
    assert_eq!(Arc::strong_count(&first_value), 2);
    assert!(map.remove(&0).is_some());
    assert_eq!(Arc::strong_count(&first_value), 1);
}

fn writer_base(writer_id: usize) -> u32 {
    match u32::try_from(writer_id) {
        Ok(value) => value * 1_000,
        Err(err) => panic!("writer id overflow: {err}"),
    }
}

#[test]
fn published_map_concurrent_multi_reader_and_multi_writer_consistency() {
    let map: PublishedMap<u32, u64> = PublishedMap::new();
    let reader = map.reader();
    let writer_count = 4_usize;
    let reader_count = 4_usize;
    let keys_per_writer = 250_u32;
    let total_parties = writer_count + reader_count;
    let start = Arc::new(TestBarrier::new(total_parties));

    thread::scope(|scope| {
        let mut reader_handles = Vec::new();
        for _ in 0..reader_count {
            let reader_clone = reader.clone();
            let start_ref = Arc::clone(&start);
            reader_handles.push(scope.spawn(move || {
                start_ref.wait();
                let mut last_gen = 0_u64;
                let mut pinned = Vec::new();
                for round in 0..400_u32 {
                    let snap = reader_clone.snapshot();
                    assert!(snap.generation() >= last_gen);
                    last_gen = snap.generation();

                    let mut count = 0_usize;
                    let mut prev_key = None;
                    for (key, value) in &snap {
                        if let Some(prev) = prev_key {
                            assert!(*key > prev);
                        }
                        assert_eq!(**value, u64::from(*key) * 17 + 3);
                        assert_eq!(snap.get(key).map(|v| **v), Some(**value));
                        prev_key = Some(*key);
                        count += 1;
                    }
                    assert_eq!(count, snap.len());

                    if round % 50 == 0 {
                        let expected_pairs: Vec<(u32, u64)> =
                            snap.iter().map(|(k, v)| (*k, **v)).collect();
                        pinned.push((snap, expected_pairs));
                    }
                }
                for (snap, expected_pairs) in pinned {
                    let current_pairs: Vec<(u32, u64)> =
                        snap.iter().map(|(k, v)| (*k, **v)).collect();
                    assert_eq!(current_pairs, expected_pairs);
                }
            }));
        }

        let mut writer_handles = Vec::new();
        for writer_id in 0..writer_count {
            let map_clone = map.clone();
            let start_ref = Arc::clone(&start);
            writer_handles.push(scope.spawn(move || {
                start_ref.wait();
                let base = writer_base(writer_id);
                for i in 0..keys_per_writer {
                    let key = base + i;
                    let value = u64::from(key) * 17 + 3;
                    assert!(map_clone.insert(key, value).is_none());
                }
                for i in (0..keys_per_writer).step_by(2) {
                    let key = base + i;
                    let value = u64::from(key) * 17 + 3;
                    assert_eq!(map_clone.insert(key, value).as_deref(), Some(&value));
                }
                for i in (0..keys_per_writer).step_by(3) {
                    let key = base + i;
                    let value = u64::from(key) * 17 + 3;
                    assert_eq!(map_clone.remove(&key).as_deref(), Some(&value));
                }
                map_clone.modify(|entries| {
                    entries.retain(|&k, _| !(k >= base && k < base + 30));
                });
            }));
        }

        for handle in writer_handles {
            assert!(handle.join().is_ok());
        }
        for handle in reader_handles {
            assert!(handle.join().is_ok());
        }
    });

    let final_snap = reader.snapshot();
    for writer_id in 0..writer_count {
        let base = writer_base(writer_id);
        for i in 0..keys_per_writer {
            let key = base + i;
            let should_exist = i >= 30 && i % 3 != 0;
            assert_eq!(final_snap.get(&key).is_some(), should_exist);
            if should_exist {
                assert_eq!(
                    final_snap.get(&key).map(|v| **v),
                    Some(u64::from(key) * 17 + 3)
                );
            }
        }
    }
}

#[test]
fn published_map_scales_across_twelve_thousand_inserts_and_removals() {
    let map: PublishedMap<u32, u64> = PublishedMap::new();
    let reader = map.reader();
    let count = 12_000_u32;
    let count_usize = match usize::try_from(count) {
        Ok(value) => value,
        Err(err) => panic!("count conversion failed: {err}"),
    };

    for i in 0..count {
        let key = i.wrapping_mul(2_654_435_761);
        assert!(map.insert(key, u64::from(i)).is_none());
    }
    assert_eq!(map.len(), count_usize);
    assert_eq!(reader.len(), count_usize);

    let full_snap = reader.snapshot();
    assert_eq!(full_snap.len(), count_usize);
    let mut prev = None;
    for (key, _) in &full_snap {
        if let Some(p) = prev {
            assert!(*key > p);
        }
        prev = Some(*key);
    }

    for i in 0..count {
        let key = i.wrapping_mul(2_654_435_761);
        assert_eq!(reader.get(&key).as_deref(), Some(&u64::from(i)));
    }

    for i in 0..count {
        let key = i.wrapping_mul(2_654_435_761);
        assert_eq!(map.remove(&key).as_deref(), Some(&u64::from(i)));
    }
    assert!(map.is_empty());
    assert!(reader.is_empty());
    assert_eq!(full_snap.len(), count_usize);
}

#[test]
fn range_from_floor_starts_at_the_greatest_key_not_above_the_bound() {
    let mut rng = XorShift64::new(0x0123_4567_89AB_CDEF);
    let mut actual: PersistentMap<u32, u32> = PersistentMap::new();
    let mut expected: BTreeMap<u32, u32> = BTreeMap::new();
    assert_eq!(actual.range_from_floor(&5).next(), None);
    for _ in 0..3_000 {
        let key = rng.next_range(4_000) * 4;
        if rng.next_range(4) == 0 {
            assert_eq!(actual.remove(&key), expected.remove(&key));
        } else {
            assert_eq!(actual.insert(key, !key), expected.insert(key, !key));
        }
    }
    for bound in 0..16_100u32 {
        let floor = expected
            .range(..=bound)
            .next_back()
            .map_or(bound, |(&key, _)| key);
        let want: Vec<(&u32, &u32)> = expected.range(floor..).take(40).collect();
        let got: Vec<(&u32, &u32)> = actual.range_from_floor(&bound).take(40).collect();
        assert_eq!(got, want, "bound {bound}");
    }
    assert_eq!(actual.range_from_floor(&0).count(), expected.len());
}
