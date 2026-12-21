// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::fmt;
use std::iter::FusedIterator;
use std::mem;
use std::sync::Arc;

use crate::persistent_node::{InsertResult, Node, insert_into, remove_from};

pub struct PersistentMap<K, V> {
    root: Option<Arc<Node<K, V>>>,
    len: usize,
}

impl<K, V> Clone for PersistentMap<K, V> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<K, V> Default for PersistentMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> fmt::Debug for PersistentMap<K, V>
where
    K: fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K, V> PersistentMap<K, V> {
    #[must_use]
    pub const fn new() -> Self {
        Self { root: None, len: 0 }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        let mut current = self.root.as_deref()?;
        loop {
            match current
                .entries
                .binary_search_by(|(k, _)| k.borrow().cmp(key))
            {
                Ok(idx) => return current.entries.get(idx).map(|(_, v)| v),
                Err(idx) => current = current.children.get(idx)?,
            }
        }
    }

    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        self.get(key).is_some()
    }

    pub fn clear(&mut self) {
        self.root = None;
        self.len = 0;
    }

    #[must_use]
    pub fn iter(&self) -> MapIter<'_, K, V> {
        MapIter::new(self.root.as_deref(), self.len)
    }
}

impl<K, V> PersistentMap<K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    fn insert_with(&mut self, key: K, value: V, on_replace: impl FnOnce(&mut V, V)) {
        let Some(mut root) = self.root.take() else {
            self.root = Some(Arc::new(Node::leaf((key, value))));
            self.len = 1;
            return;
        };
        match insert_into(&mut root, key, value, on_replace) {
            InsertResult::Replaced => {
                self.root = Some(root);
            }
            InsertResult::Inserted => {
                self.root = Some(root);
                self.len += 1;
            }
            InsertResult::Split { median, right } => {
                self.root = Some(Arc::new(Node::internal(median, root, right)));
                self.len += 1;
            }
        }
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let mut previous = None;
        self.insert_with(key, value, |slot, next| {
            previous = Some(mem::replace(slot, next));
        });
        previous
    }

    fn remove_existing<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let root = self.root.as_mut()?;
        let removed = remove_from(root, key)?;
        self.len -= 1;
        if let Some(current_root) = self.root.as_ref()
            && current_root.entries.is_empty()
        {
            self.root = current_root.children.first().cloned();
        }
        Some(removed)
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        if !self.contains_key(key) {
            return None;
        }
        self.remove_existing(key)
    }

    pub fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        let to_remove: Vec<K> = self
            .iter()
            .filter(|&(k, v)| !predicate(k, v))
            .map(|(k, _)| k.clone())
            .collect();
        if to_remove.is_empty() {
            return;
        }
        if to_remove.len() == self.len {
            self.clear();
            return;
        }
        let expected_len = self.len - to_remove.len();
        for key in to_remove {
            assert!(self.remove_existing(&key).is_some());
        }
        assert_eq!(self.len, expected_len);
    }

    pub fn entry(&mut self, key: K) -> MapEntry<'_, K, V> {
        if self.contains_key(&key) {
            MapEntry::Occupied(OccupiedMapEntry { map: self, key })
        } else {
            MapEntry::Vacant(VacantMapEntry { map: self, key })
        }
    }
}

impl<K, V> Extend<(K, V)> for PersistentMap<K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        for (key, value) in iter {
            self.insert_with(key, value, |slot, next| *slot = next);
        }
    }
}

pub enum MapEntry<'a, K, V> {
    Vacant(VacantMapEntry<'a, K, V>),
    Occupied(OccupiedMapEntry<'a, K, V>),
}

pub struct VacantMapEntry<'a, K, V> {
    map: &'a mut PersistentMap<K, V>,
    key: K,
}

impl<'a, K, V> VacantMapEntry<'a, K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    #[must_use]
    pub const fn key(&self) -> &K {
        &self.key
    }

    pub fn insert_entry(self, value: V) -> OccupiedMapEntry<'a, K, V> {
        assert!(self.map.insert(self.key.clone(), value).is_none());
        OccupiedMapEntry {
            map: self.map,
            key: self.key,
        }
    }
}

pub struct OccupiedMapEntry<'a, K, V> {
    map: &'a mut PersistentMap<K, V>,
    key: K,
}

impl<K, V> OccupiedMapEntry<'_, K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    #[must_use]
    pub const fn key(&self) -> &K {
        &self.key
    }

    #[must_use]
    pub fn get(&self) -> Option<&V> {
        self.map.get(&self.key)
    }

    pub fn insert(&mut self, value: V) -> Option<V> {
        self.map.insert(self.key.clone(), value)
    }

    pub fn remove(self) -> Option<V> {
        self.map.remove(&self.key)
    }
}

pub struct MapIter<'a, K, V> {
    stack: Vec<(&'a Node<K, V>, usize)>,
    remaining: usize,
}

impl<'a, K, V> MapIter<'a, K, V> {
    fn new(root: Option<&'a Node<K, V>>, len: usize) -> Self {
        let mut stack = Vec::new();
        if let Some(root_node) = root {
            Self::push_leftmost(&mut stack, root_node);
        }
        Self {
            stack,
            remaining: len,
        }
    }

    fn push_leftmost(stack: &mut Vec<(&'a Node<K, V>, usize)>, mut node: &'a Node<K, V>) {
        loop {
            stack.push((node, 0));
            match node.children.first() {
                Some(first_child) => node = first_child,
                None => break,
            }
        }
    }
}

impl<'a, K, V> Iterator for MapIter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        let (node, idx) = self.stack.pop()?;
        let entry = node.entries.get(idx)?;
        let next_idx = idx + 1;
        if next_idx < node.entries.len() {
            self.stack.push((node, next_idx));
        }
        if let Some(right_child) = node.children.get(next_idx) {
            Self::push_leftmost(&mut self.stack, right_child);
        }
        self.remaining -= 1;
        Some((&entry.0, &entry.1))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for MapIter<'_, K, V> {
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<K, V> FusedIterator for MapIter<'_, K, V> {}

impl<'a, K, V> IntoIterator for &'a PersistentMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = MapIter<'a, K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod invariant_tests {
    use std::collections::BTreeMap;
    use std::fmt;

    use crate::persistent_node::{MAX_KEYS, MIN_KEYS, Node};

    use super::{MapEntry, PersistentMap};

    struct Lcg(u64);

    impl Lcg {
        fn next_u32(&mut self, upper: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            match u32::try_from((self.0 >> 32) % u64::from(upper)) {
                Ok(value) => value,
                Err(err) => panic!("range conversion failed: {err}"),
            }
        }
    }

    fn verify_node<K: Ord + fmt::Debug, V>(
        node: &Node<K, V>,
        is_root: bool,
        bounds: (Option<&K>, Option<&K>),
        depth: usize,
        leaf_depth: &mut Option<usize>,
        count: &mut usize,
    ) {
        let min_keys = if is_root { 1 } else { MIN_KEYS };
        assert!(node.entries.len() >= min_keys && node.entries.len() <= MAX_KEYS);
        let (lower, upper) = bounds;
        let mut prev = lower;
        for (key, _) in &node.entries {
            if let Some(low) = prev {
                assert!(key > low);
            }
            if let Some(high) = upper {
                assert!(key < high);
            }
            prev = Some(key);
        }
        *count += node.entries.len();
        if node.is_leaf() {
            assert!(node.children.is_empty());
            match leaf_depth {
                Some(expected) => assert_eq!(depth, *expected),
                None => *leaf_depth = Some(depth),
            }
            return;
        }
        assert_eq!(node.children.len(), node.entries.len() + 1);
        for (idx, child) in node.children.iter().enumerate() {
            let lo = idx
                .checked_sub(1)
                .map_or(lower, |i| Some(&node.entries[i].0));
            let hi = node.entries.get(idx).map_or(upper, |(k, _)| Some(k));
            verify_node(child, false, (lo, hi), depth + 1, leaf_depth, count);
        }
    }

    fn verify_invariants<K: Ord + fmt::Debug, V>(map: &PersistentMap<K, V>) -> usize {
        let Some(root) = map.root.as_deref() else {
            assert_eq!(map.len, 0);
            return 0;
        };
        let mut leaf_depth = None;
        let mut count = 0;
        verify_node(root, true, (None, None), 0, &mut leaf_depth, &mut count);
        assert_eq!(count, map.len);
        match leaf_depth {
            Some(depth) => depth + 1,
            None => panic!("non-empty tree must contain at least one leaf"),
        }
    }

    #[test]
    fn btree_structural_invariants_hold_at_depth_three_and_across_mutations() {
        let mut map: PersistentMap<u32, u64> = PersistentMap::new();
        let mut reference: BTreeMap<u32, u64> = BTreeMap::new();
        let mut rng = Lcg(0xD1B5_4A32_D192_ED03);
        let mut checkpoints = Vec::new();
        let mut max_height = 0;

        for i in 0..2_500_u32 {
            let key = i.wrapping_mul(2_654_435_761);
            assert_eq!(
                map.insert(key, u64::from(i)),
                reference.insert(key, u64::from(i))
            );
            if i % 250 == 249 {
                max_height = max_height.max(verify_invariants(&map));
            }
        }
        max_height = max_height.max(verify_invariants(&map));
        assert!(max_height >= 3);
        checkpoints.push((map.clone(), reference.len()));

        for step in 0..2_500_u32 {
            let op = rng.next_u32(100);
            let key = rng.next_u32(3_000).wrapping_mul(2_654_435_761);
            if op < 45 {
                assert_eq!(
                    map.insert(key, u64::from(step)),
                    reference.insert(key, u64::from(step))
                );
            } else if op < 85 {
                assert_eq!(map.remove(&key), reference.remove(&key));
            } else if op < 92 {
                let value = u64::from(step) + 10;
                match map.entry(key) {
                    MapEntry::Vacant(vacant) => {
                        let occupied = vacant.insert_entry(value);
                        assert_eq!(*occupied.key(), key);
                        assert_eq!(reference.insert(key, value), None);
                    }
                    MapEntry::Occupied(mut occupied) => {
                        assert_eq!(occupied.insert(value), reference.insert(key, value));
                    }
                }
            } else if op < 96 {
                let divisor = u64::from(rng.next_u32(6) + 2);
                map.retain(|_, v| *v % divisor != 0);
                reference.retain(|_, v| *v % divisor != 0);
            } else {
                let batch = [
                    (
                        rng.next_u32(3_000).wrapping_mul(2_654_435_761),
                        u64::from(step),
                    ),
                    (
                        rng.next_u32(3_000).wrapping_mul(2_654_435_761),
                        u64::from(step) + 1,
                    ),
                ];
                map.extend(batch);
                reference.extend(batch);
            }
            if step % 125 == 0 {
                max_height = max_height.max(verify_invariants(&map));
                assert_eq!(map.len(), reference.len());
                checkpoints.push((map.clone(), reference.len()));
            }
        }
        assert!(max_height >= 3);
        assert_eq!(verify_invariants(&map) > 0, !reference.is_empty());
        assert_eq!(map.len(), reference.len());

        let remaining_keys: Vec<u32> = reference.keys().copied().collect();
        for (idx, key) in remaining_keys.into_iter().enumerate() {
            assert_eq!(map.remove(&key), reference.remove(&key));
            if idx % 200 == 0 {
                assert_eq!(verify_invariants(&map) > 0, !reference.is_empty());
            }
        }
        assert_eq!(verify_invariants(&map), 0);

        for (snapshot, expected_len) in &checkpoints {
            assert_eq!(verify_invariants(snapshot) > 0, *expected_len > 0);
            assert_eq!(snapshot.len(), *expected_len);
        }
    }
}
