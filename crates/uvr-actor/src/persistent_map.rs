// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::fmt;
use std::iter::FusedIterator;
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
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let Some(root) = self.root.as_mut() else {
            self.root = Some(Arc::new(Node::leaf((key, value))));
            self.len = 1;
            return None;
        };
        match insert_into(root, key, value) {
            InsertResult::Replaced(old) => Some(old),
            InsertResult::Inserted => {
                self.len += 1;
                None
            }
            InsertResult::Split { median, right } => {
                self.len += 1;
                if let Some(old_root) = self.root.take() {
                    self.root = Some(Arc::new(Node::internal(median, old_root, right)));
                }
                None
            }
        }
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        if !self.contains_key(key) {
            return None;
        }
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
        for key in to_remove {
            drop(self.remove(&key));
        }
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
            drop(self.insert(key, value));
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
        drop(self.map.insert(self.key.clone(), value));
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
        self.remaining = self.remaining.saturating_sub(1);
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
