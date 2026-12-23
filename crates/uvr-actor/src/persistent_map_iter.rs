// SPDX-License-Identifier: MIT

use std::iter::FusedIterator;

use crate::persistent_map::PersistentMap;
use crate::persistent_node::Node;

struct MapCursor<'a, K, V> {
    stack: Vec<(&'a Node<K, V>, usize)>,
}

impl<K, V> Default for MapCursor<'_, K, V> {
    fn default() -> Self {
        Self { stack: Vec::new() }
    }
}

impl<'a, K, V> MapCursor<'a, K, V> {
    fn push_entry(&mut self, node: &'a Node<K, V>, idx: usize) {
        if idx < node.entries.len() {
            self.stack.push((node, idx));
        }
    }

    fn push_leftmost(&mut self, mut node: &'a Node<K, V>) {
        loop {
            self.push_entry(node, 0);
            match node.children.first() {
                Some(first_child) => node = first_child,
                None => break,
            }
        }
    }

    fn advance(&mut self) -> Option<(&'a K, &'a V)> {
        let (node, idx) = self.stack.pop()?;
        let entry = node.entries.get(idx)?;
        let next_idx = idx + 1;
        self.push_entry(node, next_idx);
        if let Some(right_child) = node.children.get(next_idx) {
            self.push_leftmost(right_child);
        }
        Some((&entry.0, &entry.1))
    }
}

pub struct MapIter<'a, K, V> {
    cursor: MapCursor<'a, K, V>,
    remaining: usize,
}

impl<'a, K, V> MapIter<'a, K, V> {
    pub(crate) fn new(root: Option<&'a Node<K, V>>, len: usize) -> Self {
        let mut cursor = MapCursor::default();
        if let Some(root_node) = root {
            cursor.push_leftmost(root_node);
        }
        Self {
            cursor,
            remaining: len,
        }
    }
}

impl<'a, K, V> Iterator for MapIter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        let entry = self.cursor.advance()?;
        self.remaining -= 1;
        Some(entry)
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

pub struct MapRange<'a, K, V> {
    cursor: MapCursor<'a, K, V>,
}

impl<K: Ord, V> PersistentMap<K, V> {
    fn greatest_at_or_below(&self, key: &K) -> Option<&K> {
        let mut found = None;
        let mut current = self.root_node();
        while let Some(node) = current {
            match node.entries.binary_search_by(|(k, _)| k.cmp(key)) {
                Ok(idx) => return node.entries.get(idx).map(|(k, _)| k),
                Err(idx) => {
                    found = idx
                        .checked_sub(1)
                        .and_then(|below| node.entries.get(below))
                        .map(|(k, _)| k)
                        .or(found);
                    current = node.children.get(idx).map(AsRef::as_ref);
                }
            }
        }
        found
    }

    #[must_use]
    pub fn range_from_floor(&self, key: &K) -> MapRange<'_, K, V> {
        let first = self.greatest_at_or_below(key).unwrap_or(key);
        let mut cursor = MapCursor::default();
        let mut current = self.root_node();
        while let Some(node) = current {
            let (idx, found) = match node.entries.binary_search_by(|(k, _)| k.cmp(first)) {
                Ok(idx) => (idx, true),
                Err(idx) => (idx, false),
            };
            cursor.push_entry(node, idx);
            if found {
                break;
            }
            current = node.children.get(idx).map(AsRef::as_ref);
        }
        MapRange { cursor }
    }
}

impl<'a, K, V> Iterator for MapRange<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        self.cursor.advance()
    }
}

impl<K, V> FusedIterator for MapRange<'_, K, V> {}
