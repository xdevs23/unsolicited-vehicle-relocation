// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::mem;
use std::sync::Arc;

const MIN_DEGREE: usize = 16;
pub(crate) const MIN_KEYS: usize = MIN_DEGREE - 1;
pub(crate) const MAX_KEYS: usize = 2 * MIN_DEGREE - 1;

#[derive(Clone)]
pub(crate) struct Node<K, V> {
    pub(crate) entries: Vec<(K, V)>,
    pub(crate) children: Vec<Arc<Self>>,
}

impl<K, V> Node<K, V> {
    pub(crate) fn leaf(entry: (K, V)) -> Self {
        let mut entries = Vec::with_capacity(MIN_KEYS);
        entries.push(entry);
        Self {
            entries,
            children: Vec::new(),
        }
    }

    pub(crate) fn internal(entry: (K, V), left: Arc<Self>, right: Arc<Self>) -> Self {
        let mut entries = Vec::with_capacity(MIN_KEYS);
        entries.push(entry);
        let mut children = Vec::with_capacity(MIN_DEGREE);
        children.push(left);
        children.push(right);
        Self { entries, children }
    }

    pub(crate) fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    fn split(&mut self) -> ((K, V), Arc<Self>) {
        assert!(self.entries.len() > MAX_KEYS);
        assert!(self.is_leaf() || self.children.len() == self.entries.len() + 1);
        let mut right_entries = Vec::with_capacity(MAX_KEYS);
        right_entries.extend(self.entries.drain(MIN_KEYS + 1..));
        let median = self.entries.remove(MIN_KEYS);
        let right_children = if self.children.is_empty() {
            Vec::new()
        } else {
            let mut children = Vec::with_capacity(MAX_KEYS + 1);
            children.extend(self.children.drain(MIN_KEYS + 1..));
            children
        };
        let right = Arc::new(Self {
            entries: right_entries,
            children: right_children,
        });
        (median, right)
    }
}

pub(crate) enum InsertResult<K, V> {
    Replaced,
    Inserted,
    Split {
        median: (K, V),
        right: Arc<Node<K, V>>,
    },
}

pub(crate) fn insert_into<K, V>(
    node_arc: &mut Arc<Node<K, V>>,
    key: K,
    value: V,
    on_replace: impl FnOnce(&mut V, V),
) -> InsertResult<K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    match node_arc.entries.binary_search_by(|(k, _)| k.cmp(&key)) {
        Ok(idx) => {
            let node = Arc::make_mut(node_arc);
            assert!(idx < node.entries.len());
            on_replace(&mut node.entries[idx].1, value);
            InsertResult::Replaced
        }
        Err(idx) => {
            let node = Arc::make_mut(node_arc);
            if node.is_leaf() {
                node.entries.insert(idx, (key, value));
                if node.entries.len() > MAX_KEYS {
                    let (median, right) = node.split();
                    return InsertResult::Split { median, right };
                }
                return InsertResult::Inserted;
            }
            assert!(idx < node.children.len());
            match insert_into(&mut node.children[idx], key, value, on_replace) {
                InsertResult::Replaced => InsertResult::Replaced,
                InsertResult::Inserted => InsertResult::Inserted,
                InsertResult::Split { median, right } => {
                    node.entries.insert(idx, median);
                    node.children.insert(idx + 1, right);
                    if node.entries.len() > MAX_KEYS {
                        let (parent_median, parent_right) = node.split();
                        return InsertResult::Split {
                            median: parent_median,
                            right: parent_right,
                        };
                    }
                    InsertResult::Inserted
                }
            }
        }
    }
}

fn borrow_from_left<K, V>(parent: &mut Node<K, V>, child_idx: usize)
where
    K: Clone,
    V: Clone,
{
    assert!(child_idx > 0 && child_idx < parent.children.len());
    let left_idx = child_idx - 1;
    assert!(left_idx < parent.entries.len());
    let (left_slice, right_slice) = parent.children.split_at_mut(child_idx);
    let donor_arc = &mut left_slice[left_idx];
    let receiver_arc = &mut right_slice[0];
    assert!(donor_arc.entries.len() > MIN_KEYS);
    assert_eq!(donor_arc.is_leaf(), receiver_arc.is_leaf());
    assert!(donor_arc.is_leaf() || donor_arc.children.len() == donor_arc.entries.len() + 1);
    let sep_slot = &mut parent.entries[left_idx];
    let donor = Arc::make_mut(donor_arc);
    let receiver = Arc::make_mut(receiver_arc);
    let donor_entry = donor.entries.remove(donor.entries.len() - 1);
    let donor_child = if donor.children.is_empty() {
        None
    } else {
        Some(donor.children.remove(donor.children.len() - 1))
    };
    let sep = mem::replace(sep_slot, donor_entry);
    receiver.entries.insert(0, sep);
    if let Some(moved_child) = donor_child {
        receiver.children.insert(0, moved_child);
    }
}

fn borrow_from_right<K, V>(parent: &mut Node<K, V>, child_idx: usize)
where
    K: Clone,
    V: Clone,
{
    let right_idx = child_idx + 1;
    assert!(right_idx < parent.children.len());
    assert!(child_idx < parent.entries.len());
    let (left_slice, right_slice) = parent.children.split_at_mut(right_idx);
    let receiver_arc = &mut left_slice[child_idx];
    let donor_arc = &mut right_slice[0];
    assert!(donor_arc.entries.len() > MIN_KEYS);
    assert_eq!(donor_arc.is_leaf(), receiver_arc.is_leaf());
    assert!(donor_arc.is_leaf() || donor_arc.children.len() == donor_arc.entries.len() + 1);
    let sep_slot = &mut parent.entries[child_idx];
    let receiver = Arc::make_mut(receiver_arc);
    let donor = Arc::make_mut(donor_arc);
    let donor_entry = donor.entries.remove(0);
    let donor_child = if donor.children.is_empty() {
        None
    } else {
        Some(donor.children.remove(0))
    };
    let sep = mem::replace(sep_slot, donor_entry);
    receiver.entries.push(sep);
    if let Some(moved_child) = donor_child {
        receiver.children.push(moved_child);
    }
}

fn merge_children<K, V>(parent: &mut Node<K, V>, left_idx: usize)
where
    K: Clone,
    V: Clone,
{
    let right_idx = left_idx + 1;
    assert!(left_idx < parent.entries.len() && right_idx < parent.children.len());
    assert_eq!(
        parent.children[left_idx].is_leaf(),
        parent.children[right_idx].is_leaf()
    );
    let sep = parent.entries.remove(left_idx);
    let right_arc = parent.children.remove(right_idx);
    let left = Arc::make_mut(&mut parent.children[left_idx]);
    left.entries.reserve(1 + right_arc.entries.len());
    left.children.reserve(right_arc.children.len());
    left.entries.push(sep);
    match Arc::try_unwrap(right_arc) {
        Ok(mut right) => {
            left.entries.append(&mut right.entries);
            left.children.append(&mut right.children);
        }
        Err(shared_right) => {
            left.entries.extend(shared_right.entries.iter().cloned());
            left.children.extend(shared_right.children.iter().cloned());
        }
    }
}

fn rebalance_child<K, V>(parent: &mut Node<K, V>, child_idx: usize)
where
    K: Clone,
    V: Clone,
{
    let needs_rebalance = parent
        .children
        .get(child_idx)
        .is_some_and(|child| child.entries.len() < MIN_KEYS);
    if !needs_rebalance {
        return;
    }
    if child_idx > 0
        && parent
            .children
            .get(child_idx - 1)
            .is_some_and(|left| left.entries.len() > MIN_KEYS)
    {
        borrow_from_left(parent, child_idx);
        return;
    }
    if parent
        .children
        .get(child_idx + 1)
        .is_some_and(|right| right.entries.len() > MIN_KEYS)
    {
        borrow_from_right(parent, child_idx);
        return;
    }
    let left_idx = if child_idx > 0 {
        child_idx - 1
    } else {
        child_idx
    };
    merge_children(parent, left_idx);
}

fn remove_max<K, V>(node_arc: &mut Arc<Node<K, V>>) -> Option<(K, V)>
where
    K: Clone,
    V: Clone,
{
    let node = Arc::make_mut(node_arc);
    if node.is_leaf() {
        return node.entries.pop();
    }
    let last_idx = node.children.len().checked_sub(1)?;
    let max_entry = remove_max(node.children.get_mut(last_idx)?)?;
    rebalance_child(node, last_idx);
    Some(max_entry)
}

pub(crate) fn remove_from<K, V, Q>(node_arc: &mut Arc<Node<K, V>>, key: &Q) -> Option<V>
where
    K: Borrow<Q> + Ord + Clone,
    Q: Ord + ?Sized,
    V: Clone,
{
    match node_arc
        .entries
        .binary_search_by(|(k, _)| k.borrow().cmp(key))
    {
        Ok(idx) => {
            let node = Arc::make_mut(node_arc);
            if node.is_leaf() {
                let (_, removed) = node.entries.remove(idx);
                return Some(removed);
            }
            assert!(idx < node.entries.len() && idx < node.children.len());
            let predecessor = remove_max(&mut node.children[idx])?;
            let (_, removed) = mem::replace(&mut node.entries[idx], predecessor);
            rebalance_child(node, idx);
            Some(removed)
        }
        Err(idx) => {
            if node_arc.is_leaf() {
                return None;
            }
            let node = Arc::make_mut(node_arc);
            assert!(idx < node.children.len());
            let removed = remove_from(&mut node.children[idx], key)?;
            rebalance_child(node, idx);
            Some(removed)
        }
    }
}
