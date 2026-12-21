// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::mem;
use std::sync::Arc;

const MIN_DEGREE: usize = 16;
const MIN_KEYS: usize = MIN_DEGREE - 1;
const MAX_KEYS: usize = 2 * MIN_DEGREE - 1;

pub(crate) struct Node<K, V> {
    pub(crate) entries: Vec<(K, V)>,
    pub(crate) children: Vec<Arc<Self>>,
}

impl<K, V> Clone for Node<K, V>
where
    K: Clone,
    V: Clone,
{
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            children: self.children.clone(),
        }
    }
}

impl<K, V> Node<K, V> {
    pub(crate) fn leaf(entry: (K, V)) -> Self {
        Self {
            entries: vec![entry],
            children: Vec::new(),
        }
    }

    pub(crate) fn internal(entry: (K, V), left: Arc<Self>, right: Arc<Self>) -> Self {
        Self {
            entries: vec![entry],
            children: vec![left, right],
        }
    }

    pub(crate) fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    fn split(&mut self) -> Option<((K, V), Arc<Self>)> {
        let right_entries = self.entries.split_off(MIN_KEYS + 1);
        let median = self.entries.pop()?;
        let right_children = if self.children.is_empty() {
            Vec::new()
        } else {
            self.children.split_off(MIN_KEYS + 1)
        };
        let right = Arc::new(Self {
            entries: right_entries,
            children: right_children,
        });
        Some((median, right))
    }
}

pub(crate) enum InsertResult<K, V> {
    Replaced(V),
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
) -> InsertResult<K, V>
where
    K: Ord + Clone,
    V: Clone,
{
    match node_arc.entries.binary_search_by(|(k, _)| k.cmp(&key)) {
        Ok(idx) => {
            let node = Arc::make_mut(node_arc);
            if let Some((_, existing)) = node.entries.get_mut(idx) {
                return InsertResult::Replaced(mem::replace(existing, value));
            }
            InsertResult::Inserted
        }
        Err(idx) => {
            let node = Arc::make_mut(node_arc);
            if node.is_leaf() {
                node.entries.insert(idx, (key, value));
                if node.entries.len() > MAX_KEYS
                    && let Some((median, right)) = node.split()
                {
                    return InsertResult::Split { median, right };
                }
                return InsertResult::Inserted;
            }
            let Some(child) = node.children.get_mut(idx) else {
                return InsertResult::Inserted;
            };
            match insert_into(child, key, value) {
                InsertResult::Replaced(old) => InsertResult::Replaced(old),
                InsertResult::Inserted => InsertResult::Inserted,
                InsertResult::Split { median, right } => {
                    node.entries.insert(idx, median);
                    node.children.insert(idx + 1, right);
                    if node.entries.len() > MAX_KEYS
                        && let Some((parent_median, parent_right)) = node.split()
                    {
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
    let left_idx = child_idx - 1;
    let Some(donor_arc) = parent.children.get_mut(left_idx) else {
        return;
    };
    let donor = Arc::make_mut(donor_arc);
    let Some(donor_entry) = donor.entries.pop() else {
        return;
    };
    let donor_child = donor.children.pop();
    let Some(sep_slot) = parent.entries.get_mut(left_idx) else {
        return;
    };
    let sep = mem::replace(sep_slot, donor_entry);
    let Some(receiver_arc) = parent.children.get_mut(child_idx) else {
        return;
    };
    let receiver = Arc::make_mut(receiver_arc);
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
    let Some(donor_arc) = parent.children.get_mut(right_idx) else {
        return;
    };
    let donor = Arc::make_mut(donor_arc);
    if donor.entries.is_empty() {
        return;
    }
    let donor_entry = donor.entries.remove(0);
    let donor_child = (!donor.children.is_empty()).then(|| donor.children.remove(0));
    let Some(sep_slot) = parent.entries.get_mut(child_idx) else {
        return;
    };
    let sep = mem::replace(sep_slot, donor_entry);
    let Some(receiver_arc) = parent.children.get_mut(child_idx) else {
        return;
    };
    let receiver = Arc::make_mut(receiver_arc);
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
    if left_idx >= parent.entries.len() || left_idx + 1 >= parent.children.len() {
        return;
    }
    let sep = parent.entries.remove(left_idx);
    let right_arc = parent.children.remove(left_idx + 1);
    let Some(left_arc) = parent.children.get_mut(left_idx) else {
        return;
    };
    let left = Arc::make_mut(left_arc);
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
            let predecessor = remove_max(node.children.get_mut(idx)?)?;
            let (_, removed) = mem::replace(node.entries.get_mut(idx)?, predecessor);
            rebalance_child(node, idx);
            Some(removed)
        }
        Err(idx) => {
            if node_arc.is_leaf() {
                return None;
            }
            let node = Arc::make_mut(node_arc);
            let removed = remove_from(node.children.get_mut(idx)?, key)?;
            rebalance_child(node, idx);
            Some(removed)
        }
    }
}
