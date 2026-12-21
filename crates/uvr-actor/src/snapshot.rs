// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::persistent_map::{MapIter, PersistentMap};
use crate::sync::{lock_unpoisoned, read_unpoisoned, write_unpoisoned};

struct LatestInner<T> {
    value: RwLock<Arc<T>>,
    version: AtomicU64,
}

pub struct Latest<T> {
    inner: Arc<LatestInner<T>>,
}

impl<T> Clone for Latest<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Latest<T> {
    #[must_use]
    pub fn new(initial: T) -> Self {
        Self::from_arc(Arc::new(initial))
    }

    #[must_use]
    pub fn from_arc(initial: Arc<T>) -> Self {
        Self {
            inner: Arc::new(LatestInner {
                value: RwLock::new(initial),
                version: AtomicU64::new(0),
            }),
        }
    }

    #[must_use]
    pub fn load(&self) -> Arc<T> {
        let guard = read_unpoisoned(&self.inner.value);
        Arc::clone(&guard)
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.inner.version.load(Ordering::Acquire)
    }

    pub fn publish(&self, value: T) -> u64 {
        self.publish_arc(Arc::new(value))
    }

    pub fn publish_arc(&self, value: Arc<T>) -> u64 {
        let (previous, next_version) = {
            let mut guard = write_unpoisoned(&self.inner.value);
            let previous = std::mem::replace(&mut *guard, value);
            let next_version = self.inner.version.fetch_add(1, Ordering::Release) + 1;
            (previous, next_version)
        };
        drop(previous);
        next_version
    }

    #[must_use]
    pub fn reader(&self) -> LatestReader<T> {
        LatestReader {
            inner: Arc::clone(&self.inner),
        }
    }
}

pub struct LatestReader<T> {
    inner: Arc<LatestInner<T>>,
}

impl<T> Clone for LatestReader<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> LatestReader<T> {
    #[must_use]
    pub fn load(&self) -> Arc<T> {
        let guard = read_unpoisoned(&self.inner.value);
        Arc::clone(&guard)
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.inner.version.load(Ordering::Acquire)
    }
}

pub struct Snapshot<T> {
    value: Arc<T>,
    generation: u64,
}

impl<T> Clone for Snapshot<T> {
    fn clone(&self) -> Self {
        Self {
            value: Arc::clone(&self.value),
            generation: self.generation,
        }
    }
}

impl<T> Snapshot<T> {
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub fn as_arc(&self) -> &Arc<T> {
        &self.value
    }

    #[must_use]
    pub fn into_arc(self) -> Arc<T> {
        self.value
    }
}

impl<T> Deref for Snapshot<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

struct ConsistentState<T> {
    value: Arc<T>,
    generation: u64,
}

struct ConsistentInner<T> {
    write_gate: Mutex<()>,
    published: RwLock<ConsistentState<T>>,
}

pub struct ConsistentCell<T> {
    inner: Arc<ConsistentInner<T>>,
}

impl<T> Clone for ConsistentCell<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> ConsistentCell<T> {
    #[must_use]
    pub fn new(initial: T) -> Self {
        Self {
            inner: Arc::new(ConsistentInner {
                write_gate: Mutex::new(()),
                published: RwLock::new(ConsistentState {
                    value: Arc::new(initial),
                    generation: 0,
                }),
            }),
        }
    }

    #[must_use]
    pub fn read(&self) -> Snapshot<T> {
        let guard = read_unpoisoned(&self.inner.published);
        Snapshot {
            value: Arc::clone(&guard.value),
            generation: guard.generation,
        }
    }

    fn update_state<F, R>(&self, update: F) -> (R, u64)
    where
        F: FnOnce(&T) -> (T, R),
    {
        let write_guard = lock_unpoisoned(&self.inner.write_gate);
        let current = {
            let published = read_unpoisoned(&self.inner.published);
            Arc::clone(&published.value)
        };
        let (next_value, output) = update(&current);
        let (previous, next_generation) = {
            let mut published = write_unpoisoned(&self.inner.published);
            published.generation += 1;
            let previous = std::mem::replace(&mut published.value, Arc::new(next_value));
            (previous, published.generation)
        };
        drop(write_guard);
        drop(current);
        drop(previous);
        (output, next_generation)
    }

    pub fn store(&self, value: T) -> u64 {
        self.update_state(|_| (value, ())).1
    }

    pub fn modify<F, R>(&self, update: F) -> R
    where
        F: FnOnce(&T) -> (T, R),
    {
        self.update_state(update).0
    }

    #[must_use]
    pub fn reader(&self) -> ConsistentReader<T> {
        ConsistentReader {
            inner: Arc::clone(&self.inner),
        }
    }
}

pub struct ConsistentReader<T> {
    inner: Arc<ConsistentInner<T>>,
}

impl<T> Clone for ConsistentReader<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> ConsistentReader<T> {
    #[must_use]
    pub fn read(&self) -> Snapshot<T> {
        let guard = read_unpoisoned(&self.inner.published);
        Snapshot {
            value: Arc::clone(&guard.value),
            generation: guard.generation,
        }
    }
}

pub struct MapSnapshot<K, V> {
    snapshot: Snapshot<PersistentMap<K, Arc<V>>>,
}

impl<K, V> Clone for MapSnapshot<K, V> {
    fn clone(&self) -> Self {
        Self {
            snapshot: self.snapshot.clone(),
        }
    }
}

impl<K, V> MapSnapshot<K, V> {
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.snapshot.generation()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.snapshot.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.snapshot.is_empty()
    }

    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<&Arc<V>>
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        self.snapshot.get(key)
    }

    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        self.snapshot.contains_key(key)
    }

    #[must_use]
    pub fn iter(&self) -> MapIter<'_, K, Arc<V>> {
        self.snapshot.iter()
    }
}

impl<'a, K, V> IntoIterator for &'a MapSnapshot<K, V> {
    type Item = (&'a K, &'a Arc<V>);
    type IntoIter = MapIter<'a, K, Arc<V>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub struct PublishedMap<K, V> {
    cell: ConsistentCell<PersistentMap<K, Arc<V>>>,
}

impl<K, V> Clone for PublishedMap<K, V> {
    fn clone(&self) -> Self {
        Self {
            cell: self.cell.clone(),
        }
    }
}

impl<K, V> Default for PublishedMap<K, V>
where
    K: Ord + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> PublishedMap<K, V>
where
    K: Ord + Clone,
{
    #[must_use]
    pub fn new() -> Self {
        Self {
            cell: ConsistentCell::new(PersistentMap::new()),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> MapSnapshot<K, V> {
        MapSnapshot {
            snapshot: self.cell.read(),
        }
    }

    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<Arc<V>>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.cell.read().get(key).map(Arc::clone)
    }

    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.cell.read().contains_key(key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.cell.read().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cell.read().is_empty()
    }

    pub fn insert(&self, key: K, value: V) -> Option<Arc<V>> {
        self.insert_arc(key, Arc::new(value))
    }

    pub fn insert_arc(&self, key: K, value: Arc<V>) -> Option<Arc<V>> {
        self.modify(|map| map.insert(key, value))
    }

    pub fn remove<Q>(&self, key: &Q) -> Option<Arc<V>>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.modify(|map| map.remove(key))
    }

    pub fn clear(&self) {
        self.cell.modify(|_| (PersistentMap::new(), ()));
    }

    pub fn modify<F, R>(&self, update: F) -> R
    where
        F: FnOnce(&mut PersistentMap<K, Arc<V>>) -> R,
    {
        self.cell.modify(|current| {
            let mut next = current.clone();
            let output = update(&mut next);
            (next, output)
        })
    }

    #[must_use]
    pub fn reader(&self) -> PublishedMapReader<K, V> {
        PublishedMapReader {
            reader: self.cell.reader(),
        }
    }
}

pub struct PublishedMapReader<K, V> {
    reader: ConsistentReader<PersistentMap<K, Arc<V>>>,
}

impl<K, V> Clone for PublishedMapReader<K, V> {
    fn clone(&self) -> Self {
        Self {
            reader: self.reader.clone(),
        }
    }
}

impl<K, V> PublishedMapReader<K, V> {
    #[must_use]
    pub fn snapshot(&self) -> MapSnapshot<K, V> {
        MapSnapshot {
            snapshot: self.reader.read(),
        }
    }

    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<Arc<V>>
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        self.reader.read().get(key).map(Arc::clone)
    }

    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q> + Ord,
        Q: Ord + ?Sized,
    {
        self.reader.read().contains_key(key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.reader.read().len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reader.read().is_empty()
    }
}
