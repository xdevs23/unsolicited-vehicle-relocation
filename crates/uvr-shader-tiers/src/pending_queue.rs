// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::mem;

use uvr_gfx_core::ContentDigest;

use crate::cost_model::Tier2Key;
use crate::worker_types::{CompileJob, CompileKey, CompilePriority};

type PriorityOrderKey = (Reverse<u64>, Reverse<u64>, Reverse<Option<u64>>, CompileKey);

pub(crate) struct PendingCompileQueue {
    jobs: BTreeMap<CompileKey, CompileJob>,
    lanes: [BTreeSet<PriorityOrderKey>; CompilePriority::COUNT],
    digest_to_keys: HashMap<ContentDigest, Vec<CompileKey>>,
}

impl PendingCompileQueue {
    pub(crate) fn new() -> Self {
        Self {
            jobs: BTreeMap::new(),
            lanes: std::array::from_fn(|_| BTreeSet::new()),
            digest_to_keys: HashMap::new(),
        }
    }

    const fn order_key(job: &CompileJob) -> PriorityOrderKey {
        (
            Reverse(job.secondary_rank),
            Reverse(job.tertiary_rank),
            Reverse(job.estimated_cost),
            job.key,
        )
    }

    pub(crate) fn has_priority(&self, priority: CompilePriority) -> bool {
        !self.lanes[priority.dispatch_index()].is_empty()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub(crate) fn contains_key(&self, key: &CompileKey) -> bool {
        self.jobs.contains_key(key)
    }

    pub(crate) fn get(&self, key: &CompileKey) -> Option<&CompileJob> {
        self.jobs.get(key)
    }

    fn index_digest(&mut self, digest: ContentDigest, key: CompileKey) {
        let keys = self.digest_to_keys.entry(digest).or_default();
        if !keys.contains(&key) {
            keys.push(key);
        }
    }

    fn unindex_digest(&mut self, digest: ContentDigest, key: CompileKey) {
        let remove_entry = match self.digest_to_keys.get_mut(&digest) {
            Some(keys) => {
                keys.retain(|&k| k != key);
                keys.is_empty()
            }
            None => false,
        };
        if remove_entry {
            drop(self.digest_to_keys.remove(&digest));
        }
    }

    pub(crate) fn insert(&mut self, job: CompileJob) {
        let ord = Self::order_key(&job);
        let lane = job.priority.dispatch_index();
        let key = job.key;
        let digest = job.pipeline_digest;
        self.lanes[lane].extend([ord]);
        if let Some(prev) = self.jobs.insert(key, job)
            && let Some(prev_digest) = prev.pipeline_digest
            && Some(prev_digest) != digest
        {
            self.unindex_digest(prev_digest, key);
        }
        if let Some(digest) = digest {
            self.index_digest(digest, key);
        }
    }

    pub(crate) fn remove(&mut self, key: CompileKey) -> Option<CompileJob> {
        let job = self.jobs.remove(&key)?;
        let ord = Self::order_key(&job);
        if !self.lanes[job.priority.dispatch_index()].remove(&ord) {
            eprintln!(
                "uvr-shader-tiers: compile job {} missing from priority queue",
                key.digest()
            );
        }
        if let Some(digest) = job.pipeline_digest {
            self.unindex_digest(digest, key);
        }
        Some(job)
    }

    #[must_use]
    pub(crate) fn keys_for_pipeline_digest(&self, digest: ContentDigest) -> Vec<CompileKey> {
        self.digest_to_keys
            .get(&digest)
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn pop_eligible(
        &mut self,
        priority: CompilePriority,
        mut is_in_flight: impl FnMut(CompileKey) -> bool,
    ) -> Option<CompileJob> {
        let lane = priority.dispatch_index();
        let key = self.lanes[lane]
            .iter()
            .find(|(_, _, _, key)| !is_in_flight(*key))
            .map(|(_, _, _, key)| *key)?;
        self.remove(key)
    }

    pub(crate) fn drain_lane(&mut self, priority: CompilePriority) -> Vec<CompileJob> {
        let lane = priority.dispatch_index();
        let keys: Vec<CompileKey> = mem::take(&mut self.lanes[lane])
            .into_iter()
            .map(|(_, _, _, key)| key)
            .collect();
        let mut drained = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(job) = self.jobs.remove(&key) {
                if let Some(digest) = job.pipeline_digest {
                    self.unindex_digest(digest, key);
                }
                drained.push(job);
            }
        }
        drained
    }

    pub(crate) fn clear(&mut self) -> BTreeMap<CompileKey, CompileJob> {
        for queue in &mut self.lanes {
            queue.clear();
        }
        self.digest_to_keys.clear();
        mem::take(&mut self.jobs)
    }

    pub(crate) fn tier2_keys(&self) -> Vec<Tier2Key> {
        self.jobs.values().filter_map(|job| job.tier2_key).collect()
    }
}
