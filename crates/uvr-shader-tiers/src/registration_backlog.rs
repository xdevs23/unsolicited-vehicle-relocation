// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::mem;
use std::sync::Arc;

use uvr_gfx_core::{ContentDigest, PipelineStateDescriptor, StageBytecodeOwned};

use crate::worker_types::{CompileKey, CompilePriority};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RegistrationTier {
    Compute,
    Mesh,
    Graphics,
}

impl RegistrationTier {
    #[must_use]
    pub(crate) const fn priority(self) -> CompilePriority {
        match self {
            Self::Compute => CompilePriority::PsoRegistrationWarm,
            Self::Mesh | Self::Graphics => CompilePriority::SpeculativeGraphicsStageWarm,
        }
    }

    #[must_use]
    pub(crate) const fn counts_as_prewarm_pipeline(self) -> bool {
        matches!(self, Self::Compute)
    }
}

pub(crate) struct RegistrationEntry {
    pub(crate) key: CompileKey,
    pub(crate) tier: RegistrationTier,
    pub(crate) desc: Arc<PipelineStateDescriptor>,
    pub(crate) stages: Vec<StageBytecodeOwned>,
    pub(crate) estimated_cost: Option<u64>,
}

impl RegistrationEntry {
    #[must_use]
    pub(crate) const fn priority(&self) -> CompilePriority {
        self.tier.priority()
    }
}

struct BacklogSlot {
    entry: RegistrationEntry,
    boosted: bool,
}

type LongestFirstOrder = (Reverse<Option<u64>>, u64, CompileKey);

#[derive(Default)]
pub(crate) struct RegistrationBacklog {
    compute_boosted: VecDeque<CompileKey>,
    mesh_boosted: VecDeque<CompileKey>,
    graphics_boosted: VecDeque<CompileKey>,
    compute: BTreeSet<LongestFirstOrder>,
    next_arrival: u64,
    mesh: BTreeSet<LongestFirstOrder>,
    graphics: BTreeSet<LongestFirstOrder>,
    seen: HashSet<CompileKey>,
    entries: HashMap<CompileKey, BacklogSlot>,
    digest_to_keys: HashMap<ContentDigest, Vec<CompileKey>>,
    compute_queued: usize,
    speculative_queued: usize,
}

impl RegistrationBacklog {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn push(&mut self, entry: RegistrationEntry) -> bool {
        if !self.seen.insert(entry.key) {
            return false;
        }
        let key = entry.key;
        let tier = entry.tier;
        let digest = entry.desc.pipeline_digest;
        let estimated_cost = entry.estimated_cost;
        self.entries.extend([(
            key,
            BacklogSlot {
                entry,
                boosted: false,
            },
        )]);
        let keys = self.digest_to_keys.entry(digest).or_default();
        if !keys.contains(&key) {
            keys.push(key);
        }
        let arrival = self.next_arrival;
        self.next_arrival = self.next_arrival.wrapping_add(1);
        let order = (Reverse(estimated_cost), arrival, key);
        match tier {
            RegistrationTier::Compute => {
                self.compute.extend([order]);
                self.compute_queued = self.compute_queued.saturating_add(1);
            }
            RegistrationTier::Mesh => {
                self.mesh.extend([order]);
                self.speculative_queued = self.speculative_queued.saturating_add(1);
            }
            RegistrationTier::Graphics => {
                self.graphics.extend([order]);
                self.speculative_queued = self.speculative_queued.saturating_add(1);
            }
        }
        true
    }

    fn remove_entry(&mut self, key: CompileKey) -> Option<RegistrationEntry> {
        let slot = self.entries.remove(&key)?;
        let digest = slot.entry.desc.pipeline_digest;
        let remove_digest = match self.digest_to_keys.get_mut(&digest) {
            Some(keys) => {
                keys.retain(|&k| k != key);
                keys.is_empty()
            }
            None => false,
        };
        if remove_digest {
            drop(self.digest_to_keys.remove(&digest));
        }
        Some(slot.entry)
    }

    pub(crate) fn cancel(&mut self, key: CompileKey) -> Option<RegistrationTier> {
        let entry = self.remove_entry(key)?;
        let tier = entry.tier;
        drop(entry);
        match tier {
            RegistrationTier::Compute => {
                self.compute_queued = self.compute_queued.saturating_sub(1);
                if self.compute_queued == 0 {
                    self.compute_boosted.clear();
                    self.compute.clear();
                }
            }
            RegistrationTier::Mesh | RegistrationTier::Graphics => {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                if self.speculative_queued == 0 {
                    self.mesh_boosted.clear();
                    self.graphics_boosted.clear();
                    self.mesh.clear();
                    self.graphics.clear();
                }
            }
        }
        Some(tier)
    }

    fn pop_live_from_compute(&mut self) -> Option<RegistrationEntry> {
        while let Some(key) = self.compute_boosted.pop_front() {
            if let Some(entry) = self.remove_entry(key) {
                self.compute_queued = self.compute_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        while let Some((_, _, key)) = self.compute.pop_first() {
            if let Some(entry) = self.remove_entry(key) {
                self.compute_queued = self.compute_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        None
    }

    fn pop_live_from_speculative(&mut self) -> Option<RegistrationEntry> {
        while let Some(key) = self.mesh_boosted.pop_front() {
            if let Some(entry) = self.remove_entry(key) {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        while let Some(key) = self.graphics_boosted.pop_front() {
            if let Some(entry) = self.remove_entry(key) {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        while let Some((_, _, key)) = self.mesh.pop_first() {
            if let Some(entry) = self.remove_entry(key) {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        while let Some((_, _, key)) = self.graphics.pop_first() {
            if let Some(entry) = self.remove_entry(key) {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        None
    }

    pub(crate) fn pop_for_priority(
        &mut self,
        priority: CompilePriority,
    ) -> Option<RegistrationEntry> {
        match priority {
            CompilePriority::PsoRegistrationWarm => self.pop_live_from_compute(),
            CompilePriority::SpeculativeGraphicsStageWarm => self.pop_live_from_speculative(),
            CompilePriority::UrgentAsyncDraw
            | CompilePriority::ObservedPrewarm
            | CompilePriority::Tier2Optimize => None,
        }
    }

    fn boost_existing_key(&mut self, key: CompileKey) {
        let Some(slot) = self.entries.get_mut(&key) else {
            return;
        };
        if slot.boosted {
            return;
        }
        slot.boosted = true;
        match slot.entry.tier {
            RegistrationTier::Compute => self.compute_boosted.push_front(key),
            RegistrationTier::Mesh => self.mesh_boosted.push_front(key),
            RegistrationTier::Graphics => self.graphics_boosted.push_front(key),
        }
    }

    pub(crate) fn promote_keys(&mut self, keys: &[CompileKey]) {
        if keys.is_empty() || self.entries.is_empty() {
            return;
        }
        for &key in keys.iter().rev() {
            self.boost_existing_key(key);
        }
    }

    pub(crate) fn promote_pipeline_digests(&mut self, digests: &[ContentDigest]) {
        if digests.is_empty() || self.entries.is_empty() {
            return;
        }
        for digest in digests.iter().rev() {
            let Some(keys) = self.digest_to_keys.get(digest).cloned() else {
                continue;
            };
            for key in keys.into_iter().rev() {
                self.boost_existing_key(key);
            }
        }
    }

    pub(crate) fn drop_speculative(&mut self) {
        let keys = mem::take(&mut self.mesh_boosted)
            .into_iter()
            .chain(mem::take(&mut self.graphics_boosted))
            .chain(mem::take(&mut self.mesh).into_iter().map(|(_, _, key)| key))
            .chain(
                mem::take(&mut self.graphics)
                    .into_iter()
                    .map(|(_, _, key)| key),
            );
        for key in keys {
            if self.remove_entry(key).is_some() && !self.seen.remove(&key) {
                eprintln!(
                    "uvr-shader-tiers: registration backlog key {} missing from seen set",
                    key.digest()
                );
            }
        }
        self.speculative_queued = 0;
    }

    pub(crate) fn clear(&mut self) -> usize {
        let dropped_compute = self.compute_queued;
        self.compute_boosted.clear();
        self.mesh_boosted.clear();
        self.graphics_boosted.clear();
        self.compute.clear();
        self.mesh.clear();
        self.graphics.clear();
        self.seen.clear();
        self.entries.clear();
        self.digest_to_keys.clear();
        self.compute_queued = 0;
        self.speculative_queued = 0;
        dropped_compute
    }
}
