// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use uvr_gfx_core::{PipelineStateDescriptor, StageBytecodeOwned};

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
}

impl RegistrationEntry {
    #[must_use]
    pub(crate) const fn priority(&self) -> CompilePriority {
        self.tier.priority()
    }
}

#[derive(Default)]
pub(crate) struct RegistrationBacklog {
    compute: VecDeque<RegistrationEntry>,
    mesh: VecDeque<RegistrationEntry>,
    graphics: VecDeque<RegistrationEntry>,
    seen: HashSet<CompileKey>,
    queued: HashMap<CompileKey, RegistrationTier>,
    compute_queued: usize,
    speculative_queued: usize,
}

impl RegistrationBacklog {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    pub(crate) fn push(&mut self, entry: RegistrationEntry) -> bool {
        if !self.seen.insert(entry.key) {
            return false;
        }
        let tier = entry.tier;
        self.queued.extend([(entry.key, tier)]);
        match tier {
            RegistrationTier::Compute => {
                self.compute.push_back(entry);
                self.compute_queued = self.compute_queued.saturating_add(1);
            }
            RegistrationTier::Mesh => {
                self.mesh.push_back(entry);
                self.speculative_queued = self.speculative_queued.saturating_add(1);
            }
            RegistrationTier::Graphics => {
                self.graphics.push_back(entry);
                self.speculative_queued = self.speculative_queued.saturating_add(1);
            }
        }
        true
    }

    pub(crate) fn cancel(&mut self, key: CompileKey) -> Option<RegistrationTier> {
        let tier = self.queued.remove(&key)?;
        match tier {
            RegistrationTier::Compute => {
                self.compute_queued = self.compute_queued.saturating_sub(1);
                if self.compute_queued == 0 {
                    self.compute.clear();
                }
            }
            RegistrationTier::Mesh | RegistrationTier::Graphics => {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                if self.speculative_queued == 0 {
                    self.mesh.clear();
                    self.graphics.clear();
                }
            }
        }
        Some(tier)
    }

    fn pop_live_from_compute(&mut self) -> Option<RegistrationEntry> {
        while let Some(entry) = self.compute.pop_front() {
            if self.queued.remove(&entry.key).is_some() {
                self.compute_queued = self.compute_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        None
    }

    fn pop_live_from_speculative(&mut self) -> Option<RegistrationEntry> {
        while let Some(entry) = self.mesh.pop_front() {
            if self.queued.remove(&entry.key).is_some() {
                self.speculative_queued = self.speculative_queued.saturating_sub(1);
                return Some(entry);
            }
        }
        while let Some(entry) = self.graphics.pop_front() {
            if self.queued.remove(&entry.key).is_some() {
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

    pub(crate) fn drop_speculative(&mut self) {
        for entry in self.mesh.drain(..).chain(self.graphics.drain(..)) {
            if self.queued.remove(&entry.key).is_some() && !self.seen.remove(&entry.key) {
                eprintln!(
                    "uvr-shader-tiers: registration backlog key {} missing from seen set",
                    entry.key.digest()
                );
            }
        }
        self.speculative_queued = 0;
    }

    pub(crate) fn clear(&mut self) -> usize {
        let dropped_compute = self.compute_queued;
        self.compute.clear();
        self.mesh.clear();
        self.graphics.clear();
        self.seen.clear();
        self.queued.clear();
        self.compute_queued = 0;
        self.speculative_queued = 0;
        dropped_compute
    }
}
