// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use uvr_actor::Priority;
use uvr_runtime_core::StreamPriority;

use crate::uring_ring::ActorJob;

const DSTORAGE_PRIORITY_LOW: i8 = -1;
const DSTORAGE_PRIORITY_NORMAL: i8 = 0;
const DSTORAGE_PRIORITY_HIGH: i8 = 1;
const DSTORAGE_PRIORITY_REALTIME: i8 = 2;
const PRIORITY_TIER_COUNT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueuePriority {
    Realtime,
    High,
    Normal,
    Low,
}

impl QueuePriority {
    #[must_use]
    pub const fn from_dstorage(raw: i8) -> Option<Self> {
        match raw {
            DSTORAGE_PRIORITY_REALTIME => Some(Self::Realtime),
            DSTORAGE_PRIORITY_HIGH => Some(Self::High),
            DSTORAGE_PRIORITY_NORMAL => Some(Self::Normal),
            DSTORAGE_PRIORITY_LOW => Some(Self::Low),
            _ => None,
        }
    }

    #[must_use]
    pub const fn from_stream_priority(priority: StreamPriority) -> Self {
        match priority {
            StreamPriority::Realtime => Self::Realtime,
            StreamPriority::High => Self::High,
            StreamPriority::Normal => Self::Normal,
            StreamPriority::Low => Self::Low,
        }
    }

    #[must_use]
    pub(crate) const fn decompression_priority(self) -> Priority {
        match self {
            Self::Realtime => Priority::Critical,
            Self::High => Priority::High,
            Self::Normal => Priority::Normal,
            Self::Low => Priority::Background,
        }
    }

    #[must_use]
    const fn tier_index(self) -> usize {
        match self {
            Self::Realtime => 0,
            Self::High => 1,
            Self::Normal => 2,
            Self::Low => 3,
        }
    }
}

const fn tier_aging_limit(tier: usize) -> usize {
    1usize << (tier + 1)
}

#[derive(Default)]
pub(crate) struct PendingJobs {
    lanes: [VecDeque<ActorJob>; PRIORITY_TIER_COUNT],
    skipped: [usize; PRIORITY_TIER_COUNT],
    prev_skipped: [usize; PRIORITY_TIER_COUNT],
}

impl PendingJobs {
    pub(crate) fn push(&mut self, job: ActorJob) {
        let tier = job.meta.priority.tier_index();
        self.lanes[tier].push_back(job);
    }

    pub(crate) fn return_unstarted(&mut self, job: ActorJob) {
        let tier = job.meta.priority.tier_index();
        self.skipped = self.prev_skipped;
        self.lanes[tier].push_front(job);
    }

    pub(crate) fn pop_most_urgent(&mut self) -> Option<ActorJob> {
        let chosen = (1..PRIORITY_TIER_COUNT)
            .find(|&tier| {
                !self.lanes[tier].is_empty() && self.skipped[tier] >= tier_aging_limit(tier)
            })
            .or_else(|| (0..PRIORITY_TIER_COUNT).find(|&tier| !self.lanes[tier].is_empty()))?;
        self.prev_skipped = self.skipped;
        let job = self.lanes[chosen].pop_front()?;
        self.skipped[chosen] = 0;
        for lower in (chosen + 1)..PRIORITY_TIER_COUNT {
            if !self.lanes[lower].is_empty() {
                self.skipped[lower] = self.skipped[lower].saturating_add(1);
            }
        }
        Some(job)
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.lanes.iter().all(VecDeque::is_empty)
    }
}
