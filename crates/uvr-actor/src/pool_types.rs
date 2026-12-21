// SPDX-License-Identifier: MIT

use std::cmp::Ordering;

pub(crate) const PRIORITY_COUNT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Priority {
    Critical,
    High,
    Normal,
    Background,
}

impl Priority {
    pub const DISPATCH_ORDER: [Self; PRIORITY_COUNT] =
        [Self::Critical, Self::High, Self::Normal, Self::Background];

    #[must_use]
    pub const fn weight(self) -> u8 {
        match self {
            Self::Background => 0,
            Self::Normal => 1,
            Self::High => 2,
            Self::Critical => 3,
        }
    }

    #[must_use]
    pub const fn lane_index(self) -> usize {
        match self {
            Self::Critical => 0,
            Self::High => 1,
            Self::Normal => 2,
            Self::Background => 3,
        }
    }
}

impl Ord for Priority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.weight().cmp(&other.weight())
    }
}

impl PartialOrd for Priority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolMetrics {
    pub worker_count: usize,
    pub active_workers: usize,
    pub active_by_priority: [usize; PRIORITY_COUNT],
    pub queued_by_priority: [usize; PRIORITY_COUNT],
    pub panicked_jobs: usize,
    pub panicked_gates: usize,
    pub panicked_workers: usize,
}

impl PoolMetrics {
    #[must_use]
    pub const fn active_for(self, priority: Priority) -> usize {
        self.active_by_priority[priority.lane_index()]
    }

    #[must_use]
    pub const fn queued_for(self, priority: Priority) -> usize {
        self.queued_by_priority[priority.lane_index()]
    }
}

pub trait HeadroomGate: Send + Sync + 'static {
    fn permit(&self, priority: Priority, metrics: PoolMetrics) -> bool;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnlimitedHeadroom;

impl HeadroomGate for UnlimitedHeadroom {
    fn permit(&self, _: Priority, _: PoolMetrics) -> bool {
        true
    }
}
