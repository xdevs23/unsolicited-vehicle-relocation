// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const SUBMIT_STREAM_TIME: Duration = Duration::from_millis(100);
const MIN_SUBMIT_STREAM_BYTES: u64 = 4 << 20;
const INITIAL_SUBMIT_STREAM_BYTES: u64 = 32 << 20;
const MAX_SUBMIT_STREAM_BYTES: u64 = 256 << 20;

#[derive(Debug)]
pub(crate) struct BackgroundImageBudget {
    limit_bytes: u64,
    admitted_bytes: AtomicU64,
    has_deferred: AtomicBool,
    elapsed_nanos: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BackgroundImageUsage {
    pub(crate) admitted_bytes: u64,
    pub(crate) has_deferred: bool,
}

impl BackgroundImageBudget {
    #[must_use]
    pub(crate) const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            admitted_bytes: AtomicU64::new(0),
            has_deferred: AtomicBool::new(false),
            elapsed_nanos: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub(crate) fn is_full(&self) -> bool {
        let admitted = self.admitted_bytes.load(Ordering::Acquire);
        admitted > 0 && admitted >= self.limit_bytes
    }

    pub(crate) fn note_deferred(&self) {
        self.has_deferred.store(true, Ordering::Release);
    }

    pub(crate) fn add_elapsed(&self, elapsed: Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        if nanos == 0 {
            return;
        }
        let prev = self.elapsed_nanos.fetch_add(nanos, Ordering::AcqRel);
        if prev.checked_add(nanos).is_none() {
            self.elapsed_nanos.store(u64::MAX, Ordering::Release);
        }
    }

    #[must_use]
    pub(crate) fn try_admit(&self, bytes: u64) -> bool {
        let is_admitted = self
            .admitted_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                let next = admitted.saturating_add(bytes);
                (admitted == 0 || next <= self.limit_bytes).then_some(next)
            })
            .is_ok();
        if !is_admitted {
            self.has_deferred.store(true, Ordering::Release);
        }
        is_admitted
    }

    pub(crate) fn refund(&self, bytes: u64) {
        let before = self.admitted_bytes.fetch_sub(bytes, Ordering::AcqRel);
        debug_assert!(before >= bytes);
    }

    #[must_use]
    pub(crate) fn usage(&self) -> BackgroundImageUsage {
        BackgroundImageUsage {
            admitted_bytes: self.admitted_bytes.load(Ordering::Acquire),
            has_deferred: self.has_deferred.load(Ordering::Acquire),
        }
    }

    #[must_use]
    pub(crate) fn report(&self) -> BackgroundImageReport {
        BackgroundImageReport {
            usage: self.usage(),
            elapsed: Duration::from_nanos(self.elapsed_nanos.load(Ordering::Acquire)),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BackgroundImageReport {
    pub(crate) usage: BackgroundImageUsage,
    pub(crate) elapsed: Duration,
}

pub(crate) struct BackgroundImagePacer {
    limit_bytes: u64,
}

impl Default for BackgroundImagePacer {
    fn default() -> Self {
        Self {
            limit_bytes: INITIAL_SUBMIT_STREAM_BYTES,
        }
    }
}

impl BackgroundImagePacer {
    #[must_use]
    pub(crate) fn ceiling_bytes(chunk_budget_bytes: u64) -> u64 {
        chunk_budget_bytes.min(MAX_SUBMIT_STREAM_BYTES)
    }

    #[must_use]
    pub(crate) const fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub(crate) fn note_submit(&mut self, report: BackgroundImageReport, max_bytes: u64) {
        let BackgroundImageReport { usage, elapsed } = report;
        if usage.admitted_bytes == 0 {
            return;
        }
        let cap = max_bytes.min(MAX_SUBMIT_STREAM_BYTES);
        let floor = MIN_SUBMIT_STREAM_BYTES.min(cap);
        let affordable = u128::from(usage.admitted_bytes)
            .saturating_mul(SUBMIT_STREAM_TIME.as_nanos())
            / elapsed.as_nanos().max(1);
        let affordable = u64::try_from(affordable).unwrap_or(u64::MAX);
        let next = if elapsed > SUBMIT_STREAM_TIME {
            affordable
        } else if usage.has_deferred {
            affordable
                .min(self.limit_bytes.saturating_mul(2))
                .max(self.limit_bytes)
        } else {
            self.limit_bytes
        };
        self.limit_bytes = next.clamp(floor, cap);
    }
}

#[cfg(test)]
#[path = "tests_uma_image_stream.rs"]
mod tests;
