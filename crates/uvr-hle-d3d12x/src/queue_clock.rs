// SPDX-License-Identifier: MIT

use std::time::Instant;

#[derive(Clone, Copy)]
pub(crate) struct QueueClock {
    epoch: Instant,
}

impl QueueClock {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }

    #[must_use]
    pub(crate) fn ticks_ns(self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(1)
    }
}
