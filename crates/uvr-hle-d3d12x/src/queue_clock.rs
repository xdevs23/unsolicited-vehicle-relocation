// SPDX-License-Identifier: MIT

use std::sync::OnceLock;
use std::time::Instant;

static QUEUE_CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

pub(crate) fn queue_clock_ticks_ns() -> u64 {
    let epoch = QUEUE_CLOCK_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}
