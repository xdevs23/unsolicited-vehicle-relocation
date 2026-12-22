// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::rt_process::DEFAULT_QUANTUM_FRAMES;

pub(crate) struct StreamMeters {
    pub(crate) flush_epoch: AtomicU64,
    pub(crate) graph_quantum_frames: AtomicUsize,
    pub(crate) target_frames: AtomicUsize,
    pub(crate) device_frames: AtomicU64,
    pub(crate) underrun_events: AtomicU64,
    pub(crate) feed_live: AtomicBool,
    pub(crate) playing: AtomicBool,
}

impl StreamMeters {
    #[must_use]
    pub(crate) const fn new(initial_target_frames: usize) -> Self {
        Self {
            flush_epoch: AtomicU64::new(0),
            graph_quantum_frames: AtomicUsize::new(DEFAULT_QUANTUM_FRAMES),
            target_frames: AtomicUsize::new(initial_target_frames),
            device_frames: AtomicU64::new(0),
            underrun_events: AtomicU64::new(0),
            feed_live: AtomicBool::new(false),
            playing: AtomicBool::new(false),
        }
    }

    pub(crate) fn record_graph_cycle(&self, frames: usize) {
        self.graph_quantum_frames.store(frames, Ordering::Release);
        let consumed = u64::try_from(frames).unwrap_or(u64::MAX);
        let total = self
            .device_frames
            .load(Ordering::Relaxed)
            .wrapping_add(consumed);
        self.device_frames.store(total, Ordering::Release);
    }

    pub(crate) fn begin_flush(&self) {
        self.feed_live.store(false, Ordering::Release);
        let next_epoch = self.flush_epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.flush_epoch.store(next_epoch, Ordering::Release);
    }
}
