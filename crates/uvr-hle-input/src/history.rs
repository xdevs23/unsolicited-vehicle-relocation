// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use crate::reading::ReadingSnapshot;

pub(crate) struct ReadingHistory {
    entries: VecDeque<ReadingSnapshot>,
    max_entries: usize,
}

impl ReadingHistory {
    #[must_use]
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub(crate) fn push(&mut self, snapshot: &ReadingSnapshot) {
        while self.entries.len() >= self.max_entries {
            if self.entries.pop_front().is_none() {
                break;
            }
        }
        self.entries.push_back(*snapshot);
    }

    #[must_use]
    pub(crate) fn latest(
        &self,
        input_kind: u32,
        device_handle: Option<u64>,
    ) -> Option<ReadingSnapshot> {
        self.entries
            .iter()
            .rev()
            .find(|entry| matches_filter(entry, input_kind, device_handle))
            .copied()
    }

    #[must_use]
    pub(crate) fn next_after(
        &self,
        reference: &ReadingSnapshot,
        input_kind: u32,
        device_handle: Option<u64>,
    ) -> Option<ReadingSnapshot> {
        self.entries
            .iter()
            .find(|entry| {
                entry.order > reference.order && matches_filter(entry, input_kind, device_handle)
            })
            .copied()
    }

    #[must_use]
    pub(crate) fn previous_before(
        &self,
        reference: &ReadingSnapshot,
        input_kind: u32,
        device_handle: Option<u64>,
    ) -> Option<ReadingSnapshot> {
        self.entries
            .iter()
            .rev()
            .find(|entry| {
                entry.order < reference.order && matches_filter(entry, input_kind, device_handle)
            })
            .copied()
    }

    #[must_use]
    pub(crate) fn at_timestamp(
        &self,
        timestamp_us: u64,
        device_handle: u64,
    ) -> Option<ReadingSnapshot> {
        self.entries
            .iter()
            .rev()
            .find(|entry| {
                entry.timestamp_us <= timestamp_us && entry.device_handle == device_handle
            })
            .copied()
    }
}

const fn matches_filter(
    entry: &ReadingSnapshot,
    input_kind: u32,
    device_handle: Option<u64>,
) -> bool {
    let device_matches = match device_handle {
        Some(handle) => entry.device_handle == handle,
        None => true,
    };
    (entry.kind() & input_kind) != 0 && device_matches
}
