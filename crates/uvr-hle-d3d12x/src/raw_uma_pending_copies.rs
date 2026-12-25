// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::BufferHandle;

use super::RawUmaHeapBufferPool;
use crate::raw_uma_heap_buffers::PendingSpanCopy;

impl RawUmaHeapBufferPool {
    pub(crate) fn push_pending_span_copies(
        &mut self,
        copies: impl IntoIterator<Item = PendingSpanCopy>,
    ) {
        self.pending_span_copies.extend(copies);
    }

    pub(crate) fn defer_retired_buffers(
        &mut self,
        buffers: impl IntoIterator<Item = BufferHandle>,
    ) {
        self.deferred_retired_buffers.extend(buffers);
    }

    #[must_use]
    pub(crate) fn pending_copy_buffer_set(&self) -> HashSet<BufferHandle> {
        let mut set = HashSet::with_capacity(self.pending_span_copies.len().saturating_mul(2));
        for copy in &self.pending_span_copies {
            set.extend([copy.src, copy.dst]);
        }
        set
    }

    pub(crate) fn prune_pending_copies_for(
        &mut self,
        removed: &[BufferHandle],
    ) -> Vec<BufferHandle> {
        if removed.is_empty() || self.pending_span_copies.is_empty() {
            return Vec::new();
        }
        let mut dead: HashSet<BufferHandle> = removed.iter().copied().collect();
        let mut pruned_srcs: HashSet<BufferHandle> = HashSet::new();
        let mut orphaned = Vec::new();
        loop {
            let mut removed_any_copy = false;
            let mut kept_copies = Vec::with_capacity(self.pending_span_copies.len());
            for copy in std::mem::take(&mut self.pending_span_copies) {
                if dead.contains(&copy.src) || dead.contains(&copy.dst) {
                    removed_any_copy = true;
                    if !dead.contains(&copy.src) {
                        pruned_srcs.extend([copy.src]);
                    }
                } else {
                    kept_copies.push(copy);
                }
            }
            self.pending_span_copies = kept_copies;
            if !removed_any_copy {
                break;
            }
            let needed_srcs: HashSet<BufferHandle> = self
                .pending_span_copies
                .iter()
                .map(|copy| copy.src)
                .collect();
            let mut newly_orphaned = false;
            let mut kept_retired = Vec::with_capacity(self.deferred_retired_buffers.len());
            for buf in std::mem::take(&mut self.deferred_retired_buffers) {
                if pruned_srcs.contains(&buf) && !needed_srcs.contains(&buf) {
                    orphaned.push(buf);
                    dead.extend([buf]);
                    newly_orphaned = true;
                } else {
                    kept_retired.push(buf);
                }
            }
            self.deferred_retired_buffers = kept_retired;
            if !newly_orphaned {
                break;
            }
        }
        orphaned
    }

    pub(crate) fn take_pending_span_replacements(
        &mut self,
    ) -> (Vec<PendingSpanCopy>, Vec<BufferHandle>) {
        (
            std::mem::take(&mut self.pending_span_copies),
            std::mem::take(&mut self.deferred_retired_buffers),
        )
    }

    pub(crate) fn restore_pending_span_replacements(
        &mut self,
        mut copies: Vec<PendingSpanCopy>,
        mut retired: Vec<BufferHandle>,
    ) {
        retired.append(&mut self.deferred_retired_buffers);
        self.deferred_retired_buffers = retired;
        copies.append(&mut self.pending_span_copies);
        let retired_set: HashSet<BufferHandle> =
            self.deferred_retired_buffers.iter().copied().collect();
        copies.retain(|copy| {
            let src_live =
                self.by_buffer.contains_key(&copy.src) || retired_set.contains(&copy.src);
            let dst_live =
                self.by_buffer.contains_key(&copy.dst) || retired_set.contains(&copy.dst);
            src_live && dst_live
        });
        self.pending_span_copies = copies;
    }
}
