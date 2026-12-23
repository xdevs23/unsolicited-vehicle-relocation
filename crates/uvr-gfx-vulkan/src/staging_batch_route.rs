// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use uvr_gfx_core::{BufferHandle, GfxError, UploadRoute};

use super::{OwnedBufferUpload, UploadBatchOps};
use crate::buffer::UploadTarget;
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;

#[derive(Default)]
struct DisjointByteRanges {
    end_by_start: BTreeMap<u64, u64>,
}

impl DisjointByteRanges {
    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.end_by_start
            .range(..end)
            .next_back()
            .is_some_and(|(_, &prev_end)| prev_end > start)
    }
}

#[derive(Default)]
pub(super) struct StagedDstRanges {
    by_buffer: HashMap<BufferHandle, DisjointByteRanges>,
}

impl StagedDstRanges {
    pub(super) fn has_copies_into(&self, dst: BufferHandle) -> bool {
        self.by_buffer.contains_key(&dst)
    }

    pub(super) fn overlaps(&self, dst: BufferHandle, start: u64, end: u64) -> bool {
        self.by_buffer
            .get(&dst)
            .is_some_and(|ranges| ranges.overlaps(start, end))
    }

    pub(super) fn record_disjoint(&mut self, dst: BufferHandle, start: u64, end: u64) {
        self.by_buffer
            .entry(dst)
            .or_default()
            .end_by_start
            .extend([(start, end)]);
    }
}

pub(super) struct RoutedUpload {
    pub(super) target: UploadTarget,
    pub(super) route: UploadRoute,
    pub(super) pending: QueueTicketSet,
}

pub(super) fn route_upload<O: UploadBatchOps>(
    ops: &O,
    upload: &OwnedBufferUpload,
    staged_dsts: &StagedDstRanges,
) -> Result<RoutedUpload, VulkanError> {
    let target = ops.upload_target(upload.dst, upload.dst_offset, upload.len_u64)?;
    if target.route == UploadRoute::StagedCopy && !target.accepts_staged_copy() {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    if upload.len_u64 == 0 {
        return Ok(RoutedUpload {
            target,
            route: target.route,
            pending: QueueTicketSet::default(),
        });
    }
    let pending = ops.pending_tickets(target.tickets)?;
    let route = if staged_dsts.has_copies_into(upload.dst) {
        UploadRoute::StagedCopy
    } else {
        target.route_for_pending(pending)
    };
    Ok(RoutedUpload {
        target,
        route,
        pending,
    })
}
