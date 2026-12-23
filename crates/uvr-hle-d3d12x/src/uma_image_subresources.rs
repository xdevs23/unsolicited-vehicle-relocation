// SPDX-License-Identifier: MIT

use std::sync::Arc;

use crate::error::D3D12XError;
use crate::uma_image_layout::ImagePackPlan;
use crate::uma_image_sync::PendingImageUpload;

pub(crate) struct PackedSubresource {
    pub(crate) upload: PendingImageUpload,
    pub(crate) byte_offset: usize,
    pub(crate) byte_len: usize,
    pub(crate) align: usize,
}

impl ImagePackPlan {
    pub(crate) fn packed_subresources(
        &self,
    ) -> Box<dyn Iterator<Item = (usize, usize, PendingImageUpload)> + '_> {
        match self {
            Self::Linear(plan) => Box::new(
                plan.subresources
                    .iter()
                    .map(|sub| (sub.dst_off, sub.dst_len, sub.upload)),
            ),
            Self::Tiled(plan) => Box::new(
                plan.jobs
                    .iter()
                    .zip(&plan.uploads)
                    .map(|(job, &upload)| (job.dst_start, job.dst_len, upload)),
            ),
        }
    }

    pub(crate) fn digest_packed_subresources(&self, packed: &[u8]) -> Arc<[[u8; 32]]> {
        self.packed_subresources()
            .map(|(start, len, _)| *blake3::hash(&packed[start..start + len]).as_bytes())
            .collect()
    }
}

pub(crate) fn compact_changed_subresources(
    bytes: &mut Vec<u8>,
    initial_len: usize,
    changed: Vec<PackedSubresource>,
) -> Result<Vec<PendingImageUpload>, D3D12XError> {
    let mut cursor = initial_len;
    let mut uploads = Vec::with_capacity(changed.len());
    for sub in changed {
        let target = cursor
            .checked_next_multiple_of(sub.align)
            .ok_or(D3D12XError::OutOfMemory)?;
        bytes.copy_within(sub.byte_offset..sub.byte_offset + sub.byte_len, target);
        cursor = target + sub.byte_len;
        uploads.push(PendingImageUpload {
            buffer_offset: u64::try_from(target).map_err(|_| D3D12XError::OutOfMemory)?,
            ..sub.upload
        });
    }
    bytes.truncate(cursor);
    Ok(uploads)
}
