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
    pub(crate) is_zero: bool,
}

pub(crate) struct SubresourceScan {
    pub(crate) digests: Arc<[[u8; 32]]>,
    pub(crate) zero_flags: Vec<bool>,
}

#[must_use]
pub(crate) fn is_all_zero(bytes: &[u8]) -> bool {
    let (words, tail) = bytes.as_chunks::<16>();
    words.iter().all(|word| u128::from_ne_bytes(*word) == 0) && tail.iter().all(|&byte| byte == 0)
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

    pub(crate) fn scan_packed_subresources(&self, packed: &[u8]) -> SubresourceScan {
        let (digests, zero_flags): (Vec<[u8; 32]>, Vec<bool>) = self
            .packed_subresources()
            .map(|(start, len, _)| {
                let subresource = &packed[start..start + len];
                (
                    *blake3::hash(subresource).as_bytes(),
                    is_all_zero(subresource),
                )
            })
            .unzip();
        SubresourceScan {
            digests: Arc::from(digests),
            zero_flags,
        }
    }
}

struct SharedZeroRegion {
    align: usize,
    byte_len: usize,
}

const fn least_common_multiple(a: usize, b: usize) -> Option<usize> {
    let (mut gcd, mut rest) = (a, b);
    while rest != 0 {
        (gcd, rest) = (rest, gcd % rest);
    }
    if gcd == 0 {
        return None;
    }
    (a / gcd).checked_mul(b)
}

fn shared_zero_region(changed: &[PackedSubresource]) -> Result<SharedZeroRegion, D3D12XError> {
    changed.iter().filter(|sub| sub.is_zero).try_fold(
        SharedZeroRegion {
            align: 1,
            byte_len: 0,
        },
        |region, sub| {
            Ok(SharedZeroRegion {
                align: least_common_multiple(region.align, sub.align)
                    .ok_or(D3D12XError::OutOfMemory)?,
                byte_len: region.byte_len.max(sub.byte_len),
            })
        },
    )
}

pub(crate) fn compact_changed_subresources(
    bytes: &mut Vec<u8>,
    initial_len: usize,
    changed: Vec<PackedSubresource>,
) -> Result<Vec<PendingImageUpload>, D3D12XError> {
    let zero = shared_zero_region(&changed)?;
    let mut cursor = initial_len;
    let mut targets = Vec::with_capacity(changed.len());
    for sub in &changed {
        if sub.is_zero {
            targets.push(None);
            continue;
        }
        let target = cursor
            .checked_next_multiple_of(sub.align)
            .ok_or(D3D12XError::OutOfMemory)?;
        bytes.copy_within(sub.byte_offset..sub.byte_offset + sub.byte_len, target);
        cursor = target + sub.byte_len;
        targets.push(Some(target));
    }
    bytes.truncate(cursor);
    let zero_offset = cursor
        .checked_next_multiple_of(zero.align)
        .ok_or(D3D12XError::OutOfMemory)?;
    if zero.byte_len > 0 {
        let zero_end = zero_offset
            .checked_add(zero.byte_len)
            .ok_or(D3D12XError::OutOfMemory)?;
        bytes.resize(zero_end, 0);
    }
    changed
        .into_iter()
        .zip(targets)
        .map(|(sub, target)| {
            let buffer_offset = u64::try_from(target.unwrap_or(zero_offset))
                .map_err(|_| D3D12XError::OutOfMemory)?;
            Ok(PendingImageUpload {
                buffer_offset,
                ..sub.upload
            })
        })
        .collect()
}
