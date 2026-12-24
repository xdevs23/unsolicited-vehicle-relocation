// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use uvr_runtime_core::SurfaceLayoutCalculator;

use crate::error::D3D12XError;
use crate::uma_image_layout::{ImagePackPlan, PreparedImageLayout};
use crate::uma_image_stream::BackgroundImageBudget;
use crate::uma_image_subresources::is_all_zero;
use crate::uma_image_sync::{
    ImageDigestCommit, ImageSourceInput, ImageUnreadableCommit, UmaImageCandidate,
};
use crate::uma_partial_read::read_resident_uma_bytes;
use crate::uma_readability::LiveUmaReadabilityMap;

#[derive(Clone, Copy)]
pub(crate) struct ImagePackContext<'a> {
    pub(crate) layout_calc: Option<&'a dyn SurfaceLayoutCalculator>,
    pub(crate) readability: &'a LiveUmaReadabilityMap<'a>,
    pub(crate) background: &'a BackgroundImageBudget,
}

pub(crate) enum CandidateSource<'a> {
    Ready(ReadyImage<'a>),
    Unchanged(Option<ImageDigestCommit>),
    Unreadable(ImageUnreadableCommit),
    Skip,
}

pub(crate) struct ReadyImage<'a> {
    pub(crate) idx: usize,
    pub(crate) src_bytes: Cow<'a, [u8]>,
    pub(crate) digest: [u8; 32],
    pub(crate) is_zero: bool,
}

const fn skip_or_unreadable<'a>(cand: &UmaImageCandidate) -> CandidateSource<'a> {
    if cand.from_resource_heap_only {
        CandidateSource::Unreadable(ImageUnreadableCommit {
            resource_handle: cand.resource_handle,
            image: cand.gpu_image,
            dirty_generation: cand.dirty_generation,
        })
    } else {
        CandidateSource::Skip
    }
}

fn read_candidate_source<'a>(
    idx: usize,
    cand: &'a UmaImageCandidate,
    layout: &PreparedImageLayout,
    ctx: &ImagePackContext<'_>,
) -> Result<CandidateSource<'a>, D3D12XError> {
    let src_bytes: Cow<'a, [u8]> = match &cand.source {
        ImageSourceInput::PreRead(pre) => Cow::Borrowed(pre.as_slice()),
        ImageSourceInput::LiveUma => {
            let Some((required, read_va)) = layout.live_source else {
                return Ok(skip_or_unreadable(cand));
            };
            let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
            if len == 0 || read_va == 0 {
                return Ok(skip_or_unreadable(cand));
            }
            let Some(live) = read_resident_uma_bytes(read_va, len, ctx.readability)? else {
                return Ok(skip_or_unreadable(cand));
            };
            Cow::Owned(live)
        }
    };
    let digest = *blake3::hash(src_bytes.as_ref()).as_bytes();
    if cand.last_digest == Some(digest) {
        return Ok(CandidateSource::Unchanged(cand.cpu_image_dirty.then_some(
            ImageDigestCommit {
                resource_handle: cand.resource_handle,
                image: cand.gpu_image,
                dirty_generation: cand.dirty_generation,
                digest,
                subresource_digests: None,
                uploaded: false,
            },
        )));
    }
    if layout.staging_align.is_none() {
        return Ok(skip_or_unreadable(cand));
    }
    match &layout.pack_plan {
        Some(ImagePackPlan::Linear(plan)) => {
            if src_bytes.len() < plan.min_src_len {
                return Ok(skip_or_unreadable(cand));
            }
        }
        Some(ImagePackPlan::Tiled(_)) => {
            if ctx.layout_calc.is_none() {
                return Ok(skip_or_unreadable(cand));
            }
        }
        None => return Ok(skip_or_unreadable(cand)),
    }
    Ok(CandidateSource::Ready(ReadyImage {
        idx,
        is_zero: is_all_zero(&src_bytes),
        src_bytes,
        digest,
    }))
}

pub(crate) fn prepare_candidate_source<'a>(
    idx: usize,
    cand: &'a UmaImageCandidate,
    layout: &PreparedImageLayout,
    ctx: &ImagePackContext<'_>,
    admitted_budget_bytes: Option<u64>,
) -> Result<CandidateSource<'a>, D3D12XError> {
    let source = read_candidate_source(idx, cand, layout, ctx)?;
    if let Some(admitted) = admitted_budget_bytes
        && matches!(
            source,
            CandidateSource::Unreadable(_) | CandidateSource::Skip
        )
    {
        ctx.background.refund(admitted);
    }
    Ok(source)
}
