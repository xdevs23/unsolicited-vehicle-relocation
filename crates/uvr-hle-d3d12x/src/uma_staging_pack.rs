// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_runtime_core::SubmitStage;

use super::{
    MAX_STAGED_ROOT_VIEW_BYTES, MIN_UMA_SLICE_ALIGN, PackedUmaStaging, UmaStagingPrep,
    UmaStagingSnapshot,
};
use crate::error::D3D12XError;
use crate::queue_ops_query::{compute_copy_scratch_slice, pack_query_resolve_candidates};
use crate::raw_uma_heap_buffers::raw_uma_span_limits;
use crate::rectlist::pack_rectlist_candidates;
use crate::state_services::D3D12XServices;
use crate::uma_image_layout::PreparedImageLayout;
use crate::uma_image_pack::pack_uma_image_candidates_prepared;
use crate::uma_image_source_read::ImagePackContext;
use crate::uma_image_sync::{PackedUmaImages, UmaImageCandidate, pack_uma_image_candidates};
use crate::uma_raw_pack::{pack_bounded_uma_vas, pack_raw_uma_slices};
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_upload_metrics::SubmitStagingBytes;

fn pack_snapshot_images(
    candidates: &[UmaImageCandidate],
    prepared_layouts: Option<&[PreparedImageLayout]>,
    ctx: &ImagePackContext<'_>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    match prepared_layouts {
        Some(layouts) => pack_uma_image_candidates_prepared(candidates, layouts, ctx, bytes),
        None => pack_uma_image_candidates(candidates, ctx, bytes),
    }
}

pub(crate) fn pack_uma_staging(
    services: &D3D12XServices,
    snapshot: UmaStagingSnapshot,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Option<UmaStagingPrep>, D3D12XError> {
    let (max_span_bytes, _) = raw_uma_span_limits(snapshot.gpu_device.capabilities());
    readability.limit_host_views(max_span_bytes);
    let mut bytes = Vec::new();
    let offsets = pack_raw_uma_slices(
        &snapshot.raw_slices,
        &snapshot.vb_ib_raw_slices,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        readability,
        &mut bytes,
    )?;
    readability.profile().time(SubmitStage::ReadHash, || {
        pack_remaining_staging(services, snapshot, readability, offsets, bytes)
    })
}

fn pack_remaining_staging(
    services: &D3D12XServices,
    snapshot: UmaStagingSnapshot,
    readability: &LiveUmaReadabilityMap<'_>,
    offsets: HashMap<(u64, u64), u64>,
    mut bytes: Vec<u8>,
) -> Result<Option<UmaStagingPrep>, D3D12XError> {
    let page_store = readability.page_store();
    let layout_calc_arc = services.surface_layout_calculator();
    let root_views_start = bytes.len();
    let packed_root_views = pack_bounded_uma_vas(
        &snapshot.root_view_vas,
        MAX_STAGED_ROOT_VIEW_BYTES,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        readability,
        &mut bytes,
    )?;
    for gpu_va in packed_root_views.unreadable_vas {
        if services.should_log_unreadable_root_view(gpu_va) {
            eprintln!("uvr-hle-d3d12x: unreadable raw UMA root view VA 0x{gpu_va:x}");
        }
    }
    let root_views_end = bytes.len();
    let packed_global_vas = pack_bounded_uma_vas(
        &snapshot.global_va_raw_vas,
        MAX_STAGED_ROOT_VIEW_BYTES,
        snapshot.entry_align,
        snapshot.max_buffer_size,
        readability,
        &mut bytes,
    )?;
    let rectlist_draws = pack_rectlist_candidates(
        snapshot.rectlist_candidates,
        snapshot.entry_align,
        page_store,
        &mut bytes,
    )?;
    let query_resolves = pack_query_resolve_candidates(
        services,
        &snapshot.query_resolves,
        MIN_UMA_SLICE_ALIGN,
        &mut bytes,
    )?;
    let images_start = bytes.len();
    let images = pack_snapshot_images(
        &snapshot.image_candidates,
        snapshot.prepared_image_layouts.as_deref(),
        &ImagePackContext {
            layout_calc: layout_calc_arc.as_deref(),
            readability,
            background: &snapshot.background_images,
        },
        &mut bytes,
    )?;
    readability
        .profile()
        .detail()
        .count_images_hashed_unchanged(images.hashed_unchanged);
    let root_view_bytes = root_views_end - root_views_start;
    let section_bytes = |len: usize| u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory);
    let source_bytes = SubmitStagingBytes {
        raw_slices: section_bytes(images_start - root_view_bytes)?,
        root_views: section_bytes(root_view_bytes)?,
        images: section_bytes(bytes.len() - images_start)?,
    };
    let copy_scratch = compute_copy_scratch_slice(
        bytes.len(),
        snapshot.copy_scratch_bytes,
        MIN_UMA_SLICE_ALIGN,
        snapshot.max_buffer_size,
    )?;
    if bytes.is_empty()
        && copy_scratch.is_none()
        && images.digest_commits.is_empty()
        && images.unreadable_commits.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(UmaStagingPrep {
        gpu_device: snapshot.gpu_device,
        packed: PackedUmaStaging {
            bytes,
            source_bytes,
            offsets,
            root_view_offsets: packed_root_views.offsets,
            global_va_raw_offsets: packed_global_vas.offsets,
            rectlist_draws,
            query_resolves,
            copy_scratch,
            image_uploads: images.uploads,
            image_digest_commits: images.digest_commits,
            image_unreadable_commits: images.unreadable_commits,
            background_image_staged_bytes: images.background_staged_bytes,
        },
    }))
}
