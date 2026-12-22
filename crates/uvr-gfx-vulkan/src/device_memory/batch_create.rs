// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;

use uvr_actor::{default_parallelism, fork_join_indexed};
use uvr_gfx_core::{GfxError, ImageDesc, ImageHandle};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_create::{
    BoundImageCommit, RawCreatedImage, allocate_image_backing, bind_image_and_create_views,
    commit_or_rollback_bound_image, create_raw_image_and_query,
};
use crate::image_views::{CreatedImageViews, ImageSpec};
use crate::slab::MemoryAllocation;

const PARALLEL_IMAGE_BATCH_MIN: usize = 2;

pub(crate) fn effective_batch_workers(active_count: usize, workers: NonZeroUsize) -> NonZeroUsize {
    if active_count < PARALLEL_IMAGE_BATCH_MIN {
        NonZeroUsize::MIN
    } else {
        workers
    }
}

pub(crate) fn map_indexed<T, R, F>(
    items: &[T],
    workers: NonZeroUsize,
    work: F,
) -> Result<Vec<R>, VulkanError>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.len() < PARALLEL_IMAGE_BATCH_MIN || workers.get() <= 1 {
        return Ok(items.iter().map(work).collect());
    }
    fork_join_indexed(items.len(), workers, |idx| work(&items[idx])).map_err(|err| {
        eprintln!("uvr-gfx-vulkan: image batch fork_join_indexed failed: {err}");
        VulkanError::from(GfxError::DeviceUnavailable)
    })
}

pub(super) fn create_images_batch(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    images: &mut ImageTable,
    descs: &[ImageDesc],
) -> Result<Vec<Result<ImageHandle, GfxError>>, VulkanError> {
    let workers = default_parallelism();
    if descs.len() < PARALLEL_IMAGE_BATCH_MIN || workers.get() <= 1 {
        let mut results = Vec::with_capacity(descs.len());
        for desc in descs {
            results.push(images.create(ctx, allocator, desc).map_err(GfxError::from));
        }
        return Ok(results);
    }

    let specs: Vec<Result<ImageSpec, GfxError>> = descs
        .iter()
        .map(|desc| images.prepare_spec(ctx, desc).map_err(GfxError::from))
        .collect();
    let spec_workers =
        effective_batch_workers(specs.iter().filter(|res| res.is_ok()).count(), workers);
    let raw_outcomes: Vec<Result<RawCreatedImage, GfxError>> =
        map_indexed(&specs, spec_workers, |spec_res| match spec_res {
            Ok(spec) => create_raw_image_and_query(ctx.device, ctx.queue_families, spec)
                .map_err(GfxError::from),
            Err(err) => Err(err.clone()),
        })?;

    let allocated: Vec<Result<(ImageSpec, RawCreatedImage, MemoryAllocation), GfxError>> = specs
        .into_iter()
        .zip(raw_outcomes)
        .map(|(spec_res, raw_res)| {
            let spec = spec_res?;
            let raw = raw_res?;
            let alloc = allocate_image_backing(ctx, allocator, &raw).map_err(GfxError::from)?;
            Ok((spec, raw, alloc))
        })
        .collect();

    let bind_workers =
        effective_batch_workers(allocated.iter().filter(|res| res.is_ok()).count(), workers);
    let bind_outcomes: Vec<Result<CreatedImageViews, VulkanError>> =
        map_indexed(&allocated, bind_workers, |entry_res| match entry_res {
            Ok((spec, raw, alloc)) => {
                bind_image_and_create_views(ctx.device, raw.image, alloc, spec)
            }
            Err(err) => Err(VulkanError::from(err.clone())),
        })?;

    let results: Vec<Result<ImageHandle, GfxError>> = descs
        .iter()
        .zip(allocated)
        .zip(bind_outcomes)
        .map(|((desc, alloc_res), views_res)| {
            let (spec, raw, alloc) = alloc_res?;
            commit_or_rollback_bound_image(
                images,
                ctx.device,
                allocator,
                BoundImageCommit {
                    desc,
                    spec,
                    image: raw.image,
                    allocation: alloc,
                },
                views_res,
            )
            .map_err(GfxError::from)
        })
        .collect();
    Ok(results)
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "batch_create_tests.rs"]
mod tests;
