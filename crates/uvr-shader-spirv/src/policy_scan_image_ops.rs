// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    EmissionErrorKind, ImageDim, ImageOffset, IndexUniformity, IrOp, IrType, LoweringFeatureFlags,
    ResourceRef, SamplerRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::policy_scan::{
    ModuleUsage, ResourceHeapSampledKey, ResourceHeapStorageKey, ScanCtx, TextureUsage,
    const_uint_value, require_int32_heap_index, require_val_type,
};
use crate::policy_scan_image::{
    HeapLoadedImage, HeapQueriedImage, HeapStorageWrite, ImageScanScratch, SampleCheck,
    coord_lanes_from_type, mismatch, record_resource_heap_image, record_texture_usage,
    sampled_scalar_from_type, validate_coord_and_sample,
};

#[derive(Clone, Copy)]
struct HeapStorageWriteOp {
    index: ValueId,
    uniformity: IndexUniformity,
    coords: ValueId,
    sample: Option<ValueId>,
    key: ResourceHeapStorageKey,
}

fn record_heap_storage_write(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    scratch: &mut ImageScanScratch,
    write: HeapStorageWriteOp,
) -> Result<(), ShaderError> {
    validate_coord_and_sample(
        ctx,
        write.key.dim,
        write.coords,
        SampleCheck::MatchDim(write.sample),
    )?;
    record_resource_heap_image(
        ctx,
        &mut usage.feature_needs,
        &mut usage.resource_heap_storage_images,
        write.index,
        write.uniformity,
        write.key,
    )?;
    scratch.heap_storage_writes.push(HeapStorageWrite {
        index: write.index,
        const_val: const_uint_value(ctx.const_ints, write.index),
        key: write.key,
    });
    Ok(())
}

pub(crate) fn scan_storage_image_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    scratch: &mut ImageScanScratch,
    op: &IrOp,
) -> Result<bool, ShaderError> {
    match *op {
        IrOp::ImageStore {
            texture,
            dim,
            coords,
            sample,
            value,
            ..
        } => {
            let val_ty = require_val_type(ctx.val_types, ctx.block_id, value)?;
            let sampled_scalar = sampled_scalar_from_type(ctx.stage, val_ty)?;
            match texture {
                ResourceRef::Binding(texture_binding) => record_texture_usage(
                    ctx,
                    &mut usage.storage_textures,
                    texture_binding,
                    coords,
                    SampleCheck::MatchDim(sample),
                    TextureUsage {
                        dim,
                        sampled_scalar,
                        uses_dref: false,
                        is_atomic: false,
                    },
                )?,
                ResourceRef::Heap { index, uniformity } => record_heap_storage_write(
                    ctx,
                    usage,
                    scratch,
                    HeapStorageWriteOp {
                        index,
                        uniformity,
                        coords,
                        sample,
                        key: ResourceHeapStorageKey {
                            dim,
                            sampled_scalar,
                            is_atomic: false,
                        },
                    },
                )?,
            }
            Ok(true)
        }
        IrOp::ImageAtomic {
            texture,
            dim,
            coords,
            sample,
            value,
            ..
        }
        | IrOp::ImageAtomicCompareExchange {
            texture,
            dim,
            coords,
            sample,
            value,
            ..
        } => {
            let sampled_scalar = match require_val_type(ctx.val_types, ctx.block_id, value)? {
                IrType::Scalar(ScalarType::U32 | ScalarType::I32) => ScalarType::U32,
                IrType::Scalar(ScalarType::U64 | ScalarType::I64) => ScalarType::U64,
                _ => return Err(mismatch(ctx.block_id)),
            };
            match texture {
                ResourceRef::Binding(texture_binding) => record_texture_usage(
                    ctx,
                    &mut usage.storage_textures,
                    texture_binding,
                    coords,
                    SampleCheck::MatchDim(sample),
                    TextureUsage {
                        dim,
                        sampled_scalar,
                        uses_dref: false,
                        is_atomic: true,
                    },
                )?,
                ResourceRef::Heap { index, uniformity } => record_heap_storage_write(
                    ctx,
                    usage,
                    scratch,
                    HeapStorageWriteOp {
                        index,
                        uniformity,
                        coords,
                        sample,
                        key: ResourceHeapStorageKey {
                            dim,
                            sampled_scalar,
                            is_atomic: true,
                        },
                    },
                )?,
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn scan_sampler_ref(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    sampler: SamplerRef,
) -> Result<(), ShaderError> {
    match sampler {
        SamplerRef::Binding(slot) => {
            usage.samplers.extend([slot]);
        }
        SamplerRef::Heap { index, uniformity } => {
            require_int32_heap_index(ctx, index)?;
            usage
                .feature_needs
                .insert(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING);
            usage.sampler_heap.record(uniformity);
        }
    }
    Ok(())
}

pub(crate) fn scan_image_query_lod(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    texture: ResourceRef,
    sampler: SamplerRef,
    dim: ImageDim,
    coords: ValueId,
) -> Result<bool, ShaderError> {
    if ctx.stage != ShaderStage::Fragment || dim.is_msaa() {
        return Err(ShaderError::EmissionFailed {
            stage: ctx.stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        });
    }
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    if coord_lanes_from_type(coord_ty) != Some(dim.grad_lanes()) {
        return Err(mismatch(ctx.block_id));
    }
    match texture {
        ResourceRef::Binding(texture_binding) => {
            if let Some(existing) = usage.sampled_textures.get(&texture_binding) {
                if existing.dim != dim {
                    return Err(mismatch(ctx.block_id));
                }
            } else {
                usage.sampled_textures.extend([(
                    texture_binding,
                    TextureUsage {
                        dim,
                        sampled_scalar: ScalarType::F32,
                        uses_dref: false,
                        is_atomic: false,
                    },
                )]);
            }
        }
        ResourceRef::Heap { index, uniformity } => {
            record_resource_heap_image(
                ctx,
                &mut usage.feature_needs,
                &mut usage.resource_heap_sampled_images,
                index,
                uniformity,
                ResourceHeapSampledKey {
                    dim,
                    sampled_scalar: ScalarType::F32,
                    uses_dref: false,
                },
            )?;
        }
    }
    usage.image_caps.image_query = true;
    scan_sampler_ref(ctx, usage, sampler)?;
    Ok(true)
}

pub(crate) fn scan_sample_or_gather(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
    result_type: IrType,
) -> Result<bool, ShaderError> {
    let &(IrOp::ImageSample {
        texture,
        sampler,
        dim,
        coords,
        dref,
        ..
    }
    | IrOp::ImageGather {
        texture,
        sampler,
        dim,
        coords,
        dref,
        ..
    }) = op
    else {
        return Ok(false);
    };
    let sampled_scalar = sampled_scalar_from_type(ctx.stage, result_type)?;
    match texture {
        ResourceRef::Binding(texture_binding) => record_texture_usage(
            ctx,
            &mut usage.sampled_textures,
            texture_binding,
            coords,
            SampleCheck::None,
            TextureUsage {
                dim,
                sampled_scalar,
                uses_dref: dref.is_some(),
                is_atomic: false,
            },
        )?,
        ResourceRef::Heap { index, uniformity } => {
            validate_coord_and_sample(ctx, dim, coords, SampleCheck::None)?;
            record_resource_heap_image(
                ctx,
                &mut usage.feature_needs,
                &mut usage.resource_heap_sampled_images,
                index,
                uniformity,
                ResourceHeapSampledKey {
                    dim,
                    sampled_scalar,
                    uses_dref: dref.is_some(),
                },
            )?;
        }
    }
    if let IrOp::ImageSample {
        min_lod: Some(min_lod_id),
        ..
    } = *op
    {
        if require_val_type(ctx.val_types, ctx.block_id, min_lod_id)?
            != IrType::Scalar(ScalarType::F32)
        {
            return Err(mismatch(ctx.block_id));
        }
        usage
            .feature_needs
            .insert(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD);
    } else if matches!(
        op,
        IrOp::ImageGather {
            offset: ImageOffset::Dynamic(_),
            ..
        }
    ) {
        usage.image_caps.dynamic_gather_offset = true;
    }
    scan_sampler_ref(ctx, usage, sampler)?;
    Ok(true)
}

fn find_matching_heap_uav_key(
    writes: &[HeapStorageWrite],
    index: ValueId,
    const_val: Option<u64>,
    dim: ImageDim,
    sampled_scalar: Option<ScalarType>,
) -> Option<ResourceHeapStorageKey> {
    let mut any_match = false;
    let mut non_atomic_match = false;
    let mut matching_dim_key: Option<ResourceHeapStorageKey> = None;
    for w in writes {
        let same_index = w.index == index || const_val.is_some_and(|c| w.const_val == Some(c));
        if !same_index {
            continue;
        }
        any_match = true;
        if !w.key.is_atomic {
            non_atomic_match = true;
        }
        if w.key.dim == dim && matching_dim_key.is_none() {
            matching_dim_key = Some(w.key);
        }
    }
    if !any_match {
        return None;
    }
    match sampled_scalar {
        Some(scalar) => {
            if !non_atomic_match && let Some(atomic_key) = matching_dim_key.filter(|k| k.is_atomic)
            {
                return Some(atomic_key);
            }
            Some(ResourceHeapStorageKey {
                dim,
                sampled_scalar: scalar,
                is_atomic: false,
            })
        }
        None => Some(matching_dim_key.unwrap_or(ResourceHeapStorageKey {
            dim,
            sampled_scalar: ScalarType::F32,
            is_atomic: false,
        })),
    }
}

pub(crate) fn resolve_heap_image_reads(
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    usage: &mut ModuleUsage,
    writes: &[HeapStorageWrite],
    loaded_images: Vec<HeapLoadedImage>,
    queried_images: Vec<HeapQueriedImage>,
) {
    for loaded in loaded_images {
        let const_val = const_uint_value(const_ints, loaded.index);
        if let Some(storage_key) = find_matching_heap_uav_key(
            writes,
            loaded.index,
            const_val,
            loaded.dim,
            Some(loaded.sampled_scalar),
        ) {
            usage
                .resource_heap_storage_images
                .entry(storage_key)
                .or_default()
                .record(loaded.uniformity);
            usage.resource_heap_uav_load_keys.extend([(
                (loaded.index, loaded.dim, loaded.sampled_scalar),
                storage_key,
            )]);
        } else {
            usage
                .resource_heap_sampled_images
                .entry(ResourceHeapSampledKey {
                    dim: loaded.dim,
                    sampled_scalar: loaded.sampled_scalar,
                    uses_dref: false,
                })
                .or_default()
                .record(loaded.uniformity);
        }
    }
    for queried in queried_images {
        let const_val = const_uint_value(const_ints, queried.index);
        if let Some(storage_key) =
            find_matching_heap_uav_key(writes, queried.index, const_val, queried.dim, None)
        {
            usage
                .resource_heap_storage_images
                .entry(storage_key)
                .or_default()
                .record(queried.uniformity);
            usage
                .resource_heap_uav_query_keys
                .extend([((queried.index, queried.dim), storage_key)]);
        } else {
            usage
                .resource_heap_sampled_images
                .entry(ResourceHeapSampledKey {
                    dim: queried.dim,
                    sampled_scalar: ScalarType::F32,
                    uses_dref: false,
                })
                .or_default()
                .record(queried.uniformity);
        }
    }
}
