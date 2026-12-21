// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    EmissionErrorKind, ImageDim, ImageOffset, IndexUniformity, IrOp, IrType, LoweringFeatureFlags,
    SamplerRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::policy_scan::{ModuleUsage, SamplerHeapUsage, ScanCtx, TextureUsage, require_val_type};
use crate::policy_scan_image::{
    SampleCheck, coord_lanes_from_type, is_int32_scalar, mismatch, record_texture_usage,
    sampled_scalar_from_type,
};

pub(crate) fn scan_storage_image_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
) -> Result<bool, ShaderError> {
    match *op {
        IrOp::ImageStore {
            texture_binding,
            dim,
            coords,
            sample,
            value,
            ..
        } => {
            let val_ty = require_val_type(ctx.val_types, ctx.block_id, value)?;
            let sampled_scalar = sampled_scalar_from_type(ctx.stage, val_ty)?;
            record_texture_usage(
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
            )?;
            Ok(true)
        }
        IrOp::ImageAtomic {
            texture_binding,
            dim,
            coords,
            sample,
            value,
            ..
        }
        | IrOp::ImageAtomicCompareExchange {
            texture_binding,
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
            record_texture_usage(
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
            )?;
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
            let idx_ty = require_val_type(ctx.val_types, ctx.block_id, index)?;
            if !is_int32_scalar(idx_ty) {
                return Err(mismatch(ctx.block_id));
            }
            usage
                .feature_needs
                .insert(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING);
            if uniformity == IndexUniformity::NonUniform {
                usage.sampler_heap = SamplerHeapUsage::NonUniform;
            } else if usage.sampler_heap == SamplerHeapUsage::Unused {
                usage.sampler_heap = SamplerHeapUsage::DrawUniform;
            }
        }
    }
    Ok(())
}

pub(crate) fn scan_image_query_lod(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    texture_binding: u32,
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
        texture_binding,
        sampler,
        dim,
        coords,
        dref,
        ..
    }
    | IrOp::ImageGather {
        texture_binding,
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
    record_texture_usage(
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
    )?;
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
