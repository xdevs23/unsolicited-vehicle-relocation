// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BlockId, EmissionErrorKind, ImageDim, ImageOffset, IrErrorKind, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ResourceBinding, ResourceKind, ScalarType, ShaderError, ShaderStage,
    ValueId,
};

use crate::policy_scan::{ModuleUsage, ScanCtx, TextureUsage, require_val_type};

const fn coord_lanes_from_type(ty: IrType) -> Option<u8> {
    match ty {
        IrType::Scalar(_) => Some(1),
        IrType::Vector { lanes, .. } => Some(lanes),
        IrType::Void => None,
    }
}

const fn is_int32_scalar(ty: IrType) -> bool {
    matches!(ty, IrType::Scalar(ScalarType::I32 | ScalarType::U32))
}

const fn sampled_scalar_from_type(
    stage: ShaderStage,
    ty: IrType,
) -> Result<ScalarType, ShaderError> {
    let scalar = match ty {
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => s,
        IrType::Void => {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            });
        }
    };
    match scalar {
        ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => Ok(ScalarType::F32),
        ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => Ok(ScalarType::I32),
        ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => Ok(ScalarType::U32),
        ScalarType::Bool => Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        }),
    }
}

#[derive(Clone, Copy)]
enum SampleCheck {
    None,
    MatchDim(Option<ValueId>),
}

fn record_texture_usage(
    ctx: &ScanCtx<'_>,
    map: &mut BTreeMap<u32, TextureUsage>,
    texture_binding: u32,
    coords: ValueId,
    sample_check: SampleCheck,
    entry: TextureUsage,
) -> Result<(), ShaderError> {
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    if coord_lanes_from_type(coord_ty) != Some(entry.dim.coord_lanes()) {
        return Err(ShaderError::InvalidIr {
            block: ctx.block_id,
            reason: IrErrorKind::TypeMismatch,
        });
    }
    if let SampleCheck::MatchDim(sample) = sample_check {
        if sample.is_some() != entry.dim.is_msaa() {
            return Err(ShaderError::InvalidIr {
                block: ctx.block_id,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        if let Some(sample_id) = sample {
            let sample_ty = require_val_type(ctx.val_types, ctx.block_id, sample_id)?;
            if !is_int32_scalar(sample_ty) {
                return Err(ShaderError::InvalidIr {
                    block: ctx.block_id,
                    reason: IrErrorKind::TypeMismatch,
                });
            }
        }
    }
    if let Some(existing) = map.get_mut(&texture_binding) {
        if existing.dim != entry.dim {
            return Err(ShaderError::InvalidIr {
                block: ctx.block_id,
                reason: IrErrorKind::TypeMismatch,
            });
        }
        existing.uses_dref |= entry.uses_dref;
        if entry.is_atomic {
            existing.is_atomic = true;
            existing.sampled_scalar = ScalarType::U32;
        }
    } else {
        map.extend([(texture_binding, entry)]);
    }
    Ok(())
}

fn scan_storage_image_op(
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
            ..
        }
        | IrOp::ImageAtomicCompareExchange {
            texture_binding,
            dim,
            coords,
            sample,
            ..
        } => {
            record_texture_usage(
                ctx,
                &mut usage.storage_textures,
                texture_binding,
                coords,
                SampleCheck::MatchDim(sample),
                TextureUsage {
                    dim,
                    sampled_scalar: ScalarType::U32,
                    uses_dref: false,
                    is_atomic: true,
                },
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) struct ImageScanScratch {
    loaded_blocks: BTreeMap<u32, BlockId>,
    queried_textures: BTreeMap<u32, (ImageDim, BlockId)>,
}

impl ImageScanScratch {
    pub(crate) fn new() -> Self {
        Self {
            loaded_blocks: BTreeMap::new(),
            queried_textures: BTreeMap::new(),
        }
    }
}

pub(crate) fn scan_image_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    scratch: &mut ImageScanScratch,
    op: &IrOp,
    result_type: IrType,
) -> Result<bool, ShaderError> {
    match *op {
        IrOp::ImageSample {
            texture_binding,
            sampler_binding,
            dim,
            coords,
            dref,
            ..
        }
        | IrOp::ImageGather {
            texture_binding,
            sampler_binding,
            dim,
            coords,
            dref,
            ..
        } => {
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
            if matches!(
                op,
                IrOp::ImageGather {
                    offset: ImageOffset::Dynamic(_),
                    ..
                }
            ) {
                usage.image_caps.dynamic_gather_offset = true;
            }
            usage.samplers.extend([sampler_binding]);
            Ok(true)
        }
        IrOp::ImageLoad {
            texture_binding,
            dim,
            coords,
            sample,
        } => {
            let sampled_scalar = sampled_scalar_from_type(ctx.stage, result_type)?;
            record_texture_usage(
                ctx,
                &mut usage.loaded_textures,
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
            if !scratch.loaded_blocks.contains_key(&texture_binding) {
                scratch
                    .loaded_blocks
                    .extend([(texture_binding, ctx.block_id)]);
            }
            Ok(true)
        }
        IrOp::ImageQuerySize {
            texture_binding,
            dim,
            lod,
        } => {
            let lod_ty = require_val_type(ctx.val_types, ctx.block_id, lod)?;
            if !is_int32_scalar(lod_ty) {
                return Err(ShaderError::InvalidIr {
                    block: ctx.block_id,
                    reason: IrErrorKind::TypeMismatch,
                });
            }
            usage.image_caps.image_query = true;
            if let Some(&(prev_dim, _)) = scratch.queried_textures.get(&texture_binding) {
                if prev_dim != dim {
                    return Err(ShaderError::InvalidIr {
                        block: ctx.block_id,
                        reason: IrErrorKind::TypeMismatch,
                    });
                }
            } else {
                scratch
                    .queried_textures
                    .extend([(texture_binding, (dim, ctx.block_id))]);
            }
            Ok(true)
        }
        _ => scan_storage_image_op(ctx, usage, op),
    }
}

pub(crate) fn resolve_loaded_texture_binding(
    bindings: &[ResourceBinding],
    binding_idx: u32,
) -> Option<ResourceBinding> {
    bindings
        .iter()
        .copied()
        .find(|b| b.binding == binding_idx && b.kind == ResourceKind::SampledTexture)
        .or_else(|| {
            bindings
                .iter()
                .copied()
                .find(|b| b.binding == binding_idx && b.kind == ResourceKind::StorageTexture)
        })
}

pub(crate) fn finalize_image_usage(
    module: &IrModule,
    usage: &mut ModuleUsage,
    scratch: ImageScanScratch,
) -> Result<(), ShaderError> {
    for (&binding_idx, loaded_tex) in &usage.loaded_textures {
        let primary = usage
            .sampled_textures
            .get(&binding_idx)
            .or_else(|| usage.storage_textures.get(&binding_idx));
        if let Some(existing) = primary
            && existing.dim != loaded_tex.dim
        {
            let block = scratch
                .loaded_blocks
                .get(&binding_idx)
                .copied()
                .unwrap_or(module.entry_block);
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::TypeMismatch,
            });
        }
    }
    for (binding_idx, (dim, block)) in scratch.queried_textures {
        let existing = usage
            .sampled_textures
            .get(&binding_idx)
            .or_else(|| usage.storage_textures.get(&binding_idx))
            .or_else(|| usage.loaded_textures.get(&binding_idx));
        if let Some(tex) = existing {
            if tex.dim != dim {
                return Err(ShaderError::InvalidIr {
                    block,
                    reason: IrErrorKind::TypeMismatch,
                });
            }
        } else {
            usage.loaded_textures.extend([(
                binding_idx,
                TextureUsage {
                    dim,
                    sampled_scalar: ScalarType::F32,
                    uses_dref: false,
                    is_atomic: false,
                },
            )]);
        }
    }

    let mut has_non_atomic_storage = usage.storage_textures.values().any(|tex| !tex.is_atomic);
    let mut has_storage_msaa = usage.storage_textures.values().any(|tex| tex.dim.is_msaa());
    for (&binding_idx, tex) in &usage.loaded_textures {
        if !usage.sampled_textures.contains_key(&binding_idx)
            && !usage.storage_textures.contains_key(&binding_idx)
            && resolve_loaded_texture_binding(&module.bindings, binding_idx)
                .is_some_and(|b| b.kind == ResourceKind::StorageTexture)
        {
            has_non_atomic_storage = true;
            has_storage_msaa |= tex.dim.is_msaa();
        }
    }
    if has_non_atomic_storage {
        usage
            .feature_needs
            .insert(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS);
    }
    if has_storage_msaa {
        usage
            .feature_needs
            .insert(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE);
    }
    Ok(())
}
