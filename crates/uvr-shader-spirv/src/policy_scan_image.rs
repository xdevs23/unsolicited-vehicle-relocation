// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BlockId, EmissionErrorKind, ImageDim, ImageOffset, IndexUniformity, IrErrorKind, IrModule,
    IrOp, IrType, LoweringFeatureFlags, ResourceBinding, ResourceKind, SamplerRef, ScalarType,
    ShaderError, ShaderStage, ValueId,
};

use crate::policy_scan::{ModuleUsage, SamplerHeapUsage, ScanCtx, TextureUsage, require_val_type};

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

pub(crate) const fn sampled_scalar_from_type(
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

fn validate_coord_and_sample(
    ctx: &ScanCtx<'_>,
    dim: ImageDim,
    coords: ValueId,
    sample_check: SampleCheck,
) -> Result<(), ShaderError> {
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    if coord_lanes_from_type(coord_ty) != Some(dim.coord_lanes()) {
        return Err(ShaderError::InvalidIr {
            block: ctx.block_id,
            reason: IrErrorKind::TypeMismatch,
        });
    }
    if let SampleCheck::MatchDim(sample) = sample_check {
        if sample.is_some() != dim.is_msaa() {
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
    Ok(())
}

fn record_texture_usage(
    ctx: &ScanCtx<'_>,
    map: &mut BTreeMap<u32, TextureUsage>,
    texture_binding: u32,
    coords: ValueId,
    sample_check: SampleCheck,
    entry: TextureUsage,
) -> Result<(), ShaderError> {
    validate_coord_and_sample(ctx, entry.dim, coords, sample_check)?;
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
    loaded_textures: BTreeMap<u32, Vec<(TextureUsage, BlockId)>>,
    queried_textures: BTreeMap<u32, Vec<(ImageDim, BlockId)>>,
}

impl ImageScanScratch {
    pub(crate) fn new() -> Self {
        Self {
            loaded_textures: BTreeMap::new(),
            queried_textures: BTreeMap::new(),
        }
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
                return Err(ShaderError::InvalidIr {
                    block: ctx.block_id,
                    reason: IrErrorKind::TypeMismatch,
                });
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

fn scan_image_query_lod(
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
        return Err(ShaderError::InvalidIr {
            block: ctx.block_id,
            reason: IrErrorKind::TypeMismatch,
        });
    }
    if let Some(existing) = usage.sampled_textures.get(&texture_binding) {
        if existing.dim != dim {
            return Err(ShaderError::InvalidIr {
                block: ctx.block_id,
                reason: IrErrorKind::TypeMismatch,
            });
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
            scan_sampler_ref(ctx, usage, sampler)?;
            Ok(true)
        }
        IrOp::ImageLoad {
            texture_binding,
            dim,
            coords,
            sample,
        } => {
            let sampled_scalar = sampled_scalar_from_type(ctx.stage, result_type)?;
            validate_coord_and_sample(ctx, dim, coords, SampleCheck::MatchDim(sample))?;
            let entries = scratch.loaded_textures.entry(texture_binding).or_default();
            if !entries.iter().any(|(tex, _)| tex.dim == dim) {
                entries.push((
                    TextureUsage {
                        dim,
                        sampled_scalar,
                        uses_dref: false,
                        is_atomic: false,
                    },
                    ctx.block_id,
                ));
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
            let entries = scratch.queried_textures.entry(texture_binding).or_default();
            if !entries.iter().any(|&(prev_dim, _)| prev_dim == dim) {
                entries.push((dim, ctx.block_id));
            }
            Ok(true)
        }
        IrOp::ImageQueryLod {
            texture_binding,
            sampler,
            dim,
            coords,
        } => scan_image_query_lod(ctx, usage, texture_binding, sampler, dim, coords),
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

enum DeclaredTextureMatch {
    NoneDeclared,
    Unique,
    Mismatch,
    Ambiguous,
}

fn match_declared_texture_dim(
    usage: &ModuleUsage,
    binding_idx: u32,
    dim: ImageDim,
) -> DeclaredTextureMatch {
    let sampled = usage.sampled_textures.get(&binding_idx);
    let storage = usage.storage_textures.get(&binding_idx);
    if sampled.is_none() && storage.is_none() {
        return DeclaredTextureMatch::NoneDeclared;
    }
    match (
        sampled.is_some_and(|t| t.dim == dim),
        storage.is_some_and(|t| t.dim == dim),
    ) {
        (true, true) => DeclaredTextureMatch::Ambiguous,
        (true, false) | (false, true) => DeclaredTextureMatch::Unique,
        (false, false) => DeclaredTextureMatch::Mismatch,
    }
}

pub(crate) fn finalize_image_usage(
    module: &IrModule,
    usage: &mut ModuleUsage,
    scratch: ImageScanScratch,
) -> Result<(), ShaderError> {
    for (binding_idx, entries) in scratch.loaded_textures {
        for (loaded_tex, block) in entries {
            match match_declared_texture_dim(usage, binding_idx, loaded_tex.dim) {
                DeclaredTextureMatch::Unique => {}
                DeclaredTextureMatch::Mismatch | DeclaredTextureMatch::Ambiguous => {
                    return Err(ShaderError::InvalidIr {
                        block,
                        reason: IrErrorKind::TypeMismatch,
                    });
                }
                DeclaredTextureMatch::NoneDeclared => {
                    if let Some(existing) = usage.loaded_textures.get(&binding_idx) {
                        if existing.dim != loaded_tex.dim {
                            return Err(ShaderError::InvalidIr {
                                block,
                                reason: IrErrorKind::TypeMismatch,
                            });
                        }
                    } else {
                        usage.loaded_textures.extend([(binding_idx, loaded_tex)]);
                    }
                }
            }
        }
    }
    for (binding_idx, entries) in scratch.queried_textures {
        for (dim, block) in entries {
            match match_declared_texture_dim(usage, binding_idx, dim) {
                DeclaredTextureMatch::Unique => {}
                DeclaredTextureMatch::Mismatch | DeclaredTextureMatch::Ambiguous => {
                    return Err(ShaderError::InvalidIr {
                        block,
                        reason: IrErrorKind::TypeMismatch,
                    });
                }
                DeclaredTextureMatch::NoneDeclared => {
                    if let Some(existing) = usage.loaded_textures.get(&binding_idx) {
                        if existing.dim != dim {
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
            }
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
