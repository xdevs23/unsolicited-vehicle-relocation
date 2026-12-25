// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BlockId, EmissionErrorKind, ImageDim, IndexUniformity, IrErrorKind, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ResourceBinding, ResourceKind, ResourceRef, ScalarType, ShaderError,
    ShaderStage, ValueId,
};

use crate::policy_scan::{
    HeapUsage, ModuleUsage, ScanCtx, TextureUsage, require_int32_heap_index, require_val_type,
};
use crate::policy_scan_image_ops::{
    resolve_heap_image_reads, scan_image_query_lod, scan_sample_or_gather, scan_storage_image_op,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceHeapSampledKey {
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
    pub uses_dref: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceHeapStorageKey {
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
    pub is_atomic: bool,
}

pub(crate) const fn coord_lanes_from_type(ty: IrType) -> Option<u8> {
    match ty {
        IrType::Scalar(_) => Some(1),
        IrType::Vector { lanes, .. } => Some(lanes),
        IrType::Void => None,
    }
}

pub(crate) const fn is_int32_scalar(ty: IrType) -> bool {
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
pub(crate) enum SampleCheck {
    None,
    MatchDim(Option<ValueId>),
}

pub(crate) fn mismatch(block: BlockId) -> ShaderError {
    ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::TypeMismatch,
    }
}

pub(crate) fn validate_coord_and_sample(
    ctx: &ScanCtx<'_>,
    dim: ImageDim,
    coords: ValueId,
    sample_check: SampleCheck,
) -> Result<(), ShaderError> {
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    if coord_lanes_from_type(coord_ty) != Some(dim.coord_lanes()) {
        return Err(mismatch(ctx.block_id));
    }
    if let SampleCheck::MatchDim(sample) = sample_check {
        if sample.is_some() != dim.is_msaa() {
            return Err(mismatch(ctx.block_id));
        }
        if let Some(sample_id) = sample {
            let sample_ty = require_val_type(ctx.val_types, ctx.block_id, sample_id)?;
            if !is_int32_scalar(sample_ty) {
                return Err(mismatch(ctx.block_id));
            }
        }
    }
    Ok(())
}

fn validate_fetch_lod(
    ctx: &ScanCtx<'_>,
    dim: ImageDim,
    lod: Option<ValueId>,
) -> Result<(), ShaderError> {
    let Some(lod) = lod else {
        return Ok(());
    };
    let lod_ty = require_val_type(ctx.val_types, ctx.block_id, lod)?;
    if dim.is_msaa() || !is_int32_scalar(lod_ty) {
        return Err(mismatch(ctx.block_id));
    }
    Ok(())
}

pub(crate) fn record_texture_usage(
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
            return Err(mismatch(ctx.block_id));
        }
        existing.uses_dref |= entry.uses_dref;
        if entry.is_atomic {
            if existing.is_atomic && existing.sampled_scalar != entry.sampled_scalar {
                return Err(mismatch(ctx.block_id));
            }
            existing.is_atomic = true;
            existing.sampled_scalar = entry.sampled_scalar;
        }
    } else {
        map.extend([(texture_binding, entry)]);
    }
    Ok(())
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

#[derive(Clone, Copy)]
enum AmbiguousTexturePolicy {
    Reject,
    PreferSampled,
}

fn record_fallback_loaded_texture(
    usage: &mut ModuleUsage,
    binding_idx: u32,
    block: BlockId,
    loaded_tex: TextureUsage,
    ambiguous: AmbiguousTexturePolicy,
) -> Result<(), ShaderError> {
    match match_declared_texture_dim(usage, binding_idx, loaded_tex.dim) {
        DeclaredTextureMatch::Unique => Ok(()),
        DeclaredTextureMatch::Ambiguous
            if matches!(ambiguous, AmbiguousTexturePolicy::PreferSampled) =>
        {
            Ok(())
        }
        DeclaredTextureMatch::Mismatch | DeclaredTextureMatch::Ambiguous => {
            Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::TypeMismatch,
            })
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
            Ok(())
        }
    }
}

pub(crate) struct HeapStorageWrite {
    pub(crate) index: ValueId,
    pub(crate) const_val: Option<u64>,
    pub(crate) key: ResourceHeapStorageKey,
}

pub(crate) struct HeapSampledUse {
    pub(crate) index: ValueId,
    pub(crate) const_val: Option<u64>,
    pub(crate) dim: ImageDim,
}

pub(crate) struct HeapLoadedImage {
    pub(crate) index: ValueId,
    pub(crate) uniformity: IndexUniformity,
    pub(crate) dim: ImageDim,
    pub(crate) sampled_scalar: ScalarType,
    pub(crate) coherent: bool,
}

pub(crate) struct HeapQueriedImage {
    pub(crate) index: ValueId,
    pub(crate) uniformity: IndexUniformity,
    pub(crate) dim: ImageDim,
}

pub(crate) struct ImageScanScratch {
    loaded_textures: BTreeMap<u32, Vec<(TextureUsage, BlockId)>>,
    queried_textures: BTreeMap<u32, Vec<(ImageDim, BlockId)>>,
    pub(crate) heap_storage_writes: Vec<HeapStorageWrite>,
    pub(crate) heap_sampled_uses: Vec<HeapSampledUse>,
    pub(crate) heap_loaded_images: Vec<HeapLoadedImage>,
    pub(crate) heap_queried_images: Vec<HeapQueriedImage>,
}

impl ImageScanScratch {
    pub(crate) fn new() -> Self {
        Self {
            loaded_textures: BTreeMap::new(),
            queried_textures: BTreeMap::new(),
            heap_storage_writes: Vec::new(),
            heap_sampled_uses: Vec::new(),
            heap_loaded_images: Vec::new(),
            heap_queried_images: Vec::new(),
        }
    }
}

pub(crate) fn record_resource_heap_image<K: Ord>(
    ctx: &ScanCtx<'_>,
    feature_needs: &mut LoweringFeatureFlags,
    map: &mut BTreeMap<K, HeapUsage>,
    index: ValueId,
    uniformity: IndexUniformity,
    key: K,
) -> Result<(), ShaderError> {
    require_int32_heap_index(ctx, index)?;
    feature_needs.insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
    map.entry(key).or_default().record(uniformity);
    Ok(())
}

pub(crate) fn scan_image_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    scratch: &mut ImageScanScratch,
    op: &IrOp,
    result_type: IrType,
) -> Result<bool, ShaderError> {
    if scan_sample_or_gather(ctx, usage, scratch, op, result_type)? {
        return Ok(true);
    }
    match *op {
        IrOp::ImageLoad {
            texture,
            dim,
            coords,
            sample,
            lod,
            coherent,
        } => {
            let sampled_scalar = sampled_scalar_from_type(ctx.stage, result_type)?;
            validate_coord_and_sample(ctx, dim, coords, SampleCheck::MatchDim(sample))?;
            validate_fetch_lod(ctx, dim, lod)?;
            match texture {
                ResourceRef::Binding(texture_binding) => {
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
                }
                ResourceRef::Heap { index, uniformity } => {
                    require_int32_heap_index(ctx, index)?;
                    usage
                        .feature_needs
                        .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
                    scratch.heap_loaded_images.push(HeapLoadedImage {
                        index,
                        uniformity,
                        dim,
                        sampled_scalar,
                        coherent,
                    });
                }
            }
            Ok(true)
        }
        IrOp::ImageQuerySize { texture, dim, lod } => {
            let lod_ty = require_val_type(ctx.val_types, ctx.block_id, lod)?;
            if !is_int32_scalar(lod_ty) {
                return Err(mismatch(ctx.block_id));
            }
            usage.image_caps.image_query = true;
            match texture {
                ResourceRef::Binding(texture_binding) => {
                    let entries = scratch.queried_textures.entry(texture_binding).or_default();
                    if !entries.iter().any(|&(prev_dim, _)| prev_dim == dim) {
                        entries.push((dim, ctx.block_id));
                    }
                }
                ResourceRef::Heap { index, uniformity } => {
                    require_int32_heap_index(ctx, index)?;
                    usage
                        .feature_needs
                        .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
                    scratch.heap_queried_images.push(HeapQueriedImage {
                        index,
                        uniformity,
                        dim,
                    });
                }
            }
            Ok(true)
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            dim,
            coords,
        } => scan_image_query_lod(ctx, usage, scratch, texture, sampler, dim, coords),
        _ => scan_storage_image_op(ctx, usage, scratch, op),
    }
}

pub(crate) fn finalize_image_usage(
    module: &IrModule,
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    usage: &mut ModuleUsage,
    scratch: ImageScanScratch,
) -> Result<(), ShaderError> {
    for (binding_idx, entries) in scratch.loaded_textures {
        for (loaded_tex, block) in entries {
            record_fallback_loaded_texture(
                usage,
                binding_idx,
                block,
                loaded_tex,
                AmbiguousTexturePolicy::Reject,
            )?;
        }
    }
    for (binding_idx, entries) in scratch.queried_textures {
        for (dim, block) in entries {
            record_fallback_loaded_texture(
                usage,
                binding_idx,
                block,
                TextureUsage {
                    dim,
                    sampled_scalar: ScalarType::F32,
                    uses_dref: false,
                    is_atomic: false,
                },
                AmbiguousTexturePolicy::PreferSampled,
            )?;
        }
    }
    resolve_heap_image_reads(
        module,
        const_ints,
        usage,
        &scratch.heap_storage_writes,
        &scratch.heap_sampled_uses,
        scratch.heap_loaded_images,
        scratch.heap_queried_images,
    );

    let mut has_non_atomic_storage = usage.storage_textures.values().any(|tex| !tex.is_atomic)
        || usage
            .resource_heap_storage_images
            .keys()
            .any(|key| !key.is_atomic);
    let mut has_storage_msaa = usage.storage_textures.values().any(|tex| tex.dim.is_msaa())
        || usage
            .resource_heap_storage_images
            .keys()
            .any(|key| key.dim.is_msaa());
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
    if usage
        .storage_textures
        .values()
        .any(|tex| tex.is_atomic && tex.sampled_scalar == ScalarType::U64)
        || usage
            .resource_heap_storage_images
            .keys()
            .any(|key| key.is_atomic && key.sampled_scalar == ScalarType::U64)
    {
        usage.feature_needs |=
            LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS | LoweringFeatureFlags::INT64;
    }
    Ok(())
}
