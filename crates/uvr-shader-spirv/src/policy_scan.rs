// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, ImageOffset, InterpolationMode, IrErrorKind, IrModule,
    IrOp, IrType, LoweringFeatureFlags, ResourceKind, ScalarType, ShaderError, ShaderStage,
    SubgroupOp, ValueId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUsage {
    pub dim_lanes: u8,
    pub sampled_scalar: ScalarType,
    pub uses_dref: bool,
    pub is_atomic: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ImageCapabilityUsage {
    pub dynamic_gather_offset: bool,
    pub image_query: bool,
}

#[derive(Debug, Default)]
pub struct ModuleUsage {
    pub subgroup_ops: SubgroupOperationFlags,
    pub uses_full_subgroup_ops: bool,
    pub uses_quad_ops: bool,
    pub feature_needs: LoweringFeatureFlags,
    pub uses_shared_memory: bool,
    pub image_caps: ImageCapabilityUsage,
    pub inputs: BTreeMap<u32, (IrType, InterpolationMode)>,
    pub outputs: BTreeMap<u32, IrType>,
    pub loaded_builtins: BTreeMap<BuiltInKind, IrType>,
    pub stored_builtins: BTreeMap<BuiltInKind, IrType>,
    pub read_buffers: BTreeSet<u32>,
    pub write_buffers: BTreeSet<u32>,
    pub sampled_textures: BTreeMap<u32, TextureUsage>,
    pub loaded_textures: BTreeMap<u32, TextureUsage>,
    pub storage_textures: BTreeMap<u32, TextureUsage>,
    pub samplers: BTreeSet<u32>,
}

fn note_ir_type(usage: &mut ModuleUsage, ty: IrType) {
    let scalar = match ty {
        IrType::Void => return,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => s,
    };
    match scalar {
        ScalarType::F16 => usage.feature_needs.insert(LoweringFeatureFlags::FLOAT16),
        ScalarType::I16 | ScalarType::U16 => {
            usage.feature_needs.insert(LoweringFeatureFlags::INT16);
        }
        ScalarType::F64 => usage.feature_needs.insert(LoweringFeatureFlags::FLOAT64),
        ScalarType::I64 | ScalarType::U64 => {
            usage.feature_needs.insert(LoweringFeatureFlags::INT64);
        }
        ScalarType::Bool | ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => {}
    }
}

const fn coord_lanes_from_type(ty: IrType) -> u8 {
    match ty {
        IrType::Scalar(_) => 1,
        IrType::Vector { lanes, .. } => lanes,
        IrType::Void => 2,
    }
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

fn require_val_type(
    val_types: &BTreeMap<ValueId, IrType>,
    block: BlockId,
    id: ValueId,
) -> Result<IrType, ShaderError> {
    val_types.get(&id).copied().ok_or(ShaderError::InvalidIr {
        block,
        reason: IrErrorKind::UndefinedValue { value_id: id.0 },
    })
}

fn scan_subgroup_op(usage: &mut ModuleUsage, sub_op: SubgroupOp, arg_count: usize) {
    match sub_op {
        SubgroupOp::QuadSwapX
        | SubgroupOp::QuadSwapY
        | SubgroupOp::QuadSwapDiagonal
        | SubgroupOp::QuadBroadcast => {
            usage.uses_quad_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::QUAD);
        }
        SubgroupOp::Ballot | SubgroupOp::Broadcast => {
            usage.uses_full_subgroup_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT);
        }
        SubgroupOp::BroadcastFirst => {
            usage.uses_full_subgroup_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT);
            if arg_count >= 2 {
                usage.subgroup_ops.insert(SubgroupOperationFlags::SHUFFLE);
            }
        }
        SubgroupOp::Shuffle => {
            usage.uses_full_subgroup_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::SHUFFLE);
        }
        SubgroupOp::Any | SubgroupOp::All => {
            usage.uses_full_subgroup_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::VOTE);
        }
        SubgroupOp::LaneId => {
            usage.uses_full_subgroup_ops = true;
            usage.subgroup_ops.insert(SubgroupOperationFlags::BASIC);
        }
    }
}

struct ScanCtx<'a> {
    stage: ShaderStage,
    block_id: BlockId,
    val_types: &'a BTreeMap<ValueId, IrType>,
}

fn record_texture_usage(
    ctx: &ScanCtx<'_>,
    map: &mut BTreeMap<u32, TextureUsage>,
    texture_binding: u32,
    coords: ValueId,
    ty: IrType,
    uses_dref: bool,
    is_atomic: bool,
) -> Result<(), ShaderError> {
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    let dim_lanes = coord_lanes_from_type(coord_ty);
    let sampled_scalar = sampled_scalar_from_type(ctx.stage, ty)?;
    if let Some(existing) = map.get_mut(&texture_binding) {
        existing.uses_dref |= uses_dref;
        if is_atomic {
            existing.is_atomic = true;
            existing.sampled_scalar = ScalarType::U32;
        }
    } else {
        map.extend([(
            texture_binding,
            TextureUsage {
                dim_lanes,
                sampled_scalar: if is_atomic {
                    ScalarType::U32
                } else {
                    sampled_scalar
                },
                uses_dref,
                is_atomic,
            },
        )]);
    }
    Ok(())
}

fn scan_image_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
    result_type: IrType,
) -> Result<bool, ShaderError> {
    match op {
        IrOp::ImageSample {
            texture_binding,
            sampler_binding,
            coords,
            dref,
            ..
        }
        | IrOp::ImageGather {
            texture_binding,
            sampler_binding,
            coords,
            dref,
            ..
        } => {
            record_texture_usage(
                ctx,
                &mut usage.sampled_textures,
                *texture_binding,
                *coords,
                result_type,
                dref.is_some(),
                false,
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
            usage.samplers.extend([*sampler_binding]);
            Ok(true)
        }
        IrOp::ImageLoad {
            texture_binding,
            coords,
        } => {
            record_texture_usage(
                ctx,
                &mut usage.loaded_textures,
                *texture_binding,
                *coords,
                result_type,
                false,
                false,
            )?;
            Ok(true)
        }
        IrOp::ImageStore {
            texture_binding,
            coords,
            value,
            ..
        } => {
            let val_ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            record_texture_usage(
                ctx,
                &mut usage.storage_textures,
                *texture_binding,
                *coords,
                val_ty,
                false,
                false,
            )?;
            Ok(true)
        }
        IrOp::ImageAtomic {
            texture_binding,
            coords,
            ..
        }
        | IrOp::ImageAtomicCompareExchange {
            texture_binding,
            coords,
            ..
        } => {
            record_texture_usage(
                ctx,
                &mut usage.storage_textures,
                *texture_binding,
                *coords,
                IrType::Scalar(ScalarType::U32),
                false,
                true,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn scan_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    queried_textures: &mut BTreeMap<u32, u8>,
    op: &IrOp,
    result_type: IrType,
) -> Result<(), ShaderError> {
    if scan_image_op(ctx, usage, op, result_type)? {
        return Ok(());
    }
    match op {
        IrOp::ImageQuerySize {
            texture_binding,
            dim_lanes,
            ..
        } => {
            usage.image_caps.image_query = true;
            if !queried_textures.contains_key(texture_binding) {
                queried_textures.extend([(*texture_binding, (*dim_lanes).clamp(1, 3))]);
            }
        }
        IrOp::Subgroup { op: sub_op, args } => scan_subgroup_op(usage, *sub_op, args.len()),
        IrOp::BufferLoad { binding_index, .. } => {
            usage.read_buffers.extend([*binding_index]);
        }
        IrOp::BufferStore { binding_index, .. }
        | IrOp::BufferAtomic { binding_index, .. }
        | IrOp::BufferAtomicCompareExchange { binding_index, .. } => {
            usage.write_buffers.extend([*binding_index]);
        }
        IrOp::SharedLoad { .. }
        | IrOp::SharedStore { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::SharedAtomicCompareExchange { .. } => {
            usage.uses_shared_memory = true;
        }
        IrOp::LoadInput {
            location,
            interpolation,
        } => {
            if !usage.inputs.contains_key(location) {
                usage
                    .inputs
                    .extend([(*location, (result_type, *interpolation))]);
            }
        }
        IrOp::StoreOutput {
            location, value, ..
        } => {
            let ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            if !usage.outputs.contains_key(location) {
                usage.outputs.extend([(*location, ty)]);
            }
        }
        IrOp::LoadBuiltIn(kind) => {
            if *kind == BuiltInKind::SubgroupLocalInvocationId {
                usage.uses_full_subgroup_ops = true;
                usage.subgroup_ops.insert(SubgroupOperationFlags::BASIC);
            }
            if !usage.loaded_builtins.contains_key(kind) {
                usage.loaded_builtins.extend([(*kind, result_type)]);
            }
        }
        IrOp::StoreBuiltIn { kind, value, .. } => {
            let ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            if !usage.stored_builtins.contains_key(kind) {
                usage.stored_builtins.extend([(*kind, ty)]);
            }
        }
        IrOp::Demote { .. } => {
            usage
                .feature_needs
                .insert(LoweringFeatureFlags::DEMOTE_TO_HELPER);
        }
        _ => {}
    }
    Ok(())
}

pub fn scan_module(module: &IrModule) -> Result<ModuleUsage, ShaderError> {
    let mut val_types = BTreeMap::new();
    let mut usage = ModuleUsage::default();
    let mut queried_textures = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            note_ir_type(&mut usage, inst.result_type);
            if let Some(id) = inst.result {
                val_types.extend([(id, inst.result_type)]);
            }
        }
    }
    for block in &module.blocks {
        let ctx = ScanCtx {
            stage: module.stage,
            block_id: block.id,
            val_types: &val_types,
        };
        for inst in &block.instructions {
            scan_op(
                &ctx,
                &mut usage,
                &mut queried_textures,
                &inst.op,
                inst.result_type,
            )?;
        }
    }
    for (binding_idx, dim_lanes) in queried_textures {
        if !usage.loaded_textures.contains_key(&binding_idx) {
            usage.loaded_textures.extend([(
                binding_idx,
                TextureUsage {
                    dim_lanes,
                    sampled_scalar: ScalarType::F32,
                    uses_dref: false,
                    is_atomic: false,
                },
            )]);
        }
    }
    scan_module_finalize(module, &mut usage);
    Ok(usage)
}

pub(crate) fn resolve_loaded_texture_binding(
    bindings: &[uvr_shader_core::ResourceBinding],
    binding_idx: u32,
) -> Option<uvr_shader_core::ResourceBinding> {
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

fn scan_module_finalize(module: &IrModule, usage: &mut ModuleUsage) {
    let has_non_atomic_storage = usage.storage_textures.values().any(|tex| !tex.is_atomic)
        || usage.loaded_textures.keys().any(|&binding_idx| {
            !usage.sampled_textures.contains_key(&binding_idx)
                && !usage.storage_textures.contains_key(&binding_idx)
                && resolve_loaded_texture_binding(&module.bindings, binding_idx)
                    .is_some_and(|b| b.kind == ResourceKind::StorageTexture)
        });
    if has_non_atomic_storage {
        usage
            .feature_needs
            .insert(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS);
    }
}
