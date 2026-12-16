// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, InterpolationMode, IrErrorKind, IrModule, IrOp,
    IrType, LoweringFeatureFlags, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUsage {
    pub dim_lanes: u8,
    pub is_storage: bool,
    pub sampled_scalar: ScalarType,
}

#[derive(Debug, Default)]
pub struct ModuleUsage {
    pub subgroup_ops: SubgroupOperationFlags,
    pub uses_full_subgroup_ops: bool,
    pub uses_quad_ops: bool,
    pub feature_needs: LoweringFeatureFlags,
    pub uses_shared_memory: bool,
    pub inputs: BTreeMap<u32, (IrType, InterpolationMode)>,
    pub outputs: BTreeMap<u32, IrType>,
    pub loaded_builtins: BTreeMap<BuiltInKind, IrType>,
    pub stored_builtins: BTreeMap<BuiltInKind, IrType>,
    pub read_buffers: BTreeSet<u32>,
    pub write_buffers: BTreeSet<u32>,
    pub textures: BTreeMap<u32, TextureUsage>,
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
    usage: &mut ModuleUsage,
    texture_binding: u32,
    coords: ValueId,
    ty: IrType,
    is_storage: bool,
) -> Result<(), ShaderError> {
    let coord_ty = require_val_type(ctx.val_types, ctx.block_id, coords)?;
    let dim_lanes = coord_lanes_from_type(coord_ty);
    let sampled_scalar = sampled_scalar_from_type(ctx.stage, ty)?;
    if is_storage || !usage.textures.contains_key(&texture_binding) {
        usage.textures.extend([(
            texture_binding,
            TextureUsage {
                dim_lanes,
                is_storage,
                sampled_scalar,
            },
        )]);
    }
    Ok(())
}

fn scan_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
    result_type: IrType,
) -> Result<(), ShaderError> {
    match op {
        IrOp::Subgroup { op: sub_op, args } => scan_subgroup_op(usage, *sub_op, args.len()),
        IrOp::BufferLoad { binding_index, .. } => {
            usage.read_buffers.extend([*binding_index]);
        }
        IrOp::BufferStore { binding_index, .. } => {
            usage.write_buffers.extend([*binding_index]);
        }
        IrOp::ImageSample {
            texture_binding,
            sampler_binding,
            coords,
            ..
        } => {
            record_texture_usage(ctx, usage, *texture_binding, *coords, result_type, false)?;
            usage.samplers.extend([*sampler_binding]);
        }
        IrOp::ImageLoad {
            texture_binding,
            coords,
        } => {
            record_texture_usage(ctx, usage, *texture_binding, *coords, result_type, false)?;
        }
        IrOp::ImageStore {
            texture_binding,
            coords,
            value,
            ..
        } => {
            let val_ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            record_texture_usage(ctx, usage, *texture_binding, *coords, val_ty, true)?;
        }
        IrOp::SharedLoad { .. } | IrOp::SharedStore { .. } => {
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
            scan_op(&ctx, &mut usage, &inst.op, inst.result_type)?;
        }
    }
    Ok(usage)
}
