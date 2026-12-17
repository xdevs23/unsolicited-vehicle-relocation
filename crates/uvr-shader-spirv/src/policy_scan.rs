// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BlockId, BuiltInKind, ImageDim, InterpolationMode, IrErrorKind, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId,
};

pub(crate) use crate::policy_scan_image::resolve_loaded_texture_binding;
use crate::policy_scan_image::{ImageScanScratch, finalize_image_usage, scan_image_op};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUsage {
    pub dim: ImageDim,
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

pub(crate) fn require_val_type(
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

pub(crate) struct ScanCtx<'a> {
    pub(crate) stage: ShaderStage,
    pub(crate) block_id: BlockId,
    pub(crate) val_types: &'a BTreeMap<ValueId, IrType>,
}

fn scan_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    image_scratch: &mut ImageScanScratch,
    op: &IrOp,
    result_type: IrType,
) -> Result<(), ShaderError> {
    if scan_image_op(ctx, usage, image_scratch, op, result_type)? {
        return Ok(());
    }
    match op {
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
    let mut image_scratch = ImageScanScratch::new();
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
                &mut image_scratch,
                &inst.op,
                inst.result_type,
            )?;
        }
    }
    finalize_image_usage(module, &mut usage, image_scratch)?;
    Ok(usage)
}
