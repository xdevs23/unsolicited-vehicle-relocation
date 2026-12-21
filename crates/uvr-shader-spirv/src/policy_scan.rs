// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, ImageDim, InterpolationMode, IrErrorKind, IrInst,
    IrModule, IrOp, IrType, LoweringFeatureFlags, RootArgumentLayout, ScalarType, ShaderError,
    ShaderStage, SubgroupOp, ValueId,
};

use crate::policy_scan_broadcast::{NarrowBroadcastIdentity, collect_narrow_broadcast_identities};
pub(crate) use crate::policy_scan_image::resolve_loaded_texture_binding;
use crate::policy_scan_image::{ImageScanScratch, finalize_image_usage, scan_image_op};
use crate::types::WAVE32_LANES;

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CrossHalfUsage {
    #[default]
    None,
    ActiveLanes,
    LaneIndex,
}

impl CrossHalfUsage {
    fn note(&mut self, observed: Self) {
        if *self == Self::None || observed == Self::LaneIndex {
            *self = observed;
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupUsage {
    pub full_ops: bool,
    pub quad_ops: bool,
    pub cross_half: CrossHalfUsage,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SamplerHeapUsage {
    #[default]
    Unused,
    DrawUniform,
    NonUniform,
}

impl SamplerHeapUsage {
    #[must_use]
    pub const fn is_used(self) -> bool {
        !matches!(self, Self::Unused)
    }

    #[must_use]
    pub const fn is_non_uniform(self) -> bool {
        matches!(self, Self::NonUniform)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum HelperInvocationUsage {
    #[default]
    Unused,
    FragmentInput,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshOutputUsage {
    pub position: bool,
    pub primitives: bool,
    pub set_mesh_outputs: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum BufferStrideUsage {
    #[default]
    Unused,
    Used,
}

#[derive(Debug, Default)]
pub struct ModuleUsage {
    pub subgroup_ops: SubgroupOperationFlags,
    pub subgroup_usage: SubgroupUsage,
    pub feature_needs: LoweringFeatureFlags,
    pub uses_shared_memory: bool,
    pub uses_global_memory: bool,
    pub buffer_stride_table: BufferStrideUsage,
    pub helper_invocation: HelperInvocationUsage,
    pub image_caps: ImageCapabilityUsage,
    pub inputs: BTreeMap<u32, (IrType, InterpolationMode)>,
    pub outputs: BTreeMap<u32, IrType>,
    pub mesh_outputs: BTreeMap<u32, bool>,
    pub mesh_usage: MeshOutputUsage,
    pub loaded_builtins: BTreeMap<BuiltInKind, IrType>,
    pub stored_builtins: BTreeMap<BuiltInKind, IrType>,
    pub read_buffers: BTreeSet<u32>,
    pub write_buffers: BTreeSet<u32>,
    pub sampled_textures: BTreeMap<u32, TextureUsage>,
    pub loaded_textures: BTreeMap<u32, TextureUsage>,
    pub storage_textures: BTreeMap<u32, TextureUsage>,
    pub samplers: BTreeSet<u32>,
    pub sampler_heap: SamplerHeapUsage,
    pub uses_root_constants: bool,
    pub narrow_broadcast_identities: BTreeMap<ValueId, NarrowBroadcastIdentity>,
}

fn note_ir_type(usage: &mut ModuleUsage, ty: IrType) {
    let scalar = match ty {
        IrType::Void => return,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => s,
    };
    match scalar {
        ScalarType::F16 => usage.feature_needs |= LoweringFeatureFlags::FLOAT16,
        ScalarType::I16 | ScalarType::U16 => usage.feature_needs |= LoweringFeatureFlags::INT16,
        ScalarType::F64 => usage.feature_needs |= LoweringFeatureFlags::FLOAT64,
        ScalarType::I64 | ScalarType::U64 => usage.feature_needs |= LoweringFeatureFlags::INT64,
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

fn scan_subgroup_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    result: Option<ValueId>,
    sub_op: SubgroupOp,
    args: &[ValueId],
) {
    match sub_op {
        SubgroupOp::QuadSwapX
        | SubgroupOp::QuadSwapY
        | SubgroupOp::QuadSwapDiagonal
        | SubgroupOp::QuadBroadcast => {
            usage.subgroup_usage.quad_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::QUAD);
        }
        SubgroupOp::Ballot => {
            usage.subgroup_usage.full_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT);
        }
        SubgroupOp::Broadcast => {
            usage.subgroup_usage.full_ops = true;
            let below_w32 = args
                .get(1)
                .and_then(|&lane| const_uint_value(ctx.const_ints, lane))
                .is_some_and(|lane| lane < u64::from(WAVE32_LANES));
            let narrow_reduction =
                result.is_some_and(|id| usage.narrow_broadcast_identities.contains_key(&id));
            let kind = if below_w32 || narrow_reduction {
                CrossHalfUsage::ActiveLanes
            } else {
                CrossHalfUsage::LaneIndex
            };
            usage.subgroup_usage.cross_half.note(kind);
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT);
        }
        SubgroupOp::BroadcastFirst => {
            usage.subgroup_usage.full_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::BALLOT);
            if args.len() >= 2 {
                usage.subgroup_ops.insert(SubgroupOperationFlags::SHUFFLE);
            }
        }
        SubgroupOp::Shuffle => {
            usage.subgroup_usage.full_ops = true;
            usage
                .subgroup_usage
                .cross_half
                .note(CrossHalfUsage::LaneIndex);
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::SHUFFLE);
        }
        SubgroupOp::IntraHalfShuffle => {
            usage.subgroup_usage.full_ops = true;
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::SHUFFLE);
        }
        SubgroupOp::Any | SubgroupOp::All => {
            usage.subgroup_usage.full_ops = true;
            usage
                .subgroup_usage
                .cross_half
                .note(CrossHalfUsage::ActiveLanes);
            usage
                .subgroup_ops
                .insert(SubgroupOperationFlags::BASIC | SubgroupOperationFlags::VOTE);
        }
        SubgroupOp::LaneId => {
            usage.subgroup_usage.full_ops = true;
            usage.subgroup_ops.insert(SubgroupOperationFlags::BASIC);
        }
    }
}

pub(crate) fn const_uint_value(
    const_ints: &BTreeMap<ValueId, (ScalarType, u64)>,
    id: ValueId,
) -> Option<u64> {
    let &(scalar, bits) = const_ints.get(&id)?;
    match scalar {
        ScalarType::U16 | ScalarType::I16 => Some(bits & 0xFFFF),
        ScalarType::U32 | ScalarType::I32 => Some(bits & 0xFFFF_FFFF),
        ScalarType::U64 | ScalarType::I64 => Some(bits),
        _ => None,
    }
}

fn is_const_at_least_w32(const_ints: &BTreeMap<ValueId, (ScalarType, u64)>, id: ValueId) -> bool {
    const_uint_value(const_ints, id).is_some_and(|val| val >= u64::from(WAVE32_LANES))
}

pub(crate) struct ScanCtx<'a> {
    pub(crate) stage: ShaderStage,
    pub(crate) block_id: BlockId,
    pub(crate) root_layout: &'a RootArgumentLayout,
    pub(crate) val_types: &'a BTreeMap<ValueId, IrType>,
    pub(crate) lane_ids: &'a BTreeSet<ValueId>,
    pub(crate) const_ints: &'a BTreeMap<ValueId, (ScalarType, u64)>,
}

fn require_non_void(ctx: &ScanCtx<'_>, id: ValueId) -> Result<(), ShaderError> {
    let ty = require_val_type(ctx.val_types, ctx.block_id, id)?;
    if ty == IrType::Void {
        return Err(ShaderError::InvalidIr {
            block: ctx.block_id,
            reason: IrErrorKind::TypeMismatch,
        });
    }
    Ok(())
}

fn scan_io_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
    result_type: IrType,
) -> Result<(), ShaderError> {
    match op {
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
                usage.subgroup_usage.full_ops = true;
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
        IrOp::SetMeshOutputs {
            vertex_count,
            primitive_count,
        } => {
            require_non_void(ctx, *vertex_count)?;
            require_non_void(ctx, *primitive_count)?;
            usage.mesh_usage.set_mesh_outputs = true;
        }
        IrOp::StoreMeshPosition { value, .. } => {
            require_non_void(ctx, *value)?;
            usage.mesh_usage.position = true;
        }
        IrOp::StoreMeshOutput {
            location,
            per_primitive,
            value,
            ..
        } => {
            require_non_void(ctx, *value)?;
            if let Some(&existing) = usage.mesh_outputs.get(location) {
                if existing != *per_primitive {
                    return Err(ShaderError::EmissionFailed {
                        stage: ctx.stage,
                        reason: EmissionErrorKind::UnsupportedOperation,
                    });
                }
            } else {
                usage.mesh_outputs.extend([(*location, *per_primitive)]);
            }
        }
        IrOp::StoreMeshPrimitive { packed_indices, .. } => {
            require_non_void(ctx, *packed_indices)?;
            usage.mesh_usage.primitives = true;
        }
        _ => {}
    }
    Ok(())
}

fn scan_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    image_scratch: &mut ImageScanScratch,
    inst: &IrInst,
) -> Result<(), ShaderError> {
    let op = &inst.op;
    let result_type = inst.result_type;
    if scan_image_op(ctx, usage, image_scratch, op, result_type)? {
        return Ok(());
    }
    match op {
        IrOp::Subgroup { op: sub_op, args } => {
            scan_subgroup_op(ctx, usage, inst.result, *sub_op, args);
        }
        IrOp::Compare { lhs, rhs, .. } => {
            if (ctx.lane_ids.contains(lhs) && is_const_at_least_w32(ctx.const_ints, *rhs))
                || (ctx.lane_ids.contains(rhs) && is_const_at_least_w32(ctx.const_ints, *lhs))
            {
                usage
                    .subgroup_usage
                    .cross_half
                    .note(CrossHalfUsage::ActiveLanes);
            }
        }
        IrOp::BufferLoad { binding_index, .. } => {
            usage.read_buffers.extend([*binding_index]);
        }
        IrOp::BufferStride { .. } => usage.buffer_stride_table = BufferStrideUsage::Used,
        IrOp::BufferStore { binding_index, .. }
        | IrOp::BufferAtomic { binding_index, .. }
        | IrOp::BufferAtomicCompareExchange { binding_index, .. } => {
            usage.write_buffers.extend([*binding_index]);
        }
        IrOp::GlobalLoad { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => {
            usage.uses_global_memory = true;
            usage.feature_needs |=
                LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS | LoweringFeatureFlags::INT64;
        }
        IrOp::SharedLoad { .. }
        | IrOp::SharedStore { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::SharedAtomicCompareExchange { .. } => {
            usage.uses_shared_memory = true;
        }
        IrOp::LoadRootConstant { parameter, dword } => {
            if ctx
                .root_layout
                .resolve_push_dword(*parameter, *dword)
                .is_none()
            {
                return Err(ShaderError::EmissionFailed {
                    stage: ctx.stage,
                    reason: EmissionErrorKind::InvalidRootConstantBinding {
                        parameter: *parameter,
                        dword: *dword,
                    },
                });
            }
            usage.uses_root_constants = true;
        }
        IrOp::LoadInput { .. }
        | IrOp::StoreOutput { .. }
        | IrOp::LoadBuiltIn(_)
        | IrOp::StoreBuiltIn { .. }
        | IrOp::SetMeshOutputs { .. }
        | IrOp::StoreMeshPosition { .. }
        | IrOp::StoreMeshOutput { .. }
        | IrOp::StoreMeshPrimitive { .. } => scan_io_op(ctx, usage, op, result_type)?,
        IrOp::IsHelperInvocation => {
            if ctx.stage == ShaderStage::Fragment {
                usage.helper_invocation = HelperInvocationUsage::FragmentInput;
            }
        }
        IrOp::Demote { .. } => {
            usage.feature_needs |= LoweringFeatureFlags::DEMOTE_TO_HELPER;
        }
        _ => {}
    }
    Ok(())
}

pub fn scan_module(module: &IrModule) -> Result<ModuleUsage, ShaderError> {
    let mut val_types = BTreeMap::new();
    let mut lane_ids = BTreeSet::new();
    let mut const_ints = BTreeMap::new();
    let mut usage = ModuleUsage::default();
    let mut image_scratch = ImageScanScratch::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            note_ir_type(&mut usage, inst.result_type);
            if let Some(id) = inst.result {
                val_types.extend([(id, inst.result_type)]);
                match &inst.op {
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        ..
                    }
                    | IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId) => {
                        lane_ids.extend([id]);
                    }
                    IrOp::Const { bits } => {
                        if let IrType::Scalar(scalar) = inst.result_type {
                            const_ints.extend([(id, (scalar, *bits))]);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for b in &module.bindings {
        if b.kind.is_sampler_heap() {
            usage.feature_needs |= LoweringFeatureFlags::SAMPLER_HEAP_INDEXING;
        } else if b.kind.is_global_va_table() {
            usage.uses_global_memory = true;
            usage.feature_needs |=
                LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS | LoweringFeatureFlags::INT64;
        } else if b.kind.is_buffer_stride_table() {
            usage.buffer_stride_table = BufferStrideUsage::Used;
        }
    }
    usage.narrow_broadcast_identities = collect_narrow_broadcast_identities(module, &const_ints);
    for block in &module.blocks {
        let ctx = ScanCtx {
            stage: module.stage,
            block_id: block.id,
            root_layout: &module.root_argument_layout,
            val_types: &val_types,
            lane_ids: &lane_ids,
            const_ints: &const_ints,
        };
        for inst in &block.instructions {
            scan_op(&ctx, &mut usage, &mut image_scratch, inst)?;
        }
    }
    finalize_image_usage(module, &mut usage, image_scratch)?;
    if module.stage == ShaderStage::Mesh
        && !usage
            .loaded_builtins
            .contains_key(&BuiltInKind::LocalInvocationIndex)
    {
        usage.loaded_builtins.extend([(
            BuiltInKind::LocalInvocationIndex,
            IrType::Scalar(ScalarType::U32),
        )]);
    }
    Ok(usage)
}
