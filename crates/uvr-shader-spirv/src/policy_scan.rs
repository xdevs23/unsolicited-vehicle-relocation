// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, ImageDim, IndexUniformity, InterpolationMode,
    IrErrorKind, IrInst, IrModule, IrOp, IrType, LoweringFeatureFlags, ResourceRef,
    RootArgumentLayout, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId,
};

pub(crate) use crate::policy_scan_broadcast::{
    CrossHalfUsage, NarrowBroadcastIdentity, SubgroupUsage, WaveWidthSensitivity,
};
use crate::policy_scan_broadcast::{collect_narrow_broadcast_identities, scan_subgroup_op};
use crate::policy_scan_image::{ImageScanScratch, finalize_image_usage, scan_image_op};
pub use crate::policy_scan_image::{ResourceHeapSampledKey, ResourceHeapStorageKey};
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
pub enum HeapUsage {
    #[default]
    Unused,
    DrawUniform,
    NonUniform,
}

impl HeapUsage {
    #[must_use]
    pub const fn is_used(self) -> bool {
        !matches!(self, Self::Unused)
    }

    #[must_use]
    pub const fn is_non_uniform(self) -> bool {
        matches!(self, Self::NonUniform)
    }

    pub const fn record(&mut self, uniformity: IndexUniformity) {
        if matches!(uniformity, IndexUniformity::NonUniform) {
            *self = Self::NonUniform;
        } else if matches!(*self, Self::Unused) {
            *self = Self::DrawUniform;
        }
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum BufferAccessMode {
    #[default]
    ReadOnly,
    ReadWrite,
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
    pub sampler_heap: HeapUsage,
    pub resource_heap_buffers: HeapUsage,
    pub resource_heap_buffer_access: BufferAccessMode,
    pub resource_heap_sampled_images: BTreeMap<ResourceHeapSampledKey, HeapUsage>,
    pub resource_heap_storage_images: BTreeMap<ResourceHeapStorageKey, HeapUsage>,
    pub resource_heap_uav_load_keys:
        BTreeMap<(ValueId, ImageDim, ScalarType), ResourceHeapStorageKey>,
    pub resource_heap_uav_query_keys: BTreeMap<(ValueId, ImageDim), ResourceHeapStorageKey>,
    pub resource_heap_stride_table: BufferStrideUsage,
    pub uses_root_constants: bool,
    pub narrow_broadcast_identities: BTreeMap<ValueId, NarrowBroadcastIdentity>,
}

impl ModuleUsage {
    #[must_use]
    pub fn uses_resource_heap(&self) -> bool {
        self.resource_heap_buffers.is_used()
            || !self.resource_heap_sampled_images.is_empty()
            || !self.resource_heap_storage_images.is_empty()
    }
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

fn insert_absent<K: Ord, V>(map: &mut BTreeMap<K, V>, key: K, val: V) {
    if !map.contains_key(&key) {
        map.extend([(key, val)]);
    }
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
            if ctx.stage == ShaderStage::Fragment
                && matches!(
                    interpolation,
                    InterpolationMode::SmoothSample | InterpolationMode::NoPerspectiveSample
                )
            {
                usage.feature_needs |= LoweringFeatureFlags::SAMPLE_RATE_SHADING;
            }
            insert_absent(&mut usage.inputs, *location, (result_type, *interpolation));
        }
        IrOp::StoreOutput {
            location, value, ..
        } => {
            let ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            insert_absent(&mut usage.outputs, *location, ty);
        }
        IrOp::LoadBuiltIn(kind) => {
            match kind {
                BuiltInKind::SubgroupLocalInvocationId => {
                    usage
                        .subgroup_usage
                        .note_full_op(WaveWidthSensitivity::LaneIdOnly);
                    usage.subgroup_ops.insert(SubgroupOperationFlags::BASIC);
                }
                BuiltInKind::VertexId | BuiltInKind::InstanceId => {
                    usage.feature_needs |= LoweringFeatureFlags::SHADER_DRAW_PARAMETERS;
                }
                BuiltInKind::SampleId => {
                    usage.feature_needs |= LoweringFeatureFlags::SAMPLE_RATE_SHADING;
                }
                _ => {}
            }
            insert_absent(&mut usage.loaded_builtins, *kind, result_type);
        }
        IrOp::StoreBuiltIn { kind, value, .. } => {
            let ty = require_val_type(ctx.val_types, ctx.block_id, *value)?;
            insert_absent(&mut usage.stored_builtins, *kind, ty);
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

pub(crate) fn require_int32_heap_index(
    ctx: &ScanCtx<'_>,
    index: ValueId,
) -> Result<(), ShaderError> {
    let idx_ty = require_val_type(ctx.val_types, ctx.block_id, index)?;
    if !matches!(idx_ty, IrType::Scalar(ScalarType::I32 | ScalarType::U32)) {
        return Err(ShaderError::InvalidIr {
            block: ctx.block_id,
            reason: IrErrorKind::TypeMismatch,
        });
    }
    Ok(())
}

fn scan_resource_heap_buffer(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    index: ValueId,
    uniformity: IndexUniformity,
    writable: bool,
) -> Result<(), ShaderError> {
    require_int32_heap_index(ctx, index)?;
    usage
        .feature_needs
        .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
    usage.resource_heap_buffers.record(uniformity);
    usage.resource_heap_stride_table = BufferStrideUsage::Used;
    if writable {
        usage.resource_heap_buffer_access = BufferAccessMode::ReadWrite;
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
        IrOp::BufferLoad { buffer, .. } => match *buffer {
            ResourceRef::Binding(binding_index) => usage.read_buffers.extend([binding_index]),
            ResourceRef::Heap { index, uniformity } => {
                scan_resource_heap_buffer(ctx, usage, index, uniformity, false)?;
            }
        },
        IrOp::BufferStride { buffer, .. } => match *buffer {
            ResourceRef::Binding(_) => usage.buffer_stride_table = BufferStrideUsage::Used,
            ResourceRef::Heap { index, .. } => {
                require_int32_heap_index(ctx, index)?;
                usage
                    .feature_needs
                    .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
                usage.resource_heap_stride_table = BufferStrideUsage::Used;
            }
        },
        IrOp::BufferStore { buffer, .. }
        | IrOp::BufferAtomic { buffer, .. }
        | IrOp::BufferAtomicCompareExchange { buffer, .. } => match *buffer {
            ResourceRef::Binding(binding_index) => usage.write_buffers.extend([binding_index]),
            ResourceRef::Heap { index, uniformity } => {
                scan_resource_heap_buffer(ctx, usage, index, uniformity, true)?;
            }
        },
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
        } else if b.kind.is_resource_heap_array() {
            usage.feature_needs |= LoweringFeatureFlags::RESOURCE_HEAP_INDEXING;
            if b.kind.is_resource_heap_buffers() {
                usage.resource_heap_stride_table = BufferStrideUsage::Used;
            }
        } else if b.kind.is_resource_heap_stride_table() {
            usage.feature_needs |= LoweringFeatureFlags::RESOURCE_HEAP_INDEXING;
            usage.resource_heap_stride_table = BufferStrideUsage::Used;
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
    finalize_image_usage(module, &const_ints, &mut usage, image_scratch)?;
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
