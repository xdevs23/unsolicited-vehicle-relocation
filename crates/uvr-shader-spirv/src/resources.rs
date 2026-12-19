// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::{Builder, Operand};
use spirv::{Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use uvr_gfx_core::{ImageComponentType, ImageViewKind, SubgroupOperationFlags};
use uvr_shader_core::{
    BuiltInKind, EmissionErrorKind, ImageDim, IrModule, IrType, ResourceBinding, ResourceKind,
    ScalarType, ShaderError, ShaderStage,
};

use crate::policy::LoweringPlan;
use crate::resources_io::{declare_images_and_samplers, declare_io_and_builtins};
use crate::types::TypeCache;

#[derive(Debug, Clone, Copy)]
pub enum BufferVar {
    StorageBuffer(Word),
    UniformBuffer(Word),
    PushConstant(Word),
}

#[derive(Debug, Clone, Copy)]
pub struct SampledTextureVar {
    pub var: Word,
    pub image_ty: Word,
    pub sampled_image_ty: Word,
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
}

#[derive(Debug, Clone, Copy)]
pub struct StorageTextureVar {
    pub var: Word,
    pub image_ty: Word,
    pub dim: ImageDim,
    pub sampled_scalar: ScalarType,
}

#[derive(Debug, Clone, Copy)]
pub struct InterfaceVar {
    pub var: Word,
    pub var_ir_ty: IrType,
}

#[derive(Debug, Default)]
pub struct Resources {
    pub read_buffers: BTreeMap<u32, BufferVar>,
    pub write_buffers: BTreeMap<u32, Word>,
    pub sampled_textures: BTreeMap<u32, SampledTextureVar>,
    pub storage_textures: BTreeMap<u32, StorageTextureVar>,
    pub image_component_types: BTreeMap<(u32, u32), ImageComponentType>,
    pub image_view_kinds: BTreeMap<(u32, u32), ImageViewKind>,
    pub samplers: BTreeMap<u32, (Word, Word)>,
    pub shared_var: Option<Word>,
    pub inputs: BTreeMap<u32, InterfaceVar>,
    pub outputs: BTreeMap<u32, InterfaceVar>,
    pub loaded_builtins: BTreeMap<BuiltInKind, (Word, IrType)>,
    pub stored_builtins: BTreeMap<BuiltInKind, (Word, IrType)>,
    pub subgroup_local_id_var: Option<Word>,
    pub interface_vars: Vec<Word>,
}

const fn scalar_to_image_component_type(scalar: ScalarType) -> ImageComponentType {
    match scalar {
        ScalarType::U32 => ImageComponentType::Uint,
        ScalarType::I32 => ImageComponentType::Sint,
        _ => ImageComponentType::Float,
    }
}

const fn image_dim_to_view_kind(dim: ImageDim) -> ImageViewKind {
    match dim {
        ImageDim::D1 => ImageViewKind::Dim1D,
        ImageDim::D1Array => ImageViewKind::Dim1DArray,
        ImageDim::D2 => ImageViewKind::Dim2D,
        ImageDim::D2Array => ImageViewKind::Dim2DArray,
        ImageDim::D2Msaa => ImageViewKind::Dim2DMs,
        ImageDim::D2MsaaArray => ImageViewKind::Dim2DArrayMs,
        ImageDim::D3 => ImageViewKind::Dim3D,
        ImageDim::Cube => ImageViewKind::Cube,
    }
}

impl Resources {
    pub fn record_image_metadata(
        &mut self,
        binding: ResourceBinding,
        dim: ImageDim,
        scalar: ScalarType,
    ) {
        let key = (binding.set, binding.binding);
        self.image_component_types
            .extend([(key, scalar_to_image_component_type(scalar))]);
        self.image_view_kinds
            .extend([(key, image_dim_to_view_kind(dim))]);
    }
}

pub fn emit_capabilities_and_extensions(
    builder: &mut Builder,
    module: &IrModule,
    plan: &LoweringPlan,
) {
    builder.capability(Capability::Shader);
    match module.stage {
        ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation => {
            builder.capability(Capability::Tessellation);
        }
        ShaderStage::Geometry => {
            builder.capability(Capability::Geometry);
        }
        ShaderStage::Task | ShaderStage::Mesh => {
            builder.extension("SPV_EXT_mesh_shader");
            builder.capability(Capability::MeshShadingEXT);
        }
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute => {}
    }

    if plan.native_f16() {
        builder.capability(Capability::Float16);
    }
    if plan.native_i16() {
        builder.capability(Capability::Int16);
    }
    if plan.native_f64() {
        builder.capability(Capability::Float64);
    }
    if plan.native_i64() {
        builder.capability(Capability::Int64);
    }
    if plan.use_demote_ext() {
        builder.extension("SPV_EXT_demote_to_helper_invocation");
        builder.capability(Capability::DemoteToHelperInvocation);
    }

    let sg = plan.usage.subgroup_ops;
    if sg.contains(SubgroupOperationFlags::BASIC) || plan.wave_lowering.is_emulate_wave64() {
        builder.capability(Capability::GroupNonUniform);
    }
    if sg.contains(SubgroupOperationFlags::VOTE) {
        builder.capability(Capability::GroupNonUniformVote);
    }
    if sg.contains(SubgroupOperationFlags::BALLOT) {
        builder.capability(Capability::GroupNonUniformBallot);
    }
    if sg.contains(SubgroupOperationFlags::SHUFFLE) {
        builder.capability(Capability::GroupNonUniformShuffle);
    }
    if sg.contains(SubgroupOperationFlags::QUAD) {
        builder.capability(Capability::GroupNonUniformQuad);
    }

    emit_image_capabilities(builder, module, plan);
}

fn emit_image_capabilities(builder: &mut Builder, module: &IrModule, plan: &LoweringPlan) {
    let mut need_sampled_1d = plan
        .usage
        .sampled_textures
        .values()
        .any(|tex| tex.dim.is_1d());
    let mut need_image_1d = plan
        .usage
        .storage_textures
        .values()
        .any(|tex| tex.dim.is_1d());
    let mut need_image_ms_array = plan
        .usage
        .storage_textures
        .values()
        .any(|tex| tex.dim == ImageDim::D2MsaaArray);
    for (&binding_idx, tex) in &plan.usage.loaded_textures {
        if plan.usage.sampled_textures.contains_key(&binding_idx)
            || plan.usage.storage_textures.contains_key(&binding_idx)
        {
            continue;
        }
        match crate::policy_scan::resolve_loaded_texture_binding(&module.bindings, binding_idx) {
            Some(b) if b.kind == ResourceKind::SampledTexture => {
                need_sampled_1d |= tex.dim.is_1d();
            }
            Some(_) => {
                need_image_1d |= tex.dim.is_1d();
                need_image_ms_array |= tex.dim == ImageDim::D2MsaaArray;
            }
            None => {}
        }
    }
    if need_sampled_1d {
        builder.capability(Capability::Sampled1D);
    }
    if need_image_1d {
        builder.capability(Capability::Image1D);
    }
    if plan.use_storage_image_multisample() {
        builder.capability(Capability::StorageImageMultisample);
        if need_image_ms_array {
            builder.capability(Capability::ImageMSArray);
        }
    }
    if plan.usage.image_caps.dynamic_gather_offset {
        builder.capability(Capability::ImageGatherExtended);
    }
    if plan.usage.image_caps.image_query {
        builder.capability(Capability::ImageQuery);
    }
    if plan.use_formatless_storage_image() {
        builder.capability(Capability::StorageImageReadWithoutFormat);
        builder.capability(Capability::StorageImageWriteWithoutFormat);
    }
}

fn find_buffer_binding(
    bindings: &[ResourceBinding],
    binding_index: u32,
    require_writable: bool,
) -> Option<ResourceBinding> {
    if require_writable {
        return bindings
            .iter()
            .copied()
            .find(|b| b.binding == binding_index && b.kind == ResourceKind::StorageBuffer);
    }
    bindings.iter().copied().find(|b| {
        b.binding == binding_index
            && matches!(
                b.kind,
                ResourceKind::StorageBuffer
                    | ResourceKind::UniformBuffer
                    | ResourceKind::RootConstants { .. }
            )
    })
}

fn declare_storage_buffer(
    builder: &mut Builder,
    types: &mut TypeCache,
    binding: ResourceBinding,
    read_only: bool,
    interface_vars: &mut Vec<Word>,
) -> Word {
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let rarr_id = builder.id();
    let rarr_ty = builder.type_runtime_array_id(Some(rarr_id), u32_ty);
    builder.decorate(rarr_ty, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);

    let struct_id = builder.id();
    let struct_ty = builder.type_struct_id(Some(struct_id), [rarr_ty]);
    builder.decorate(struct_ty, Decoration::Block, []);
    builder.member_decorate(struct_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let ptr_ty = types.pointer_ty(builder, StorageClass::StorageBuffer, struct_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::StorageBuffer, None);
    builder.decorate(
        var,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(binding.set)],
    );
    builder.decorate(
        var,
        Decoration::Binding,
        [Operand::LiteralBit32(binding.binding)],
    );
    if read_only {
        builder.decorate(var, Decoration::NonWritable, []);
    }
    interface_vars.push(var);
    var
}

fn declare_uniform_buffer(
    builder: &mut Builder,
    types: &mut TypeCache,
    binding: ResourceBinding,
    uniform_vec4_count: u32,
    interface_vars: &mut Vec<Word>,
) -> Result<Word, ShaderError> {
    let vec4_u32_ty = types.vector_ty(builder, 4, ScalarType::U32)?;
    let len_const = types.const_u32(builder, uniform_vec4_count);
    let arr_id = builder.id();
    let arr_ty = builder.type_array_id(Some(arr_id), vec4_u32_ty, len_const);
    builder.decorate(arr_ty, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);

    let struct_id = builder.id();
    let struct_ty = builder.type_struct_id(Some(struct_id), [arr_ty]);
    builder.decorate(struct_ty, Decoration::Block, []);
    builder.member_decorate(struct_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let ptr_ty = types.pointer_ty(builder, StorageClass::Uniform, struct_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::Uniform, None);
    builder.decorate(
        var,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(binding.set)],
    );
    builder.decorate(
        var,
        Decoration::Binding,
        [Operand::LiteralBit32(binding.binding)],
    );
    interface_vars.push(var);
    Ok(var)
}

fn declare_push_constants(
    builder: &mut Builder,
    types: &mut TypeCache,
    num_32bit_values: u32,
    interface_vars: &mut Vec<Word>,
) -> Word {
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let len_const = types.const_u32(builder, num_32bit_values.max(1));
    let arr_id = builder.id();
    let arr_ty = builder.type_array_id(Some(arr_id), u32_ty, len_const);
    builder.decorate(arr_ty, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);

    let struct_id = builder.id();
    let struct_ty = builder.type_struct_id(Some(struct_id), [arr_ty]);
    builder.decorate(struct_ty, Decoration::Block, []);
    builder.member_decorate(struct_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let ptr_ty = types.pointer_ty(builder, StorageClass::PushConstant, struct_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::PushConstant, None);
    interface_vars.push(var);
    var
}

fn declare_buffers(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;
    for &idx in &plan.usage.write_buffers {
        let Some(binding) = find_buffer_binding(&module.bindings, idx, true) else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let var = declare_storage_buffer(builder, types, binding, false, &mut res.interface_vars);
        res.write_buffers.extend([(idx, var)]);
        res.read_buffers
            .extend([(idx, BufferVar::StorageBuffer(var))]);
    }
    for &idx in &plan.usage.read_buffers {
        if res.read_buffers.contains_key(&idx) {
            continue;
        }
        let Some(binding) = find_buffer_binding(&module.bindings, idx, false) else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let bvar = match binding.kind {
            ResourceKind::StorageBuffer => {
                let var =
                    declare_storage_buffer(builder, types, binding, true, &mut res.interface_vars);
                BufferVar::StorageBuffer(var)
            }
            ResourceKind::UniformBuffer => {
                let var = declare_uniform_buffer(
                    builder,
                    types,
                    binding,
                    plan.uniform_vec4_count,
                    &mut res.interface_vars,
                )?;
                BufferVar::UniformBuffer(var)
            }
            ResourceKind::RootConstants { num_32bit_values } => {
                let var = declare_push_constants(
                    builder,
                    types,
                    num_32bit_values,
                    &mut res.interface_vars,
                );
                BufferVar::PushConstant(var)
            }
            _ => {
                return Err(ShaderError::EmissionFailed {
                    stage,
                    reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
                });
            }
        };
        res.read_buffers.extend([(idx, bvar)]);
    }
    Ok(())
}

pub fn declare_resources(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
) -> Result<Resources, ShaderError> {
    let mut res = Resources::default();
    declare_buffers(builder, types, module, plan, &mut res)?;
    declare_images_and_samplers(builder, types, module, plan, &mut res)?;

    if plan.usage.uses_shared_memory {
        let u32_ty = types.scalar_ty(builder, ScalarType::U32);
        let len_const = types.const_u32(builder, plan.shared_mem_words);
        let arr_id = builder.id();
        let arr_ty = builder.type_array_id(Some(arr_id), u32_ty, len_const);
        let ptr_ty = types.pointer_ty(builder, StorageClass::Workgroup, arr_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::Workgroup, None);
        res.interface_vars.push(var);
        res.shared_var = Some(var);
    }

    declare_io_and_builtins(builder, types, module, plan, &mut res)?;
    Ok(res)
}

#[must_use]
pub const fn execution_model_for_stage(stage: ShaderStage) -> ExecutionModel {
    match stage {
        ShaderStage::Vertex => ExecutionModel::Vertex,
        ShaderStage::TessellationControl => ExecutionModel::TessellationControl,
        ShaderStage::TessellationEvaluation => ExecutionModel::TessellationEvaluation,
        ShaderStage::Geometry => ExecutionModel::Geometry,
        ShaderStage::Task => ExecutionModel::TaskEXT,
        ShaderStage::Mesh => ExecutionModel::MeshEXT,
        ShaderStage::Fragment => ExecutionModel::Fragment,
        ShaderStage::Compute => ExecutionModel::GLCompute,
    }
}

pub fn emit_execution_modes(
    builder: &mut Builder,
    entry_fn: Word,
    stage: ShaderStage,
    plan: &LoweringPlan,
) {
    match stage {
        ShaderStage::Fragment => {
            builder.execution_mode(entry_fn, ExecutionMode::OriginUpperLeft, []);
        }
        ShaderStage::Compute | ShaderStage::Task | ShaderStage::Mesh => {
            builder.execution_mode(entry_fn, ExecutionMode::LocalSize, plan.local_size);
        }
        ShaderStage::Vertex
        | ShaderStage::TessellationControl
        | ShaderStage::TessellationEvaluation
        | ShaderStage::Geometry => {}
    }
}
