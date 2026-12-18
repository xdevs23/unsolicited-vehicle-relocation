// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{BuiltIn, Decoration, Dim, ImageFormat, StorageClass, Word};
use uvr_gfx_core::ImageComponentType;
use uvr_shader_core::{
    BuiltInKind, EmissionErrorKind, ImageDim, InterpolationMode, IrModule, IrType, ResourceBinding,
    ResourceKind, ScalarType, ShaderError, ShaderStage,
};

use crate::policy::LoweringPlan;
use crate::policy_scan::TextureUsage;
use crate::resources::{InterfaceVar, Resources, SampledTextureVar, StorageTextureVar};
use crate::types::TypeCache;

const fn spirv_image_dim(dim: ImageDim) -> (Dim, u32, u32) {
    match dim {
        ImageDim::D1 => (Dim::Dim1D, 0, 0),
        ImageDim::D2 => (Dim::Dim2D, 0, 0),
        ImageDim::D3 => (Dim::Dim3D, 0, 0),
        ImageDim::Cube => (Dim::DimCube, 0, 0),
        ImageDim::D1Array => (Dim::Dim1D, 1, 0),
        ImageDim::D2Array => (Dim::Dim2D, 1, 0),
        ImageDim::D2Msaa => (Dim::Dim2D, 0, 1),
        ImageDim::D2MsaaArray => (Dim::Dim2D, 1, 1),
    }
}

const fn widen_interface_scalar(scalar: ScalarType) -> ScalarType {
    match scalar {
        ScalarType::F16 => ScalarType::F32,
        ScalarType::I16 => ScalarType::I32,
        ScalarType::U16 => ScalarType::U32,
        other => other,
    }
}

const fn widen_interface_type(ty: IrType) -> IrType {
    match ty {
        IrType::Void => IrType::Void,
        IrType::Scalar(s) => IrType::Scalar(widen_interface_scalar(s)),
        IrType::Vector { lanes, scalar } => IrType::Vector {
            lanes,
            scalar: widen_interface_scalar(scalar),
        },
    }
}

const fn is_integer_ir_type(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(
            ScalarType::Bool
                | ScalarType::I16
                | ScalarType::U16
                | ScalarType::I32
                | ScalarType::U32
                | ScalarType::I64
                | ScalarType::U64
        ) | IrType::Vector {
            scalar: ScalarType::Bool
                | ScalarType::I16
                | ScalarType::U16
                | ScalarType::I32
                | ScalarType::U32
                | ScalarType::I64
                | ScalarType::U64,
            ..
        }
    )
}

const fn builtin_spirv_spec(kind: BuiltInKind) -> (BuiltIn, IrType) {
    match kind {
        BuiltInKind::Position => (
            BuiltIn::Position,
            IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            },
        ),
        BuiltInKind::VertexId => (BuiltIn::VertexIndex, IrType::Scalar(ScalarType::U32)),
        BuiltInKind::InstanceId => (BuiltIn::InstanceIndex, IrType::Scalar(ScalarType::U32)),
        BuiltInKind::FragCoord => (
            BuiltIn::FragCoord,
            IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            },
        ),
        BuiltInKind::FrontFacing => (BuiltIn::FrontFacing, IrType::Scalar(ScalarType::Bool)),
        BuiltInKind::WorkgroupId => (
            BuiltIn::WorkgroupId,
            IrType::Vector {
                lanes: 3,
                scalar: ScalarType::U32,
            },
        ),
        BuiltInKind::LocalInvocationId => (
            BuiltIn::LocalInvocationId,
            IrType::Vector {
                lanes: 3,
                scalar: ScalarType::U32,
            },
        ),
        BuiltInKind::GlobalInvocationId => (
            BuiltIn::GlobalInvocationId,
            IrType::Vector {
                lanes: 3,
                scalar: ScalarType::U32,
            },
        ),
        BuiltInKind::LocalInvocationIndex => (
            BuiltIn::LocalInvocationIndex,
            IrType::Scalar(ScalarType::U32),
        ),
        BuiltInKind::SubgroupLocalInvocationId => (
            BuiltIn::SubgroupLocalInvocationId,
            IrType::Scalar(ScalarType::U32),
        ),
    }
}

fn declare_samplers(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;
    for &idx in &plan.usage.samplers {
        let Some(binding) = module
            .bindings
            .iter()
            .copied()
            .find(|b| b.binding == idx && b.kind == ResourceKind::Sampler)
        else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let sampler_ty = builder.type_sampler();
        let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, sampler_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::UniformConstant, None);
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
        res.interface_vars.push(var);
        res.samplers.extend([(idx, (var, sampler_ty))]);
    }
    Ok(())
}

const fn scalar_to_image_component_type(scalar: ScalarType) -> ImageComponentType {
    match scalar {
        ScalarType::U32 => ImageComponentType::Uint,
        ScalarType::I32 => ImageComponentType::Sint,
        _ => ImageComponentType::Float,
    }
}

const fn storage_image_format(scalar: ScalarType) -> ImageFormat {
    match scalar {
        ScalarType::I32 => ImageFormat::Rgba32i,
        ScalarType::U32 => ImageFormat::Rgba32ui,
        _ => ImageFormat::Rgba32f,
    }
}

fn declare_sampled_texture(
    builder: &mut Builder,
    types: &mut TypeCache,
    binding: ResourceBinding,
    tex: TextureUsage,
    interface_vars: &mut Vec<Word>,
) -> SampledTextureVar {
    let (dim, arrayed, ms) = spirv_image_dim(tex.dim);
    let sampled_ty = types.scalar_ty(builder, tex.sampled_scalar);
    let depth = if tex.uses_dref { 2 } else { 0 };
    let image_ty = builder.type_image(
        sampled_ty,
        dim,
        depth,
        arrayed,
        ms,
        1,
        ImageFormat::Unknown,
        None,
    );
    let sampled_image_ty = builder.type_sampled_image(image_ty);
    let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, image_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::UniformConstant, None);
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
    SampledTextureVar {
        var,
        image_ty,
        sampled_image_ty,
        dim: tex.dim,
        sampled_scalar: tex.sampled_scalar,
    }
}

fn declare_storage_texture(
    builder: &mut Builder,
    types: &mut TypeCache,
    binding: ResourceBinding,
    tex: TextureUsage,
    formatless: bool,
    interface_vars: &mut Vec<Word>,
) -> StorageTextureVar {
    let (dim, arrayed, ms) = spirv_image_dim(tex.dim);
    let scalar = if tex.is_atomic {
        ScalarType::U32
    } else {
        tex.sampled_scalar
    };
    let sampled_ty = types.scalar_ty(builder, scalar);
    let format = if tex.is_atomic {
        ImageFormat::R32ui
    } else if formatless {
        ImageFormat::Unknown
    } else {
        storage_image_format(scalar)
    };
    let image_ty = builder.type_image(sampled_ty, dim, 0, arrayed, ms, 2, format, None);
    let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, image_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::UniformConstant, None);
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
    StorageTextureVar {
        var,
        image_ty,
        dim: tex.dim,
        sampled_scalar: scalar,
    }
}

fn find_texture_binding(
    bindings: &[ResourceBinding],
    idx: u32,
    kind: ResourceKind,
) -> Option<ResourceBinding> {
    bindings
        .iter()
        .copied()
        .find(|b| b.binding == idx && b.kind == kind)
}

pub fn declare_images_and_samplers(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;
    for (&idx, &tex) in &plan.usage.sampled_textures {
        let Some(binding) =
            find_texture_binding(&module.bindings, idx, ResourceKind::SampledTexture)
        else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let tvar = declare_sampled_texture(builder, types, binding, tex, &mut res.interface_vars);
        res.image_component_types.extend([(
            (binding.set, binding.binding),
            scalar_to_image_component_type(tvar.sampled_scalar),
        )]);
        res.sampled_textures.extend([(idx, tvar)]);
    }

    let formatless = plan.use_formatless_storage_image();

    for (&idx, &tex) in &plan.usage.storage_textures {
        let Some(binding) =
            find_texture_binding(&module.bindings, idx, ResourceKind::StorageTexture)
        else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let tvar = declare_storage_texture(
            builder,
            types,
            binding,
            tex,
            formatless,
            &mut res.interface_vars,
        );
        res.image_component_types.extend([(
            (binding.set, binding.binding),
            scalar_to_image_component_type(tvar.sampled_scalar),
        )]);
        res.storage_textures.extend([(idx, tvar)]);
    }

    for (&idx, &tex) in &plan.usage.loaded_textures {
        if res.sampled_textures.contains_key(&idx) || res.storage_textures.contains_key(&idx) {
            continue;
        }
        match crate::policy_scan::resolve_loaded_texture_binding(&module.bindings, idx) {
            Some(binding) if binding.kind == ResourceKind::SampledTexture => {
                let tvar =
                    declare_sampled_texture(builder, types, binding, tex, &mut res.interface_vars);
                res.image_component_types.extend([(
                    (binding.set, binding.binding),
                    scalar_to_image_component_type(tvar.sampled_scalar),
                )]);
                res.sampled_textures.extend([(idx, tvar)]);
            }
            Some(binding) => {
                let tvar = declare_storage_texture(
                    builder,
                    types,
                    binding,
                    tex,
                    formatless,
                    &mut res.interface_vars,
                );
                res.image_component_types.extend([(
                    (binding.set, binding.binding),
                    scalar_to_image_component_type(tvar.sampled_scalar),
                )]);
                res.storage_textures.extend([(idx, tvar)]);
            }
            None => {
                return Err(ShaderError::EmissionFailed {
                    stage,
                    reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
                });
            }
        }
    }

    declare_samplers(builder, types, module, plan, res)
}

fn declare_builtin_var(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    kind: BuiltInKind,
    storage_class: StorageClass,
    interface_vars: &mut Vec<Word>,
) -> Result<(Word, IrType), ShaderError> {
    let (spirv_builtin, ir_ty) = builtin_spirv_spec(kind);
    let ty_id = types.ir_type(builder, ir_ty)?;
    let ptr_ty = types.pointer_ty(builder, storage_class, ty_id);
    let var = builder.variable(ptr_ty, None, storage_class, None);
    builder.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(spirv_builtin)]);
    if stage == ShaderStage::Fragment
        && storage_class == StorageClass::Input
        && is_integer_ir_type(ir_ty)
    {
        builder.decorate(var, Decoration::Flat, []);
    }
    interface_vars.push(var);
    Ok((var, ir_ty))
}

pub fn declare_io_and_builtins(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;

    for (&location, &(orig_ty, interp)) in &plan.usage.inputs {
        let var_ir_ty = widen_interface_type(orig_ty);
        let ty_id = types.ir_type(builder, var_ir_ty)?;
        let ptr_ty = types.pointer_ty(builder, StorageClass::Input, ty_id);
        let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
        builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        if stage == ShaderStage::Fragment {
            if is_integer_ir_type(var_ir_ty) || interp == InterpolationMode::Flat {
                builder.decorate(var, Decoration::Flat, []);
            } else if interp == InterpolationMode::NoPerspective {
                builder.decorate(var, Decoration::NoPerspective, []);
            }
        }
        res.interface_vars.push(var);
        res.inputs
            .extend([(location, InterfaceVar { var, var_ir_ty })]);
    }

    for (&location, &orig_ty) in &plan.usage.outputs {
        let var_ir_ty = widen_interface_type(orig_ty);
        let ty_id = types.ir_type(builder, var_ir_ty)?;
        let ptr_ty = types.pointer_ty(builder, StorageClass::Output, ty_id);
        let var = builder.variable(ptr_ty, None, StorageClass::Output, None);
        builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        res.interface_vars.push(var);
        res.outputs
            .extend([(location, InterfaceVar { var, var_ir_ty })]);
    }

    let mut need_loaded_builtins: Vec<BuiltInKind> =
        plan.usage.loaded_builtins.keys().copied().collect();
    if plan.wave_lowering.remaps_invocation_ids() {
        if plan
            .usage
            .loaded_builtins
            .contains_key(&BuiltInKind::GlobalInvocationId)
        {
            need_loaded_builtins.push(BuiltInKind::WorkgroupId);
            need_loaded_builtins.push(BuiltInKind::LocalInvocationId);
        }
        if plan
            .usage
            .loaded_builtins
            .contains_key(&BuiltInKind::LocalInvocationIndex)
        {
            need_loaded_builtins.push(BuiltInKind::LocalInvocationId);
        }
    }
    if plan.usage.subgroup_usage.full_ops {
        need_loaded_builtins.push(BuiltInKind::SubgroupLocalInvocationId);
    }

    for kind in need_loaded_builtins {
        if res.loaded_builtins.contains_key(&kind) {
            continue;
        }
        let pair = declare_builtin_var(
            builder,
            types,
            stage,
            kind,
            StorageClass::Input,
            &mut res.interface_vars,
        )?;
        if kind == BuiltInKind::SubgroupLocalInvocationId {
            res.subgroup_local_id_var = Some(pair.0);
        }
        res.loaded_builtins.extend([(kind, pair)]);
    }

    for &kind in plan.usage.stored_builtins.keys() {
        let pair = declare_builtin_var(
            builder,
            types,
            stage,
            kind,
            StorageClass::Output,
            &mut res.interface_vars,
        )?;
        res.stored_builtins.extend([(kind, pair)]);
    }

    Ok(())
}
