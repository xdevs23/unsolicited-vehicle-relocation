// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{Decoration, Dim, ImageFormat, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, ImageDim, IrModule, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, SAMPLER_HEAP_BINDING, ScalarType, ShaderError,
};

use crate::policy::LoweringPlan;
use crate::policy_scan::TextureUsage;
use crate::resources::{Resources, SampledTextureVar, StorageTextureVar};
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
            .find(|b| b.binding == idx && b.kind.is_sampler())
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
    if let Some(binding) = module
        .bindings
        .iter()
        .copied()
        .find(|b| b.kind.is_sampler_heap())
    {
        let sampler_ty = builder.type_sampler();
        let rarr_id = builder.id();
        let rarr_ty = builder.type_runtime_array_id(Some(rarr_id), sampler_ty);
        let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, rarr_ty);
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
        res.sampler_heap = Some((var, sampler_ty));
    } else if plan.usage.sampler_heap.is_used() {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::InvalidBindingIndex {
                binding_index: SAMPLER_HEAP_BINDING,
            },
        });
    }
    Ok(())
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
    coherent: bool,
    formatless: bool,
    interface_vars: &mut Vec<Word>,
) -> StorageTextureVar {
    let (dim, arrayed, ms) = spirv_image_dim(tex.dim);
    let scalar = if tex.is_atomic {
        if tex.sampled_scalar == ScalarType::U64 {
            ScalarType::U64
        } else {
            ScalarType::U32
        }
    } else {
        tex.sampled_scalar
    };
    let sampled_ty = types.scalar_ty(builder, scalar);
    let format = if tex.is_atomic {
        if scalar == ScalarType::U64 {
            ImageFormat::R64ui
        } else {
            ImageFormat::R32ui
        }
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
    if coherent {
        builder.decorate(var, Decoration::Coherent, []);
    }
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

pub fn declare_resource_heap_buffers(
    builder: &mut Builder,
    types: &mut TypeCache,
    plan: &LoweringPlan,
    res: &mut Resources,
) {
    if !plan.usage.resource_heap_buffers.is_used() {
        return;
    }
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let data_arr_id = builder.id();
    let data_arr_ty = builder.type_runtime_array_id(Some(data_arr_id), u32_ty);
    builder.decorate(
        data_arr_ty,
        Decoration::ArrayStride,
        [Operand::LiteralBit32(4)],
    );
    let struct_id = builder.id();
    let struct_ty = builder.type_struct_id(Some(struct_id), [data_arr_ty]);
    builder.decorate(struct_ty, Decoration::Block, []);
    builder.member_decorate(struct_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let heap_arr_id = builder.id();
    let heap_arr_ty = builder.type_runtime_array_id(Some(heap_arr_id), struct_ty);
    let ptr_ty = types.pointer_ty(builder, StorageClass::StorageBuffer, heap_arr_ty);
    let var = builder.variable(ptr_ty, None, StorageClass::StorageBuffer, None);
    builder.decorate(
        var,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(RESOURCE_HEAP_STORAGE_BUFFER_SET)],
    );
    builder.decorate(
        var,
        Decoration::Binding,
        [Operand::LiteralBit32(RESOURCE_HEAP_BINDING)],
    );
    if plan.usage.resource_heap_buffer_access == crate::policy_scan::BufferAccessMode::ReadOnly {
        builder.decorate(var, Decoration::NonWritable, []);
    }
    if plan.usage.coherent.resource_heap_buffers {
        builder.decorate(var, Decoration::Coherent, []);
    }
    res.interface_vars.push(var);
    res.resource_heap_buffers = Some(var);
    res.resource_heap_buffer_struct_ty = Some(struct_ty);
}

fn declare_resource_heap_images(
    builder: &mut Builder,
    types: &mut TypeCache,
    plan: &LoweringPlan,
    res: &mut Resources,
) {
    for &key in plan.usage.resource_heap_sampled_images.keys() {
        let (spv_dim, arrayed, ms) = spirv_image_dim(key.dim);
        let sampled_ty = types.scalar_ty(builder, key.sampled_scalar);
        let depth = if key.uses_dref { 2 } else { 0 };
        let image_ty = builder.type_image(
            sampled_ty,
            spv_dim,
            depth,
            arrayed,
            ms,
            1,
            ImageFormat::Unknown,
            None,
        );
        let sampled_image_ty = builder.type_sampled_image(image_ty);
        let rarr_id = builder.id();
        let rarr_ty = builder.type_runtime_array_id(Some(rarr_id), image_ty);
        let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, rarr_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::UniformConstant, None);
        builder.decorate(
            var,
            Decoration::DescriptorSet,
            [Operand::LiteralBit32(RESOURCE_HEAP_SAMPLED_IMAGE_SET)],
        );
        builder.decorate(
            var,
            Decoration::Binding,
            [Operand::LiteralBit32(RESOURCE_HEAP_BINDING)],
        );
        res.interface_vars.push(var);
        res.resource_heap_sampled_images.extend([(
            key,
            SampledTextureVar {
                var,
                image_ty,
                sampled_image_ty,
                dim: key.dim,
                sampled_scalar: key.sampled_scalar,
            },
        )]);
    }

    for &key in plan.usage.resource_heap_storage_images.keys() {
        let (spv_dim, arrayed, ms) = spirv_image_dim(key.dim);
        let effective_scalar = if key.is_atomic {
            if key.sampled_scalar == ScalarType::U64 {
                ScalarType::U64
            } else {
                ScalarType::U32
            }
        } else {
            key.sampled_scalar
        };
        let sampled_ty = types.scalar_ty(builder, effective_scalar);
        let format = if key.is_atomic {
            if effective_scalar == ScalarType::U64 {
                ImageFormat::R64ui
            } else {
                ImageFormat::R32ui
            }
        } else {
            ImageFormat::Unknown
        };
        let image_ty = builder.type_image(sampled_ty, spv_dim, 0, arrayed, ms, 2, format, None);
        let rarr_id = builder.id();
        let rarr_ty = builder.type_runtime_array_id(Some(rarr_id), image_ty);
        let ptr_ty = types.pointer_ty(builder, StorageClass::UniformConstant, rarr_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::UniformConstant, None);
        builder.decorate(
            var,
            Decoration::DescriptorSet,
            [Operand::LiteralBit32(RESOURCE_HEAP_STORAGE_IMAGE_SET)],
        );
        builder.decorate(
            var,
            Decoration::Binding,
            [Operand::LiteralBit32(RESOURCE_HEAP_BINDING)],
        );
        if plan.usage.coherent.resource_heap_images.contains(&key) {
            builder.decorate(var, Decoration::Coherent, []);
        }
        res.interface_vars.push(var);
        res.resource_heap_storage_images.extend([(
            key,
            StorageTextureVar {
                var,
                image_ty,
                dim: key.dim,
                sampled_scalar: effective_scalar,
            },
        )]);
    }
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
        res.record_image_metadata(binding, tvar.dim, tvar.sampled_scalar, tex.uses_dref, false);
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
            plan.usage.coherent.textures.contains(&idx),
            formatless,
            &mut res.interface_vars,
        );
        res.record_image_metadata(binding, tvar.dim, tvar.sampled_scalar, false, tex.is_atomic);
        res.storage_textures.extend([(idx, tvar)]);
    }

    for (&idx, &tex) in &plan.usage.loaded_textures {
        if res.sampled_textures.contains_key(&idx) || res.storage_textures.contains_key(&idx) {
            continue;
        }
        match crate::policy_scan_image::resolve_loaded_texture_binding(&module.bindings, idx) {
            Some(binding) if binding.kind == ResourceKind::SampledTexture => {
                let tvar =
                    declare_sampled_texture(builder, types, binding, tex, &mut res.interface_vars);
                res.record_image_metadata(
                    binding,
                    tvar.dim,
                    tvar.sampled_scalar,
                    tex.uses_dref,
                    false,
                );
                res.sampled_textures.extend([(idx, tvar)]);
            }
            Some(binding) => {
                let tvar = declare_storage_texture(
                    builder,
                    types,
                    binding,
                    tex,
                    plan.usage.coherent.textures.contains(&idx),
                    formatless,
                    &mut res.interface_vars,
                );
                res.record_image_metadata(
                    binding,
                    tvar.dim,
                    tvar.sampled_scalar,
                    false,
                    tex.is_atomic,
                );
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

    declare_resource_heap_images(builder, types, plan, res);
    declare_samplers(builder, types, module, plan, res)
}
