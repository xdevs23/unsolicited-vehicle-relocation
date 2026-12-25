// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrModule, ResourceBinding, ResourceKind, ScalarType, ShaderError,
};

use crate::policy::LoweringPlan;
use crate::resources::{BufferVar, Resources};
use crate::types::TypeCache;

fn find_buffer_binding(
    bindings: &[ResourceBinding],
    binding_index: u32,
    require_writable: bool,
    prefer_storage: bool,
) -> Option<ResourceBinding> {
    if require_writable {
        return bindings
            .iter()
            .copied()
            .find(|b| b.binding == binding_index && b.kind == ResourceKind::StorageBuffer);
    }
    if prefer_storage
        && let Some(storage) = bindings
            .iter()
            .copied()
            .find(|b| b.binding == binding_index && b.kind == ResourceKind::StorageBuffer)
    {
        return Some(storage);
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

fn coherent_qualifier(plan: &LoweringPlan, binding_index: u32) -> &'static [Decoration] {
    if plan.usage.coherent.buffers.contains(&binding_index) {
        &[Decoration::Coherent]
    } else {
        &[]
    }
}

pub(crate) fn declare_storage_buffer(
    builder: &mut Builder,
    types: &mut TypeCache,
    binding: ResourceBinding,
    qualifiers: &[Decoration],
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
    for &qualifier in qualifiers {
        builder.decorate(var, qualifier, []);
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

fn resolve_push_constant_dwords(
    module: &IrModule,
    plan: &LoweringPlan,
    res: &Resources,
) -> Result<u32, ShaderError> {
    let stage = module.stage;
    if plan.usage.uses_root_constants
        && module
            .bindings
            .iter()
            .any(|b| matches!(b.kind, ResourceKind::RootConstants { .. }))
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::ConflictingRootConstantBindings,
        });
    }
    let mut push_constant_dwords = if plan.usage.uses_root_constants {
        module
            .root_argument_layout
            .total_push_constant_dwords()
            .ok_or(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidRootConstantBinding {
                    parameter: 0,
                    dword: 0,
                },
            })?
    } else {
        0
    };
    for &idx in &plan.usage.read_buffers {
        if res.read_buffers.contains_key(&idx) {
            continue;
        }
        if let Some(ResourceBinding {
            kind: ResourceKind::RootConstants { num_32bit_values },
            ..
        }) = find_buffer_binding(
            &module.bindings,
            idx,
            false,
            plan.usage.needs_storage_buffer(idx),
        ) {
            push_constant_dwords = push_constant_dwords.max(num_32bit_values.max(1));
        }
    }
    Ok(push_constant_dwords)
}

pub(crate) fn declare_buffers(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;
    for &idx in &plan.usage.write_buffers {
        let Some(binding) = find_buffer_binding(&module.bindings, idx, true, true) else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let var = declare_storage_buffer(
            builder,
            types,
            binding,
            coherent_qualifier(plan, idx),
            &mut res.interface_vars,
        );
        res.write_buffers.extend([(idx, var)]);
        res.read_buffers
            .extend([(idx, BufferVar::StorageBuffer(var))]);
    }
    let push_constant_dwords = resolve_push_constant_dwords(module, plan, res)?;
    if push_constant_dwords > 0 {
        let var = declare_push_constants(
            builder,
            types,
            push_constant_dwords,
            &mut res.interface_vars,
        );
        res.push_constant_var = Some(var);
        res.push_constant_dwords = push_constant_dwords;
    }
    for &idx in &plan.usage.read_buffers {
        if res.read_buffers.contains_key(&idx) {
            continue;
        }
        let needs_storage = plan.usage.needs_storage_buffer(idx);
        let Some(binding) = find_buffer_binding(&module.bindings, idx, false, needs_storage) else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
            });
        };
        let bvar = match binding.kind {
            ResourceKind::UniformBuffer if !needs_storage => {
                let var = declare_uniform_buffer(
                    builder,
                    types,
                    binding,
                    plan.uniform_vec4_count,
                    &mut res.interface_vars,
                )?;
                BufferVar::UniformBuffer(var)
            }
            ResourceKind::StorageBuffer | ResourceKind::UniformBuffer => {
                let mut qualifiers = vec![Decoration::NonWritable];
                qualifiers.extend(coherent_qualifier(plan, idx));
                let var = declare_storage_buffer(
                    builder,
                    types,
                    binding,
                    &qualifiers,
                    &mut res.interface_vars,
                );
                BufferVar::StorageBuffer(var)
            }
            ResourceKind::RootConstants { .. } => {
                let Some(var) = res.push_constant_var else {
                    return Err(ShaderError::EmissionFailed {
                        stage,
                        reason: EmissionErrorKind::InvalidBindingIndex { binding_index: idx },
                    });
                };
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
