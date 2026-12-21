// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{BuiltIn, Decoration, StorageClass, Word};
use uvr_shader_core::{
    BuiltInKind, InterpolationMode, IrModule, IrType, ScalarType, ShaderError, ShaderStage,
};

use crate::policy::LoweringPlan;
use crate::policy_precision::decorate_relaxed_word;
use crate::policy_scan::HelperInvocationUsage;
use crate::resources::{InterfaceVar, Resources};
use crate::types::TypeCache;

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

fn declare_optional_subgroup_and_helper_builtins(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    plan: &LoweringPlan,
    res: &mut Resources,
) {
    if plan.usage.subgroup_usage.full_ops
        && !plan.wave_lowering.is_emulate_wave64()
        && plan.required_subgroup_size.is_none()
    {
        let u32_ty = types.scalar_ty(builder, ScalarType::U32);
        let ptr_ty = types.pointer_ty(builder, StorageClass::Input, u32_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
        builder.decorate(
            var,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::SubgroupSize)],
        );
        if stage == ShaderStage::Fragment {
            builder.decorate(var, Decoration::Flat, []);
        }
        res.interface_vars.push(var);
        res.subgroup_size_var = Some(var);
    }

    if plan.usage.helper_invocation == HelperInvocationUsage::FragmentInput {
        let bool_ty = types.scalar_ty(builder, ScalarType::Bool);
        let ptr_ty = types.pointer_ty(builder, StorageClass::Input, bool_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
        builder.decorate(
            var,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::HelperInvocation)],
        );
        res.interface_vars.push(var);
        res.helper_invocation_var = Some(var);
    }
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

    let dual_src = stage == ShaderStage::Fragment && plan.dual_src_blend();
    for (&location, &orig_ty) in &plan.usage.outputs {
        let var_ir_ty = widen_interface_type(orig_ty);
        let ty_id = types.ir_type(builder, var_ir_ty)?;
        let ptr_ty = types.pointer_ty(builder, StorageClass::Output, ty_id);
        let var = builder.variable(ptr_ty, None, StorageClass::Output, None);
        if dual_src && location <= 1 {
            builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(0)]);
            builder.decorate(var, Decoration::Index, [Operand::LiteralBit32(location)]);
        } else {
            builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        }
        if stage == ShaderStage::Fragment && plan.relaxed_outputs.contains(&location) {
            decorate_relaxed_word(builder, var);
        }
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
    if plan.wave_lowering.padded_tail_threads().is_some() {
        need_loaded_builtins.push(BuiltInKind::LocalInvocationId);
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

    declare_optional_subgroup_and_helper_builtins(builder, types, stage, plan, res);
    Ok(())
}
