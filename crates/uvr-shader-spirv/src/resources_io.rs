// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{BuiltIn, Decoration, StorageClass, Word};
use uvr_shader_core::{
    BuiltInKind, InterpolationMode, IrModule, IrOp, IrType, ScalarType, ShaderError, ShaderStage,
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
        BuiltInKind::FragDepth => (BuiltIn::FragDepth, IrType::Scalar(ScalarType::F32)),
        BuiltInKind::SampleId => (BuiltIn::SampleId, IrType::Scalar(ScalarType::U32)),
        BuiltInKind::SampleMask => (BuiltIn::SampleMask, IrType::Scalar(ScalarType::U32)),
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

fn declare_stage_inputs_and_outputs(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    for (&location, &(orig_ty, interp)) in &plan.usage.inputs {
        let var_ir_ty = widen_interface_type(orig_ty);
        let ty_id = types.ir_type(builder, var_ir_ty)?;
        let ptr_ty = types.pointer_ty(builder, StorageClass::Input, ty_id);
        let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
        builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        if stage == ShaderStage::Fragment {
            if is_integer_ir_type(var_ir_ty) || interp == InterpolationMode::Flat {
                builder.decorate(var, Decoration::Flat, []);
            } else {
                match interp {
                    InterpolationMode::SmoothCentroid => {
                        builder.decorate(var, Decoration::Centroid, []);
                    }
                    InterpolationMode::SmoothSample => {
                        builder.decorate(var, Decoration::Sample, []);
                    }
                    InterpolationMode::NoPerspective => {
                        builder.decorate(var, Decoration::NoPerspective, []);
                    }
                    InterpolationMode::NoPerspectiveCentroid => {
                        builder.decorate(var, Decoration::NoPerspective, []);
                        builder.decorate(var, Decoration::Centroid, []);
                    }
                    InterpolationMode::NoPerspectiveSample => {
                        builder.decorate(var, Decoration::NoPerspective, []);
                        builder.decorate(var, Decoration::Sample, []);
                    }
                    InterpolationMode::Smooth | InterpolationMode::Flat => {}
                }
            }
        }
        res.interface_vars.push(var);
        res.inputs
            .extend([(location, InterfaceVar { var, var_ir_ty })]);
    }

    let dual_src = stage == ShaderStage::Fragment && plan.dual_src_blend();
    for (&location, &orig_ty) in &plan.usage.outputs {
        let mut var_ir_ty = widen_interface_type(orig_ty);
        if stage == ShaderStage::Fragment {
            let rt_slot = if dual_src && location <= 1 {
                0
            } else {
                location
            };
            let rt_scalar = plan
                .fragment_output_types
                .for_location(rt_slot)
                .to_scalar_type();
            var_ir_ty = match var_ir_ty {
                IrType::Scalar(_) => IrType::Scalar(rt_scalar),
                IrType::Vector { lanes, .. } => IrType::Vector {
                    lanes,
                    scalar: rt_scalar,
                },
                IrType::Void => IrType::Void,
            };
        }
        let ty_id = types.ir_type(builder, var_ir_ty)?;
        let ptr_ty = types.pointer_ty(builder, StorageClass::Output, ty_id);
        let var = builder.variable(ptr_ty, None, StorageClass::Output, None);
        if dual_src && location <= 1 {
            builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(0)]);
            builder.decorate(var, Decoration::Index, [Operand::LiteralBit32(location)]);
        } else {
            builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        }
        if stage == ShaderStage::Fragment
            && !is_integer_ir_type(var_ir_ty)
            && plan.relaxed_outputs.contains(&location)
        {
            decorate_relaxed_word(builder, var);
        }
        res.interface_vars.push(var);
        res.outputs
            .extend([(location, InterfaceVar { var, var_ir_ty })]);
    }
    Ok(())
}

fn declare_u32_input_builtin(
    builder: &mut Builder,
    types: &mut TypeCache,
    builtin: BuiltIn,
    slot: &mut Option<Word>,
    interface_vars: &mut Vec<Word>,
) {
    if slot.is_none() {
        let u32_ty = types.scalar_ty(builder, ScalarType::U32);
        let ptr_ty = types.pointer_ty(builder, StorageClass::Input, u32_ty);
        let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
        builder.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(builtin)]);
        interface_vars.push(var);
        *slot = Some(var);
    }
}

fn collect_needed_loaded_builtins(module: &IrModule, plan: &LoweringPlan) -> Vec<BuiltInKind> {
    let mesh_w64_lane_from_local_idx =
        plan.uses_mesh_wave64_local_lane(module.stage, module.wave_size);
    let needs_hw_subgroup_lane = !mesh_w64_lane_from_local_idx
        || module.blocks.iter().any(|block| {
            block
                .instructions
                .iter()
                .any(|inst| matches!(inst.op, IrOp::Subgroup { .. }))
        });

    let mut need_loaded_builtins: Vec<BuiltInKind> = plan
        .usage
        .loaded_builtins
        .keys()
        .copied()
        .filter(|&kind| kind != BuiltInKind::SubgroupLocalInvocationId || needs_hw_subgroup_lane)
        .collect();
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
    if plan.usage.subgroup_usage.full_ops && needs_hw_subgroup_lane {
        need_loaded_builtins.push(BuiltInKind::SubgroupLocalInvocationId);
    }
    need_loaded_builtins
}

pub fn declare_io_and_builtins(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    let stage = module.stage;
    declare_stage_inputs_and_outputs(builder, types, stage, plan, res)?;

    let need_loaded_builtins = collect_needed_loaded_builtins(module, plan);

    for kind in need_loaded_builtins {
        if kind == BuiltInKind::SampleMask {
            if res.sample_mask_var.is_none() {
                let u32_ty = types.scalar_ty(builder, ScalarType::U32);
                let len_const = types.const_u32(builder, 1);
                let arr_id = builder.id();
                let arr_ty = builder.type_array_id(Some(arr_id), u32_ty, len_const);
                let ptr_ty = types.pointer_ty(builder, StorageClass::Input, arr_ty);
                let var = builder.variable(ptr_ty, None, StorageClass::Input, None);
                builder.decorate(
                    var,
                    Decoration::BuiltIn,
                    [Operand::BuiltIn(BuiltIn::SampleMask)],
                );
                res.interface_vars.push(var);
                res.sample_mask_var = Some(var);
            }
            continue;
        }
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
        } else if kind == BuiltInKind::VertexId && plan.use_draw_parameters() {
            declare_u32_input_builtin(
                builder,
                types,
                BuiltIn::BaseVertex,
                &mut res.base_vertex_var,
                &mut res.interface_vars,
            );
        } else if kind == BuiltInKind::InstanceId && plan.use_draw_parameters() {
            declare_u32_input_builtin(
                builder,
                types,
                BuiltIn::BaseInstance,
                &mut res.base_instance_var,
                &mut res.interface_vars,
            );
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
