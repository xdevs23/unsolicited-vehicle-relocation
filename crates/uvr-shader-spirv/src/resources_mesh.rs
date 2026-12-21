// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rspirv::dr::{Builder, Operand};
use spirv::{BuiltIn, Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrModule, MeshContract, MeshOutputTopology, ScalarType, ShaderError,
    ShaderStage,
};

use crate::policy::LoweringPlan;
use crate::resources::Resources;
use crate::types::TypeCache;

#[derive(Debug, Clone, Copy)]
pub struct MeshPositionResources {
    pub priv_has: Word,
    pub priv_val: Word,
    pub output_var: Word,
}

#[derive(Debug, Clone, Copy)]
pub struct MeshPrimitiveResources {
    pub priv_has: Word,
    pub priv_packed: Word,
    pub output_var: Word,
    pub topology: MeshOutputTopology,
}

#[derive(Debug, Clone, Copy)]
pub struct MeshOutputResources {
    pub priv_has: Word,
    pub priv_val: Word,
    pub output_var: Word,
    pub per_primitive: bool,
}

#[derive(Debug)]
pub struct MeshResources {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub wg_mesh_verts: Word,
    pub wg_mesh_prims: Word,
    pub position: Option<MeshPositionResources>,
    pub primitives: Option<MeshPrimitiveResources>,
    pub outputs: BTreeMap<u32, MeshOutputResources>,
}

fn declare_var(
    builder: &mut Builder,
    types: &mut TypeCache,
    storage_class: StorageClass,
    pointee_ty: Word,
    interface_vars: &mut Vec<Word>,
) -> Word {
    let ptr_ty = types.pointer_ty(builder, storage_class, pointee_ty);
    let var = builder.variable(ptr_ty, None, storage_class, None);
    interface_vars.push(var);
    var
}

fn declare_mesh_position(
    builder: &mut Builder,
    types: &mut TypeCache,
    mesh: &MeshContract,
    interface_vars: &mut Vec<Word>,
) -> Result<MeshPositionResources, ShaderError> {
    let bool_ty = types.scalar_ty(builder, ScalarType::Bool);
    let vec4_f32_ty = types.vector_ty(builder, 4, ScalarType::F32)?;
    let priv_has = declare_var(
        builder,
        types,
        StorageClass::Private,
        bool_ty,
        interface_vars,
    );
    let priv_val = declare_var(
        builder,
        types,
        StorageClass::Private,
        vec4_f32_ty,
        interface_vars,
    );
    let struct_id = builder.id();
    let per_vert_struct = builder.type_struct_id(Some(struct_id), [vec4_f32_ty]);
    builder.decorate(per_vert_struct, Decoration::Block, []);
    builder.member_decorate(
        per_vert_struct,
        0,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::Position)],
    );
    let len_const = types.const_u32(builder, mesh.max_vertices);
    let arr_ty = builder.type_array(per_vert_struct, len_const);
    let output_var = declare_var(builder, types, StorageClass::Output, arr_ty, interface_vars);
    Ok(MeshPositionResources {
        priv_has,
        priv_val,
        output_var,
    })
}

fn declare_mesh_primitives(
    builder: &mut Builder,
    types: &mut TypeCache,
    mesh: &MeshContract,
    interface_vars: &mut Vec<Word>,
) -> Result<MeshPrimitiveResources, ShaderError> {
    let bool_ty = types.scalar_ty(builder, ScalarType::Bool);
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let priv_has = declare_var(
        builder,
        types,
        StorageClass::Private,
        bool_ty,
        interface_vars,
    );
    let priv_packed = declare_var(
        builder,
        types,
        StorageClass::Private,
        u32_ty,
        interface_vars,
    );
    let (lanes, builtin) = match mesh.topology {
        MeshOutputTopology::Triangles => (3u8, BuiltIn::PrimitiveTriangleIndicesEXT),
        MeshOutputTopology::Lines => (2u8, BuiltIn::PrimitiveLineIndicesEXT),
    };
    let idx_vec_ty = types.vector_ty(builder, lanes, ScalarType::U32)?;
    let len_const = types.const_u32(builder, mesh.max_primitives);
    let arr_ty = builder.type_array(idx_vec_ty, len_const);
    let output_var = declare_var(builder, types, StorageClass::Output, arr_ty, interface_vars);
    builder.decorate(output_var, Decoration::BuiltIn, [Operand::BuiltIn(builtin)]);
    Ok(MeshPrimitiveResources {
        priv_has,
        priv_packed,
        output_var,
        topology: mesh.topology,
    })
}

fn declare_mesh_outputs(
    builder: &mut Builder,
    types: &mut TypeCache,
    mesh: &MeshContract,
    plan: &LoweringPlan,
    interface_vars: &mut Vec<Word>,
) -> Result<BTreeMap<u32, MeshOutputResources>, ShaderError> {
    let bool_ty = types.scalar_ty(builder, ScalarType::Bool);
    let vec4_f32_ty = types.vector_ty(builder, 4, ScalarType::F32)?;
    let mut outputs = BTreeMap::new();
    for (&location, &per_primitive) in &plan.usage.mesh_outputs {
        let priv_has = declare_var(
            builder,
            types,
            StorageClass::Private,
            bool_ty,
            interface_vars,
        );
        let priv_val = declare_var(
            builder,
            types,
            StorageClass::Private,
            vec4_f32_ty,
            interface_vars,
        );
        let count = if per_primitive {
            mesh.max_primitives
        } else {
            mesh.max_vertices
        };
        let len_const = types.const_u32(builder, count);
        let arr_ty = builder.type_array(vec4_f32_ty, len_const);
        let output_var = declare_var(builder, types, StorageClass::Output, arr_ty, interface_vars);
        builder.decorate(
            output_var,
            Decoration::Location,
            [Operand::LiteralBit32(location)],
        );
        if per_primitive {
            builder.decorate(output_var, Decoration::PerPrimitiveEXT, []);
        }
        outputs.extend([(
            location,
            MeshOutputResources {
                priv_has,
                priv_val,
                output_var,
                per_primitive,
            },
        )]);
    }
    Ok(outputs)
}

pub fn declare_mesh_resources(
    builder: &mut Builder,
    types: &mut TypeCache,
    module: &IrModule,
    plan: &LoweringPlan,
    res: &mut Resources,
) -> Result<(), ShaderError> {
    if module.stage != ShaderStage::Mesh {
        return Ok(());
    }
    let Some(mesh) = module.mesh.as_ref() else {
        return Err(ShaderError::EmissionFailed {
            stage: module.stage,
            reason: EmissionErrorKind::UnsupportedStage,
        });
    };

    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let wg_mesh_verts = declare_var(
        builder,
        types,
        StorageClass::Workgroup,
        u32_ty,
        &mut res.interface_vars,
    );
    let wg_mesh_prims = declare_var(
        builder,
        types,
        StorageClass::Workgroup,
        u32_ty,
        &mut res.interface_vars,
    );

    let position = if plan.usage.mesh_usage.position {
        Some(declare_mesh_position(
            builder,
            types,
            mesh,
            &mut res.interface_vars,
        )?)
    } else {
        None
    };
    let primitives = if plan.usage.mesh_usage.primitives {
        Some(declare_mesh_primitives(
            builder,
            types,
            mesh,
            &mut res.interface_vars,
        )?)
    } else {
        None
    };
    let outputs = declare_mesh_outputs(builder, types, mesh, plan, &mut res.interface_vars)?;

    res.mesh = Some(MeshResources {
        max_vertices: mesh.max_vertices,
        max_primitives: mesh.max_primitives,
        wg_mesh_verts,
        wg_mesh_prims,
        position,
        primitives,
        outputs,
    });
    Ok(())
}
