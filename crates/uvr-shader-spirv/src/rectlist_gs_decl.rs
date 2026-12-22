// SPDX-License-Identifier: MIT

use rspirv::dr::{Builder, Operand};
use spirv::{AddressingModel, BuiltIn, Capability, Decoration, MemoryModel, StorageClass, Word};
use uvr_shader_core::{EmissionErrorKind, ScalarType, ShaderError, ShaderStage};

use crate::rectlist_gs::RectListVaryingDesc;

#[derive(Clone, Copy)]
enum VaryingScalarKind {
    F32,
    U32,
    I32,
}

pub(crate) struct VaryingVars {
    pub(crate) vec4_ty: Word,
    pub(crate) ptr_in_vec4: Word,
    pub(crate) in_var: Word,
    pub(crate) out_var: Word,
    pub(crate) flat: bool,
}

pub(crate) struct RectListModule {
    pub(crate) builder: Builder,
    pub(crate) bool_ty: Word,
    pub(crate) f32_ty: Word,
    pub(crate) i32_ty: Word,
    pub(crate) vec4_f32_ty: Word,
    pub(crate) ptr_in_vec4_f32: Word,
    pub(crate) ptr_out_vec4_f32: Word,
    pub(crate) c_idx: [Word; 3],
    pub(crate) f0: Word,
    pub(crate) in_per_vertex: Word,
    pub(crate) out_per_vertex: Word,
    pub(crate) in_prim_id: Word,
    pub(crate) out_prim_id: Word,
    pub(crate) varyings: Vec<VaryingVars>,
    pub(crate) interface_vars: Vec<Word>,
}

struct ScalarTypeTriple {
    vec4_ty: Word,
    ptr_in_arr: Option<Word>,
    ptr_in_vec4: Option<Word>,
    ptr_out_vec4: Option<Word>,
}

fn normalize_varying_scalar(scalar: ScalarType) -> Result<VaryingScalarKind, ShaderError> {
    match scalar {
        ScalarType::F16 | ScalarType::F32 => Ok(VaryingScalarKind::F32),
        ScalarType::U16 | ScalarType::U32 => Ok(VaryingScalarKind::U32),
        ScalarType::I16 | ScalarType::I32 => Ok(VaryingScalarKind::I32),
        ScalarType::Bool | ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => {
            Err(ShaderError::EmissionFailed {
                stage: ShaderStage::Geometry,
                reason: EmissionErrorKind::UnsupportedOperation,
            })
        }
    }
}

fn ensure_varying_ptrs(
    builder: &mut Builder,
    c3: Word,
    slot: &mut ScalarTypeTriple,
) -> (Word, Word, Word, Word) {
    let ptr_in_arr = *slot.ptr_in_arr.get_or_insert_with(|| {
        let arr_id = builder.id();
        let arr_ty = builder.type_array_id(Some(arr_id), slot.vec4_ty, c3);
        builder.type_pointer(None, StorageClass::Input, arr_ty)
    });
    let ptr_in_vec4 = *slot
        .ptr_in_vec4
        .get_or_insert_with(|| builder.type_pointer(None, StorageClass::Input, slot.vec4_ty));
    let ptr_out_vec4 = *slot
        .ptr_out_vec4
        .get_or_insert_with(|| builder.type_pointer(None, StorageClass::Output, slot.vec4_ty));
    (slot.vec4_ty, ptr_in_arr, ptr_in_vec4, ptr_out_vec4)
}

fn declare_varying_interfaces(
    builder: &mut Builder,
    c3: Word,
    specs: &[(u32, VaryingScalarKind, bool)],
    slots: &mut [ScalarTypeTriple; 3],
    interface_vars: &mut Vec<Word>,
) -> Vec<VaryingVars> {
    let mut varyings = Vec::with_capacity(specs.len());
    for &(location, scalar, flat) in specs {
        let slot = match scalar {
            VaryingScalarKind::F32 => &mut slots[0],
            VaryingScalarKind::U32 => &mut slots[1],
            VaryingScalarKind::I32 => &mut slots[2],
        };
        let (vec4_ty, ptr_in_arr, ptr_in_vec4, ptr_out_vec4) =
            ensure_varying_ptrs(builder, c3, slot);
        let in_var = builder.variable(ptr_in_arr, None, StorageClass::Input, None);
        let out_var = builder.variable(ptr_out_vec4, None, StorageClass::Output, None);
        for var in [in_var, out_var] {
            builder.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
            if flat {
                builder.decorate(var, Decoration::Flat, []);
            }
            interface_vars.push(var);
        }
        varyings.push(VaryingVars {
            vec4_ty,
            ptr_in_vec4,
            in_var,
            out_var,
            flat,
        });
    }
    varyings
}

pub(crate) fn declare_rectlist_module(
    outputs: &[RectListVaryingDesc],
) -> Result<RectListModule, ShaderError> {
    let mut sorted = outputs.to_vec();
    sorted.sort_unstable();
    sorted.dedup_by_key(|v| v.location);

    let mut specs = Vec::with_capacity(sorted.len());
    for desc in sorted {
        let scalar = normalize_varying_scalar(desc.scalar)?;
        specs.push((
            desc.location,
            scalar,
            desc.flat || !matches!(scalar, VaryingScalarKind::F32),
        ));
    }

    let mut builder = Builder::new();
    builder.set_version(1, 5);
    builder.capability(Capability::Shader);
    builder.capability(Capability::Geometry);
    builder.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let bool_ty = builder.type_bool();
    let f32_ty = builder.type_float(32, None);
    let i32_ty = builder.type_int(32, 1);
    let u32_ty = builder.type_int(32, 0);
    let f32_vec4 = builder.type_vector(f32_ty, 4);
    let uint_vec4 = builder.type_vector(u32_ty, 4);
    let sint_vec4 = builder.type_vector(i32_ty, 4);

    let c0 = builder.constant_bit32(u32_ty, 0);
    let c1 = builder.constant_bit32(u32_ty, 1);
    let c2 = builder.constant_bit32(u32_ty, 2);
    let c3 = builder.constant_bit32(u32_ty, 3);
    let f0 = builder.constant_bit32(f32_ty, 0.0f32.to_bits());

    let pv_id = builder.id();
    let per_vertex_ty = builder.type_struct_id(Some(pv_id), [f32_vec4]);
    builder.decorate(per_vertex_ty, Decoration::Block, []);
    builder.member_decorate(
        per_vertex_ty,
        0,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::Position)],
    );

    let in_pv_arr_id = builder.id();
    let in_pv_arr_ty = builder.type_array_id(Some(in_pv_arr_id), per_vertex_ty, c3);
    let ptr_in_pv_arr = builder.type_pointer(None, StorageClass::Input, in_pv_arr_ty);
    let ptr_in_vec4_f32 = builder.type_pointer(None, StorageClass::Input, f32_vec4);
    let ptr_out_pv = builder.type_pointer(None, StorageClass::Output, per_vertex_ty);
    let ptr_out_vec4_f32 = builder.type_pointer(None, StorageClass::Output, f32_vec4);

    let in_per_vertex = builder.variable(ptr_in_pv_arr, None, StorageClass::Input, None);
    let out_per_vertex = builder.variable(ptr_out_pv, None, StorageClass::Output, None);

    let ptr_in_i32 = builder.type_pointer(None, StorageClass::Input, i32_ty);
    let ptr_out_i32 = builder.type_pointer(None, StorageClass::Output, i32_ty);
    let in_prim_id = builder.variable(ptr_in_i32, None, StorageClass::Input, None);
    let out_prim_id = builder.variable(ptr_out_i32, None, StorageClass::Output, None);
    for var in [in_prim_id, out_prim_id] {
        builder.decorate(
            var,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::PrimitiveId)],
        );
    }

    let mut slots = [
        ScalarTypeTriple {
            vec4_ty: f32_vec4,
            ptr_in_arr: None,
            ptr_in_vec4: Some(ptr_in_vec4_f32),
            ptr_out_vec4: Some(ptr_out_vec4_f32),
        },
        ScalarTypeTriple {
            vec4_ty: uint_vec4,
            ptr_in_arr: None,
            ptr_in_vec4: None,
            ptr_out_vec4: None,
        },
        ScalarTypeTriple {
            vec4_ty: sint_vec4,
            ptr_in_arr: None,
            ptr_in_vec4: None,
            ptr_out_vec4: None,
        },
    ];
    let mut interface_vars = vec![in_per_vertex, out_per_vertex, in_prim_id, out_prim_id];
    let varyings =
        declare_varying_interfaces(&mut builder, c3, &specs, &mut slots, &mut interface_vars);

    Ok(RectListModule {
        builder,
        bool_ty,
        f32_ty,
        i32_ty,
        vec4_f32_ty: f32_vec4,
        ptr_in_vec4_f32,
        ptr_out_vec4_f32,
        c_idx: [c0, c1, c2],
        f0,
        in_per_vertex,
        out_per_vertex,
        in_prim_id,
        out_prim_id,
        varyings,
        interface_vars,
    })
}
