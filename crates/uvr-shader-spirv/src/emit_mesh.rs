// SPDX-License-Identifier: MIT

use rspirv::dr::Error as BuilderError;
use spirv::{FunctionControl, GlslStd450Op as GLOp, MemorySemantics, Scope, StorageClass, Word};
use uvr_shader_core::{
    BuiltInKind, EmissionErrorKind, IrType, MemoryScope, MeshOutputTopology, ScalarType,
    ShaderError, ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::resources_mesh::{MeshOutputResources, MeshPositionResources, MeshPrimitiveResources};

const VEC4_F32_TY: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

const U32_TY: IrType = IrType::Scalar(ScalarType::U32);

fn builder_ok<T>(stage: ShaderStage, res: Result<T, BuilderError>) -> Result<T, ShaderError> {
    res.map_err(|_| ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::BuilderFailed,
    })
}

impl Emitter<'_> {
    pub fn emit_set_mesh_outputs(
        &mut self,
        vertex_count: ValueId,
        primitive_count: ValueId,
    ) -> Result<(), ShaderError> {
        let stage = self.stage;
        let Some(mesh) = self.resources.mesh.as_ref() else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (max_vertices, max_primitives, wg_verts, wg_prims) = (
            mesh.max_vertices,
            mesh.max_primitives,
            mesh.wg_mesh_verts,
            mesh.wg_mesh_prims,
        );
        let (v_ty, v_val) = self.lookup(vertex_count)?;
        let (p_ty, p_val) = self.lookup(primitive_count)?;
        let raw_verts = self.emit_bitcast_word(v_ty, U32_TY, v_val.lo())?;
        let raw_prims = self.emit_bitcast_word(p_ty, U32_TY, p_val.lo())?;

        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let max_v = self.types.const_u32(&mut self.builder, max_vertices);
        let max_p = self.types.const_u32(&mut self.builder, max_primitives);
        let zero = self.types.const_u32(&mut self.builder, 0);

        let verts = self.glsl_ext_inst(u32_ty, GLOp::UMin, &[raw_verts, max_v])?;
        let prims_clamped = self.glsl_ext_inst(u32_ty, GLOp::UMin, &[raw_prims, max_p])?;
        let verts_zero = builder_ok(stage, self.builder.i_equal(bool_ty, None, verts, zero))?;
        let prims = builder_ok(
            stage,
            self.builder
                .select(u32_ty, None, verts_zero, zero, prims_clamped),
        )?;

        let scope = self
            .types
            .const_u32(&mut self.builder, Scope::Workgroup as u32);
        let sem = self
            .types
            .const_u32(&mut self.builder, MemorySemantics::empty().bits());
        builder_ok(
            stage,
            self.builder.atomic_store(wg_verts, scope, sem, verts),
        )?;
        builder_ok(
            stage,
            self.builder.atomic_store(wg_prims, scope, sem, prims),
        )
    }

    fn emit_predicated_mesh_vec4_store(
        &mut self,
        priv_val: Word,
        priv_has: Word,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let (val_ty, val_v) = self.lookup(value)?;
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        self.emit_predicated(pred_w, |this| {
            let stage = this.stage;
            let converted = this.emit_convert_word(val_ty, VEC4_F32_TY, val_v.lo())?;
            let true_val = this.types.const_bool(&mut this.builder, true);
            builder_ok(stage, this.builder.store(priv_val, converted, None, []))?;
            builder_ok(stage, this.builder.store(priv_has, true_val, None, []))
        })
    }

    pub fn emit_store_mesh_position(
        &mut self,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(pos) = self.resources.mesh.as_ref().and_then(|m| m.position) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        self.emit_predicated_mesh_vec4_store(pos.priv_val, pos.priv_has, value, predicate)
    }

    pub fn emit_store_mesh_output(
        &mut self,
        location: u32,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&out) = self
            .resources
            .mesh
            .as_ref()
            .and_then(|m| m.outputs.get(&location))
        else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        self.emit_predicated_mesh_vec4_store(out.priv_val, out.priv_has, value, predicate)
    }

    pub fn emit_store_mesh_primitive(
        &mut self,
        packed_indices: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(prim) = self.resources.mesh.as_ref().and_then(|m| m.primitives) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (val_ty, val_v) = self.lookup(packed_indices)?;
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        self.emit_predicated(pred_w, |this| {
            let stage = this.stage;
            let raw = this.emit_bitcast_word(val_ty, U32_TY, val_v.lo())?;
            let true_val = this.types.const_bool(&mut this.builder, true);
            builder_ok(stage, this.builder.store(prim.priv_packed, raw, None, []))?;
            builder_ok(stage, this.builder.store(prim.priv_has, true_val, None, []))
        })
    }

    fn flush_mesh_position(
        &mut self,
        pos: MeshPositionResources,
        tid: Word,
        verts: Word,
    ) -> Result<(), ShaderError> {
        let stage = self.stage;
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let in_range = builder_ok(stage, self.builder.u_less_than(bool_ty, None, tid, verts))?;
        self.emit_predicated(Some(in_range), |this| {
            let stage = this.stage;
            let vec4_ty = this
                .types
                .vector_ty(&mut this.builder, 4, ScalarType::F32)?;
            let bool_ty = this.types.scalar_ty(&mut this.builder, ScalarType::Bool);
            let has = builder_ok(
                stage,
                this.builder.load(bool_ty, None, pos.priv_has, None, []),
            )?;
            let raw = builder_ok(
                stage,
                this.builder.load(vec4_ty, None, pos.priv_val, None, []),
            )?;
            let zero = this
                .types
                .const_float_zero(&mut this.builder, VEC4_F32_TY)?;
            let val = builder_ok(stage, this.builder.select(vec4_ty, None, has, raw, zero))?;
            let c0 = this.types.const_u32(&mut this.builder, 0);
            let ptr_ty = this
                .types
                .pointer_ty(&mut this.builder, StorageClass::Output, vec4_ty);
            let ptr = builder_ok(
                stage,
                this.builder
                    .access_chain(ptr_ty, None, pos.output_var, [tid, c0]),
            )?;
            builder_ok(stage, this.builder.store(ptr, val, None, []))
        })
    }

    fn flush_mesh_output(
        &mut self,
        out: MeshOutputResources,
        tid: Word,
        verts: Word,
        prims: Word,
    ) -> Result<(), ShaderError> {
        let stage = self.stage;
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let limit = if out.per_primitive { prims } else { verts };
        let in_range = builder_ok(stage, self.builder.u_less_than(bool_ty, None, tid, limit))?;
        self.emit_predicated(Some(in_range), |this| {
            let stage = this.stage;
            let vec4_ty = this
                .types
                .vector_ty(&mut this.builder, 4, ScalarType::F32)?;
            let bool_ty = this.types.scalar_ty(&mut this.builder, ScalarType::Bool);
            let has = builder_ok(
                stage,
                this.builder.load(bool_ty, None, out.priv_has, None, []),
            )?;
            let raw = builder_ok(
                stage,
                this.builder.load(vec4_ty, None, out.priv_val, None, []),
            )?;
            let zero = this
                .types
                .const_float_zero(&mut this.builder, VEC4_F32_TY)?;
            let val = builder_ok(stage, this.builder.select(vec4_ty, None, has, raw, zero))?;
            let ptr_ty = this
                .types
                .pointer_ty(&mut this.builder, StorageClass::Output, vec4_ty);
            let ptr = builder_ok(
                stage,
                this.builder
                    .access_chain(ptr_ty, None, out.output_var, [tid]),
            )?;
            builder_ok(stage, this.builder.store(ptr, val, None, []))
        })
    }

    fn build_unpacked_primitive_indices(
        &mut self,
        topology: MeshOutputTopology,
        has_prim: Word,
        packed: Word,
        verts: Word,
    ) -> Result<(Word, Word), ShaderError> {
        let stage = self.stage;
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let mask9 = self.types.const_u32(&mut self.builder, 0x1FF);
        let shift10 = self.types.const_u32(&mut self.builder, 10);
        let shift31 = self.types.const_u32(&mut self.builder, 31);

        let i0 = builder_ok(stage, self.builder.bitwise_and(u32_ty, None, packed, mask9))?;
        let s10 = builder_ok(
            stage,
            self.builder
                .shift_right_logical(u32_ty, None, packed, shift10),
        )?;
        let i1 = builder_ok(stage, self.builder.bitwise_and(u32_ty, None, s10, mask9))?;
        let null_bit = builder_ok(
            stage,
            self.builder
                .shift_right_logical(u32_ty, None, packed, shift31),
        )?;
        let is_null = builder_ok(
            stage,
            self.builder.i_not_equal(bool_ty, None, null_bit, zero),
        )?;
        let missing = builder_ok(stage, self.builder.logical_not(bool_ty, None, has_prim))?;
        let invalid_prim = builder_ok(
            stage,
            self.builder.logical_or(bool_ty, None, is_null, missing),
        )?;
        let oob0 = builder_ok(
            stage,
            self.builder.u_greater_than_equal(bool_ty, None, i0, verts),
        )?;
        let oob1 = builder_ok(
            stage,
            self.builder.u_greater_than_equal(bool_ty, None, i1, verts),
        )?;
        let any_oob_pair = builder_ok(stage, self.builder.logical_or(bool_ty, None, oob0, oob1))?;
        let culled_pair = builder_ok(
            stage,
            self.builder
                .logical_or(bool_ty, None, invalid_prim, any_oob_pair),
        )?;

        match topology {
            MeshOutputTopology::Triangles => {
                let shift20 = self.types.const_u32(&mut self.builder, 20);
                let s20 = builder_ok(
                    stage,
                    self.builder
                        .shift_right_logical(u32_ty, None, packed, shift20),
                )?;
                let i2 = builder_ok(stage, self.builder.bitwise_and(u32_ty, None, s20, mask9))?;
                let oob2 = builder_ok(
                    stage,
                    self.builder.u_greater_than_equal(bool_ty, None, i2, verts),
                )?;
                let culled = builder_ok(
                    stage,
                    self.builder.logical_or(bool_ty, None, culled_pair, oob2),
                )?;
                let v0 = builder_ok(stage, self.builder.select(u32_ty, None, culled, zero, i0))?;
                let v1 = builder_ok(stage, self.builder.select(u32_ty, None, culled, zero, i1))?;
                let v2 = builder_ok(stage, self.builder.select(u32_ty, None, culled, zero, i2))?;
                let vec_ty = self
                    .types
                    .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
                let vec_val = builder_ok(
                    stage,
                    self.builder.composite_construct(vec_ty, None, [v0, v1, v2]),
                )?;
                Ok((vec_ty, vec_val))
            }
            MeshOutputTopology::Lines => {
                let v0 = builder_ok(
                    stage,
                    self.builder.select(u32_ty, None, culled_pair, zero, i0),
                )?;
                let v1 = builder_ok(
                    stage,
                    self.builder.select(u32_ty, None, culled_pair, zero, i1),
                )?;
                let vec_ty = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::U32)?;
                let vec_val = builder_ok(
                    stage,
                    self.builder.composite_construct(vec_ty, None, [v0, v1]),
                )?;
                Ok((vec_ty, vec_val))
            }
        }
    }

    fn flush_mesh_primitive(
        &mut self,
        prim: MeshPrimitiveResources,
        tid: Word,
        verts: Word,
        prims: Word,
    ) -> Result<(), ShaderError> {
        let stage = self.stage;
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let in_range = builder_ok(stage, self.builder.u_less_than(bool_ty, None, tid, prims))?;
        self.emit_predicated(Some(in_range), |this| {
            let stage = this.stage;
            let bool_ty = this.types.scalar_ty(&mut this.builder, ScalarType::Bool);
            let u32_ty = this.types.scalar_ty(&mut this.builder, ScalarType::U32);
            let has = builder_ok(
                stage,
                this.builder.load(bool_ty, None, prim.priv_has, None, []),
            )?;
            let packed = builder_ok(
                stage,
                this.builder.load(u32_ty, None, prim.priv_packed, None, []),
            )?;
            let (idx_vec_ty, idx_vec) =
                this.build_unpacked_primitive_indices(prim.topology, has, packed, verts)?;
            let ptr_ty = this
                .types
                .pointer_ty(&mut this.builder, StorageClass::Output, idx_vec_ty);
            let ptr = builder_ok(
                stage,
                this.builder
                    .access_chain(ptr_ty, None, prim.output_var, [tid]),
            )?;
            builder_ok(stage, this.builder.store(ptr, idx_vec, None, []))
        })
    }

    fn init_mesh_staging_vars(
        &mut self,
        position: Option<MeshPositionResources>,
        primitives: Option<MeshPrimitiveResources>,
        outputs: &[MeshOutputResources],
    ) -> Result<(), ShaderError> {
        let stage = self.stage;
        let false_val = self.types.const_bool(&mut self.builder, false);
        let u32_zero = self.types.const_u32(&mut self.builder, 0);
        let vec4_zero = self
            .types
            .const_float_zero(&mut self.builder, VEC4_F32_TY)?;

        if let Some(pos) = position {
            builder_ok(stage, self.builder.store(pos.priv_has, false_val, None, []))?;
            builder_ok(stage, self.builder.store(pos.priv_val, vec4_zero, None, []))?;
        }
        if let Some(prim) = primitives {
            builder_ok(
                stage,
                self.builder.store(prim.priv_has, false_val, None, []),
            )?;
            builder_ok(
                stage,
                self.builder.store(prim.priv_packed, u32_zero, None, []),
            )?;
        }
        for &out in outputs {
            builder_ok(stage, self.builder.store(out.priv_has, false_val, None, []))?;
            builder_ok(stage, self.builder.store(out.priv_val, vec4_zero, None, []))?;
        }
        Ok(())
    }

    pub fn finalize_entry_fn(
        &mut self,
        body_fn: Word,
        void_ty: Word,
        fn_ty: Word,
    ) -> Result<Word, ShaderError> {
        let stage = self.stage;
        if stage != ShaderStage::Mesh {
            return Ok(body_fn);
        }
        let Some(mesh) = self.resources.mesh.as_ref() else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (wg_verts, wg_prims) = (mesh.wg_mesh_verts, mesh.wg_mesh_prims);
        let position = mesh.position;
        let primitives = mesh.primitives;
        let outputs: Vec<MeshOutputResources> = mesh.outputs.values().copied().collect();

        let Some(&(local_idx_var, _)) = self
            .resources
            .loaded_builtins
            .get(&BuiltInKind::LocalInvocationIndex)
        else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };

        let entry_fn = builder_ok(
            stage,
            self.builder
                .begin_function(void_ty, None, FunctionControl::NONE, fn_ty),
        )?;
        let entry_label = builder_ok(stage, self.builder.begin_block(None))?;
        self.current_label = entry_label;
        self.init_mesh_staging_vars(position, primitives, &outputs)?;

        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let u32_zero = self.types.const_u32(&mut self.builder, 0);
        let tid = builder_ok(
            stage,
            self.builder.load(u32_ty, None, local_idx_var, None, []),
        )?;
        let is_tid0 = builder_ok(stage, self.builder.i_equal(bool_ty, None, tid, u32_zero))?;
        self.emit_predicated(Some(is_tid0), |this| {
            let v0 = this.types.const_u32(&mut this.builder, 0);
            builder_ok(stage, this.builder.store(wg_verts, v0, None, []))?;
            builder_ok(stage, this.builder.store(wg_prims, v0, None, []))
        })?;

        self.emit_barrier(Some(MemoryScope::Workgroup), MemoryScope::Workgroup)?;
        let call_id = builder_ok(
            stage,
            self.builder.function_call(void_ty, None, body_fn, []),
        )?;
        if call_id == 0 {
            return Err(self.err(EmissionErrorKind::BuilderFailed));
        }
        self.emit_barrier(Some(MemoryScope::Workgroup), MemoryScope::Workgroup)?;

        let verts = builder_ok(stage, self.builder.load(u32_ty, None, wg_verts, None, []))?;
        let prims = builder_ok(stage, self.builder.load(u32_ty, None, wg_prims, None, []))?;
        builder_ok(stage, self.builder.set_mesh_outputs_ext(verts, prims))?;

        if let Some(pos) = position {
            self.flush_mesh_position(pos, tid, verts)?;
        }
        for out in outputs {
            self.flush_mesh_output(out, tid, verts, prims)?;
        }
        if let Some(prim) = primitives {
            self.flush_mesh_primitive(prim, tid, verts, prims)?;
        }

        builder_ok(stage, self.builder.ret())?;
        builder_ok(stage, self.builder.end_function())?;
        Ok(entry_fn)
    }
}
