// SPDX-License-Identifier: MIT

use rspirv::binary::Assemble;
use spirv::{ExecutionMode, ExecutionModel, FunctionControl, SelectionControl, Word};
use uvr_shader_core::{EmissionErrorKind, ShaderError, ShaderStage};

pub use uvr_shader_core::RectListVaryingDesc;

use crate::rectlist_gs_decl::{RectListModule, declare_rectlist_module};

struct LoadedInputs {
    pos: [Word; 3],
    px: [Word; 3],
    py: [Word; 3],
    pw: [Word; 3],
    var_vals: Vec<[Word; 3]>,
}

struct EmitCtx<'a> {
    out_pos_ptr: Word,
    prim_id: Word,
    pos: [Word; 3],
    var_vals: &'a [[Word; 3]],
}

fn fail_builder() -> ShaderError {
    ShaderError::EmissionFailed {
        stage: ShaderStage::Geometry,
        reason: EmissionErrorKind::BuilderFailed,
    }
}

impl RectListModule {
    fn begin_block(&mut self, label: Option<Word>) -> Result<(), ShaderError> {
        self.builder
            .begin_block(label)
            .map(|_| ())
            .map_err(|_| fail_builder())
    }

    fn f_eq(&mut self, a: Word, b: Word) -> Result<Word, ShaderError> {
        self.builder
            .f_ord_equal(self.bool_ty, None, a, b)
            .map_err(|_| fail_builder())
    }

    fn and(&mut self, a: Word, b: Word) -> Result<Word, ShaderError> {
        self.builder
            .logical_and(self.bool_ty, None, a, b)
            .map_err(|_| fail_builder())
    }

    fn or(&mut self, a: Word, b: Word) -> Result<Word, ShaderError> {
        self.builder
            .logical_or(self.bool_ty, None, a, b)
            .map_err(|_| fail_builder())
    }

    fn eq_xy(
        &mut self,
        x: [Word; 3],
        y: [Word; 3],
        i: usize,
        j: usize,
    ) -> Result<Word, ShaderError> {
        let ex = self.f_eq(x[i], x[j])?;
        let ey = self.f_eq(y[i], y[j])?;
        self.and(ex, ey)
    }

    fn corner_match(
        &mut self,
        x: [Word; 3],
        y: [Word; 3],
        corner: usize,
        a: usize,
        b: usize,
    ) -> Result<Word, ShaderError> {
        let m1_x = self.f_eq(x[corner], x[a])?;
        let m1_y = self.f_eq(y[corner], y[b])?;
        let m1 = self.and(m1_x, m1_y)?;
        let m2_x = self.f_eq(x[corner], x[b])?;
        let m2_y = self.f_eq(y[corner], y[a])?;
        let m2 = self.and(m2_x, m2_y)?;
        self.or(m1, m2)
    }

    fn emit_tri(
        &mut self,
        out_pos_ptr: Word,
        prim_id: Word,
        pos_all: [Word; 4],
        var_all: &[[Word; 4]],
        verts: [usize; 3],
    ) -> Result<(), ShaderError> {
        for v_idx in verts {
            self.builder
                .store(out_pos_ptr, pos_all[v_idx], None, [])
                .map_err(|_| fail_builder())?;
            self.builder
                .store(self.out_prim_id, prim_id, None, [])
                .map_err(|_| fail_builder())?;
            for (var, vals) in self.varyings.iter().zip(var_all) {
                self.builder
                    .store(var.out_var, vals[v_idx], None, [])
                    .map_err(|_| fail_builder())?;
            }
            self.builder.emit_vertex().map_err(|_| fail_builder())?;
        }
        self.builder.end_primitive().map_err(|_| fail_builder())
    }

    fn emit_corner_quad(
        &mut self,
        lbl: Word,
        merge_lbl: Word,
        ctx: &EmitCtx<'_>,
        abc: [usize; 3],
        tris: [[usize; 3]; 2],
    ) -> Result<(), ShaderError> {
        self.begin_block(Some(lbl))?;
        let [a, b, corner] = abc;
        let pos_sum = self
            .builder
            .f_add(self.vec4_f32_ty, None, ctx.pos[a], ctx.pos[b])
            .map_err(|_| fail_builder())?;
        let p3 = self
            .builder
            .f_sub(self.vec4_f32_ty, None, pos_sum, ctx.pos[corner])
            .map_err(|_| fail_builder())?;
        let mut var_all = Vec::with_capacity(self.varyings.len());
        for (var, vals) in self.varyings.iter().zip(ctx.var_vals) {
            let v3 = if var.flat {
                vals[0]
            } else {
                let sum = self
                    .builder
                    .f_add(var.vec4_ty, None, vals[a], vals[b])
                    .map_err(|_| fail_builder())?;
                self.builder
                    .f_sub(var.vec4_ty, None, sum, vals[corner])
                    .map_err(|_| fail_builder())?
            };
            var_all.push([vals[0], vals[1], vals[2], v3]);
        }
        let pos_all = [ctx.pos[0], ctx.pos[1], ctx.pos[2], p3];
        self.emit_tri(ctx.out_pos_ptr, ctx.prim_id, pos_all, &var_all, tris[0])?;
        self.emit_tri(ctx.out_pos_ptr, ctx.prim_id, pos_all, &var_all, tris[1])?;
        self.builder.branch(merge_lbl).map_err(|_| fail_builder())
    }

    fn load_inputs(&mut self) -> Result<LoadedInputs, ShaderError> {
        let mut pos = [0u32; 3];
        let mut px = [0u32; 3];
        let mut py = [0u32; 3];
        let mut pw = [0u32; 3];
        for i in 0..3 {
            let ptr = self
                .builder
                .access_chain(
                    self.ptr_in_vec4_f32,
                    None,
                    self.in_per_vertex,
                    [self.c_idx[i], self.c_idx[0]],
                )
                .map_err(|_| fail_builder())?;
            pos[i] = self
                .builder
                .load(self.vec4_f32_ty, None, ptr, None, [])
                .map_err(|_| fail_builder())?;
            px[i] = self
                .builder
                .composite_extract(self.f32_ty, None, pos[i], [0])
                .map_err(|_| fail_builder())?;
            py[i] = self
                .builder
                .composite_extract(self.f32_ty, None, pos[i], [1])
                .map_err(|_| fail_builder())?;
            pw[i] = self
                .builder
                .composite_extract(self.f32_ty, None, pos[i], [3])
                .map_err(|_| fail_builder())?;
        }
        let mut var_vals = Vec::with_capacity(self.varyings.len());
        for var in &self.varyings {
            let mut vals = [0u32; 3];
            for (idx, dst) in vals.iter_mut().enumerate() {
                let ptr = self
                    .builder
                    .access_chain(var.ptr_in_vec4, None, var.in_var, [self.c_idx[idx]])
                    .map_err(|_| fail_builder())?;
                *dst = self
                    .builder
                    .load(var.vec4_ty, None, ptr, None, [])
                    .map_err(|_| fail_builder())?;
            }
            var_vals.push(vals);
        }
        Ok(LoadedInputs {
            pos,
            px,
            py,
            pw,
            var_vals,
        })
    }

    fn compute_corner_flags(&mut self, inputs: &LoadedInputs) -> Result<[Word; 3], ShaderError> {
        let w_pos = self
            .builder
            .f_ord_greater_than(self.bool_ty, None, inputs.pw[0], self.f0)
            .map_err(|_| fail_builder())?;
        let w_eq01 = self.f_eq(inputs.pw[0], inputs.pw[1])?;
        let w_eq02 = self.f_eq(inputs.pw[0], inputs.pw[2])?;
        let w_eq = self.and(w_eq01, w_eq02)?;
        let w_ok = self.and(w_pos, w_eq)?;

        let eq01 = self.eq_xy(inputs.px, inputs.py, 0, 1)?;
        let eq12 = self.eq_xy(inputs.px, inputs.py, 1, 2)?;
        let eq20 = self.eq_xy(inputs.px, inputs.py, 2, 0)?;
        let eq_12_20 = self.or(eq12, eq20)?;
        let any_coincide = self.or(eq01, eq_12_20)?;
        let distinct = self
            .builder
            .logical_not(self.bool_ty, None, any_coincide)
            .map_err(|_| fail_builder())?;
        let base_ok = self.and(w_ok, distinct)?;

        let m0 = self.corner_match(inputs.px, inputs.py, 0, 1, 2)?;
        let m1 = self.corner_match(inputs.px, inputs.py, 1, 0, 2)?;
        let m2 = self.corner_match(inputs.px, inputs.py, 2, 0, 1)?;
        Ok([
            self.and(base_ok, m0)?,
            self.and(base_ok, m1)?,
            self.and(base_ok, m2)?,
        ])
    }

    fn build(mut self) -> Result<Vec<u32>, ShaderError> {
        let void_ty = self.builder.type_void();
        let fn_ty = self.builder.type_function(void_ty, []);
        let main_fn = self
            .builder
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .map_err(|_| fail_builder())?;
        self.begin_block(None)?;

        let prim_id = self
            .builder
            .load(self.i32_ty, None, self.in_prim_id, None, [])
            .map_err(|_| fail_builder())?;
        let out_pos_ptr = self
            .builder
            .access_chain(
                self.ptr_out_vec4_f32,
                None,
                self.out_per_vertex,
                [self.c_idx[0]],
            )
            .map_err(|_| fail_builder())?;
        let inputs = self.load_inputs()?;
        let [is_c0, is_c1, is_c2] = self.compute_corner_flags(&inputs)?;

        let [
            c0,
            check_c1,
            c1,
            check_c2,
            c2,
            degen,
            done_c2,
            done_c1,
            done,
        ] = [0; 9].map(|_| self.builder.id());
        let ctx = EmitCtx {
            out_pos_ptr,
            prim_id,
            pos: inputs.pos,
            var_vals: &inputs.var_vals,
        };

        self.builder
            .selection_merge(done, SelectionControl::NONE)
            .map_err(|_| fail_builder())?;
        self.builder
            .branch_conditional(is_c0, c0, check_c1, [])
            .map_err(|_| fail_builder())?;
        self.emit_corner_quad(c0, done, &ctx, [1, 2, 0], [[0, 1, 3], [0, 3, 2]])?;

        self.begin_block(Some(check_c1))?;
        self.builder
            .selection_merge(done_c1, SelectionControl::NONE)
            .map_err(|_| fail_builder())?;
        self.builder
            .branch_conditional(is_c1, c1, check_c2, [])
            .map_err(|_| fail_builder())?;
        self.emit_corner_quad(c1, done_c1, &ctx, [0, 2, 1], [[0, 1, 2], [0, 2, 3]])?;

        self.begin_block(Some(check_c2))?;
        self.builder
            .selection_merge(done_c2, SelectionControl::NONE)
            .map_err(|_| fail_builder())?;
        self.builder
            .branch_conditional(is_c2, c2, degen, [])
            .map_err(|_| fail_builder())?;
        self.emit_corner_quad(c2, done_c2, &ctx, [0, 1, 2], [[0, 1, 2], [0, 3, 1]])?;

        self.begin_block(Some(degen))?;
        let var_degen: Vec<[Word; 4]> = inputs
            .var_vals
            .iter()
            .map(|v| [v[0], v[1], v[2], v[0]])
            .collect();
        let pos = inputs.pos;
        self.emit_tri(
            out_pos_ptr,
            prim_id,
            [pos[0], pos[1], pos[2], pos[0]],
            &var_degen,
            [0, 1, 2],
        )?;
        self.builder.branch(done_c2).map_err(|_| fail_builder())?;

        self.begin_block(Some(done_c2))?;
        self.builder.branch(done_c1).map_err(|_| fail_builder())?;
        self.begin_block(Some(done_c1))?;
        self.builder.branch(done).map_err(|_| fail_builder())?;

        self.begin_block(Some(done))?;
        self.builder.ret().map_err(|_| fail_builder())?;
        self.builder.end_function().map_err(|_| fail_builder())?;

        self.builder.entry_point(
            ExecutionModel::Geometry,
            main_fn,
            "main",
            self.interface_vars,
        );
        self.builder
            .execution_mode(main_fn, ExecutionMode::Triangles, []);
        self.builder
            .execution_mode(main_fn, ExecutionMode::OutputTriangleStrip, []);
        self.builder
            .execution_mode(main_fn, ExecutionMode::OutputVertices, [6]);
        self.builder
            .execution_mode(main_fn, ExecutionMode::Invocations, [1]);

        Ok(self.builder.module().assemble())
    }
}

pub fn emit_rectlist_geometry_spirv(
    outputs: &[RectListVaryingDesc],
) -> Result<Vec<u32>, ShaderError> {
    declare_rectlist_module(outputs)?.build()
}
