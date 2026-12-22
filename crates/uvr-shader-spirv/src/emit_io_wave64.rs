// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{BuiltInKind, EmissionErrorKind, ScalarType, ShaderError};

use crate::emit_ops::Emitter;
use crate::policy::EmulateWorkgroupLayout;
use crate::types::{EmittedValue, WAVE32_LANES, WAVE32_MASK, WAVE32_SHIFT, WAVE64_SHIFT};

pub(crate) struct EmulatedLocalCoords {
    pub(crate) x_lo: Word,
    pub(crate) x_hi: Word,
    pub(crate) y_lo: Word,
    pub(crate) y_hi: Word,
    pub(crate) z_lo: Word,
    pub(crate) z_hi: Word,
}

impl Emitter<'_> {
    fn emit_emulated_lane_pair_from_x(&mut self, lx: Word) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let w32_shift = self.types.const_u32(&mut self.builder, WAVE32_SHIFT);
        let w64_shift = self.types.const_u32(&mut self.builder, WAVE64_SHIFT);
        let w32_mask = self.types.const_u32(&mut self.builder, WAVE32_MASK);
        let w32_lanes = self.types.const_u32(&mut self.builder, WAVE32_LANES);
        let wave_idx = self
            .builder
            .shift_right_logical(u32_ty, None, lx, w32_shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let wave_base = self
            .builder
            .shift_left_logical(u32_ty, None, wave_idx, w64_shift)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lane = self
            .builder
            .bitwise_and(u32_ty, None, lx, w32_mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo = self
            .builder
            .bitwise_or(u32_ty, None, wave_base, lane)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .i_add(u32_ty, None, lo, w32_lanes)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok((lo, hi))
    }

    fn decompose_linear_coord(
        &mut self,
        flat: Word,
        wg_x: Word,
        wg_y: Word,
    ) -> Result<(Word, Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let x = self
            .builder
            .u_mod(u32_ty, None, flat, wg_x)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let yz = self
            .builder
            .u_div(u32_ty, None, flat, wg_x)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let y = self
            .builder
            .u_mod(u32_ty, None, yz, wg_y)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let z = self
            .builder
            .u_div(u32_ty, None, yz, wg_y)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok((x, y, z))
    }

    fn load_hw_local_id_vec(&mut self) -> Result<Word, ShaderError> {
        let Some(&(lid_var, _)) = self
            .resources
            .loaded_builtins
            .get(&BuiltInKind::LocalInvocationId)
        else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        self.builder
            .load(vec3_u32, None, lid_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn load_hw_local_id_x(&mut self) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lid = self.load_hw_local_id_vec()?;
        self.builder
            .composite_extract(u32_ty, None, lid, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_narrowed_local_coords(&mut self) -> Result<(Word, Word, Word), ShaderError> {
        let wg_x = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[0].max(1));
        let wg_y = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[1].max(1));
        let flat = self.load_hw_local_id_x()?;
        self.decompose_linear_coord(flat, wg_x, wg_y)
    }

    pub(crate) fn emit_narrowed_local_id(&mut self) -> Result<EmittedValue, ShaderError> {
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        let (x, y, z) = self.emit_narrowed_local_coords()?;
        let id = self
            .builder
            .composite_construct(vec3_u32, None, [x, y, z])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Single(id))
    }

    pub(crate) fn emit_narrowed_global_id(&mut self) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        let (x, y, z) = self.emit_narrowed_local_coords()?;
        let (bx, by, bz) = self.load_workgroup_origin()?;
        let gx = self
            .builder
            .i_add(u32_ty, None, bx, x)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gy = self
            .builder
            .i_add(u32_ty, None, by, y)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gz = self
            .builder
            .i_add(u32_ty, None, bz, z)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let id = self
            .builder
            .composite_construct(vec3_u32, None, [gx, gy, gz])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Single(id))
    }

    fn load_workgroup_origin(&mut self) -> Result<(Word, Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        let Some(&(wg_var, _)) = self
            .resources
            .loaded_builtins
            .get(&BuiltInKind::WorkgroupId)
        else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let wg = self
            .builder
            .load(vec3_u32, None, wg_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let mut origin = [0; 3];
        for ((axis, slot), dim) in (0u32..3).zip(&mut origin).zip(self.module.workgroup_size) {
            let wg_axis = self
                .builder
                .composite_extract(u32_ty, None, wg, [axis])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let size = self.types.const_u32(&mut self.builder, dim.max(1));
            *slot = self
                .builder
                .i_mul(u32_ty, None, wg_axis, size)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        }
        Ok((origin[0], origin[1], origin[2]))
    }

    fn emit_emulated_linear_pair(
        &mut self,
        lx: Word,
        layout: EmulateWorkgroupLayout,
    ) -> Result<(Word, Word), ShaderError> {
        let (p_lo, p_hi) = self.emit_emulated_lane_pair_from_x(lx)?;
        match layout {
            EmulateWorkgroupLayout::PaddedLinearized3D { total_threads } => {
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let max_idx = self
                    .types
                    .const_u32(&mut self.builder, total_threads.saturating_sub(1));
                let lo = self.glsl_ext_inst(u32_ty, GLOp::UMin, &[p_lo, max_idx])?;
                let hi = self.glsl_ext_inst(u32_ty, GLOp::UMin, &[p_hi, max_idx])?;
                Ok((lo, hi))
            }
            EmulateWorkgroupLayout::SplitX | EmulateWorkgroupLayout::Linearized3D => {
                Ok((p_lo, p_hi))
            }
        }
    }

    pub(crate) fn emit_emulated_local_id_components(
        &mut self,
        layout: EmulateWorkgroupLayout,
    ) -> Result<EmulatedLocalCoords, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lid = self.load_hw_local_id_vec()?;
        let lx = self
            .builder
            .composite_extract(u32_ty, None, lid, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let (p_lo, p_hi) = self.emit_emulated_linear_pair(lx, layout)?;
        match layout {
            EmulateWorkgroupLayout::SplitX => {
                let ly = self
                    .builder
                    .composite_extract(u32_ty, None, lid, [1])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let lz = self
                    .builder
                    .composite_extract(u32_ty, None, lid, [2])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(EmulatedLocalCoords {
                    x_lo: p_lo,
                    x_hi: p_hi,
                    y_lo: ly,
                    y_hi: ly,
                    z_lo: lz,
                    z_hi: lz,
                })
            }
            EmulateWorkgroupLayout::Linearized3D
            | EmulateWorkgroupLayout::PaddedLinearized3D { .. } => {
                let wg_x = self
                    .types
                    .const_u32(&mut self.builder, self.module.workgroup_size[0].max(1));
                let wg_y = self
                    .types
                    .const_u32(&mut self.builder, self.module.workgroup_size[1].max(1));
                let (x_lo, y_lo, z_lo) = self.decompose_linear_coord(p_lo, wg_x, wg_y)?;
                let (x_hi, y_hi, z_hi) = self.decompose_linear_coord(p_hi, wg_x, wg_y)?;
                Ok(EmulatedLocalCoords {
                    x_lo,
                    x_hi,
                    y_lo,
                    y_hi,
                    z_lo,
                    z_hi,
                })
            }
        }
    }

    fn add_global_axis_pair(
        &mut self,
        base: Word,
        local_lo: Word,
        local_hi: Word,
    ) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lo = self
            .builder
            .i_add(u32_ty, None, base, local_lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = if local_hi == local_lo {
            lo
        } else {
            self.builder
                .i_add(u32_ty, None, base, local_hi)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        Ok((lo, hi))
    }

    pub(crate) fn emit_emulated_global_id(
        &mut self,
        layout: EmulateWorkgroupLayout,
    ) -> Result<EmittedValue, ShaderError> {
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        let c = self.emit_emulated_local_id_components(layout)?;
        let (bx, by, bz) = self.load_workgroup_origin()?;
        let global_x = self.add_global_axis_pair(bx, c.x_lo, c.x_hi)?;
        let global_y = self.add_global_axis_pair(by, c.y_lo, c.y_hi)?;
        let global_z = self.add_global_axis_pair(bz, c.z_lo, c.z_hi)?;
        let lo = self
            .builder
            .composite_construct(vec3_u32, None, [global_x.0, global_y.0, global_z.0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .composite_construct(vec3_u32, None, [global_x.1, global_y.1, global_z.1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }

    pub(crate) fn emit_padded_active_mask(
        &mut self,
        total_threads: u32,
    ) -> Result<EmittedValue, ShaderError> {
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let lx = self.load_hw_local_id_x()?;
        let (p_lo, p_hi) = self.emit_emulated_lane_pair_from_x(lx)?;
        let limit = self.types.const_u32(&mut self.builder, total_threads);
        let lo = self
            .builder
            .u_less_than(bool_ty, None, p_lo, limit)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .u_less_than(bool_ty, None, p_hi, limit)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }

    pub(crate) fn emit_emulated_local_index(
        &mut self,
        layout: EmulateWorkgroupLayout,
    ) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        if matches!(
            layout,
            EmulateWorkgroupLayout::Linearized3D
                | EmulateWorkgroupLayout::PaddedLinearized3D { .. }
        ) {
            let flat = self.load_hw_local_id_x()?;
            let (lo, hi) = self.emit_emulated_linear_pair(flat, layout)?;
            return Ok(EmittedValue::Dual { lo, hi });
        }
        let c = self.emit_emulated_local_id_components(layout)?;
        let sx = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[0].max(1));
        let sy = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[1].max(1));
        let z_stride = self
            .builder
            .i_mul(u32_ty, None, sx, sy)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let z_off = self
            .builder
            .i_mul(u32_ty, None, c.z_lo, z_stride)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let y_off = self
            .builder
            .i_mul(u32_ty, None, c.y_lo, sx)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let yz = self
            .builder
            .i_add(u32_ty, None, z_off, y_off)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo = self
            .builder
            .i_add(u32_ty, None, yz, c.x_lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .i_add(u32_ty, None, yz, c.x_hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }
}
