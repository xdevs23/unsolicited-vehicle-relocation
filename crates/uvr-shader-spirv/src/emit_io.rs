// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{BuiltInKind, EmissionErrorKind, IrType, ScalarType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::policy::WaveLowering;
use crate::types::{EmittedValue, WAVE32_LANES, WAVE32_MASK, WAVE32_SHIFT, WAVE64_SHIFT};

impl Emitter<'_> {
    pub fn emit_load_input(
        &mut self,
        location: u32,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&ivar) = self.resources.inputs.get(&location) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let var_ty = self.types.ir_type(&mut self.builder, ivar.var_ir_ty)?;
        let loaded = self
            .builder
            .load(var_ty, None, ivar.var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let converted = self.emit_convert_word(ivar.var_ir_ty, result_type, loaded)?;
        Ok(EmittedValue::Single(converted))
    }

    pub fn emit_store_output(
        &mut self,
        location: u32,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&ivar) = self.resources.outputs.get(&location) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (val_ty, val_v) = self.lookup(value)?;
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        self.emit_predicated(pred_w, |this| {
            let converted = this.emit_convert_word(val_ty, ivar.var_ir_ty, val_v.lo())?;
            this.builder
                .store(ivar.var, converted, None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    fn emit_emulated_local_id_components(
        &mut self,
    ) -> Result<(Word, Word, Word, Word), ShaderError> {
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
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let lid = self
            .builder
            .load(vec3_u32, None, lid_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lx = self
            .builder
            .composite_extract(u32_ty, None, lid, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let ly = self
            .builder
            .composite_extract(u32_ty, None, lid, [1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lz = self
            .builder
            .composite_extract(u32_ty, None, lid, [2])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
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
        let x_lo = self
            .builder
            .bitwise_or(u32_ty, None, wave_base, lane)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let x_hi = self
            .builder
            .i_add(u32_ty, None, x_lo, w32_lanes)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok((x_lo, x_hi, ly, lz))
    }

    fn emit_emulated_global_id(&mut self) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec3_u32 = self
            .types
            .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
        let (x_lo, x_hi, ly, lz) = self.emit_emulated_local_id_components()?;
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
        let wx = self
            .builder
            .composite_extract(u32_ty, None, wg, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let wy = self
            .builder
            .composite_extract(u32_ty, None, wg, [1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let wz = self
            .builder
            .composite_extract(u32_ty, None, wg, [2])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let sx = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[0].max(1));
        let sy = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[1].max(1));
        let sz = self
            .types
            .const_u32(&mut self.builder, self.module.workgroup_size[2].max(1));
        let bx = self
            .builder
            .i_mul(u32_ty, None, wx, sx)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let by = self
            .builder
            .i_mul(u32_ty, None, wy, sy)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let bz = self
            .builder
            .i_mul(u32_ty, None, wz, sz)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gx_lo = self
            .builder
            .i_add(u32_ty, None, bx, x_lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gx_hi = self
            .builder
            .i_add(u32_ty, None, bx, x_hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gy = self
            .builder
            .i_add(u32_ty, None, by, ly)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let gz = self
            .builder
            .i_add(u32_ty, None, bz, lz)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo = self
            .builder
            .composite_construct(vec3_u32, None, [gx_lo, gy, gz])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .composite_construct(vec3_u32, None, [gx_hi, gy, gz])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }

    fn emit_emulated_local_index(&mut self) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let (x_lo, x_hi, ly, lz) = self.emit_emulated_local_id_components()?;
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
            .i_mul(u32_ty, None, lz, z_stride)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let y_off = self
            .builder
            .i_mul(u32_ty, None, ly, sx)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let yz = self
            .builder
            .i_add(u32_ty, None, z_off, y_off)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo = self
            .builder
            .i_add(u32_ty, None, yz, x_lo)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .i_add(u32_ty, None, yz, x_hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok(EmittedValue::Dual { lo, hi })
    }

    pub fn emit_load_builtin(
        &mut self,
        kind: BuiltInKind,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if self.plan.wave_lowering == WaveLowering::EmulateWave64OnWave32 {
            let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
            let vec3_u32 = self
                .types
                .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
            match kind {
                BuiltInKind::LocalInvocationId => {
                    let (x_lo, x_hi, ly, lz) = self.emit_emulated_local_id_components()?;
                    let lo = self
                        .builder
                        .composite_construct(vec3_u32, None, [x_lo, ly, lz])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let hi = self
                        .builder
                        .composite_construct(vec3_u32, None, [x_hi, ly, lz])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    return Ok(EmittedValue::Dual { lo, hi });
                }
                BuiltInKind::GlobalInvocationId => return self.emit_emulated_global_id(),
                BuiltInKind::LocalInvocationIndex => return self.emit_emulated_local_index(),
                BuiltInKind::SubgroupLocalInvocationId => {
                    let Some(&(var, _)) = self.resources.loaded_builtins.get(&kind) else {
                        return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                    };
                    let lo = self
                        .builder
                        .load(u32_ty, None, var, None, [])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let w32_lanes = self.types.const_u32(&mut self.builder, WAVE32_LANES);
                    let hi = self
                        .builder
                        .i_add(u32_ty, None, lo, w32_lanes)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    return Ok(EmittedValue::Dual { lo, hi });
                }
                _ => {}
            }
        }
        let Some(&(var, var_ir_ty)) = self.resources.loaded_builtins.get(&kind) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let ty_id = self.types.ir_type(&mut self.builder, var_ir_ty)?;
        let loaded = self
            .builder
            .load(ty_id, None, var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let converted = self.emit_bitcast_word(var_ir_ty, result_type, loaded)?;
        Ok(EmittedValue::Single(converted))
    }

    pub fn emit_store_builtin(
        &mut self,
        kind: BuiltInKind,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&(var, var_ir_ty)) = self.resources.stored_builtins.get(&kind) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let (val_ty, val_v) = self.lookup(value)?;
        let pred_w = match predicate {
            Some(p) => Some(self.lookup(p)?.1.lo()),
            None => None,
        };
        self.emit_predicated(pred_w, |this| {
            let converted = this.emit_convert_word(val_ty, var_ir_ty, val_v.lo())?;
            this.builder
                .store(var, converted, None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }
}
