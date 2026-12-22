// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, StorageClass, Word};
use uvr_shader_core::{
    BuiltInKind, EmissionErrorKind, IrType, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::policy::WaveLowering;
use crate::types::{EmittedValue, WAVE32_LANES, WAVE64_LANES};

const fn is_same_width_32bit_fragment_bitcast(src: IrType, dst: IrType) -> bool {
    match (src, dst) {
        (
            IrType::Scalar(ScalarType::F32 | ScalarType::U32 | ScalarType::I32),
            IrType::Scalar(ScalarType::U32 | ScalarType::I32),
        ) => true,
        (
            IrType::Vector {
                lanes: s_lanes,
                scalar: ScalarType::F32 | ScalarType::U32 | ScalarType::I32,
            },
            IrType::Vector {
                lanes: d_lanes,
                scalar: ScalarType::U32 | ScalarType::I32,
            },
        ) => s_lanes == d_lanes,
        _ => false,
    }
}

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

    fn emit_compressed_fragment_output(
        &mut self,
        val_ty: IrType,
        dst_ty: IrType,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match dst_ty {
            IrType::Vector {
                lanes: 4,
                scalar: ScalarType::I32,
            } => {
                let sint4_ty = self
                    .types
                    .vector_ty(&mut self.builder, 4, ScalarType::I32)?;
                if self.plan.native_i16() {
                    let short4_ty = self
                        .types
                        .vector_ty(&mut self.builder, 4, ScalarType::I16)?;
                    let as_i16 = self
                        .builder
                        .bitcast(short4_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    self.builder
                        .s_convert(sint4_ty, None, as_i16)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                } else {
                    let as_i32 = self
                        .builder
                        .bitcast(sint4_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let c0 = self.types.const_u32(&mut self.builder, 0);
                    let c16 = self.types.const_u32(&mut self.builder, 16);
                    self.builder
                        .bit_field_s_extract(sint4_ty, None, as_i32, c0, c16)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                }
            }
            IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            } => {
                let uint4_ty = self
                    .types
                    .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
                let as_u32_vec4 = if self.plan.native_i16() {
                    self.builder
                        .u_convert(uint4_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                } else {
                    let mask =
                        self.types
                            .const_splat_lowered_int(&mut self.builder, val_ty, 0xFFFF)?;
                    self.builder
                        .bitwise_and(uint4_ty, None, val, mask)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                };
                let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
                let pair_f32_ty = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::F32)?;
                let float4_ty = self
                    .types
                    .vector_ty(&mut self.builder, 4, ScalarType::F32)?;
                let c16 = self.types.const_u32(&mut self.builder, 16);
                let mut lanes = [0u32; 4];
                for pair in 0..2u32 {
                    let lo = self
                        .builder
                        .composite_extract(u32_ty, None, as_u32_vec4, [pair * 2])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let hi = self
                        .builder
                        .composite_extract(u32_ty, None, as_u32_vec4, [pair * 2 + 1])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let hi_shifted = self
                        .builder
                        .shift_left_logical(u32_ty, None, hi, c16)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let packed = self
                        .builder
                        .bitwise_or(u32_ty, None, lo, hi_shifted)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let unpacked =
                        self.glsl_ext_inst(pair_f32_ty, GLOp::UnpackHalf2x16, &[packed])?;
                    lanes[usize::try_from(pair * 2).unwrap_or(0)] = self
                        .builder
                        .composite_extract(f32_ty, None, unpacked, [0])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    lanes[usize::try_from(pair * 2 + 1).unwrap_or(0)] = self
                        .builder
                        .composite_extract(f32_ty, None, unpacked, [1])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                }
                self.builder
                    .composite_construct(float4_ty, None, lanes)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            _ => self.emit_convert_word(val_ty, dst_ty, val),
        }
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
        let is_compr_frag = matches!(self.stage, ShaderStage::Fragment)
            && val_ty
                == IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::U16,
                };
        let use_bitcast = this_stage_is_fragment_bitcast(self.stage, val_ty, ivar.var_ir_ty);
        self.emit_predicated(pred_w, |this| {
            let converted = if is_compr_frag {
                this.emit_compressed_fragment_output(val_ty, ivar.var_ir_ty, val_v.lo())?
            } else if use_bitcast {
                this.emit_bitcast_word(val_ty, ivar.var_ir_ty, val_v.lo())?
            } else {
                this.emit_convert_word(val_ty, ivar.var_ir_ty, val_v.lo())?
            };
            this.builder
                .store(ivar.var, converted, None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })
    }

    fn emit_load_zero_based_index(
        &mut self,
        kind: BuiltInKind,
        base_var: Option<spirv::Word>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&(idx_var, var_ir_ty)) = self.resources.loaded_builtins.get(&kind) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let Some(base_var) = base_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let idx = self
            .builder
            .load(u32_ty, None, idx_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let base = self
            .builder
            .load(u32_ty, None, base_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let zero_based = self
            .builder
            .i_sub(u32_ty, None, idx, base)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let converted = self.emit_bitcast_word(var_ir_ty, result_type, zero_based)?;
        Ok(EmittedValue::Single(converted))
    }

    fn emit_load_sample_mask(&mut self, result_type: IrType) -> Result<EmittedValue, ShaderError> {
        let Some(mask_var) = self.resources.sample_mask_var else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::Input, u32_ty);
        let zero = self.types.const_u32(&mut self.builder, 0);
        let elem_ptr = self
            .builder
            .access_chain(ptr_ty, None, mask_var, [zero])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let loaded = self
            .builder
            .load(u32_ty, None, elem_ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let converted =
            self.emit_bitcast_word(IrType::Scalar(ScalarType::U32), result_type, loaded)?;
        Ok(EmittedValue::Single(converted))
    }

    fn emit_mesh_wave64_narrowed_lane_id(
        &mut self,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&(local_idx_var, _)) = self
            .resources
            .loaded_builtins
            .get(&BuiltInKind::LocalInvocationIndex)
        else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let local_idx = self
            .builder
            .load(u32_ty, None, local_idx_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let mask = self.types.const_u32(&mut self.builder, WAVE64_LANES - 1);
        let lane64 = self
            .builder
            .bitwise_and(u32_ty, None, local_idx, mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let converted =
            self.emit_bitcast_word(IrType::Scalar(ScalarType::U32), result_type, lane64)?;
        Ok(EmittedValue::Single(converted))
    }

    pub fn emit_load_builtin(
        &mut self,
        kind: BuiltInKind,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if self
            .plan
            .uses_mesh_wave64_local_lane(self.stage, self.module.wave_size)
            && kind == BuiltInKind::SubgroupLocalInvocationId
        {
            return self.emit_mesh_wave64_narrowed_lane_id(result_type);
        }
        match self.plan.wave_lowering {
            WaveLowering::EmulateWave64OnWave32(layout) => {
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let vec3_u32 = self
                    .types
                    .vector_ty(&mut self.builder, 3, ScalarType::U32)?;
                match kind {
                    BuiltInKind::LocalInvocationId => {
                        let c = self.emit_emulated_local_id_components(layout)?;
                        let lo = self
                            .builder
                            .composite_construct(vec3_u32, None, [c.x_lo, c.y_lo, c.z_lo])
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                        let hi = self
                            .builder
                            .composite_construct(vec3_u32, None, [c.x_hi, c.y_hi, c.z_hi])
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                        return Ok(EmittedValue::Dual { lo, hi });
                    }
                    BuiltInKind::GlobalInvocationId => {
                        return self.emit_emulated_global_id(layout);
                    }
                    BuiltInKind::LocalInvocationIndex => {
                        return self.emit_emulated_local_index(layout);
                    }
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
            WaveLowering::NarrowWave64ToWave32 => match kind {
                BuiltInKind::LocalInvocationId => return self.emit_narrowed_local_id(),
                BuiltInKind::GlobalInvocationId => return self.emit_narrowed_global_id(),
                BuiltInKind::LocalInvocationIndex => {
                    return Ok(EmittedValue::Single(self.load_hw_local_id_x()?));
                }
                _ => {}
            },
            _ => {}
        }

        match kind {
            BuiltInKind::VertexId if self.plan.use_draw_parameters() => {
                return self.emit_load_zero_based_index(
                    kind,
                    self.resources.base_vertex_var,
                    result_type,
                );
            }
            BuiltInKind::InstanceId if self.plan.use_draw_parameters() => {
                return self.emit_load_zero_based_index(
                    kind,
                    self.resources.base_instance_var,
                    result_type,
                );
            }
            BuiltInKind::SampleMask => return self.emit_load_sample_mask(result_type),
            _ => {}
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

const fn this_stage_is_fragment_bitcast(
    stage: ShaderStage,
    src_ty: IrType,
    dst_ty: IrType,
) -> bool {
    matches!(stage, ShaderStage::Fragment) && is_same_width_32bit_fragment_bitcast(src_ty, dst_ty)
}
