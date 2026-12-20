// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, StorageClass, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

const fn scalar_byte_stride(scalar: ScalarType) -> Result<u32, EmissionErrorKind> {
    match scalar {
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => Ok(2),
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => Ok(4),
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => Ok(8),
        ScalarType::Bool => Err(EmissionErrorKind::UnsupportedOperation),
    }
}

impl Emitter<'_> {
    fn halfword_bit_shift(&mut self, byte_offset: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c2 = self.types.const_u32(&mut self.builder, 2);
        let c3 = self.types.const_u32(&mut self.builder, 3);
        let byte_pos = self
            .builder
            .bitwise_and(u32_ty, None, byte_offset, c2)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .shift_left_logical(u32_ty, None, byte_pos, c3)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn decode_16bit_from_u32(
        &mut self,
        scalar: ScalarType,
        low16_u32: Word,
    ) -> Result<Word, ShaderError> {
        match scalar {
            ScalarType::U16 => {
                if self.plan.native_i16() {
                    let u16_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U16);
                    self.builder
                        .u_convert(u16_ty, None, low16_u32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                } else {
                    Ok(low16_u32)
                }
            }
            ScalarType::I16 => {
                if self.plan.native_i16() {
                    let i16_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I16);
                    self.builder
                        .s_convert(i16_ty, None, low16_u32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                } else {
                    let i32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I32);
                    let as_i32 = self
                        .builder
                        .bitcast(i32_ty, None, low16_u32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let c0 = self.types.const_u32(&mut self.builder, 0);
                    let c16 = self.types.const_u32(&mut self.builder, 16);
                    self.builder
                        .bit_field_s_extract(i32_ty, None, as_i32, c0, c16)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                }
            }
            ScalarType::F16 => {
                let vec2_f32_ty = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::F32)?;
                let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
                let unpacked =
                    self.glsl_ext_inst(vec2_f32_ty, GLOp::UnpackHalf2x16, &[low16_u32])?;
                let lo_f32 = self
                    .builder
                    .composite_extract(f32_ty, None, unpacked, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                if self.plan.native_f16() {
                    let f16_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F16);
                    self.builder
                        .f_convert(f16_ty, None, lo_f32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                } else {
                    Ok(lo_f32)
                }
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn encode_16bit_to_u32(&mut self, scalar: ScalarType, val: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let mask16 = self.types.const_u32(&mut self.builder, 0xFFFF);
        match scalar {
            ScalarType::U16 | ScalarType::I16 => {
                let raw = if self.plan.native_i16() {
                    self.builder
                        .u_convert(u32_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                } else if scalar == ScalarType::I16 {
                    self.builder
                        .bitcast(u32_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                } else {
                    val
                };
                self.builder
                    .bitwise_and(u32_ty, None, raw, mask16)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            ScalarType::F16 => {
                let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
                let vec2_f32_ty = self
                    .types
                    .vector_ty(&mut self.builder, 2, ScalarType::F32)?;
                let as_f32 = if self.plan.native_f16() {
                    self.builder
                        .f_convert(f32_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                } else {
                    val
                };
                let zero_f = self.types.const_f32(&mut self.builder, 0.0);
                let pair = self
                    .builder
                    .composite_construct(vec2_f32_ty, None, [as_f32, zero_f])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let packed = self.glsl_ext_inst(u32_ty, GLOp::PackHalf2x16, &[pair])?;
                self.builder
                    .bitwise_and(u32_ty, None, packed, mask16)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn load_scalar_from_u32_fn<F>(
        &mut self,
        byte_offset: Word,
        scalar: ScalarType,
        load_word: &mut F,
    ) -> Result<Word, ShaderError>
    where
        F: FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
    {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match scalar {
            ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => {
                let raw = load_word(self, byte_offset)?;
                let bit_shift = self.halfword_bit_shift(byte_offset)?;
                let shifted = self
                    .builder
                    .shift_right_logical(u32_ty, None, raw, bit_shift)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let mask16 = self.types.const_u32(&mut self.builder, 0xFFFF);
                let low16 = self
                    .builder
                    .bitwise_and(u32_ty, None, shifted, mask16)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.decode_16bit_from_u32(scalar, low16)
            }
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => {
                let raw = load_word(self, byte_offset)?;
                self.emit_bitcast_word(IrType::Scalar(ScalarType::U32), IrType::Scalar(scalar), raw)
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => {
                let lo = load_word(self, byte_offset)?;
                let c4 = self.types.const_u32(&mut self.builder, 4);
                let off_hi = self
                    .builder
                    .i_add(u32_ty, None, byte_offset, c4)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let hi = load_word(self, off_hi)?;
                if scalar == ScalarType::F64 && !self.plan.native_i64() {
                    let vec2_u32 = self
                        .types
                        .vector_ty(&mut self.builder, 2, ScalarType::U32)?;
                    let pair = self
                        .builder
                        .composite_construct(vec2_u32, None, [lo, hi])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let f64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F64);
                    return self
                        .builder
                        .bitcast(f64_ty, None, pair)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
                }
                let combined = self.pack_u32_pair_to_u64(lo, hi)?;
                if scalar == ScalarType::U64 {
                    Ok(combined)
                } else {
                    let dst_ty = self.types.scalar_ty(&mut self.builder, scalar);
                    self.builder
                        .bitcast(dst_ty, None, combined)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                }
            }
            ScalarType::Bool => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn store_scalar_to_u32_fn<FL, FS>(
        &mut self,
        byte_offset: Word,
        scalar: ScalarType,
        val: Word,
        load_word: &mut FL,
        store_word: &mut FS,
    ) -> Result<(), ShaderError>
    where
        FL: FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
        FS: FnMut(&mut Self, Word, Word) -> Result<(), ShaderError>,
    {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match scalar {
            ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => {
                let val16 = self.encode_16bit_to_u32(scalar, val)?;
                let existing = load_word(self, byte_offset)?;
                let bit_shift = self.halfword_bit_shift(byte_offset)?;
                let mask16 = self.types.const_u32(&mut self.builder, 0xFFFF);
                let lane_mask = self
                    .builder
                    .shift_left_logical(u32_ty, None, mask16, bit_shift)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let keep_mask = self
                    .builder
                    .not(u32_ty, None, lane_mask)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let cleared = self
                    .builder
                    .bitwise_and(u32_ty, None, existing, keep_mask)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let placed = self
                    .builder
                    .shift_left_logical(u32_ty, None, val16, bit_shift)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let merged = self
                    .builder
                    .bitwise_or(u32_ty, None, cleared, placed)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                store_word(self, byte_offset, merged)
            }
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => {
                let raw = self.emit_bitcast_word(
                    IrType::Scalar(scalar),
                    IrType::Scalar(ScalarType::U32),
                    val,
                )?;
                store_word(self, byte_offset, raw)
            }
            ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => {
                let (lo, hi) = if scalar == ScalarType::F64 && !self.plan.native_i64() {
                    let vec2_u32 = self
                        .types
                        .vector_ty(&mut self.builder, 2, ScalarType::U32)?;
                    let pair = self
                        .builder
                        .bitcast(vec2_u32, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let l = self
                        .builder
                        .composite_extract(u32_ty, None, pair, [0])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let h = self
                        .builder
                        .composite_extract(u32_ty, None, pair, [1])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    (l, h)
                } else {
                    let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
                    let as_u64 = if scalar == ScalarType::U64 {
                        val
                    } else {
                        self.builder
                            .bitcast(u64_ty, None, val)
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                    };
                    let l = self
                        .builder
                        .u_convert(u32_ty, None, as_u64)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let sh32 = self
                        .types
                        .const_u64(&mut self.builder, u64::from(u32::BITS));
                    let shifted = self
                        .builder
                        .shift_right_logical(u64_ty, None, as_u64, sh32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let h = self
                        .builder
                        .u_convert(u32_ty, None, shifted)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    (l, h)
                };
                store_word(self, byte_offset, lo)?;
                let c4 = self.types.const_u32(&mut self.builder, 4);
                let off_hi = self
                    .builder
                    .i_add(u32_ty, None, byte_offset, c4)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                store_word(self, off_hi, hi)
            }
            ScalarType::Bool => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    pub(crate) fn load_typed_from_u32_fn<F>(
        &mut self,
        byte_offset: Word,
        result_type: IrType,
        mut load_word: F,
    ) -> Result<Word, ShaderError>
    where
        F: FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
    {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match result_type {
            IrType::Scalar(s) => self.load_scalar_from_u32_fn(byte_offset, s, &mut load_word),
            IrType::Vector { lanes, scalar } => {
                let stride = scalar_byte_stride(scalar).map_err(|r| self.err(r))?;
                let mut elems = Vec::with_capacity(usize::from(lanes));
                for lane in 0..u32::from(lanes) {
                    let off = if lane == 0 {
                        byte_offset
                    } else {
                        let delta = self.types.const_u32(&mut self.builder, lane * stride);
                        self.builder
                            .i_add(u32_ty, None, byte_offset, delta)
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                    };
                    elems.push(self.load_scalar_from_u32_fn(off, scalar, &mut load_word)?);
                }
                let vec_ty = self.types.vector_ty(&mut self.builder, lanes, scalar)?;
                self.builder
                    .composite_construct(vec_ty, None, elems)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            IrType::Void => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    pub(crate) fn store_typed_to_u32_fn<FL, FS>(
        &mut self,
        byte_offset: Word,
        val_ty: IrType,
        val: Word,
        mut load_word: FL,
        mut store_word: FS,
    ) -> Result<(), ShaderError>
    where
        FL: FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
        FS: FnMut(&mut Self, Word, Word) -> Result<(), ShaderError>,
    {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        match val_ty {
            IrType::Scalar(s) => {
                self.store_scalar_to_u32_fn(byte_offset, s, val, &mut load_word, &mut store_word)
            }
            IrType::Vector { lanes, scalar } => {
                let stride = scalar_byte_stride(scalar).map_err(|r| self.err(r))?;
                let elem_ty = self.types.scalar_ty(&mut self.builder, scalar);
                for lane in 0..u32::from(lanes) {
                    let elem = self
                        .builder
                        .composite_extract(elem_ty, None, val, [lane])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let off = if lane == 0 {
                        byte_offset
                    } else {
                        let delta = self.types.const_u32(&mut self.builder, lane * stride);
                        self.builder
                            .i_add(u32_ty, None, byte_offset, delta)
                            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                    };
                    self.store_scalar_to_u32_fn(
                        off,
                        scalar,
                        elem,
                        &mut load_word,
                        &mut store_word,
                    )?;
                }
                Ok(())
            }
            IrType::Void => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    pub fn emit_load_root_constant(
        &mut self,
        parameter: u32,
        dword: u32,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let invalid =
            || self.err(EmissionErrorKind::InvalidRootConstantBinding { parameter, dword });
        let var = self.resources.push_constant_var.ok_or_else(invalid)?;
        let word_offset = self
            .module
            .root_argument_layout
            .resolve_push_dword(parameter, dword)
            .ok_or_else(invalid)?;
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let idx = self.types.const_u32(&mut self.builder, word_offset);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::PushConstant, u32_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [c0, idx])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let raw = self
            .builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let val = self.emit_bitcast_word(IrType::Scalar(ScalarType::U32), result_type, raw)?;
        Ok(EmittedValue::Single(val))
    }
}
