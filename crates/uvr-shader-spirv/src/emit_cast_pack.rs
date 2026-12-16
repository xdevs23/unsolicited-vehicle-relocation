// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError};

use crate::emit_ops::Emitter;

const fn scalar_of(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
    }
}

const fn same_shape(a: IrType, b: IrType) -> bool {
    match (a, b) {
        (IrType::Scalar(_), IrType::Scalar(_)) => true,
        (IrType::Vector { lanes: la, .. }, IrType::Vector { lanes: lb, .. }) => la == lb,
        _ => false,
    }
}

impl Emitter<'_> {
    fn unpack_int16_to_f16(&mut self, orig_src: IrType, val: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
        let vec2_f32_ty = self
            .types
            .vector_ty(&mut self.builder, 2, ScalarType::F32)?;
        let as_u32 = if self.plan.native_i16() {
            self.builder
                .u_convert(u32_ty, None, val)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        } else {
            self.ensure_u32_bits(orig_src, val)?
        };
        let unpacked = self.glsl_ext_inst(vec2_f32_ty, GLOp::UnpackHalf2x16, &[as_u32])?;
        let lo_f32 = self
            .builder
            .composite_extract(f32_ty, None, unpacked, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if self.plan.native_f16() {
            let f16_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F16);
            return self
                .builder
                .f_convert(f16_ty, None, lo_f32)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        Ok(lo_f32)
    }

    fn pack_f16_to_int16(&mut self, orig_dst: IrType, val: Word) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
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
        if self.plan.native_i16() {
            let dst_ty = self.types.ir_type(&mut self.builder, orig_dst)?;
            return if orig_dst == IrType::Scalar(ScalarType::I16) {
                self.builder.s_convert(dst_ty, None, packed)
            } else {
                self.builder.u_convert(dst_ty, None, packed)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        self.emit_convert_word(IrType::Scalar(ScalarType::U32), orig_dst, packed)
    }

    fn unpack_u32_to_vec2_int16(
        &mut self,
        orig_src: IrType,
        signed: bool,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let elem_s = if signed {
            ScalarType::I32
        } else {
            ScalarType::U32
        };
        let elem_ty = self.types.scalar_ty(&mut self.builder, elem_s);
        let vec_ty = self.types.vector_ty(&mut self.builder, 2, elem_s)?;
        let c0 = self.types.const_u32(&mut self.builder, 0);
        let c16 = self.types.const_u32(&mut self.builder, 16);
        let base = if signed {
            self.builder
                .bitcast(elem_ty, None, val)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        } else {
            self.ensure_u32_bits(orig_src, val)?
        };
        let (lo, hi) = if signed {
            let l = self
                .builder
                .bit_field_s_extract(elem_ty, None, base, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let h = self
                .builder
                .bit_field_s_extract(elem_ty, None, base, c16, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            (l, h)
        } else {
            let l = self
                .builder
                .bit_field_u_extract(elem_ty, None, base, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let h = self
                .builder
                .bit_field_u_extract(elem_ty, None, base, c16, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            (l, h)
        };
        self.builder
            .composite_construct(vec_ty, None, [lo, hi])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn pack_vec2_int16_to_u32(
        &mut self,
        signed: bool,
        orig_dst: IrType,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let elem_s = if signed {
            ScalarType::I32
        } else {
            ScalarType::U32
        };
        let elem_ty = self.types.scalar_ty(&mut self.builder, elem_s);
        let e0 = self
            .builder
            .composite_extract(elem_ty, None, val, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let e1 = self
            .builder
            .composite_extract(elem_ty, None, val, [1])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let (u0, u1) = if signed {
            let a = self
                .builder
                .bitcast(u32_ty, None, e0)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let b = self
                .builder
                .bitcast(u32_ty, None, e1)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            (a, b)
        } else {
            (e0, e1)
        };
        let mask = self.types.const_u32(&mut self.builder, 0xFFFF);
        let c16 = self.types.const_u32(&mut self.builder, 16);
        let lo = self
            .builder
            .bitwise_and(u32_ty, None, u0, mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi = self
            .builder
            .shift_left_logical(u32_ty, None, u1, c16)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let packed = self
            .builder
            .bitwise_or(u32_ty, None, lo, hi)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if orig_dst == IrType::Scalar(ScalarType::I32) {
            let i32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I32);
            return self
                .builder
                .bitcast(i32_ty, None, packed)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        Ok(packed)
    }

    fn try_emit_widened_i16_sign_bitcast(
        &mut self,
        orig_src: IrType,
        orig_dst: IrType,
        val: Word,
    ) -> Result<Option<Word>, ShaderError> {
        if self.plan.native_i16() || !same_shape(orig_src, orig_dst) {
            return Ok(None);
        }
        match (scalar_of(orig_src), scalar_of(orig_dst)) {
            (Some(ScalarType::U16), Some(ScalarType::I16)) => {
                let dst_ty = self.types.ir_type(&mut self.builder, orig_dst)?;
                let as_i32 = self
                    .builder
                    .bitcast(dst_ty, None, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let c0 = self.types.const_u32(&mut self.builder, 0);
                let c16 = self.types.const_u32(&mut self.builder, 16);
                let sext = self
                    .builder
                    .bit_field_s_extract(dst_ty, None, as_i32, c0, c16)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(Some(sext))
            }
            (Some(ScalarType::I16), Some(ScalarType::U16)) => {
                let dst_ty = self.types.ir_type(&mut self.builder, orig_dst)?;
                let as_u32 = self
                    .builder
                    .bitcast(dst_ty, None, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let mask =
                    self.types
                        .const_splat_lowered_int(&mut self.builder, orig_dst, 0xFFFF)?;
                let zext = self
                    .builder
                    .bitwise_and(dst_ty, None, as_u32, mask)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                Ok(Some(zext))
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn try_emit_widened_16bit_bitcast(
        &mut self,
        orig_src: IrType,
        orig_dst: IrType,
        val: Word,
    ) -> Result<Option<Word>, ShaderError> {
        if let Some(word) = self.try_emit_widened_i16_sign_bitcast(orig_src, orig_dst, val)? {
            return Ok(Some(word));
        }

        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let vec2_f32_ty = self
            .types
            .vector_ty(&mut self.builder, 2, ScalarType::F32)?;

        match (orig_src, orig_dst) {
            (
                IrType::Scalar(ScalarType::U16 | ScalarType::I16),
                IrType::Scalar(ScalarType::F16),
            ) if !self.plan.native_f16() || !self.plan.native_i16() => {
                Ok(Some(self.unpack_int16_to_f16(orig_src, val)?))
            }
            (
                IrType::Scalar(ScalarType::F16),
                IrType::Scalar(ScalarType::U16 | ScalarType::I16),
            ) if !self.plan.native_f16() || !self.plan.native_i16() => {
                Ok(Some(self.pack_f16_to_int16(orig_dst, val)?))
            }
            (
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
                IrType::Vector {
                    lanes: 2,
                    scalar: ScalarType::F16,
                },
            ) if !self.plan.native_f16() => {
                let as_u32 = self.ensure_u32_bits(orig_src, val)?;
                Ok(Some(self.glsl_ext_inst(
                    vec2_f32_ty,
                    GLOp::UnpackHalf2x16,
                    &[as_u32],
                )?))
            }
            (
                IrType::Vector {
                    lanes: 2,
                    scalar: ScalarType::F16,
                },
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
            ) if !self.plan.native_f16() => {
                let packed = self.glsl_ext_inst(u32_ty, GLOp::PackHalf2x16, &[val])?;
                let res = if orig_dst == IrType::Scalar(ScalarType::I32) {
                    let i32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::I32);
                    self.builder
                        .bitcast(i32_ty, None, packed)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                } else {
                    packed
                };
                Ok(Some(res))
            }
            (
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
                IrType::Vector {
                    lanes: 2,
                    scalar: ScalarType::U16 | ScalarType::I16,
                },
            ) if !self.plan.native_i16() => {
                let signed = matches!(
                    orig_dst,
                    IrType::Vector {
                        scalar: ScalarType::I16,
                        ..
                    }
                );
                Ok(Some(self.unpack_u32_to_vec2_int16(orig_src, signed, val)?))
            }
            (
                IrType::Vector {
                    lanes: 2,
                    scalar: ScalarType::U16 | ScalarType::I16,
                },
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
            ) if !self.plan.native_i16() => {
                let signed = matches!(
                    orig_src,
                    IrType::Vector {
                        scalar: ScalarType::I16,
                        ..
                    }
                );
                Ok(Some(self.pack_vec2_int16_to_u32(signed, orig_dst, val)?))
            }
            _ => Ok(None),
        }
    }

    fn ensure_u32_bits(&mut self, orig_src: IrType, val: Word) -> Result<Word, ShaderError> {
        let low = self.types.lower_type(orig_src);
        if low == IrType::Scalar(ScalarType::U32) {
            return Ok(val);
        }
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        self.builder
            .bitcast(u32_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }
}
