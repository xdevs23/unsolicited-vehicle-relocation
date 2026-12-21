// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError};

use crate::emit_ops::Emitter;

const fn scalar_of(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
    }
}

pub(crate) const fn is_float(s: ScalarType) -> bool {
    matches!(s, ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
}

const fn is_signed_int(s: ScalarType) -> bool {
    matches!(s, ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
}

const fn is_unsigned_int(s: ScalarType) -> bool {
    matches!(s, ScalarType::U16 | ScalarType::U32 | ScalarType::U64)
}

pub(crate) const fn bit_width(s: ScalarType) -> u32 {
    match s {
        ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => 16,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 32,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 64,
    }
}

impl Emitter<'_> {
    fn normalize_widened_i16(&mut self, orig_ty: IrType, val: Word) -> Result<Word, ShaderError> {
        if self.plan.native_i16() {
            return Ok(val);
        }
        let Some(orig_s) = scalar_of(orig_ty) else {
            return Ok(val);
        };
        let res_ty = self.types.ir_type(&mut self.builder, orig_ty)?;
        match orig_s {
            ScalarType::I16 => {
                let c0 = self.types.const_u32(&mut self.builder, 0);
                let c16 = self.types.const_u32(&mut self.builder, 16);
                self.builder
                    .bit_field_s_extract(res_ty, None, val, c0, c16)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            ScalarType::U16 => {
                let mask =
                    self.types
                        .const_splat_lowered_int(&mut self.builder, orig_ty, 0xFFFF)?;
                self.builder
                    .bitwise_and(res_ty, None, val, mask)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            _ => Ok(val),
        }
    }

    pub fn emit_convert_word(
        &mut self,
        orig_src: IrType,
        orig_dst: IrType,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let Some(orig_src_s) = scalar_of(orig_src) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let Some(orig_dst_s) = scalar_of(orig_dst) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };

        let norm_val = self.normalize_widened_i16(orig_src, val)?;
        let low_src = self.types.lower_type(orig_src);
        let low_dst = self.types.lower_type(orig_dst);
        let dst_ty = self.types.ir_type(&mut self.builder, orig_dst)?;

        let converted = if low_src == low_dst {
            norm_val
        } else {
            let Some(src_s) = scalar_of(low_src) else {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            };
            let Some(dst_s) = scalar_of(low_dst) else {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            };
            if is_float(src_s) && is_float(dst_s) {
                self.builder
                    .f_convert(dst_ty, None, norm_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else if is_float(src_s) && is_signed_int(dst_s) {
                self.builder
                    .convert_f_to_s(dst_ty, None, norm_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else if is_float(src_s) && is_unsigned_int(dst_s) {
                self.builder
                    .convert_f_to_u(dst_ty, None, norm_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else if is_signed_int(src_s) && is_float(dst_s) {
                self.builder
                    .convert_s_to_f(dst_ty, None, norm_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else if is_unsigned_int(src_s) && is_float(dst_s) {
                self.builder
                    .convert_u_to_f(dst_ty, None, norm_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else if (is_signed_int(src_s) || is_unsigned_int(src_s))
                && (is_signed_int(dst_s) || is_unsigned_int(dst_s))
            {
                self.emit_int_width_convert(src_s, dst_s, low_dst, dst_ty, norm_val)?
            } else {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            }
        };

        if !self.plan.native_f16() && orig_dst_s == ScalarType::F16 && orig_src_s != ScalarType::F16
        {
            return self
                .builder
                .quantize_to_f16(dst_ty, None, converted)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        if !self.plan.native_i16()
            && matches!(orig_dst_s, ScalarType::I16 | ScalarType::U16)
            && orig_src_s != orig_dst_s
        {
            return self.normalize_widened_i16(orig_dst, converted);
        }
        Ok(converted)
    }

    fn emit_int_width_convert(
        &mut self,
        src_s: ScalarType,
        dst_s: ScalarType,
        low_dst: IrType,
        dst_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let id = if bit_width(src_s) == bit_width(dst_s) {
            self.builder.bitcast(dst_ty, None, val)
        } else if is_signed_int(src_s) && is_signed_int(dst_s) {
            self.builder.s_convert(dst_ty, None, val)
        } else if is_unsigned_int(src_s) && is_unsigned_int(dst_s) {
            self.builder.u_convert(dst_ty, None, val)
        } else if is_signed_int(src_s) {
            let mid_s = match bit_width(dst_s) {
                16 => ScalarType::I16,
                64 => ScalarType::I64,
                _ => ScalarType::I32,
            };
            let mid_ir = match low_dst {
                IrType::Vector { lanes, .. } => IrType::Vector {
                    lanes,
                    scalar: mid_s,
                },
                _ => IrType::Scalar(mid_s),
            };
            let mid_ty = self.types.ir_type(&mut self.builder, mid_ir)?;
            let mid = self
                .builder
                .s_convert(mid_ty, None, val)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder.bitcast(dst_ty, None, mid)
        } else {
            let mid_s = match bit_width(dst_s) {
                16 => ScalarType::U16,
                64 => ScalarType::U64,
                _ => ScalarType::U32,
            };
            let mid_ir = match low_dst {
                IrType::Vector { lanes, .. } => IrType::Vector {
                    lanes,
                    scalar: mid_s,
                },
                _ => IrType::Scalar(mid_s),
            };
            let mid_ty = self.types.ir_type(&mut self.builder, mid_ir)?;
            let mid = self
                .builder
                .u_convert(mid_ty, None, val)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder.bitcast(dst_ty, None, mid)
        };
        id.map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_bitcast_word(
        &mut self,
        orig_src: IrType,
        orig_dst: IrType,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let low_src = self.types.lower_type(orig_src);
        let low_dst = self.types.lower_type(orig_dst);

        if let Some(handled) = self.try_emit_widened_16bit_bitcast(orig_src, orig_dst, val)? {
            return Ok(handled);
        }

        if low_src == low_dst {
            return Ok(val);
        }
        let dst_ty = self.types.ir_type(&mut self.builder, orig_dst)?;
        self.builder
            .bitcast(dst_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }
}
