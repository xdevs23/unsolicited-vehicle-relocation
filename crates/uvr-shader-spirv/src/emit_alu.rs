// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{
    BinaryOp, ComparePredicate, EmissionErrorKind, IrType, ScalarType, ShaderError, UnaryOp,
};

use crate::emit_ops::Emitter;

const fn ir_scalar(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
        IrType::Void => None,
    }
}

impl Emitter<'_> {
    pub fn emit_unary_word(
        &mut self,
        op: UnaryOp,
        result_type: IrType,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let Some(orig_scalar) = ir_scalar(result_type) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let lowered = self.types.lower_type(result_type);
        let Some(scalar) = ir_scalar(lowered) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let is_float = matches!(scalar, ScalarType::F16 | ScalarType::F32 | ScalarType::F64);
        let is_signed = matches!(scalar, ScalarType::I16 | ScalarType::I32 | ScalarType::I64);
        let widened_i16 =
            !self.plan.native_i16() && matches!(orig_scalar, ScalarType::I16 | ScalarType::U16);
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;

        match op {
            UnaryOp::Neg => if is_float {
                self.builder.f_negate(res_ty, None, val)
            } else {
                self.builder.s_negate(res_ty, None, val)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            UnaryOp::Abs => {
                let gl_op = if is_float { GLOp::FAbs } else { GLOp::SAbs };
                self.glsl_ext_inst(res_ty, gl_op, &[val])
            }
            UnaryOp::Not => {
                if scalar == ScalarType::Bool {
                    self.builder
                        .logical_not(res_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                } else if widened_i16 {
                    self.emit_widened_i16_not(result_type, orig_scalar, res_ty, val)
                } else {
                    self.builder
                        .not(res_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                }
            }
            UnaryOp::Sqrt => self.glsl_ext_inst(res_ty, GLOp::Sqrt, &[val]),
            UnaryOp::Rsq => self.glsl_ext_inst(res_ty, GLOp::InverseSqrt, &[val]),
            UnaryOp::Rcp => {
                let one = self.types.const_float_one(&mut self.builder, result_type)?;
                self.builder
                    .f_div(res_ty, None, one, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            UnaryOp::Exp2 => self.glsl_ext_inst(res_ty, GLOp::Exp2, &[val]),
            UnaryOp::Log2 => self.glsl_ext_inst(res_ty, GLOp::Log2, &[val]),
            UnaryOp::Sin => self.glsl_ext_inst(res_ty, GLOp::Sin, &[val]),
            UnaryOp::Cos => self.glsl_ext_inst(res_ty, GLOp::Cos, &[val]),
            UnaryOp::Floor => self.glsl_ext_inst(res_ty, GLOp::Floor, &[val]),
            UnaryOp::Ceil => self.glsl_ext_inst(res_ty, GLOp::Ceil, &[val]),
            UnaryOp::Trunc => self.glsl_ext_inst(res_ty, GLOp::Trunc, &[val]),
            UnaryOp::Fract => self.glsl_ext_inst(res_ty, GLOp::Fract, &[val]),
            UnaryOp::RoundEven => self.glsl_ext_inst(res_ty, GLOp::RoundEven, &[val]),
            UnaryOp::BitCount => self
                .builder
                .bit_count(res_ty, None, val)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            UnaryOp::BitReverse => {
                if widened_i16 {
                    self.emit_widened_i16_bit_reverse(result_type, orig_scalar, res_ty, val)
                } else {
                    self.builder
                        .bit_reverse(res_ty, None, val)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
                }
            }
            UnaryOp::FindLsb => self.glsl_ext_inst(res_ty, GLOp::FindILsb, &[val]),
            UnaryOp::FindMsb => {
                let gl_op = if is_signed {
                    GLOp::FindSMsb
                } else {
                    GLOp::FindUMsb
                };
                self.glsl_ext_inst(res_ty, gl_op, &[val])
            }
            UnaryOp::Clz => self.emit_clz(result_type, orig_scalar, res_ty, val),
            UnaryOp::Saturate => {
                let zero = self
                    .types
                    .const_float_zero(&mut self.builder, result_type)?;
                let one = self.types.const_float_one(&mut self.builder, result_type)?;
                self.glsl_ext_inst(res_ty, GLOp::FClamp, &[val, zero, one])
            }
        }
    }

    fn emit_mul_legacy(
        &mut self,
        result_type: IrType,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let zero = self
            .types
            .const_float_zero(&mut self.builder, result_type)?;
        let bool_ty = self.types.bool_ty_for(&mut self.builder, result_type)?;
        let lz = self
            .builder
            .f_ord_equal(bool_ty, None, lhs, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let rz = self
            .builder
            .f_ord_equal(bool_ty, None, rhs, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let either = self
            .builder
            .logical_or(bool_ty, None, lz, rz)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let prod = self
            .builder
            .f_mul(res_ty, None, lhs, rhs)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .select(res_ty, None, either, zero, prod)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_bitwise_binary(
        &mut self,
        op: BinaryOp,
        result_type: IrType,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let Some(orig_scalar) = ir_scalar(result_type) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let Some(scalar) = ir_scalar(self.types.lower_type(result_type)) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let widened_i16 =
            !self.plan.native_i16() && matches!(orig_scalar, ScalarType::I16 | ScalarType::U16);
        match op {
            BinaryOp::BitAnd => {
                if scalar == ScalarType::Bool {
                    self.builder.logical_and(res_ty, None, lhs, rhs)
                } else {
                    self.builder.bitwise_and(res_ty, None, lhs, rhs)
                }
            }
            BinaryOp::BitOr => {
                if scalar == ScalarType::Bool {
                    self.builder.logical_or(res_ty, None, lhs, rhs)
                } else {
                    self.builder.bitwise_or(res_ty, None, lhs, rhs)
                }
            }
            BinaryOp::BitXor => {
                if scalar == ScalarType::Bool {
                    self.builder.logical_not_equal(res_ty, None, lhs, rhs)
                } else {
                    self.builder.bitwise_xor(res_ty, None, lhs, rhs)
                }
            }
            BinaryOp::Shl => self.builder.shift_left_logical(res_ty, None, lhs, rhs),
            BinaryOp::ShrLogical => {
                if widened_i16 {
                    return self.emit_widened_i16_shr_logical(
                        result_type,
                        orig_scalar,
                        res_ty,
                        lhs,
                        rhs,
                    );
                }
                self.builder.shift_right_logical(res_ty, None, lhs, rhs)
            }
            BinaryOp::ShrArith => self.builder.shift_right_arithmetic(res_ty, None, lhs, rhs),
            _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_binary_word(
        &mut self,
        op: BinaryOp,
        result_type: IrType,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let Some(orig_scalar) = ir_scalar(result_type) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let lowered = self.types.lower_type(result_type);
        let Some(scalar) = ir_scalar(lowered) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let is_float = matches!(scalar, ScalarType::F16 | ScalarType::F32 | ScalarType::F64);
        let is_signed = matches!(scalar, ScalarType::I16 | ScalarType::I32 | ScalarType::I64);
        let widened_i16 =
            !self.plan.native_i16() && matches!(orig_scalar, ScalarType::I16 | ScalarType::U16);
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;

        match op {
            BinaryOp::Add => if is_float {
                self.builder.f_add(res_ty, None, lhs, rhs)
            } else {
                self.builder.i_add(res_ty, None, lhs, rhs)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            BinaryOp::Sub => if is_float {
                self.builder.f_sub(res_ty, None, lhs, rhs)
            } else {
                self.builder.i_sub(res_ty, None, lhs, rhs)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            BinaryOp::Mul => if is_float {
                self.builder.f_mul(res_ty, None, lhs, rhs)
            } else {
                self.builder.i_mul(res_ty, None, lhs, rhs)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            BinaryOp::MulLegacy => self.emit_mul_legacy(result_type, res_ty, lhs, rhs),
            BinaryOp::MulHigh => {
                if widened_i16 {
                    return self.emit_widened_i16_mul_high(
                        result_type,
                        orig_scalar,
                        res_ty,
                        lhs,
                        rhs,
                    );
                }
                let pair_ty = self.types.mul_extended_struct_ty(&mut self.builder, scalar);
                let pair = if is_signed {
                    self.builder.s_mul_extended(pair_ty, None, lhs, rhs)
                } else {
                    self.builder.u_mul_extended(pair_ty, None, lhs, rhs)
                }
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .composite_extract(res_ty, None, pair, [1])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            BinaryOp::Div => if is_float {
                self.builder.f_div(res_ty, None, lhs, rhs)
            } else if is_signed {
                self.builder.s_div(res_ty, None, lhs, rhs)
            } else {
                self.builder.u_div(res_ty, None, lhs, rhs)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            BinaryOp::Rem => if is_float {
                self.builder.f_rem(res_ty, None, lhs, rhs)
            } else if is_signed {
                self.builder.s_rem(res_ty, None, lhs, rhs)
            } else {
                self.builder.u_mod(res_ty, None, lhs, rhs)
            }
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
            BinaryOp::Min => {
                let gl_op = if is_float {
                    GLOp::FMin
                } else if is_signed {
                    GLOp::SMin
                } else {
                    GLOp::UMin
                };
                self.glsl_ext_inst(res_ty, gl_op, &[lhs, rhs])
            }
            BinaryOp::Max => {
                let gl_op = if is_float {
                    GLOp::FMax
                } else if is_signed {
                    GLOp::SMax
                } else {
                    GLOp::UMax
                };
                self.glsl_ext_inst(res_ty, gl_op, &[lhs, rhs])
            }
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::ShrLogical
            | BinaryOp::ShrArith => self.emit_bitwise_binary(op, result_type, res_ty, lhs, rhs),
        }
    }

    fn emit_float_compare(
        &mut self,
        pred: ComparePredicate,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        match pred {
            ComparePredicate::Eq | ComparePredicate::OrderedEq => {
                self.builder.f_ord_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Ne | ComparePredicate::OrderedNe => {
                self.builder.f_ord_not_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Lt | ComparePredicate::OrderedLt => {
                self.builder.f_ord_less_than(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Le | ComparePredicate::OrderedLe => {
                self.builder.f_ord_less_than_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Gt | ComparePredicate::OrderedGt => {
                self.builder.f_ord_greater_than(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Ge | ComparePredicate::OrderedGe => self
                .builder
                .f_ord_greater_than_equal(res_ty, None, lhs, rhs),
            ComparePredicate::UnorderedEq => self.builder.f_unord_equal(res_ty, None, lhs, rhs),
            ComparePredicate::UnorderedNe => self.builder.f_unord_not_equal(res_ty, None, lhs, rhs),
            ComparePredicate::UnorderedLt => self.builder.f_unord_less_than(res_ty, None, lhs, rhs),
            ComparePredicate::UnorderedLe => {
                self.builder.f_unord_less_than_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::UnorderedGt => {
                self.builder.f_unord_greater_than(res_ty, None, lhs, rhs)
            }
            ComparePredicate::UnorderedGe => self
                .builder
                .f_unord_greater_than_equal(res_ty, None, lhs, rhs),
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_int_compare(
        &mut self,
        pred: ComparePredicate,
        signed: bool,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        match pred {
            ComparePredicate::Eq | ComparePredicate::OrderedEq | ComparePredicate::UnorderedEq => {
                self.builder.i_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Ne | ComparePredicate::OrderedNe | ComparePredicate::UnorderedNe => {
                self.builder.i_not_equal(res_ty, None, lhs, rhs)
            }
            ComparePredicate::Lt | ComparePredicate::OrderedLt | ComparePredicate::UnorderedLt => {
                if signed {
                    self.builder.s_less_than(res_ty, None, lhs, rhs)
                } else {
                    self.builder.u_less_than(res_ty, None, lhs, rhs)
                }
            }
            ComparePredicate::Le | ComparePredicate::OrderedLe | ComparePredicate::UnorderedLe => {
                if signed {
                    self.builder.s_less_than_equal(res_ty, None, lhs, rhs)
                } else {
                    self.builder.u_less_than_equal(res_ty, None, lhs, rhs)
                }
            }
            ComparePredicate::Gt | ComparePredicate::OrderedGt | ComparePredicate::UnorderedGt => {
                if signed {
                    self.builder.s_greater_than(res_ty, None, lhs, rhs)
                } else {
                    self.builder.u_greater_than(res_ty, None, lhs, rhs)
                }
            }
            ComparePredicate::Ge | ComparePredicate::OrderedGe | ComparePredicate::UnorderedGe => {
                if signed {
                    self.builder.s_greater_than_equal(res_ty, None, lhs, rhs)
                } else {
                    self.builder.u_greater_than_equal(res_ty, None, lhs, rhs)
                }
            }
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_compare_word(
        &mut self,
        pred: ComparePredicate,
        lhs_ty: IrType,
        result_type: IrType,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let lowered = self.types.lower_type(lhs_ty);
        let Some(scalar) = ir_scalar(lowered) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        match scalar {
            ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => {
                self.emit_float_compare(pred, res_ty, lhs, rhs)
            }
            ScalarType::Bool => match pred {
                ComparePredicate::Eq
                | ComparePredicate::OrderedEq
                | ComparePredicate::UnorderedEq => self
                    .builder
                    .logical_equal(res_ty, None, lhs, rhs)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
                ComparePredicate::Ne
                | ComparePredicate::OrderedNe
                | ComparePredicate::UnorderedNe => self
                    .builder
                    .logical_not_equal(res_ty, None, lhs, rhs)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
                _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
            },
            ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
                self.emit_int_compare(pred, true, res_ty, lhs, rhs)
            }
            ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => {
                self.emit_int_compare(pred, false, res_ty, lhs, rhs)
            }
        }
    }
}
