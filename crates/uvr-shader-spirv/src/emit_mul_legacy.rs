// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{EmissionErrorKind, IrType, ShaderError};

use crate::emit_ops::Emitter;

impl Emitter<'_> {
    fn emit_operands_include_zero(
        &mut self,
        result_type: IrType,
        operands: &[Word],
        zero: Word,
    ) -> Result<Option<Word>, ShaderError> {
        let bool_ty = self.types.bool_ty_for(&mut self.builder, result_type)?;
        let mut any_zero = None;
        for &operand in operands {
            if self.types.is_nonzero_float_const(operand) {
                continue;
            }
            let is_zero = self
                .builder
                .f_ord_equal(bool_ty, None, operand, zero)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            any_zero = Some(match any_zero {
                None => is_zero,
                Some(prior) => self
                    .builder
                    .logical_or(bool_ty, None, prior, is_zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
            });
        }
        Ok(any_zero)
    }

    pub(crate) fn emit_mul_legacy(
        &mut self,
        result_type: IrType,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let zero = self
            .types
            .const_float_zero(&mut self.builder, result_type)?;
        let distinct_operands: &[Word] = if lhs == rhs { &[lhs] } else { &[lhs, rhs] };
        let any_zero = self.emit_operands_include_zero(result_type, distinct_operands, zero)?;
        let product = self
            .builder
            .f_mul(res_ty, None, lhs, rhs)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        match any_zero {
            None => Ok(product),
            Some(any_zero) => self
                .builder
                .select(res_ty, None, any_zero, zero, product)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed)),
        }
    }
}
