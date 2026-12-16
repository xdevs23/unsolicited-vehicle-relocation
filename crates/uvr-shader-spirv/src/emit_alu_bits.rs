// SPDX-License-Identifier: MIT

use spirv::{GlslStd450Op as GLOp, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError};

use crate::emit_ops::Emitter;

const fn same_shape_u32_ir(ty: IrType) -> Option<IrType> {
    match ty {
        IrType::Scalar(_) => Some(IrType::Scalar(ScalarType::U32)),
        IrType::Vector { lanes, .. } => Some(IrType::Vector {
            lanes,
            scalar: ScalarType::U32,
        }),
        IrType::Void => None,
    }
}

impl Emitter<'_> {
    pub(crate) fn emit_clz(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        match orig_scalar {
            ScalarType::I16 | ScalarType::U16 => {
                self.emit_clz_16(result_type, orig_scalar, res_ty, val)
            }
            ScalarType::I32 | ScalarType::U32 => self.emit_clz_32(result_type, res_ty, val),
            ScalarType::I64 | ScalarType::U64 => {
                self.emit_clz_64(result_type, orig_scalar, res_ty, val)
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_clz_32(
        &mut self,
        result_type: IrType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let bool_ty = self.types.bool_ty_for(&mut self.builder, result_type)?;
        let zero = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 0)?;
        let all_ones =
            self.types
                .const_splat_lowered_int(&mut self.builder, result_type, u64::MAX)?;
        let c31 = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 31)?;
        let msb = self.glsl_ext_inst(res_ty, GLOp::FindUMsb, &[val])?;
        let clz = self
            .builder
            .i_sub(res_ty, None, c31, msb)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let is_zero = self
            .builder
            .i_equal(bool_ty, None, val, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .select(res_ty, None, is_zero, all_ones, clz)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_clz_16(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let bool_ty = self.types.bool_ty_for(&mut self.builder, result_type)?;
        if !self.plan.native_i16() {
            let mask =
                self.types
                    .const_splat_lowered_int(&mut self.builder, result_type, 0xFFFF)?;
            let low = self
                .builder
                .bitwise_and(res_ty, None, val, mask)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let zero = self
                .types
                .const_splat_lowered_int(&mut self.builder, result_type, 0)?;
            let c15 = self
                .types
                .const_splat_lowered_int(&mut self.builder, result_type, 15)?;
            let all_ones_bits = if orig_scalar == ScalarType::I16 {
                u64::MAX
            } else {
                0xFFFF
            };
            let all_ones = self.types.const_splat_lowered_int(
                &mut self.builder,
                result_type,
                all_ones_bits,
            )?;
            let msb = self.glsl_ext_inst(res_ty, GLOp::FindUMsb, &[low])?;
            let clz = self
                .builder
                .i_sub(res_ty, None, c15, msb)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let is_zero = self
                .builder
                .i_equal(bool_ty, None, low, zero)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            return self
                .builder
                .select(res_ty, None, is_zero, all_ones, clz)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }

        let Some(u32_ir) = same_shape_u32_ir(result_type) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.ir_type(&mut self.builder, u32_ir)?;
        let val32 = self
            .builder
            .u_convert(u32_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let zero = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 0)?;
        let c15 = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 15)?;
        let all_ones32 = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 0xFFFF)?;
        let msb = self.glsl_ext_inst(u32_ty, GLOp::FindUMsb, &[val32])?;
        let clz32 = self
            .builder
            .i_sub(u32_ty, None, c15, msb)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let is_zero = self
            .builder
            .i_equal(bool_ty, None, val32, zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let res32 = self
            .builder
            .select(u32_ty, None, is_zero, all_ones32, clz32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if orig_scalar == ScalarType::I16 {
            self.builder.s_convert(res_ty, None, res32)
        } else {
            self.builder.u_convert(res_ty, None, res32)
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn emit_clz_64(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let Some(u32_ir) = same_shape_u32_ir(result_type) else {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        };
        let u32_ty = self.types.ir_type(&mut self.builder, u32_ir)?;
        let bool_ty = self.types.bool_ty_for(&mut self.builder, result_type)?;
        let sh32 = self.types.const_splat_lowered_int(
            &mut self.builder,
            result_type,
            u64::from(u32::BITS),
        )?;
        let hi64 = self
            .builder
            .shift_right_logical(res_ty, None, val, sh32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi32 = self
            .builder
            .u_convert(u32_ty, None, hi64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo32 = self
            .builder
            .u_convert(u32_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let zero32 = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 0)?;
        let c31 = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 31)?;
        let c63 = self
            .types
            .const_splat_lowered_int(&mut self.builder, u32_ir, 63)?;
        let hi_msb = self.glsl_ext_inst(u32_ty, GLOp::FindUMsb, &[hi32])?;
        let lo_msb = self.glsl_ext_inst(u32_ty, GLOp::FindUMsb, &[lo32])?;
        let hi_clz = self
            .builder
            .i_sub(u32_ty, None, c31, hi_msb)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo_clz = self
            .builder
            .i_sub(u32_ty, None, c63, lo_msb)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi_zero = self
            .builder
            .i_equal(bool_ty, None, hi32, zero32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo_zero = self
            .builder
            .i_equal(bool_ty, None, lo32, zero32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let both_zero = self
            .builder
            .logical_and(bool_ty, None, hi_zero, lo_zero)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let nz_clz32 = self
            .builder
            .select(u32_ty, None, hi_zero, lo_clz, hi_clz)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let nz_clz64 = if orig_scalar == ScalarType::I64 {
            self.builder.s_convert(res_ty, None, nz_clz32)
        } else {
            self.builder.u_convert(res_ty, None, nz_clz32)
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let all_ones64 =
            self.types
                .const_splat_lowered_int(&mut self.builder, result_type, u64::MAX)?;
        self.builder
            .select(res_ty, None, both_zero, all_ones64, nz_clz64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn emit_widened_i16_not(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let inv = self
            .builder
            .not(res_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if orig_scalar == ScalarType::I16 {
            let c0 = self.types.const_u32(&mut self.builder, 0);
            let c16 = self.types.const_u32(&mut self.builder, 16);
            return self
                .builder
                .bit_field_s_extract(res_ty, None, inv, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        let mask = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 0xFFFF)?;
        self.builder
            .bitwise_and(res_ty, None, inv, mask)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn emit_widened_i16_bit_reverse(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let rev = self
            .builder
            .bit_reverse(res_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let sh16 = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 16)?;
        let shifted = self
            .builder
            .shift_right_logical(res_ty, None, rev, sh16)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if orig_scalar == ScalarType::I16 {
            let c0 = self.types.const_u32(&mut self.builder, 0);
            let c16 = self.types.const_u32(&mut self.builder, 16);
            return self
                .builder
                .bit_field_s_extract(res_ty, None, shifted, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        Ok(shifted)
    }

    pub(crate) fn emit_widened_i16_shr_logical(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let mask16 = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 0xFFFF)?;
        let mask15 = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 15)?;
        let a = self
            .builder
            .bitwise_and(res_ty, None, lhs, mask16)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let b = self
            .builder
            .bitwise_and(res_ty, None, rhs, mask15)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let shifted = self
            .builder
            .shift_right_logical(res_ty, None, a, b)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if orig_scalar == ScalarType::I16 {
            let c0 = self.types.const_u32(&mut self.builder, 0);
            let c16 = self.types.const_u32(&mut self.builder, 16);
            return self
                .builder
                .bit_field_s_extract(res_ty, None, shifted, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed));
        }
        Ok(shifted)
    }

    pub(crate) fn emit_widened_i16_mul_high(
        &mut self,
        result_type: IrType,
        orig_scalar: ScalarType,
        res_ty: Word,
        lhs: Word,
        rhs: Word,
    ) -> Result<Word, ShaderError> {
        let sh16 = self
            .types
            .const_splat_lowered_int(&mut self.builder, result_type, 16)?;
        if orig_scalar == ScalarType::I16 {
            let c0 = self.types.const_u32(&mut self.builder, 0);
            let c16 = self.types.const_u32(&mut self.builder, 16);
            let a = self
                .builder
                .bit_field_s_extract(res_ty, None, lhs, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let b = self
                .builder
                .bit_field_s_extract(res_ty, None, rhs, c0, c16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let prod = self
                .builder
                .i_mul(res_ty, None, a, b)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder
                .shift_right_arithmetic(res_ty, None, prod, sh16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        } else {
            let mask =
                self.types
                    .const_splat_lowered_int(&mut self.builder, result_type, 0xFFFF)?;
            let a = self
                .builder
                .bitwise_and(res_ty, None, lhs, mask)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let b = self
                .builder
                .bitwise_and(res_ty, None, rhs, mask)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let prod = self
                .builder
                .i_mul(res_ty, None, a, b)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder
                .shift_right_logical(res_ty, None, prod, sh16)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
        }
    }
}
