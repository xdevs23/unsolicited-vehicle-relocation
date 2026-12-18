// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{AtomicOp, EmissionErrorKind, ScalarType, ShaderError};

use crate::emit_ops::Emitter;

impl Emitter<'_> {
    pub(crate) fn emit_float_cas_next(
        &mut self,
        op: AtomicOp,
        cur: Word,
        val: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let cur_f = self
            .builder
            .bitcast(f32_ty, None, cur)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let val_f = self
            .builder
            .bitcast(f32_ty, None, val)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let take = if op == AtomicOp::FMax {
            self.builder.f_ord_greater_than(bool_ty, None, val_f, cur_f)
        } else {
            self.builder.f_ord_less_than(bool_ty, None, val_f, cur_f)
        }
        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let next_f = self
            .builder
            .select(f32_ty, None, take, val_f, cur_f)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .bitcast(u32_ty, None, next_f)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }
}
