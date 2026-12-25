// SPDX-License-Identifier: MIT

use spirv::{LoopControl, MemorySemantics, Scope, Word};
use uvr_shader_core::{AtomicOp, EmissionErrorKind, IrType, ScalarType, ShaderError};

use crate::coherent_memory::AtomicSemantics;
use crate::emit_ops::Emitter;

impl Emitter<'_> {
    pub(crate) fn emit_cas_loop_next(
        &mut self,
        op: AtomicOp,
        cur: Word,
        val: Word,
        scalar: ScalarType,
    ) -> Result<Word, ShaderError> {
        let elem_ty = self.types.scalar_ty(&mut self.builder, scalar);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let zero = self.types.const_scalar(&mut self.builder, scalar, 0);
        let one = self.types.const_scalar(&mut self.builder, scalar, 1);
        match op {
            AtomicOp::CSub => {
                let ge = self
                    .builder
                    .u_greater_than_equal(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let diff = self
                    .builder
                    .i_sub(elem_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(elem_ty, None, ge, diff, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            AtomicOp::IncWrap => {
                let ge = self
                    .builder
                    .u_greater_than_equal(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let inc = self
                    .builder
                    .i_add(elem_ty, None, cur, one)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(elem_ty, None, ge, zero, inc)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            AtomicOp::DecWrap => {
                let is_zero = self
                    .builder
                    .i_equal(bool_ty, None, cur, zero)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let gt_val = self
                    .builder
                    .u_greater_than(bool_ty, None, cur, val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let wrap = self
                    .builder
                    .logical_or(bool_ty, None, is_zero, gt_val)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let dec = self
                    .builder
                    .i_sub(elem_ty, None, cur, one)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .select(elem_ty, None, wrap, val, dec)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            AtomicOp::FMin | AtomicOp::FMax if scalar == ScalarType::U32 => {
                self.emit_float_cas_next(op, cur, val)
            }
            _ => Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        }
    }

    fn emit_cas_loop_observed(
        &mut self,
        ptr: Word,
        scope_id: Word,
        semantics: AtomicSemantics,
        scalar: ScalarType,
        mut compute_next: impl FnMut(&mut Self, Word) -> Result<Word, ShaderError>,
        observed_out: Option<&mut Word>,
    ) -> Result<(), ShaderError> {
        let elem_ty = self.types.scalar_ty(&mut self.builder, scalar);
        let bool_ty = self.types.scalar_ty(&mut self.builder, ScalarType::Bool);
        let relaxed = self
            .types
            .memory_semantics_const(&mut self.builder, MemorySemantics::RELAXED);
        let equal = self
            .types
            .memory_semantics_const(&mut self.builder, semantics.on_write);
        let unequal = self
            .types
            .memory_semantics_const(&mut self.builder, semantics.on_failed_exchange);
        let pre_label = self.current_label;
        let init = self
            .builder
            .atomic_load(elem_ty, None, ptr, scope_id, relaxed)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let head_label = self.builder.id();
        let body_label = self.builder.id();
        let cont_label = self.builder.id();
        let merge_label = self.builder.id();
        let observed_id = self.builder.id();
        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(head_label)?;
        let cur = self
            .builder
            .phi(
                elem_ty,
                None,
                [(init, pre_label), (observed_id, cont_label)],
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .loop_merge(merge_label, cont_label, LoopControl::NONE, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch(body_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(body_label)?;
        let next = compute_next(self, cur)?;
        let observed = self
            .builder
            .atomic_compare_exchange(
                elem_ty,
                Some(observed_id),
                ptr,
                scope_id,
                equal,
                unequal,
                next,
                cur,
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        debug_assert_eq!(observed, observed_id);
        let done = self
            .builder
            .i_equal(bool_ty, None, observed, cur)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        self.builder
            .branch_conditional(done, merge_label, cont_label, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(cont_label)?;
        self.builder
            .branch(head_label)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        self.begin_atomic_block(merge_label)?;
        if let Some(slot) = observed_out {
            *slot = observed;
        }
        Ok(())
    }

    pub(crate) fn emit_cas_loop_atomic(
        &mut self,
        op: AtomicOp,
        ptr: Word,
        scope_id: Word,
        semantics: AtomicSemantics,
        val: Word,
        scalar: ScalarType,
    ) -> Result<Word, ShaderError> {
        let mut observed = 0;
        self.emit_cas_loop_observed(
            ptr,
            scope_id,
            semantics,
            scalar,
            |this, cur| this.emit_cas_loop_next(op, cur, val, scalar),
            Some(&mut observed),
        )?;
        Ok(observed)
    }

    pub(crate) fn emit_masked_cas_store(
        &mut self,
        ptr: Word,
        clear_mask: Word,
        placed: Word,
    ) -> Result<(), ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let scope = self.types.scope_const(&mut self.builder, Scope::Device);
        self.emit_cas_loop_observed(
            ptr,
            scope,
            AtomicSemantics::RELAXED,
            ScalarType::U32,
            |this, cur| {
                let kept = this
                    .builder
                    .bitwise_and(u32_ty, None, cur, clear_mask)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.builder
                    .bitwise_or(u32_ty, None, kept, placed)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            },
            None,
        )
    }

    pub(crate) fn bitcast_atomic_lane(
        &mut self,
        src_ty: IrType,
        dst_ty: IrType,
        word: Word,
    ) -> Result<Word, ShaderError> {
        if src_ty == dst_ty {
            return Ok(word);
        }
        let same_width = matches!(
            (src_ty, dst_ty),
            (
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
            ) | (
                IrType::Scalar(ScalarType::U64 | ScalarType::I64),
                IrType::Scalar(ScalarType::U64 | ScalarType::I64),
            )
        );
        if !same_width {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let spv_ty = self.types.ir_type(&mut self.builder, dst_ty)?;
        self.builder
            .bitcast(spv_ty, None, word)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }
}
