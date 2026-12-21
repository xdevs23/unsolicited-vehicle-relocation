// SPDX-License-Identifier: MIT

use spirv::{SelectionControl, Word};
use uvr_shader_core::{
    EmissionErrorKind, IrType, ScalarType, SelectLoweringPolicy, ShaderError, ValueId,
};

use crate::emit_ops::Emitter;
use crate::types::EmittedValue;

impl Emitter<'_> {
    pub(crate) fn begin_labeled_block(&mut self, label: Word) -> Result<(), ShaderError> {
        let entered = self
            .builder
            .begin_block(Some(label))
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if entered != label {
            return Err(self.err(EmissionErrorKind::BuilderFailed));
        }
        self.current_label = label;
        Ok(())
    }

    pub(crate) fn emit_select_op(
        &mut self,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (cond_ty, vc) = self.lookup(cond)?;
        let (_, vt) = self.lookup(if_true)?;
        let (_, vf) = self.lookup(if_false)?;
        if !vc.is_dual() {
            if self.types.is_const_bool(vc.lo(), true) {
                return Ok(vt);
            }
            if self.types.is_const_bool(vc.lo(), false) {
                return Ok(vf);
            }
        }
        let res_ty = self.types.ir_type(&mut self.builder, result_type)?;
        if self.plan.select_lowering == SelectLoweringPolicy::StructuredBranch
            && cond_ty == IrType::Scalar(ScalarType::Bool)
            && !vc.is_dual()
            && !vt.is_dual()
            && !vf.is_dual()
        {
            let then_label = self.builder.id();
            let else_label = self.builder.id();
            let merge_label = self.builder.id();
            let selection_control = if self.plan.selection_control == SelectionControl::FLATTEN {
                SelectionControl::NONE
            } else {
                self.plan.selection_control
            };
            self.builder
                .selection_merge(merge_label, selection_control)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder
                .branch_conditional(vc.lo(), then_label, else_label, [])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.begin_labeled_block(then_label)?;
            self.builder
                .branch(merge_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.begin_labeled_block(else_label)?;
            self.builder
                .branch(merge_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.begin_labeled_block(merge_label)?;
            let phi = self
                .builder
                .phi(res_ty, None, [(vt.lo(), then_label), (vf.lo(), else_label)])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            Ok(EmittedValue::Single(phi))
        } else {
            self.emit_lane_3(vc, vt, vf, |this, c, t, f| {
                this.builder
                    .select(res_ty, None, c, t, f)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            })
        }
    }
}
