// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use spirv::Decoration;
use uvr_shader_core::{
    EmissionErrorKind, IrInst, IrModule, IrOp, IrType, PrecisionPolicy, RelaxedPrecisionMode,
    ScalarType, SelectLoweringPolicy, ShaderError, ShaderStage, ValueId,
};

use crate::emit_ops::Emitter;
use crate::policy_scan::ModuleUsage;
use crate::types::EmittedValue;

#[derive(Debug, Default)]
pub struct RelaxedPrecisionPlan {
    pub outputs: BTreeSet<u32>,
    pub values: BTreeSet<ValueId>,
}

const fn is_f32_after_lowering(ty: IrType, native_f16: bool) -> bool {
    let scalar = match ty {
        IrType::Void => return false,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => s,
    };
    matches!(scalar, ScalarType::F32) || (matches!(scalar, ScalarType::F16) && !native_f16)
}

const fn is_interface_f32(ty: IrType) -> bool {
    let scalar = match ty {
        IrType::Void => return false,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => s,
    };
    matches!(scalar, ScalarType::F32 | ScalarType::F16)
}

const fn is_relaxable_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Unary { .. }
            | IrOp::Binary { .. }
            | IrOp::Fma { .. }
            | IrOp::Select { .. }
            | IrOp::Construct { .. }
            | IrOp::Extract { .. }
            | IrOp::Insert { .. }
    )
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Packed16BitUsage {
    pub(crate) float_vectors: bool,
    pub(crate) int_vectors: bool,
}

pub(crate) fn scan_packed_16bit_vectors(module: &IrModule) -> Packed16BitUsage {
    let mut found = Packed16BitUsage::default();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let IrType::Vector { lanes, scalar } = inst.result_type
                && lanes >= 2
            {
                match scalar {
                    ScalarType::F16 => found.float_vectors = true,
                    ScalarType::I16 | ScalarType::U16 => found.int_vectors = true,
                    _ => {}
                }
            }
        }
    }
    found
}

#[derive(Clone, Copy)]
enum ValueUse {
    RelaxedOutput,
    RelaxableInst(ValueId),
    Strict,
}

fn record_inst_uses(
    inst: &IrInst,
    relaxed_outputs: &BTreeSet<u32>,
    relaxable_defs: &BTreeSet<ValueId>,
    uses: &mut BTreeMap<ValueId, Vec<ValueUse>>,
) {
    match &inst.op {
        IrOp::StoreOutput {
            location,
            value,
            predicate,
        } => {
            let kind = if relaxed_outputs.contains(location) {
                ValueUse::RelaxedOutput
            } else {
                ValueUse::Strict
            };
            uses.entry(*value).or_default().push(kind);
            if let Some(pred) = predicate {
                uses.entry(*pred).or_default().push(ValueUse::Strict);
            }
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            uses.entry(*cond).or_default().push(ValueUse::Strict);
            let branch_use = match inst.result {
                Some(def_id) if relaxable_defs.contains(&def_id) => ValueUse::RelaxableInst(def_id),
                _ => ValueUse::Strict,
            };
            uses.entry(*if_true).or_default().push(branch_use);
            uses.entry(*if_false).or_default().push(branch_use);
        }
        op => {
            let kind = match inst.result {
                Some(def_id) if relaxable_defs.contains(&def_id) => ValueUse::RelaxableInst(def_id),
                _ => ValueUse::Strict,
            };
            op.visit_uses(&mut |id| {
                uses.entry(id).or_default().push(kind);
            });
        }
    }
}

pub(crate) fn compute_relaxed_precision(
    module: &IrModule,
    usage: &ModuleUsage,
    precision: PrecisionPolicy,
    native_f16: bool,
) -> RelaxedPrecisionPlan {
    if module.stage != ShaderStage::Fragment
        || precision.relaxed_precision == RelaxedPrecisionMode::Strict
        || precision.relaxed_fragment_output_mask == 0
    {
        return RelaxedPrecisionPlan::default();
    }

    let mut outputs = BTreeSet::new();
    for (&location, &ty) in &usage.outputs {
        if location < 8
            && (precision.relaxed_fragment_output_mask & (1u8 << location)) != 0
            && is_interface_f32(ty)
        {
            outputs.extend([location]);
        }
    }
    if outputs.is_empty() {
        return RelaxedPrecisionPlan::default();
    }

    let mut relaxable_defs = BTreeSet::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && is_relaxable_op(&inst.op)
                && is_f32_after_lowering(inst.result_type, native_f16)
            {
                relaxable_defs.extend([id]);
            }
        }
    }

    let mut uses: BTreeMap<ValueId, Vec<ValueUse>> = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            record_inst_uses(inst, &outputs, &relaxable_defs, &mut uses);
        }
    }

    let mut values = BTreeSet::new();
    for (&def_id, def_uses) in &uses {
        if relaxable_defs.contains(&def_id)
            && !def_uses.is_empty()
            && def_uses
                .iter()
                .all(|u| matches!(u, ValueUse::RelaxedOutput))
        {
            values.extend([def_id]);
        }
    }

    if precision.relaxed_precision == RelaxedPrecisionMode::RegisterPressureAware {
        let mut changed = true;
        while changed {
            changed = false;
            for (&def_id, def_uses) in &uses {
                if values.contains(&def_id)
                    || !relaxable_defs.contains(&def_id)
                    || def_uses.is_empty()
                {
                    continue;
                }
                let all_relaxed = def_uses.iter().all(|u| match *u {
                    ValueUse::RelaxedOutput => true,
                    ValueUse::RelaxableInst(consumer) => values.contains(&consumer),
                    ValueUse::Strict => false,
                });
                if all_relaxed {
                    values.extend([def_id]);
                    changed = true;
                }
            }
        }
    }

    RelaxedPrecisionPlan { outputs, values }
}

impl Emitter<'_> {
    pub(crate) fn decorate_relaxed_emitted(&mut self, res_id: Option<ValueId>, val: EmittedValue) {
        if let Some(id) = res_id
            && self.plan.relaxed_values.contains(&id)
        {
            self.builder
                .decorate(val.lo(), Decoration::RelaxedPrecision, []);
            if val.is_dual() {
                self.builder
                    .decorate(val.hi(), Decoration::RelaxedPrecision, []);
            }
        }
    }

    pub(crate) fn decorate_relaxed_result(
        &mut self,
        res_id: ValueId,
        op: &IrOp,
        emitted: EmittedValue,
    ) {
        if !matches!(op, IrOp::Select { .. }) {
            self.decorate_relaxed_emitted(Some(res_id), emitted);
        }
    }

    pub(crate) fn emit_select_op(
        &mut self,
        result_id: Option<ValueId>,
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
        let emitted = if self.plan.select_lowering == SelectLoweringPolicy::StructuredBranch
            && cond_ty == IrType::Scalar(ScalarType::Bool)
            && !vc.is_dual()
            && !vt.is_dual()
            && !vf.is_dual()
        {
            let then_label = self.builder.id();
            let else_label = self.builder.id();
            let merge_label = self.builder.id();
            self.builder
                .selection_merge(merge_label, self.plan.selection_control)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            self.builder
                .branch_conditional(vc.lo(), then_label, else_label, [])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let entered_then = self
                .builder
                .begin_block(Some(then_label))
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            debug_assert_eq!(entered_then, then_label);
            self.builder
                .branch(merge_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let entered_else = self
                .builder
                .begin_block(Some(else_label))
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            debug_assert_eq!(entered_else, else_label);
            self.builder
                .branch(merge_label)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let entered_merge = self
                .builder
                .begin_block(Some(merge_label))
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            debug_assert_eq!(entered_merge, merge_label);
            self.current_label = merge_label;
            let phi = self
                .builder
                .phi(res_ty, None, [(vt.lo(), then_label), (vf.lo(), else_label)])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            EmittedValue::Single(phi)
        } else {
            self.emit_lane_3(vc, vt, vf, |this, c, t, f| {
                this.builder
                    .select(res_ty, None, c, t, f)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            })?
        };
        self.decorate_relaxed_emitted(result_id, emitted);
        Ok(emitted)
    }
}
