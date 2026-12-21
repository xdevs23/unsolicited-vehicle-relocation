// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::dr::Builder;
use spirv::{Decoration, Word};
use uvr_shader_core::{
    IrInst, IrModule, IrOp, IrType, PrecisionPolicy, RelaxedPrecisionMode, ScalarType, ShaderStage,
    ValueId,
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

const fn render_target_attachment(location: u32, dual_src_blend: bool) -> u32 {
    if dual_src_blend && location == 1 {
        0
    } else {
        location
    }
}

fn is_relaxable_pass_through(op: &IrOp, const_bools: &BTreeSet<ValueId>) -> bool {
    match op {
        IrOp::Construct { .. } | IrOp::Extract { .. } | IrOp::Insert { .. } => true,
        IrOp::Select { cond, .. } => !const_bools.contains(cond),
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum ValueUse {
    RelaxedOutput,
    Strict,
}

fn record_inst_uses(
    inst: &IrInst,
    relaxed_outputs: &BTreeSet<u32>,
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
        op => {
            op.visit_uses(&mut |id| {
                uses.entry(id).or_default().push(ValueUse::Strict);
            });
        }
    }
}

pub(crate) fn compute_relaxed_precision(
    module: &IrModule,
    usage: &ModuleUsage,
    precision: PrecisionPolicy,
    native_f16: bool,
    dual_src_blend: bool,
) -> RelaxedPrecisionPlan {
    if module.stage != ShaderStage::Fragment
        || precision.relaxed_precision == RelaxedPrecisionMode::Strict
        || precision.relaxed_fragment_output_mask == 0
    {
        return RelaxedPrecisionPlan::default();
    }

    let mut outputs = BTreeSet::new();
    for (&location, &ty) in &usage.outputs {
        let attachment = render_target_attachment(location, dual_src_blend);
        if attachment < u8::BITS
            && (precision.relaxed_fragment_output_mask & (1u8 << attachment)) != 0
            && is_interface_f32(ty)
        {
            outputs.extend([location]);
        }
    }
    if outputs.is_empty() {
        return RelaxedPrecisionPlan::default();
    }

    let mut const_bools = BTreeSet::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && matches!(inst.op, IrOp::Const { .. })
                && inst.result_type == IrType::Scalar(ScalarType::Bool)
            {
                const_bools.extend([id]);
            }
        }
    }

    let mut relaxable_defs = BTreeSet::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && is_relaxable_pass_through(&inst.op, &const_bools)
                && is_f32_after_lowering(inst.result_type, native_f16)
            {
                relaxable_defs.extend([id]);
            }
        }
    }

    let mut uses: BTreeMap<ValueId, Vec<ValueUse>> = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            record_inst_uses(inst, &outputs, &mut uses);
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

    RelaxedPrecisionPlan { outputs, values }
}

pub(crate) fn decorate_relaxed_word(builder: &mut Builder, id: Word) {
    builder.decorate(id, Decoration::RelaxedPrecision, []);
}

impl Emitter<'_> {
    pub(crate) fn decorate_relaxed_value(&mut self, res_id: ValueId, val: EmittedValue) {
        if self.plan.relaxed_values.contains(&res_id) {
            decorate_relaxed_word(&mut self.builder, val.lo());
            if val.is_dual() {
                decorate_relaxed_word(&mut self.builder, val.hi());
            }
        }
    }
}
