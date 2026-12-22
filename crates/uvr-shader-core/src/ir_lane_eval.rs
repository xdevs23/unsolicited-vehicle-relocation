// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use crate::ir::{BuiltInKind, IrInst, IrModule, IrOp, SubgroupOp, ValueId};
use crate::ir_const_eval::{ConstValue, eval_const_op};

const MAX_LANE_EXPR_DEPTH: usize = 64;

pub(crate) struct LaneEvaluator<'a> {
    defs: BTreeMap<ValueId, &'a IrInst>,
    known: HashMap<(ValueId, u32), Option<ConstValue>>,
}

impl<'a> LaneEvaluator<'a> {
    pub(crate) fn new(module: &'a IrModule) -> Self {
        let defs = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| inst.result.map(|id| (id, inst)))
            .collect();
        Self {
            defs,
            known: HashMap::new(),
        }
    }

    pub(crate) fn def(&self, value: ValueId) -> Option<&'a IrInst> {
        self.defs.get(&value).copied()
    }

    pub(crate) fn eval(&mut self, value: ValueId, lane: u32) -> Option<ConstValue> {
        self.eval_at_depth(value, lane, 0)
    }

    fn eval_at_depth(&mut self, value: ValueId, lane: u32, depth: usize) -> Option<ConstValue> {
        if let Some(&known) = self.known.get(&(value, lane)) {
            return known;
        }
        if depth > MAX_LANE_EXPR_DEPTH {
            return None;
        }
        let evaluated = self.eval_def(value, lane, depth);
        self.known.extend([((value, lane), evaluated)]);
        evaluated
    }

    fn eval_def(&mut self, value: ValueId, lane: u32, depth: usize) -> Option<ConstValue> {
        let inst = self.def(value)?;
        if matches!(
            inst.op,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            } | IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId)
        ) {
            return ConstValue::from_const_op(inst.result_type, u64::from(lane));
        }
        if !is_lane_expression(&inst.op) {
            return None;
        }
        let mut operands = Vec::new();
        inst.op.visit_uses(&mut |used| operands.push(used));
        if operands
            .into_iter()
            .any(|operand| self.eval_at_depth(operand, lane, depth + 1).is_none())
        {
            return None;
        }
        eval_const_op(&inst.op, inst.result_type, |used| {
            self.known.get(&(used, lane)).copied().flatten()
        })
    }
}

const fn is_lane_expression(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Const { .. }
            | IrOp::Unary { .. }
            | IrOp::Binary { .. }
            | IrOp::BitFieldExtract { .. }
            | IrOp::BitFieldInsert { .. }
            | IrOp::Compare { .. }
            | IrOp::Select { .. }
            | IrOp::Convert { .. }
            | IrOp::Bitcast { .. }
    )
}
