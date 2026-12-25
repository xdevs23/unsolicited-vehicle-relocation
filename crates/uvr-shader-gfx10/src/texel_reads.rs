// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, IrInst, IrOp, IrType, ScalarType, SubgroupOp, SubgroupReduceOp, ValueId,
};

use crate::texel_float_flow::FloatFlow;
use crate::texel_numeric::{Evidence, is_float};
use crate::texel_operand_use::classify_operand_use;
use crate::texel_walk::{
    Carrier, FlowPath, FlowQueue, RegisterBits, ValueDefs, converts_between_register_halves,
    half_move, moves_lane_value, scalar_of,
};

pub(crate) struct ValueUsers<'m> {
    users: Vec<Vec<&'m IrInst>>,
}

impl<'m> ValueUsers<'m> {
    pub(crate) fn of_defs(defs: &ValueDefs<'m>) -> Self {
        let mut users: Vec<Vec<&'m IrInst>> = Vec::new();
        for inst in defs.instructions() {
            inst.op.visit_uses(&mut |used| {
                let Ok(slot) = usize::try_from(used.0) else {
                    return;
                };
                if slot >= users.len() {
                    users.resize_with(slot + 1, Vec::new);
                }
                if users[slot]
                    .last()
                    .is_none_or(|&last| !std::ptr::eq(last, inst))
                {
                    users[slot].push(inst);
                }
            });
        }
        Self { users }
    }

    pub(crate) fn of_value(&self, value: ValueId) -> &[&'m IrInst] {
        usize::try_from(value.0)
            .ok()
            .and_then(|slot| self.users.get(slot))
            .map_or(&[], Vec::as_slice)
    }
}

fn carried_bits(
    defs: &ValueDefs<'_>,
    inst: &IrInst,
    from: Carrier,
    texel: RegisterBits,
) -> Option<RegisterBits> {
    match &inst.op {
        IrOp::Select { cond, .. } if *cond == from.value => None,
        IrOp::Select { .. }
        | IrOp::Phi { .. }
        | IrOp::Bitcast { .. }
        | IrOp::Construct { .. }
        | IrOp::Extract { .. } => Some(from.bits),
        IrOp::Subgroup { op, args }
            if (moves_lane_value(*op)
                || (matches!(
                    op,
                    SubgroupOp::Reduce(SubgroupReduceOp::Min | SubgroupReduceOp::Max)
                ) && scalar_of(inst.result_type).is_some_and(|s| !is_float(s))))
                && args.first() == Some(&from.value) =>
        {
            Some(from.bits)
        }
        IrOp::Binary {
            op: BinaryOp::Min | BinaryOp::Max,
            ..
        } if scalar_of(inst.result_type).is_some_and(|s| !is_float(s)) => Some(from.bits),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } if texel == RegisterBits::All => {
            let other = if *lhs == from.value { *rhs } else { *lhs };
            (defs.constant(other) == Some(0xFFFF)).then_some(from.bits)
        }
        IrOp::Convert { value } => {
            let source = defs.inst(*value)?.result_type;
            let keeps_texel = from.bits != RegisterBits::High
                && converts_between_register_halves(source, inst.result_type)
                && (texel == RegisterBits::Low || source != IrType::Scalar(ScalarType::U16));
            keeps_texel.then_some(RegisterBits::Low)
        }
        _ if texel != RegisterBits::Low => None,
        IrOp::Binary {
            op: BinaryOp::BitOr,
            ..
        } => Some(from.bits),
        op => {
            let moved = half_move(defs, op)?;
            (moved.source == from.value && moved.from == from.bits).then_some(moved.to)
        }
    }
}

fn path_through(defs: &ValueDefs<'_>, inst: &IrInst, value: ValueId, path: FlowPath) -> FlowPath {
    let step = match inst.op {
        IrOp::Phi { .. } => FlowPath::Joined,
        IrOp::Select { if_true, .. }
            if if_true != value
                && inst
                    .result
                    .is_some_and(|result| defs.masked_writes.contains(result)) =>
        {
            FlowPath::Overwritten
        }
        _ => FlowPath::Straight,
    };
    path.max(step)
}

pub(crate) fn visit_texel_uses(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    float_flow: &FloatFlow,
    (texel, loads): (IrType, &[ValueId]),
    visit: &mut impl FnMut(Evidence, FlowPath),
) {
    let bits = RegisterBits::of_type(texel);
    let mut queue = FlowQueue::default();
    for &value in loads {
        queue.push(Carrier { value, bits }, FlowPath::Straight);
    }
    while let Some((from, path)) = queue.pop() {
        for &inst in users.of_value(from.value) {
            if let Some(evidence) = classify_operand_use(defs, users, float_flow, inst, from, bits)
            {
                visit(evidence, path);
            }
            if let Some(value) = inst.result
                && let Some(bits) = carried_bits(defs, inst, from, bits)
            {
                let next = path_through(defs, inst, from.value, path);
                queue.push(Carrier { value, bits }, next);
            }
        }
    }
}
