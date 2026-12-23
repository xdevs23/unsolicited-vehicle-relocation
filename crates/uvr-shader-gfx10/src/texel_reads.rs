// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{
    AtomicOp, BinaryOp, BuiltInKind, IrInst, IrOp, IrType, ScalarType, SubgroupOp,
    SubgroupReduceOp, ValueId,
};

use crate::texel_numeric::{
    Evidence, is_float, is_float_bit_add_sub, is_float_special, is_half_float_special,
    is_shifted_float_special, is_shifted_half_special,
};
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

fn uses_value_as_float(
    defs: &ValueDefs<'_>,
    user: &IrInst,
    val: ValueId,
    val_scalar: ScalarType,
    texel: RegisterBits,
) -> bool {
    match user.op {
        IrOp::Unary { .. }
        | IrOp::Binary { .. }
        | IrOp::Fma { .. }
        | IrOp::Compare { .. }
        | IrOp::Subgroup {
            op: SubgroupOp::Reduce(_),
            ..
        } if is_float(val_scalar) => true,
        IrOp::Convert { value } if value == val && is_float(val_scalar) => true,
        IrOp::ImageSample { coords, .. }
        | IrOp::ImageGather { coords, .. }
        | IrOp::ImageQueryLod { coords, .. }
            if coords == val =>
        {
            true
        }
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::FragDepth | BuiltInKind::Position,
            value,
            ..
        }
        | IrOp::StoreMeshPosition { value, .. }
        | IrOp::BufferAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::SharedAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::GlobalAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        }
        | IrOp::ImageAtomic {
            op: AtomicOp::FMin | AtomicOp::FMax,
            value,
            ..
        } if value == val => true,
        IrOp::Binary {
            op: op @ (BinaryOp::Add | BinaryOp::Sub),
            lhs,
            rhs,
        } if !is_float(val_scalar) && is_float_bit_add_sub(defs, op, lhs, rhs) => true,
        IrOp::Compare { lhs, rhs, .. } if !is_float(val_scalar) => {
            let other = if val == lhs { rhs } else { lhs };
            defs.constant(other).is_some_and(|bits| {
                is_float_special(bits)
                    || is_shifted_float_special(bits)
                    || (texel == RegisterBits::Low
                        && (is_half_float_special(bits) || is_shifted_half_special(bits)))
            })
        }
        _ => false,
    }
}

fn forwards_float_bits(
    defs: &ValueDefs<'_>,
    user: &IrInst,
    next: ValueId,
    val: ValueId,
    val_scalar: ScalarType,
) -> bool {
    match &user.op {
        IrOp::Bitcast { .. } | IrOp::Construct { .. } | IrOp::Extract { .. } => true,
        IrOp::Select { cond, if_true, .. } => {
            *cond != val && (*if_true == val || !defs.masked_writes.contains(next))
        }
        IrOp::Subgroup { op, args } => {
            (moves_lane_value(*op)
                || matches!(
                    op,
                    SubgroupOp::Reduce(SubgroupReduceOp::Min | SubgroupReduceOp::Max)
                ))
                && args.first() == Some(&val)
        }
        IrOp::Binary { op, .. } if !is_float(val_scalar) => matches!(
            op,
            BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Min
                | BinaryOp::Max
                | BinaryOp::ShrArith
                | BinaryOp::ShrLogical
                | BinaryOp::Shl
        ),
        _ => false,
    }
}

pub(crate) fn result_feeds_float(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
    starts: &[ValueId],
    texel: RegisterBits,
) -> bool {
    let mut stack = starts.to_vec();
    let mut visited: FxHashSet<ValueId> = starts.iter().copied().collect();
    while let Some(val) = stack.pop() {
        let Some(val_scalar) = defs.scalar(val) else {
            continue;
        };
        for &user in users.of_value(val) {
            if uses_value_as_float(defs, user, val, val_scalar, texel) {
                return true;
            }
            if let Some(next) = user.result
                && forwards_float_bits(defs, user, next, val, val_scalar)
                && visited.insert(next)
            {
                stack.push(next);
            }
        }
    }
    false
}

pub(crate) fn visit_texel_uses(
    defs: &ValueDefs<'_>,
    users: &ValueUsers<'_>,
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
            if let Some(evidence) = classify_operand_use(defs, users, inst, from, bits) {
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
