// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{BinaryOp, IrInst, IrOp, ValueId};

use crate::texel_numeric::{Evidence, NumericUse, assembles_half_float, is_float};
use crate::texel_origin::classify_origin;
use crate::texel_shared::{SharedAddress, SharedCell, SharedCells};
use crate::texel_walk::{
    Carrier, FlowPath, FlowQueue, RegisterBits, ValueDefs, converts_between_register_halves,
    half_move, is_packed_16bit_vector, moves_lane_value, scalar_of,
};

pub(crate) enum TexelOrigin {
    Evidence(Evidence),
    LoadedTexel(ValueId),
}

struct WriteTrace<'d, 'm> {
    defs: &'d ValueDefs<'m>,
    queue: FlowQueue,
    predicate: Option<ValueId>,
    unpacks_halves: bool,
}

impl WriteTrace<'_, '_> {
    fn follow(&mut self, inst: &IrInst, to: Carrier, path: FlowPath) -> bool {
        let mut push = |value: ValueId, bits: RegisterBits, step: FlowPath| {
            self.queue.push(Carrier { value, bits }, path.max(step));
        };
        match &inst.op {
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                push(*if_true, to.bits, FlowPath::Straight);
                if Some(*cond) == self.predicate {
                    return true;
                }
                let masked = inst
                    .result
                    .is_some_and(|result| self.defs.masked_writes.contains(result));
                let kept = if masked {
                    FlowPath::Overwritten
                } else {
                    FlowPath::Straight
                };
                push(*if_false, to.bits, kept);
            }
            IrOp::Phi { incoming } => {
                for &(_, value) in incoming {
                    push(value, to.bits, FlowPath::Joined);
                }
            }
            IrOp::Bitcast { value } => {
                if !self.unpacks_halves
                    && self
                        .defs
                        .inst(*value)
                        .is_some_and(|src| is_packed_16bit_vector(src.result_type))
                {
                    return false;
                }
                push(*value, to.bits, FlowPath::Straight);
            }
            IrOp::Construct { elements } => {
                for &element in elements {
                    push(element, to.bits, FlowPath::Straight);
                }
            }
            IrOp::Subgroup { op, args } if moves_lane_value(*op) => {
                let Some(&moved) = args.first() else {
                    return false;
                };
                push(moved, to.bits, FlowPath::Straight);
            }
            IrOp::Binary {
                op: BinaryOp::Min | BinaryOp::Max,
                lhs,
                rhs,
            } if scalar_of(inst.result_type).is_some_and(|s| !is_float(s)) => {
                push(*lhs, to.bits, FlowPath::Straight);
                push(*rhs, to.bits, FlowPath::Straight);
            }
            IrOp::Convert { value } => {
                if !self.unpacks_halves {
                    return false;
                }
                let halves = self.defs.inst(*value).is_some_and(|source| {
                    converts_between_register_halves(source.result_type, inst.result_type)
                });
                if halves && to.bits != RegisterBits::High {
                    push(*value, RegisterBits::Low, FlowPath::Straight);
                }
                return halves;
            }
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs,
                rhs,
            } if self.unpacks_halves => {
                let merges_half = [*lhs, *rhs].into_iter().any(|operand| {
                    self.defs
                        .constant(operand)
                        .is_some_and(|c| assembles_half_float(BinaryOp::BitOr, to.bits.select(c)))
                });
                if merges_half {
                    return false;
                }
                push(*lhs, to.bits, FlowPath::Straight);
                push(*rhs, to.bits, FlowPath::Straight);
            }
            op if self.unpacks_halves => {
                let Some(moved) = half_move(self.defs, op) else {
                    return false;
                };
                if to.bits == moved.to {
                    push(moved.source, moved.from, FlowPath::Straight);
                }
            }
            _ => return false,
        }
        true
    }
}

#[derive(Default)]
struct SharedTrace {
    reached: FxHashSet<(SharedAddress, RegisterBits)>,
    ordering: Option<NumericUse>,
    copies_texel: bool,
}

impl SharedTrace {
    fn follow(
        &mut self,
        (address, cell): (SharedAddress, &SharedCell),
        (bits, path): (RegisterBits, FlowPath),
        queue: &mut FlowQueue,
    ) -> Option<Evidence> {
        if !self.reached.insert((address, bits)) {
            return None;
        }
        for &value in &cell.values {
            queue.push(Carrier { value, bits }, path.max(FlowPath::Joined));
        }
        if bits == RegisterBits::All && path != FlowPath::Overwritten {
            self.ordering = NumericUse::join(self.ordering, cell.ordering);
        }
        cell.combined.map(NumericUse::conclusive)
    }

    fn ordering_evidence(&self) -> Option<Evidence> {
        self.ordering
            .filter(|_| !self.copies_texel)
            .map(NumericUse::suggestive)
    }
}

pub(crate) fn visit_texel_origins(
    (defs, cells): (&ValueDefs<'_>, &SharedCells),
    (texel, predicate): (ValueId, Option<ValueId>),
    visit: &mut impl FnMut(TexelOrigin, FlowPath),
) {
    let Some(stored) = defs.inst(texel) else {
        return;
    };
    let bits = RegisterBits::of_type(stored.result_type);
    let mut trace = WriteTrace {
        defs,
        queue: FlowQueue::default(),
        predicate,
        unpacks_halves: bits == RegisterBits::Low,
    };
    trace
        .queue
        .push(Carrier { value: texel, bits }, FlowPath::Straight);
    let mut shared = SharedTrace::default();
    while let Some((to, path)) = trace.queue.pop() {
        let Some(inst) = defs.inst(to.value) else {
            continue;
        };
        if let Some(read) = cells.read_by(inst) {
            if let Some(evidence) = shared.follow(read, (to.bits, path), &mut trace.queue) {
                visit(TexelOrigin::Evidence(evidence), path);
            }
            continue;
        }
        if trace.follow(inst, to, path) {
            continue;
        }
        if let IrOp::Extract { vector, .. } = inst.op
            && matches!(
                defs.inst(vector).map(|source| &source.op),
                Some(IrOp::ImageLoad { .. })
            )
        {
            shared.copies_texel |= path != FlowPath::Overwritten;
            visit(TexelOrigin::LoadedTexel(vector), path);
        } else if let Some(evidence) = classify_origin(defs, inst, to.bits) {
            visit(TexelOrigin::Evidence(evidence), path);
        }
    }
    if let Some(evidence) = shared.ordering_evidence() {
        visit(TexelOrigin::Evidence(evidence), FlowPath::Joined);
    }
}
