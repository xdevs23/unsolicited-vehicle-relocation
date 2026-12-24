// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, IrBlock, IrInst, IrOp, IrType, ScalarType, ShaderError, SubgroupOp, UnaryOp, ValueId,
};

use crate::code_pointer::CodePointers;
use crate::code_provenance_add::compute_unsigned_carry_adds;
use crate::dense_val::DenseValSet;
use crate::ir_dce::val_idx;
use crate::lane_mask::ActiveLanes;
use crate::ssa_graph::SsaGraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Provenance {
    Unvisited,
    Foreign,
    Code { lowest_byte: u32 },
    Ambiguous,
}

impl Provenance {
    pub(crate) fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unvisited, known) | (known, Self::Unvisited) => known,
            (Self::Code { lowest_byte: a }, Self::Code { lowest_byte: b }) => Self::Code {
                lowest_byte: a.min(b),
            },
            (Self::Foreign, Self::Foreign) => Self::Foreign,
            _ => Self::Ambiguous,
        }
    }

    const fn after_non_address_arithmetic(self) -> Self {
        match self {
            Self::Code { .. } => Self::Ambiguous,
            other => other,
        }
    }
}

const fn is_address_width(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(ScalarType::U32 | ScalarType::I32 | ScalarType::U64 | ScalarType::I64)
    )
}

const fn is_wide_int(ty: IrType) -> bool {
    matches!(ty, IrType::Scalar(ScalarType::U64 | ScalarType::I64))
}

const fn is_narrow_unsigned(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(ScalarType::U32 | ScalarType::U16 | ScalarType::Bool)
    )
}

const fn is_float_scalar(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
    )
}

const fn is_int_scalar(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Scalar(
            ScalarType::Bool
                | ScalarType::U16
                | ScalarType::I16
                | ScalarType::U32
                | ScalarType::I32
                | ScalarType::U64
                | ScalarType::I64
        )
    )
}

const fn is_word_bits(ty: IrType) -> bool {
    is_address_width(ty) || matches!(ty, IrType::Scalar(ScalarType::F32 | ScalarType::F64))
}

pub(crate) const fn forwards_source_lane(op: SubgroupOp) -> bool {
    matches!(
        op,
        SubgroupOp::Broadcast
            | SubgroupOp::BroadcastFirst
            | SubgroupOp::Shuffle
            | SubgroupOp::IntraHalfShuffle
            | SubgroupOp::QuadSwapX
            | SubgroupOp::QuadSwapY
            | SubgroupOp::QuadSwapDiagonal
            | SubgroupOp::QuadBroadcast
    )
}

pub(crate) fn unwrap_select_branch(
    graph: &SsaGraph<'_>,
    mut id: ValueId,
    cond: ValueId,
    cond_is_true: bool,
) -> ValueId {
    let known_lanes = cond_is_true.then(|| ActiveLanes::selected_by(graph, cond));
    let mut steps = 0usize;
    while let Some(&IrOp::Select {
        cond: inner_cond,
        if_true,
        if_false,
    }) = graph.op(id)
    {
        if steps >= 64 {
            break;
        }
        let determined = if inner_cond == cond {
            true
        } else if let Some(lanes) = &known_lanes {
            lanes.imply(graph, inner_cond)
        } else {
            ActiveLanes::selected_by(graph, inner_cond).imply(graph, cond)
        };
        if !determined {
            break;
        }
        id = if cond_is_true { if_true } else { if_false };
        steps += 1;
    }
    id
}

fn displace(lowest_byte: u32, displacement: i64) -> u32 {
    let moved = i64::from(lowest_byte).saturating_add(displacement);
    u32::try_from(moved.max(0)).unwrap_or(u32::MAX)
}

pub(crate) struct LowestByteDescent {
    round: usize,
    joins: usize,
}

impl LowestByteDescent {
    pub(crate) const fn over(joins: usize) -> Self {
        Self { round: 0, joins }
    }

    pub(crate) const fn finish_round(&mut self) {
        self.round += 1;
    }

    pub(crate) fn advance(
        &self,
        previous: Provenance,
        incoming: Provenance,
        floor: impl FnOnce(u32) -> u32,
    ) -> Provenance {
        let next = previous.join(incoming);
        if self.round > self.joins
            && next != previous
            && let Provenance::Code { lowest_byte } = next
        {
            Provenance::Code {
                lowest_byte: floor(lowest_byte),
            }
        } else {
            next
        }
    }
}

pub(crate) struct ProvenanceMap<'a> {
    pub(crate) graph: SsaGraph<'a>,
    pointers: &'a CodePointers,
    unsigned_carry_adds: DenseValSet,
    states: Vec<Provenance>,
}

impl<'a> ProvenanceMap<'a> {
    pub(crate) fn analyze(
        blocks: &'a [IrBlock],
        pointers: &'a CodePointers,
    ) -> Result<Self, ShaderError> {
        let graph = SsaGraph::build(blocks)?;
        let unsigned_carry_adds = compute_unsigned_carry_adds(&graph);
        let mut map = Self {
            states: vec![Provenance::Unvisited; graph.value_count()],
            unsigned_carry_adds,
            graph,
            pointers,
        };
        map.run_to_fixpoint();
        Ok(map)
    }

    fn run_to_fixpoint(&mut self) {
        let instructions: Vec<(ValueId, &IrInst)> = self
            .graph
            .instructions()
            .filter_map(|inst| Some((inst.result?, inst)))
            .collect();
        let mut descent = LowestByteDescent::over(
            instructions
                .iter()
                .filter(|(_, inst)| matches!(inst.op, IrOp::Phi { .. }))
                .count(),
        );
        let mut changed = true;
        while changed {
            changed = false;
            for &(id, inst) in &instructions {
                let previous = self.state(id);
                let next = descent.advance(
                    previous,
                    self.transfer(id, inst, |used| self.state(used)),
                    |byte| self.pointers.data_floor(byte),
                );
                if next != previous
                    && let Some(slot) = val_idx(id).and_then(|idx| self.states.get_mut(idx))
                {
                    *slot = next;
                    changed = true;
                }
            }
            descent.finish_round();
        }
    }

    pub(crate) fn state(&self, id: ValueId) -> Provenance {
        val_idx(id)
            .and_then(|idx| self.states.get(idx).copied())
            .unwrap_or(Provenance::Foreign)
    }

    fn const_displacement(&self, id: ValueId) -> Option<i64> {
        let inst = self.graph.inst(id)?;
        if self.pointers.byte_by_base.contains_key(&id) {
            return None;
        }
        let IrOp::Const { bits } = inst.op else {
            return None;
        };
        match inst.result_type {
            IrType::Scalar(ScalarType::U32 | ScalarType::I32) => {
                let word = u32::try_from(bits & u64::from(u32::MAX)).ok()?;
                Some(i64::from(word.cast_signed()))
            }
            _ => Some(bits.cast_signed()),
        }
    }

    fn const_mask(&self, id: ValueId) -> Option<i64> {
        let inst = self.graph.inst(id)?;
        if self.pointers.byte_by_base.contains_key(&id) {
            return None;
        }
        match inst.op {
            IrOp::Const { .. } => self.const_displacement(id),
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            } => self.const_displacement(value).map(|bits| !bits),
            _ => None,
        }
    }

    fn is_nonnegative_dynamic_offset(
        &self,
        add_id: ValueId,
        add_ty: IrType,
        offset: ValueId,
    ) -> bool {
        if is_wide_int(add_ty) {
            matches!(
                self.graph.op(offset),
                Some(&IrOp::Convert { value })
                    if self
                        .graph
                        .inst(value)
                        .is_some_and(|inst| is_narrow_unsigned(inst.result_type))
            )
        } else {
            self.unsigned_carry_adds.contains(add_id)
        }
    }

    pub(crate) fn data_floor(&self, byte: u32) -> u32 {
        self.pointers.data_floor(byte)
    }

    fn add_lowest_byte(
        &self,
        add_id: ValueId,
        add_ty: IrType,
        lowest_byte: u32,
        offset: ValueId,
    ) -> u32 {
        if let Some(step) = self.const_displacement(offset) {
            displace(lowest_byte, step)
        } else if self.is_nonnegative_dynamic_offset(add_id, add_ty, offset) {
            lowest_byte
        } else {
            self.pointers.data_floor(lowest_byte)
        }
    }

    fn is_high_word_shift(&self, id: ValueId) -> bool {
        matches!(
            self.graph.op(id),
            Some(&IrOp::Binary {
                op: BinaryOp::Shl,
                rhs,
                ..
            }) if self
                .graph
                .const_bits(rhs)
                .is_some_and(|shift| shift >= u64::from(u32::BITS))
        )
    }

    fn transfer_binary(
        &self,
        id: ValueId,
        result_type: IrType,
        op: BinaryOp,
        (lhs, lhs_state): (ValueId, Provenance),
        (rhs, rhs_state): (ValueId, Provenance),
    ) -> Provenance {
        use Provenance::{Ambiguous, Code, Foreign, Unvisited};
        match (op, lhs_state, rhs_state) {
            (_, Unvisited, _) | (_, _, Unvisited) => Unvisited,
            (_, Foreign, Foreign) | (BinaryOp::Sub, Code { .. }, Code { .. }) => Foreign,
            (BinaryOp::Add, Code { lowest_byte }, Foreign) => Code {
                lowest_byte: self.add_lowest_byte(id, result_type, lowest_byte, rhs),
            },
            (BinaryOp::Add, Foreign, Code { lowest_byte }) => Code {
                lowest_byte: self.add_lowest_byte(id, result_type, lowest_byte, lhs),
            },
            (BinaryOp::Sub, Code { lowest_byte }, Foreign) => Code {
                lowest_byte: self.const_displacement(rhs).map_or_else(
                    || self.pointers.data_floor(lowest_byte),
                    |step| displace(lowest_byte, step.saturating_neg()),
                ),
            },
            (BinaryOp::BitOr, Code { lowest_byte }, Foreign)
            | (BinaryOp::BitOr, Foreign, Code { lowest_byte }) => Code { lowest_byte },
            (BinaryOp::BitOr, Code { lowest_byte }, Ambiguous) if self.is_high_word_shift(rhs) => {
                Code { lowest_byte }
            }
            (BinaryOp::BitOr, Ambiguous, Code { lowest_byte }) if self.is_high_word_shift(lhs) => {
                Code { lowest_byte }
            }
            (BinaryOp::BitAnd, Code { lowest_byte }, Foreign) => self.align_down(lowest_byte, rhs),
            (BinaryOp::BitAnd, Foreign, Code { lowest_byte }) => self.align_down(lowest_byte, lhs),
            _ => Ambiguous,
        }
    }

    fn align_down(&self, lowest_byte: u32, mask: ValueId) -> Provenance {
        match self.const_mask(mask) {
            Some(bits) if bits < 0 && bits.count_zeros() == bits.trailing_zeros() => {
                Provenance::Code {
                    lowest_byte: displace(0, i64::from(lowest_byte) & bits),
                }
            }
            _ => Provenance::Ambiguous,
        }
    }

    pub(crate) fn transfer(
        &self,
        id: ValueId,
        inst: &IrInst,
        state: impl Fn(ValueId) -> Provenance,
    ) -> Provenance {
        if let Some(&lowest_byte) = self.pointers.byte_by_base.get(&id) {
            return Provenance::Code { lowest_byte };
        }
        match &inst.op {
            IrOp::Phi { incoming } => incoming
                .iter()
                .fold(Provenance::Unvisited, |joined, &(_, value)| {
                    joined.join(state(value))
                }),
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                let true_branch = unwrap_select_branch(&self.graph, *if_true, *cond, true);
                let false_branch = unwrap_select_branch(&self.graph, *if_false, *cond, false);
                state(true_branch).join(state(false_branch))
            }
            IrOp::Bitcast { value } if is_word_bits(inst.result_type) => state(*value),
            IrOp::Convert { value }
                if is_address_width(inst.result_type)
                    && self
                        .graph
                        .inst(*value)
                        .is_some_and(|src| is_int_scalar(src.result_type)) =>
            {
                state(*value)
            }
            IrOp::Convert { value }
                if is_float_scalar(inst.result_type)
                    || self
                        .graph
                        .inst(*value)
                        .is_some_and(|src| is_float_scalar(src.result_type)) =>
            {
                Provenance::Foreign
            }
            IrOp::Subgroup { op, args } if forwards_source_lane(*op) => args
                .first()
                .map_or(Provenance::Foreign, |&value| state(value)),
            IrOp::Binary { op, lhs, rhs } if is_address_width(inst.result_type) => self
                .transfer_binary(
                    id,
                    inst.result_type,
                    *op,
                    (*lhs, state(*lhs)),
                    (*rhs, state(*rhs)),
                ),
            IrOp::Binary { .. } | IrOp::Unary { .. } | IrOp::Fma { .. }
                if is_float_scalar(inst.result_type) =>
            {
                Provenance::Foreign
            }
            IrOp::Const { .. }
            | IrOp::Compare { .. }
            | IrOp::Subgroup {
                op: SubgroupOp::Ballot | SubgroupOp::Any | SubgroupOp::All | SubgroupOp::LaneId,
                ..
            }
            | IrOp::BufferLoad { .. }
            | IrOp::BufferStride { .. }
            | IrOp::BufferByteLength { .. }
            | IrOp::BufferGuestAddress { .. }
            | IrOp::BufferFormatLoad { .. }
            | IrOp::BufferAtomic { .. }
            | IrOp::BufferAtomicCompareExchange { .. }
            | IrOp::GlobalLoad { .. }
            | IrOp::GlobalAtomic { .. }
            | IrOp::GlobalAtomicCompareExchange { .. }
            | IrOp::ImageSample { .. }
            | IrOp::ImageGather { .. }
            | IrOp::ImageQuerySize { .. }
            | IrOp::ImageQueryLod { .. }
            | IrOp::ImageLoad { .. }
            | IrOp::ImageAtomic { .. }
            | IrOp::ImageAtomicCompareExchange { .. }
            | IrOp::SharedLoad { .. }
            | IrOp::LoadCodeData { .. }
            | IrOp::SharedAtomic { .. }
            | IrOp::SharedAtomicCompareExchange { .. }
            | IrOp::LoadRootConstant { .. }
            | IrOp::LoadInput { .. }
            | IrOp::LoadBuiltIn(_)
            | IrOp::IsHelperInvocation => Provenance::Foreign,
            op => {
                let mut joined = Provenance::Foreign;
                op.visit_uses(&mut |used| {
                    joined = joined.join(state(used).after_non_address_arithmetic());
                });
                joined
            }
        }
    }
}
