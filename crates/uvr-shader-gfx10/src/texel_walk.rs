// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{
    BinaryOp, IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp, UnaryOp, ValueId,
};

use crate::dense_val::{DenseValMap, DenseValSet};

#[derive(Clone, Copy)]
enum ConstState {
    Visiting,
    Resolved(Option<u32>),
}

pub(crate) struct ValueDefs<'m> {
    pub(crate) module: &'m IrModule,
    pub(crate) masked_writes: &'m DenseValSet,
    locations: DenseValMap<(usize, usize)>,
    constants: DenseValMap<u32>,
}

fn inst_at<'m>(
    module: &'m IrModule,
    locations: &DenseValMap<(usize, usize)>,
    value: ValueId,
) -> Option<&'m IrInst> {
    let (block, index) = locations.get(value)?;
    module.blocks.get(block)?.instructions.get(index)
}

fn resolved_const(states: &DenseValMap<ConstState>, value: ValueId) -> Option<u32> {
    match states.get(value) {
        Some(ConstState::Resolved(bits)) => bits,
        _ => None,
    }
}

fn resolve_constants(
    module: &IrModule,
    locations: &DenseValMap<(usize, usize)>,
) -> DenseValMap<u32> {
    let mut states: DenseValMap<ConstState> = DenseValMap::with_len(locations.len());
    let mut constants: DenseValMap<u32> = DenseValMap::with_len(locations.len());
    let mut stack: Vec<(ValueId, bool)> = Vec::new();
    for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
        let Some(root) = inst.result else {
            continue;
        };
        if !matches!(
            inst.op,
            IrOp::Const { .. }
                | IrOp::Unary {
                    op: UnaryOp::Not,
                    ..
                }
                | IrOp::Binary {
                    op: BinaryOp::BitAnd | BinaryOp::ShrLogical,
                    ..
                }
        ) || states.get(root).is_some()
        {
            continue;
        }
        stack.push((root, false));
        while let Some((current, ready)) = stack.pop() {
            if ready {
                let evaluated = match inst_at(module, locations, current).map(|i| &i.op) {
                    Some(&IrOp::Unary {
                        op: UnaryOp::Not,
                        value,
                    }) => resolved_const(&states, value).map(|bits| !bits),
                    Some(&IrOp::Binary {
                        op: op @ (BinaryOp::BitAnd | BinaryOp::ShrLogical),
                        lhs,
                        rhs,
                    }) => resolved_const(&states, lhs)
                        .zip(resolved_const(&states, rhs))
                        .and_then(|(a, b)| match op {
                            BinaryOp::BitAnd => Some(a & b),
                            _ => a.checked_shr(b),
                        }),
                    _ => None,
                };
                states.insert(current, ConstState::Resolved(evaluated));
                if let Some(bits) = evaluated {
                    constants.insert(current, bits);
                }
                continue;
            }
            if states.get(current).is_some() {
                continue;
            }
            states.insert(current, ConstState::Visiting);
            match inst_at(module, locations, current).map(|i| &i.op) {
                Some(&IrOp::Const { bits }) => {
                    let narrow = u32::try_from(bits).ok();
                    states.insert(current, ConstState::Resolved(narrow));
                    if let Some(val) = narrow {
                        constants.insert(current, val);
                    }
                }
                Some(&IrOp::Unary {
                    op: UnaryOp::Not,
                    value,
                }) => {
                    stack.push((current, true));
                    if states.get(value).is_none() {
                        stack.push((value, false));
                    }
                }
                Some(&IrOp::Binary {
                    op: BinaryOp::BitAnd | BinaryOp::ShrLogical,
                    lhs,
                    rhs,
                }) => {
                    stack.push((current, true));
                    if states.get(lhs).is_none() {
                        stack.push((lhs, false));
                    }
                    if rhs != lhs && states.get(rhs).is_none() {
                        stack.push((rhs, false));
                    }
                }
                _ => {
                    states.insert(current, ConstState::Resolved(None));
                }
            }
        }
    }
    constants
}

impl<'m> ValueDefs<'m> {
    pub(crate) fn of_module(module: &'m IrModule, masked_writes: &'m DenseValSet) -> Self {
        let mut locations = DenseValMap::default();
        for (block, body) in module.blocks.iter().enumerate() {
            for (index, inst) in body.instructions.iter().enumerate() {
                if let Some(result) = inst.result {
                    locations.insert(result, (block, index));
                }
            }
        }
        let constants = resolve_constants(module, &locations);
        Self {
            module,
            masked_writes,
            locations,
            constants,
        }
    }

    pub(crate) fn inst(&self, value: ValueId) -> Option<&'m IrInst> {
        inst_at(self.module, &self.locations, value)
    }

    pub(crate) fn instructions(&self) -> impl Iterator<Item = &'m IrInst> {
        self.module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
    }

    pub(crate) fn scalar(&self, value: ValueId) -> Option<ScalarType> {
        scalar_of(self.inst(value)?.result_type)
    }

    pub(crate) fn constant(&self, value: ValueId) -> Option<u32> {
        self.constants.get(value)
    }

    pub(crate) fn value_count(&self) -> usize {
        self.locations.len()
    }
}

pub(crate) const fn scalar_of(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Scalar(scalar) | IrType::Vector { scalar, .. } => Some(scalar),
        IrType::Void => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum RegisterBits {
    All,
    Low,
    High,
}

impl RegisterBits {
    pub(crate) const fn of_type(ty: IrType) -> Self {
        match scalar_of(ty) {
            Some(ScalarType::U16 | ScalarType::I16 | ScalarType::F16) => Self::Low,
            _ => Self::All,
        }
    }

    pub(crate) const fn select(self, register: u32) -> u32 {
        match self {
            Self::All => register,
            Self::Low => register & 0xFFFF,
            Self::High => register >> 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Carrier {
    pub(crate) value: ValueId,
    pub(crate) bits: RegisterBits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FlowPath {
    Straight,
    Joined,
    Overwritten,
}

#[derive(Default)]
pub(crate) struct FlowQueue {
    straight: Vec<Carrier>,
    joined: Vec<Carrier>,
    overwritten: Vec<Carrier>,
    reached: FxHashSet<Carrier>,
}

impl FlowQueue {
    pub(crate) fn push(&mut self, carrier: Carrier, path: FlowPath) {
        if self.reached.contains(&carrier) {
            return;
        }
        match path {
            FlowPath::Straight => self.straight.push(carrier),
            FlowPath::Joined => self.joined.push(carrier),
            FlowPath::Overwritten => self.overwritten.push(carrier),
        }
    }

    pub(crate) fn pop(&mut self) -> Option<(Carrier, FlowPath)> {
        loop {
            let next = if let Some(carrier) = self.straight.pop() {
                (carrier, FlowPath::Straight)
            } else if let Some(carrier) = self.joined.pop() {
                (carrier, FlowPath::Joined)
            } else {
                (self.overwritten.pop()?, FlowPath::Overwritten)
            };
            if self.reached.insert(next.0) {
                return Some(next);
            }
        }
    }
}

pub(crate) const fn moves_lane_value(op: SubgroupOp) -> bool {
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

pub(crate) struct HalfMove {
    pub(crate) source: ValueId,
    pub(crate) from: RegisterBits,
    pub(crate) to: RegisterBits,
}

pub(crate) fn half_move(defs: &ValueDefs<'_>, op: &IrOp) -> Option<HalfMove> {
    use RegisterBits::{High, Low};
    let (source, from, to) = match *op {
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => {
            let (source, mask) = match (defs.constant(lhs), defs.constant(rhs)) {
                (_, Some(mask)) => (lhs, mask),
                (Some(mask), None) => (rhs, mask),
                (None, None) => return None,
            };
            match mask {
                0x0000_FFFF => (source, Low, Low),
                0xFFFF_0000 => (source, High, High),
                _ => return None,
            }
        }
        IrOp::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        } if defs.constant(rhs) == Some(16) => (lhs, Low, High),
        IrOp::Binary {
            op: BinaryOp::ShrLogical,
            lhs,
            rhs,
        } if defs.constant(rhs) == Some(16) => (lhs, High, Low),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed: false,
        } if defs.constant(count) == Some(16) => match defs.constant(offset)? {
            0 => (value, Low, Low),
            16 => (value, High, Low),
            _ => return None,
        },
        _ => return None,
    };
    Some(HalfMove { source, from, to })
}

pub(crate) const fn is_packed_16bit_vector(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16 | ScalarType::U16 | ScalarType::I16,
        }
    )
}

pub(crate) const fn converts_between_register_halves(from: IrType, to: IrType) -> bool {
    matches!(
        (from, to),
        (
            IrType::Scalar(ScalarType::U32 | ScalarType::I32),
            IrType::Scalar(ScalarType::U16 | ScalarType::I16)
        ) | (
            IrType::Scalar(ScalarType::U16),
            IrType::Scalar(ScalarType::U32)
        )
    )
}
