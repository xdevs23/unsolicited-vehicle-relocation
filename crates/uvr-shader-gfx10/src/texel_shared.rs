// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{AtomicOp, BinaryOp, IrInst, IrOp, ValueId};

use crate::dense_val::DenseValMap;
use crate::texel_numeric::NumericUse;
use crate::texel_origin::originates_from_float;
use crate::texel_reads::{ValueUsers, result_feeds_float};
use crate::texel_walk::{RegisterBits, ValueDefs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SharedAddress {
    base: Option<ValueId>,
    offset: u32,
}

#[derive(Default)]
pub(crate) struct SharedCell {
    pub(crate) values: Vec<ValueId>,
    pub(crate) combined: Option<NumericUse>,
    pub(crate) ordering: Option<NumericUse>,
    operands: Vec<ValueId>,
    compared: Vec<ValueId>,
}

#[derive(Default)]
pub(crate) struct SharedCells {
    addresses: DenseValMap<SharedAddress>,
    cells: FxHashMap<SharedAddress, SharedCell>,
}

const fn shared_offset(op: &IrOp) -> Option<ValueId> {
    match *op {
        IrOp::SharedLoad { byte_offset }
        | IrOp::SharedStore { byte_offset, .. }
        | IrOp::SharedAtomic { byte_offset, .. }
        | IrOp::SharedAtomicCompareExchange { byte_offset, .. } => Some(byte_offset),
        _ => None,
    }
}

fn address_step(defs: &ValueDefs<'_>, value: ValueId) -> Option<(ValueId, u32)> {
    if defs.constant(value).is_some() {
        return None;
    }
    match defs.inst(value)?.op {
        IrOp::Bitcast { value } => Some((value, 0)),
        IrOp::Select { if_true, .. } if defs.masked_writes.contains(value) => Some((if_true, 0)),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => match (defs.constant(lhs), defs.constant(rhs)) {
            (_, Some(offset)) => Some((lhs, offset)),
            (Some(offset), None) => Some((rhs, offset)),
            (None, None) => None,
        },
        IrOp::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
        } => Some((lhs, defs.constant(rhs)?.wrapping_neg())),
        _ => None,
    }
}

fn value_under_predicate(
    defs: &ValueDefs<'_>,
    stored: ValueId,
    predicate: Option<ValueId>,
) -> ValueId {
    let mut value = stored;
    while let Some(&IrOp::Select { cond, if_true, .. }) = defs.inst(value).map(|inst| &inst.op)
        && Some(cond) == predicate
    {
        value = if_true;
    }
    value
}

fn field_value(clear: &IrOp, merge: &IrOp) -> Option<ValueId> {
    match (clear, merge) {
        (
            IrOp::SharedAtomic {
                op: AtomicOp::And,
                byte_offset: cleared,
                predicate: clearing,
                ..
            },
            &IrOp::SharedAtomic {
                op: AtomicOp::Or,
                byte_offset: ref merged,
                predicate: ref merging,
                value,
            },
        ) if cleared == merged && clearing == merging => Some(value),
        _ => None,
    }
}

impl SharedCell {
    fn combine(&mut self, value: ValueId, numeric: NumericUse) {
        self.operands.push(value);
        self.combined = NumericUse::join(self.combined, Some(numeric));
    }

    fn order(&mut self, defs: &ValueDefs<'_>, value: ValueId, numeric: NumericUse) {
        self.values.push(value);
        self.ordering = NumericUse::join(self.ordering, Some(numeric));
        if defs.constant(value).is_none() {
            self.compared.push(value);
        }
    }

    fn record_atomic(&mut self, defs: &ValueDefs<'_>, op: AtomicOp, value: ValueId) {
        match op {
            AtomicOp::Exchange => self.values.push(value),
            AtomicOp::FMin | AtomicOp::FMax => self.combine(value, NumericUse::Float),
            AtomicOp::SMin | AtomicOp::SMax => self.order(defs, value, NumericUse::Signed),
            AtomicOp::UMin | AtomicOp::UMax => self.order(defs, value, NumericUse::Unsigned),
            AtomicOp::CSub | AtomicOp::IncWrap | AtomicOp::DecWrap => {
                self.combine(value, NumericUse::Unsigned);
            }
            AtomicOp::Add | AtomicOp::Sub | AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => {
                self.combine(value, NumericUse::Integer);
            }
        }
    }

    fn record(&mut self, defs: &ValueDefs<'_>, access: &IrInst) {
        self.compared.extend(access.result);
        match access.op {
            IrOp::SharedStore {
                value, predicate, ..
            }
            | IrOp::SharedAtomicCompareExchange {
                value, predicate, ..
            } => self
                .values
                .push(value_under_predicate(defs, value, predicate)),
            IrOp::SharedAtomic {
                op,
                value,
                predicate,
                ..
            } => self.record_atomic(defs, op, value_under_predicate(defs, value, predicate)),
            _ => {}
        }
    }
}

impl SharedCells {
    pub(crate) fn of_defs(defs: &ValueDefs<'_>) -> Self {
        let mut shared = Self::default();
        let mut accesses = defs
            .instructions()
            .filter_map(|inst| Some((inst, shared_offset(&inst.op)?)))
            .peekable();
        while let Some((access, byte_offset)) = accesses.next() {
            let address = shared.resolve(defs, byte_offset);
            let cell = shared.cells.entry(address).or_default();
            let field =
                accesses.next_if_map(|merge| field_value(&access.op, &merge.0.op).ok_or(merge));
            match field {
                Some(value) => cell.operands.push(value),
                None => cell.record(defs, access),
            }
        }
        shared.veto_float_cells(defs);
        shared
    }

    fn resolve(&mut self, defs: &ValueDefs<'_>, byte_offset: ValueId) -> SharedAddress {
        let mut steps = Vec::new();
        let mut value = byte_offset;
        let mut address = loop {
            if let Some(known) = self.addresses.get(value) {
                break known;
            }
            let own = defs.constant(value).map_or(
                SharedAddress {
                    base: Some(value),
                    offset: 0,
                },
                |offset| SharedAddress { base: None, offset },
            );
            self.addresses.insert(value, own);
            let Some((next, offset)) = address_step(defs, value) else {
                break own;
            };
            steps.push((value, offset));
            value = next;
        };
        for (value, offset) in steps.into_iter().rev() {
            address.offset = address.offset.wrapping_add(offset);
            self.addresses.insert(value, address);
        }
        address
    }

    fn veto_float_cells(&mut self, defs: &ValueDefs<'_>) {
        let mut users = None;
        for cell in self.cells.values_mut() {
            let holds_float = originates_from_float(defs, &cell.operands)
                || (cell.ordering.is_some() && {
                    let users = users.get_or_insert_with(|| ValueUsers::of_defs(defs));
                    result_feeds_float(defs, users, &cell.compared, RegisterBits::All)
                });
            if holds_float {
                cell.combined = Some(NumericUse::Float);
            }
        }
    }

    pub(crate) fn read_by(&self, inst: &IrInst) -> Option<(SharedAddress, &SharedCell)> {
        let address = self.addresses.get(shared_offset(&inst.op)?)?;
        Some((address, self.cells.get(&address)?))
    }
}
