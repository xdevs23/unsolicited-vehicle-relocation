// SPDX-License-Identifier: MIT

use bitflags::bitflags;
use rustc_hash::FxHashMap;
use uvr_shader_core::{AtomicOp, BinaryOp, IrInst, IrOp, ValueId};

use crate::dense_val::DenseValMap;
use crate::texel_numeric::{NumericUse, is_subnormal};
use crate::texel_walk::ValueDefs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CellId(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SharedAddress {
    base: Option<ValueId>,
    offset: u32,
}

bitflags! {
    #[derive(Clone, Copy, Default)]
    pub(crate) struct OrderingOps: u8 {
        const UMIN = 1 << 0;
        const UMAX = 1 << 1;
        const SMIN = 1 << 2;
        const SMAX = 1 << 3;
    }
}

impl OrderingOps {
    fn matches_integer_init(self, bits: u32) -> bool {
        let small = is_subnormal(bits);
        (self.contains(Self::UMIN) && (small || bits == u32::MAX))
            || (self.contains(Self::UMAX) && (bits == 0 || small))
            || (self.contains(Self::SMIN) && (small || bits == i32::MAX.cast_unsigned()))
            || (self.contains(Self::SMAX) && (bits == 0 || small || bits == u32::MAX))
    }
}

#[derive(Default)]
pub(crate) struct SharedCell {
    pub(crate) values: Vec<ValueId>,
    pub(crate) operands: Vec<ValueId>,
    pub(crate) sub_dword_values: Vec<ValueId>,
    pub(crate) read_results: Vec<ValueId>,
    pub(crate) combined: Option<NumericUse>,
    pub(crate) ordering: Option<NumericUse>,
    pub(crate) ordering_ops: OrderingOps,
    pub(crate) has_float_atomic: bool,
    pub(crate) has_sub_dword_write: bool,
    plain_stores: Vec<ValueId>,
}

impl SharedCell {
    pub(crate) const fn has_atomic_or_subdword(&self) -> bool {
        self.combined.is_some() || self.ordering.is_some() || self.has_sub_dword_write
    }

    pub(crate) fn has_integer_ordering_init(&self, defs: &ValueDefs<'_>) -> bool {
        self.plain_stores.iter().any(|&val| {
            defs.constant(val)
                .is_some_and(|bits| self.ordering_ops.matches_integer_init(bits))
        })
    }

    pub(crate) fn written_values(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.values
            .iter()
            .chain(&self.operands)
            .chain(&self.sub_dword_values)
            .copied()
    }

    fn combine(&mut self, value: ValueId, numeric: NumericUse) {
        self.operands.push(value);
        self.combined = NumericUse::join(self.combined, Some(numeric));
    }

    fn order(&mut self, value: ValueId, numeric: NumericUse, op: AtomicOp) {
        self.values.push(value);
        self.ordering = NumericUse::join(self.ordering, Some(numeric));
        match op {
            AtomicOp::UMin => self.ordering_ops.insert(OrderingOps::UMIN),
            AtomicOp::UMax => self.ordering_ops.insert(OrderingOps::UMAX),
            AtomicOp::SMin => self.ordering_ops.insert(OrderingOps::SMIN),
            AtomicOp::SMax => self.ordering_ops.insert(OrderingOps::SMAX),
            _ => {}
        }
    }

    fn record_atomic(&mut self, op: AtomicOp, value: ValueId) {
        match op {
            AtomicOp::Exchange => {
                self.values.push(value);
                self.plain_stores.push(value);
            }
            AtomicOp::FMin | AtomicOp::FMax => {
                self.has_float_atomic = true;
                self.combine(value, NumericUse::Float);
            }
            AtomicOp::SMin | AtomicOp::SMax => self.order(value, NumericUse::Signed, op),
            AtomicOp::UMin | AtomicOp::UMax => self.order(value, NumericUse::Unsigned, op),
            AtomicOp::CSub | AtomicOp::IncWrap | AtomicOp::DecWrap => {
                self.combine(value, NumericUse::Unsigned);
            }
            AtomicOp::Add | AtomicOp::Sub | AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => {
                self.combine(value, NumericUse::Integer);
            }
        }
    }

    fn record(&mut self, defs: &ValueDefs<'_>, access: &IrInst) {
        self.read_results.extend(access.result);
        match access.op {
            IrOp::SharedStore {
                value, predicate, ..
            }
            | IrOp::SharedAtomicCompareExchange {
                value, predicate, ..
            } => {
                let unwrapped = value_under_predicate(defs, value, predicate);
                self.values.push(unwrapped);
                self.plain_stores.push(unwrapped);
            }
            IrOp::SharedAtomic {
                op,
                value,
                predicate,
                ..
            } => self.record_atomic(op, value_under_predicate(defs, value, predicate)),
            _ => {}
        }
    }

    fn record_sub_dword(
        &mut self,
        defs: &ValueDefs<'_>,
        value: ValueId,
        predicate: Option<ValueId>,
    ) {
        self.has_sub_dword_write = true;
        self.sub_dword_values
            .push(value_under_predicate(defs, value, predicate));
    }
}

#[derive(Default)]
pub(crate) struct SharedCells {
    addresses: DenseValMap<SharedAddress>,
    address_to_cell: FxHashMap<SharedAddress, CellId>,
    cells: Vec<SharedCell>,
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

struct AddressStep {
    next: ValueId,
    add_offset: u32,
    and_mask: u32,
}

fn address_step(defs: &ValueDefs<'_>, value: ValueId) -> Option<AddressStep> {
    if defs.constant(value).is_some() {
        return None;
    }
    match defs.inst(value)?.op {
        IrOp::Bitcast { value } => Some(AddressStep {
            next: value,
            add_offset: 0,
            and_mask: u32::MAX,
        }),
        IrOp::Select { if_true, .. } if defs.masked_writes.contains(value) => Some(AddressStep {
            next: if_true,
            add_offset: 0,
            and_mask: u32::MAX,
        }),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => match (defs.constant(lhs), defs.constant(rhs)) {
            (_, Some(offset)) => Some(AddressStep {
                next: lhs,
                add_offset: offset,
                and_mask: u32::MAX,
            }),
            (Some(offset), None) => Some(AddressStep {
                next: rhs,
                add_offset: offset,
                and_mask: u32::MAX,
            }),
            (None, None) => None,
        },
        IrOp::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
        } => Some(AddressStep {
            next: lhs,
            add_offset: defs.constant(rhs)?.wrapping_neg(),
            and_mask: u32::MAX,
        }),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => match (defs.constant(lhs), defs.constant(rhs)) {
            (_, Some(mask)) if (mask & !3) == !3 => Some(AddressStep {
                next: lhs,
                add_offset: 0,
                and_mask: mask,
            }),
            (Some(mask), None) if (mask & !3) == !3 => Some(AddressStep {
                next: rhs,
                add_offset: 0,
                and_mask: mask,
            }),
            _ => None,
        },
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

fn sub_dword_field_value(clear: &IrInst, merge: &IrInst) -> Option<(ValueId, Option<ValueId>)> {
    if clear.result.is_some() || merge.result.is_some() {
        return None;
    }
    match (&clear.op, &merge.op) {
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
        ) if cleared == merged && clearing == merging => Some((value, *merging)),
        _ => None,
    }
}

impl SharedCells {
    pub(crate) fn of_defs(defs: &ValueDefs<'_>) -> Self {
        let mut shared = Self::default();
        for block in &defs.module.blocks {
            let insts = &block.instructions;
            let mut idx = 0;
            while idx < insts.len() {
                let access = &insts[idx];
                let Some(byte_offset) = shared_offset(&access.op) else {
                    idx += 1;
                    continue;
                };
                let address = shared.resolve(defs, byte_offset);
                let cell_id = shared.intern_cell(address);
                if let Some(next_inst) = insts.get(idx + 1)
                    && let Some((value, predicate)) = sub_dword_field_value(access, next_inst)
                {
                    shared.cells[cell_id.0].record_sub_dword(defs, value, predicate);
                    idx += 2;
                    continue;
                }
                shared.cells[cell_id.0].record(defs, access);
                idx += 1;
            }
        }
        shared
    }

    fn intern_cell(&mut self, address: SharedAddress) -> CellId {
        if let Some(&id) = self.address_to_cell.get(&address) {
            return id;
        }
        let id = CellId(self.cells.len());
        self.cells.push(SharedCell::default());
        self.address_to_cell.extend([(address, id)]);
        id
    }

    fn resolve(&mut self, defs: &ValueDefs<'_>, byte_offset: ValueId) -> SharedAddress {
        let mut steps: Vec<(ValueId, u32, u32)> = Vec::new();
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
            let Some(step) = address_step(defs, value) else {
                break own;
            };
            steps.push((value, step.add_offset, step.and_mask));
            value = step.next;
        };
        for (value, add_offset, and_mask) in steps.into_iter().rev() {
            address.offset = address.offset.wrapping_add(add_offset) & and_mask;
            self.addresses.insert(value, address);
        }
        address
    }

    pub(crate) fn len(&self) -> usize {
        self.cells.len()
    }

    pub(crate) fn cell(&self, id: CellId) -> &SharedCell {
        &self.cells[id.0]
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (CellId, &SharedCell)> {
        self.cells
            .iter()
            .enumerate()
            .map(|(idx, cell)| (CellId(idx), cell))
    }

    pub(crate) fn cell_of_inst(&self, inst: &IrInst) -> Option<CellId> {
        let address = self.addresses.get(shared_offset(&inst.op)?)?;
        self.address_to_cell.get(&address).copied()
    }
}
