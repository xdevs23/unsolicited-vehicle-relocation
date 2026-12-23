// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{BinaryOp, IrBlock, IrInst, IrOp, IrType, ScalarType, ValueId};

const WORD_TYPE: IrType = IrType::Scalar(ScalarType::U32);

#[derive(Clone, Copy)]
enum LowWord {
    Zero,
    Value(ValueId),
}

pub(crate) struct ByteOffsetLowering {
    defs: FxHashMap<ValueId, (IrType, IrOp)>,
    next_id: u32,
    offsets_in_block: FxHashMap<ValueId, LowWord>,
}

impl ByteOffsetLowering {
    pub(crate) fn new(blocks: &[IrBlock]) -> Self {
        let defs: FxHashMap<ValueId, (IrType, IrOp)> = blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| Some((inst.result?, (inst.result_type, inst.op.clone()))))
            .collect();
        let next_id = defs.keys().map(|id| id.0 + 1).max().unwrap_or(0);
        Self {
            defs,
            next_id,
            offsets_in_block: FxHashMap::default(),
        }
    }

    pub(crate) fn enter_block(&mut self) {
        self.offsets_in_block.clear();
    }

    pub(crate) fn byte_offset(&mut self, address: ValueId, out: &mut Vec<IrInst>) -> ValueId {
        match self.low_word(address, out) {
            LowWord::Value(offset) => offset,
            LowWord::Zero => self.push(IrOp::Const { bits: 0 }, out),
        }
    }

    fn push(&mut self, op: IrOp, out: &mut Vec<IrInst>) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        out.push(IrInst {
            result: Some(id),
            result_type: WORD_TYPE,
            op,
        });
        id
    }

    fn const_bits(&self, id: ValueId) -> Option<u64> {
        match self.defs.get(&id)? {
            (_, IrOp::Const { bits }) => Some(*bits),
            _ => None,
        }
    }

    fn low_word(&mut self, address: ValueId, out: &mut Vec<IrInst>) -> LowWord {
        if let Some(&known) = self.offsets_in_block.get(&address) {
            return known;
        }
        let low = self.lower_low_word(address, out);
        self.offsets_in_block.extend([(address, low)]);
        low
    }

    fn lower_low_word(&mut self, address: ValueId, out: &mut Vec<IrInst>) -> LowWord {
        match self.defs.get(&address).map(|(_, op)| op) {
            Some(&IrOp::Const { bits }) => match bits & u64::from(u32::MAX) {
                0 => LowWord::Zero,
                bits => LowWord::Value(self.push(IrOp::Const { bits }, out)),
            },
            Some(&IrOp::Convert { value })
                if self
                    .defs
                    .get(&value)
                    .is_some_and(|(ty, _)| *ty == WORD_TYPE) =>
            {
                LowWord::Value(value)
            }
            Some(&IrOp::Binary {
                op: BinaryOp::Shl,
                rhs,
                ..
            }) if self
                .const_bits(rhs)
                .is_some_and(|shift| shift >= u64::from(u32::BITS)) =>
            {
                LowWord::Zero
            }
            Some(&IrOp::Binary {
                op: op @ (BinaryOp::Add | BinaryOp::BitOr | BinaryOp::BitAnd),
                lhs,
                rhs,
            }) => {
                let lhs = self.low_word(lhs, out);
                let rhs = self.low_word(rhs, out);
                match (lhs, rhs) {
                    (LowWord::Value(lhs), LowWord::Value(rhs)) => {
                        LowWord::Value(self.push(IrOp::Binary { op, lhs, rhs }, out))
                    }
                    (LowWord::Zero, _) | (_, LowWord::Zero) if op == BinaryOp::BitAnd => {
                        LowWord::Zero
                    }
                    (LowWord::Zero, other) | (other, LowWord::Zero) => other,
                }
            }
            _ => LowWord::Value(self.push(IrOp::Convert { value: address }, out)),
        }
    }
}
