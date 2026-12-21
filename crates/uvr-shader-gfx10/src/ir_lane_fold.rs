// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp,
    UnaryOp, ValueId,
};

use crate::ssa_rewrite::map_uses_in_op;

#[derive(Clone)]
enum MaskDef {
    ConstBool(bool),
    Ballot(ValueId),
    Not(ValueId),
    Bin(BinaryOp, ValueId, ValueId),
    Select(ValueId, ValueId, ValueId),
}

#[derive(Default)]
struct LaneMaskCache {
    lane_u32: Option<ValueId>,
    lane_u64: Option<ValueId>,
    u32_0: Option<ValueId>,
    u32_1: Option<ValueId>,
    u64_0: Option<ValueId>,
    u64_1: Option<ValueId>,
}

struct FoldContext {
    next_id: u32,
    const_true: ValueId,
    const_false: ValueId,
    cache: LaneMaskCache,
    val_types: HashMap<ValueId, IrType>,
    const_ints: HashMap<ValueId, (ScalarType, u64)>,
    lane_ids: HashSet<ValueId>,
    shift_by_lane: HashMap<ValueId, ValueId>,
    bit_of_mask: HashMap<ValueId, ValueId>,
    mask_defs: HashMap<ValueId, MaskDef>,
    has_ballot: HashSet<ValueId>,
    block_lane_bits: HashMap<(BlockId, ValueId), ValueId>,
    bool_not: HashMap<ValueId, ValueId>,
    replacements: HashMap<ValueId, ValueId>,
}

impl FoldContext {
    fn new(module: &IrModule) -> Self {
        let max_id = module
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter_map(|i| i.result.map(|id| id.0.saturating_add(1)))
            .max()
            .unwrap_or(0);
        Self {
            next_id: max_id.saturating_add(2),
            const_false: ValueId(max_id),
            const_true: ValueId(max_id.saturating_add(1)),
            cache: LaneMaskCache::default(),
            val_types: HashMap::new(),
            const_ints: HashMap::new(),
            lane_ids: HashSet::new(),
            shift_by_lane: HashMap::new(),
            bit_of_mask: HashMap::new(),
            mask_defs: HashMap::new(),
            has_ballot: HashSet::new(),
            block_lane_bits: HashMap::new(),
            bool_not: HashMap::new(),
            replacements: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn resolve(&self, mut id: ValueId) -> ValueId {
        for _ in 0..64 {
            let Some(&next) = self.replacements.get(&id) else {
                break;
            };
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    fn push_bool(&mut self, op: IrOp, out: &mut Vec<IrInst>) -> ValueId {
        let id = self.alloc_id();
        out.push(IrInst {
            result: Some(id),
            result_type: IrType::Scalar(ScalarType::Bool),
            op,
        });
        self.val_types
            .extend([(id, IrType::Scalar(ScalarType::Bool))]);
        id
    }

    fn emit_bool_not(&mut self, value: ValueId, out: &mut Vec<IrInst>) -> ValueId {
        let value = self.resolve(value);
        if value == self.const_true {
            return self.const_false;
        }
        if value == self.const_false {
            return self.const_true;
        }
        if let Some(&orig) = self.bool_not.get(&value) {
            return orig;
        }
        let id = self.push_bool(
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            },
            out,
        );
        self.bool_not.extend([(id, value)]);
        id
    }

    fn emit_bool_bin(
        &mut self,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        out: &mut Vec<IrInst>,
    ) -> ValueId {
        let (lhs, rhs) = (self.resolve(lhs), self.resolve(rhs));
        let (t, f) = (self.const_true, self.const_false);
        match (op, lhs == t, lhs == f, rhs == t, rhs == f, lhs == rhs) {
            (BinaryOp::BitAnd, _, true, _, _, _) | (BinaryOp::BitAnd, _, _, _, true, _) => f,
            (BinaryOp::BitAnd, true, _, _, _, _) | (BinaryOp::BitOr, _, true, _, _, _) => rhs,
            (BinaryOp::BitAnd, _, _, true, _, _)
            | (BinaryOp::BitAnd | BinaryOp::BitOr, _, _, _, _, true)
            | (BinaryOp::BitOr | BinaryOp::BitXor, _, _, _, true, _) => lhs,
            (BinaryOp::BitOr, true, _, _, _, _) | (BinaryOp::BitOr, _, _, true, _, _) => t,
            (BinaryOp::BitXor, _, _, _, _, true) => f,
            (BinaryOp::BitXor, _, true, _, _, _) => rhs,
            (BinaryOp::BitXor, true, _, _, _, _) => self.emit_bool_not(rhs, out),
            (BinaryOp::BitXor, _, _, true, _, _) => self.emit_bool_not(lhs, out),
            _ => self.push_bool(IrOp::Binary { op, lhs, rhs }, out),
        }
    }

    fn push_scalar(&mut self, scalar: ScalarType, op: IrOp, out: &mut Vec<IrInst>) -> ValueId {
        let id = self.alloc_id();
        out.push(IrInst {
            result: Some(id),
            result_type: IrType::Scalar(scalar),
            op,
        });
        id
    }

    fn try_const_bit(&self, id: ValueId, expected: u64) -> bool {
        self.const_ints
            .get(&id)
            .is_some_and(|&(_, bits)| bits == expected)
    }

    fn emit_opaque_lane_bit(
        &mut self,
        block: BlockId,
        mask: ValueId,
        out: &mut Vec<IrInst>,
    ) -> Option<ValueId> {
        let IrType::Scalar(scalar @ (ScalarType::U32 | ScalarType::U64)) =
            self.val_types.get(&mask).copied()?
        else {
            return None;
        };
        let (lane, one, zero) = match scalar {
            ScalarType::U32 => (self.cache.lane_u32?, self.cache.u32_1?, self.cache.u32_0?),
            ScalarType::U64 => (self.cache.lane_u64?, self.cache.u64_1?, self.cache.u64_0?),
            _ => return None,
        };
        let shifted = self.push_scalar(
            scalar,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: mask,
                rhs: lane,
            },
            out,
        );
        let bit = self.push_scalar(
            scalar,
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: shifted,
                rhs: one,
            },
            out,
        );
        let pred = self.push_bool(
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: bit,
                rhs: zero,
            },
            out,
        );
        self.block_lane_bits.extend([((block, mask), pred)]);
        Some(pred)
    }

    fn materialize_lane_bit(
        &mut self,
        block: BlockId,
        mask: ValueId,
        depth: usize,
        out: &mut Vec<IrInst>,
    ) -> Option<ValueId> {
        let mask = self.resolve(mask);
        if let Some(&cached) = self.block_lane_bits.get(&(block, mask)) {
            return Some(cached);
        }
        if depth > 64 {
            return self.emit_opaque_lane_bit(block, mask, out);
        }
        let computed = match self.mask_defs.get(&mask).cloned() {
            Some(MaskDef::ConstBool(true)) => Some(self.const_true),
            Some(MaskDef::ConstBool(false)) => Some(self.const_false),
            Some(MaskDef::Ballot(pred)) => Some(self.resolve(pred)),
            Some(MaskDef::Not(inner)) if self.has_ballot.contains(&mask) => {
                let b = self.materialize_lane_bit(block, inner, depth + 1, out)?;
                Some(self.emit_bool_not(b, out))
            }
            Some(MaskDef::Bin(op, lhs, rhs)) if self.has_ballot.contains(&mask) => {
                let lb = self.materialize_lane_bit(block, lhs, depth + 1, out)?;
                let rb = self.materialize_lane_bit(block, rhs, depth + 1, out)?;
                Some(self.emit_bool_bin(op, lb, rb, out))
            }
            Some(MaskDef::Select(cond, t, f)) if self.has_ballot.contains(&mask) => {
                let tb = self.materialize_lane_bit(block, t, depth + 1, out)?;
                let fb = self.materialize_lane_bit(block, f, depth + 1, out)?;
                if tb == fb {
                    Some(tb)
                } else {
                    Some(self.push_bool(
                        IrOp::Select {
                            cond: self.resolve(cond),
                            if_true: tb,
                            if_false: fb,
                        },
                        out,
                    ))
                }
            }
            _ => self.emit_opaque_lane_bit(block, mask, out),
        }?;
        self.block_lane_bits.extend([((block, mask), computed)]);
        Some(computed)
    }

    fn record_const(&mut self, res: ValueId, scalar: ScalarType, bits: u64) {
        self.const_ints.extend([(res, (scalar, bits))]);
        match (scalar, bits) {
            (ScalarType::U32, 0) => {
                if self.cache.u32_0.is_none() {
                    self.cache.u32_0 = Some(res);
                }
                self.mask_defs.extend([(res, MaskDef::ConstBool(false))]);
            }
            (ScalarType::U32, 1) if self.cache.u32_1.is_none() => self.cache.u32_1 = Some(res),
            (ScalarType::U64, 0) => {
                if self.cache.u64_0.is_none() {
                    self.cache.u64_0 = Some(res);
                }
                self.mask_defs.extend([(res, MaskDef::ConstBool(false))]);
            }
            (ScalarType::U64, 1) if self.cache.u64_1.is_none() => self.cache.u64_1 = Some(res),
            (ScalarType::U32, b) if b == u64::from(u32::MAX) => {
                self.mask_defs.extend([(res, MaskDef::ConstBool(true))]);
            }
            (ScalarType::U64, u64::MAX) => {
                self.mask_defs.extend([(res, MaskDef::ConstBool(true))]);
            }
            _ => {}
        }
    }

    fn record_binary(
        &mut self,
        res: ValueId,
        result_type: IrType,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let (l, r) = (self.resolve(lhs), self.resolve(rhs));
        if op == BinaryOp::ShrLogical && self.lane_ids.contains(&r) {
            self.shift_by_lane.extend([(res, l)]);
            return;
        }
        if !matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor) {
            return;
        }
        if op == BinaryOp::BitAnd {
            if let Some(&mask) = self.shift_by_lane.get(&l)
                && self.try_const_bit(r, 1)
            {
                self.bit_of_mask.extend([(res, mask)]);
            } else if let Some(&mask) = self.shift_by_lane.get(&r)
                && self.try_const_bit(l, 1)
            {
                self.bit_of_mask.extend([(res, mask)]);
            }
        }
        if matches!(
            result_type,
            IrType::Scalar(ScalarType::U32 | ScalarType::U64)
        ) {
            if self.has_ballot.contains(&l) || self.has_ballot.contains(&r) {
                self.has_ballot.extend([res]);
            }
            self.mask_defs.extend([(res, MaskDef::Bin(op, l, r))]);
        }
    }

    fn record_not(&mut self, res: ValueId, result_type: IrType, value: ValueId) {
        let v = self.resolve(value);
        if matches!(
            result_type,
            IrType::Scalar(ScalarType::U32 | ScalarType::U64)
        ) {
            if self.has_ballot.contains(&v) {
                self.has_ballot.extend([res]);
            }
            self.mask_defs.extend([(res, MaskDef::Not(v))]);
        } else if result_type == IrType::Scalar(ScalarType::Bool) {
            if v == self.const_true {
                self.replacements.extend([(res, self.const_false)]);
            } else if v == self.const_false {
                self.replacements.extend([(res, self.const_true)]);
            } else if let Some(&orig) = self.bool_not.get(&v) {
                self.replacements.extend([(res, orig)]);
            } else {
                self.bool_not.extend([(res, v)]);
            }
        }
    }

    fn record_select(
        &mut self,
        res: ValueId,
        result_type: IrType,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    ) {
        let (c, t, f) = (
            self.resolve(cond),
            self.resolve(if_true),
            self.resolve(if_false),
        );
        if c == self.const_true || t == f {
            self.replacements.extend([(res, t)]);
        } else if c == self.const_false {
            self.replacements.extend([(res, f)]);
        } else if matches!(
            result_type,
            IrType::Scalar(ScalarType::U32 | ScalarType::U64)
        ) {
            if self.has_ballot.contains(&t) || self.has_ballot.contains(&f) {
                self.has_ballot.extend([res]);
            }
            self.mask_defs.extend([(res, MaskDef::Select(c, t, f))]);
        }
    }

    fn fold_compare(
        &mut self,
        block: BlockId,
        res: ValueId,
        pred: ComparePredicate,
        lhs: ValueId,
        rhs: ValueId,
        out: &mut Vec<IrInst>,
    ) {
        let (l, r) = (self.resolve(lhs), self.resolve(rhs));
        let mask_opt = if let Some(&mask) = self.bit_of_mask.get(&l)
            && self.try_const_bit(r, 0)
        {
            Some(mask)
        } else if let Some(&mask) = self.bit_of_mask.get(&r)
            && self.try_const_bit(l, 0)
        {
            Some(mask)
        } else {
            None
        };
        let Some(mask) = mask_opt.map(|m| self.resolve(m)) else {
            return;
        };
        if self.has_ballot.contains(&mask) {
            if let Some(b) = self.materialize_lane_bit(block, mask, 0, out) {
                let folded = if pred == ComparePredicate::Ne {
                    b
                } else {
                    self.emit_bool_not(b, out)
                };
                self.replacements.extend([(res, folded)]);
            }
        } else if pred == ComparePredicate::Ne {
            self.block_lane_bits.extend([((block, mask), res)]);
        }
    }

    fn inspect_and_fold(&mut self, block: BlockId, inst: &IrInst, out: &mut Vec<IrInst>) {
        let Some(res) = inst.result else {
            return;
        };
        self.val_types.extend([(res, inst.result_type)]);
        match &inst.op {
            IrOp::Const { bits } => {
                if let IrType::Scalar(s) = inst.result_type {
                    self.record_const(res, s, *bits);
                }
            }
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                ..
            } => {
                self.lane_ids.extend([res]);
                if self.cache.lane_u32.is_none() {
                    self.cache.lane_u32 = Some(res);
                }
            }
            IrOp::Convert { value } if self.lane_ids.contains(&self.resolve(*value)) => {
                self.lane_ids.extend([res]);
                if inst.result_type == IrType::Scalar(ScalarType::U64)
                    && self.cache.lane_u64.is_none()
                {
                    self.cache.lane_u64 = Some(res);
                }
            }
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                args,
            } => {
                if let [pred] = args.as_slice() {
                    let pred = self.resolve(*pred);
                    if self.val_types.get(&pred) == Some(&IrType::Scalar(ScalarType::Bool))
                        && !self.const_ints.contains_key(&pred)
                    {
                        self.mask_defs.extend([(res, MaskDef::Ballot(pred))]);
                        self.has_ballot.extend([res]);
                    }
                }
            }
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            } => self.record_not(res, inst.result_type, *value),
            IrOp::Binary { op, lhs, rhs } => {
                self.record_binary(res, inst.result_type, *op, *lhs, *rhs);
            }
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => self.record_select(res, inst.result_type, *cond, *if_true, *if_false),
            IrOp::Compare {
                predicate: pred @ (ComparePredicate::Ne | ComparePredicate::Eq),
                lhs,
                rhs,
            } if inst.result_type == IrType::Scalar(ScalarType::Bool) => {
                self.fold_compare(block, res, *pred, *lhs, *rhs, out);
            }
            _ => {}
        }
    }
}

pub fn fold_lane_mask_bits(module: &mut IrModule) {
    if module.blocks.is_empty() {
        return;
    }
    let mut ctx = FoldContext::new(module);
    let entry_id = module.entry_block;
    for block in &mut module.blocks {
        let block_id = block.id;
        let old = std::mem::take(&mut block.instructions);
        let mut new_insts = Vec::with_capacity(old.len());
        if block_id == entry_id {
            for (id, bits) in [(ctx.const_false, 0), (ctx.const_true, 1)] {
                new_insts.push(IrInst {
                    result: Some(id),
                    result_type: IrType::Scalar(ScalarType::Bool),
                    op: IrOp::Const { bits },
                });
                ctx.val_types
                    .extend([(id, IrType::Scalar(ScalarType::Bool))]);
            }
        }
        for mut inst in old {
            map_uses_in_op(&mut inst.op, &mut |u| *u = ctx.resolve(*u));
            new_insts.push(inst);
            let mut extra = Vec::new();
            ctx.inspect_and_fold(block_id, &new_insts[new_insts.len() - 1], &mut extra);
            new_insts.extend(extra);
        }
        block.instructions = new_insts;
    }
    if !ctx.replacements.is_empty() {
        for block in &mut module.blocks {
            for inst in &mut block.instructions {
                map_uses_in_op(&mut inst.op, &mut |u| *u = ctx.resolve(*u));
            }
        }
    }
}
