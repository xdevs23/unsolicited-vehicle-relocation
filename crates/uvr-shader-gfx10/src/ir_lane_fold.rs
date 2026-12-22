// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType, ShaderStage,
    SubgroupOp, UnaryOp, ValueId,
};

use crate::dense_val::{DenseValMap, DenseValSet};
use crate::ssa_rewrite::map_uses_in_op;

#[derive(Clone, Copy)]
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

fn is_mask_scalar(ty: IrType) -> bool {
    matches!(ty, IrType::Scalar(ScalarType::U32 | ScalarType::U64))
}

fn set_if_none(slot: &mut Option<ValueId>, value: ValueId) {
    if slot.is_none() {
        *slot = Some(value);
    }
}

struct FoldContext {
    next_id: u32,
    const_true: ValueId,
    const_false: ValueId,
    all_lanes_active_at_entry: bool,
    cache: LaneMaskCache,
    val_types: DenseValMap<IrType>,
    const_ints: DenseValMap<(ScalarType, u64)>,
    lane_ids: DenseValSet,
    shift_by_lane: DenseValMap<ValueId>,
    bit_of_mask: DenseValMap<ValueId>,
    mask_defs: DenseValMap<(MaskDef, bool)>,
    block_lane_bits: DenseValMap<(BlockId, ValueId)>,
    bool_not: DenseValMap<ValueId>,
    replacements: DenseValMap<ValueId>,
    has_replacements: bool,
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
        let cap = usize::try_from(max_id.saturating_add(2)).unwrap_or(0);
        let [wx, wy, wz] = module.workgroup_size;
        let total = wx.saturating_mul(wy).saturating_mul(wz);
        let all_lanes_active_at_entry = module.stage == ShaderStage::Compute
            && total > 0
            && total % module.wave_size.lanes() == 0;
        Self {
            next_id: max_id.saturating_add(2),
            const_false: ValueId(max_id),
            const_true: ValueId(max_id.saturating_add(1)),
            all_lanes_active_at_entry,
            cache: LaneMaskCache::default(),
            val_types: DenseValMap::with_len(cap),
            const_ints: DenseValMap::with_len(cap),
            lane_ids: DenseValSet::with_len(cap),
            shift_by_lane: DenseValMap::with_len(cap),
            bit_of_mask: DenseValMap::with_len(cap),
            mask_defs: DenseValMap::with_len(cap),
            block_lane_bits: DenseValMap::with_len(cap),
            bool_not: DenseValMap::with_len(cap),
            replacements: DenseValMap::with_len(cap),
            has_replacements: false,
        }
    }

    fn alloc_id(&mut self) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn record_replacement(&mut self, from: ValueId, to: ValueId) {
        self.replacements.insert(from, to);
        self.has_replacements = true;
    }

    fn resolve(&self, mut id: ValueId) -> ValueId {
        for _ in 0..64 {
            match self.replacements.get(id) {
                Some(next) if next != id => id = next,
                _ => break,
            }
        }
        id
    }

    fn push_scalar(&mut self, scalar: ScalarType, op: IrOp, out: &mut Vec<IrInst>) -> ValueId {
        let id = self.alloc_id();
        out.push(IrInst {
            result: Some(id),
            result_type: IrType::Scalar(scalar),
            op,
        });
        self.val_types.insert(id, IrType::Scalar(scalar));
        id
    }

    fn has_ballot(&self, id: ValueId) -> bool {
        self.mask_defs.get(id).is_some_and(|(_, ballot)| ballot)
    }

    fn record_mask_def(&mut self, res: ValueId, def: MaskDef, ballot: bool) {
        self.mask_defs.insert(res, (def, ballot));
    }

    fn fold_bool_not(&self, value: ValueId) -> Option<ValueId> {
        if value == self.const_true {
            Some(self.const_false)
        } else if value == self.const_false {
            Some(self.const_true)
        } else {
            self.bool_not.get(value)
        }
    }

    fn emit_bool_not(&mut self, value: ValueId, out: &mut Vec<IrInst>) -> ValueId {
        let value = self.resolve(value);
        if let Some(folded) = self.fold_bool_not(value) {
            return folded;
        }
        let id = self.push_scalar(
            ScalarType::Bool,
            IrOp::Unary {
                op: UnaryOp::Not,
                value,
            },
            out,
        );
        self.bool_not.insert(id, value);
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
            _ => self.push_scalar(ScalarType::Bool, IrOp::Binary { op, lhs, rhs }, out),
        }
    }

    fn try_const_bit(&self, id: ValueId, expected: u64) -> bool {
        self.const_ints
            .get(id)
            .is_some_and(|(_, bits)| bits == expected)
    }

    fn match_mapped_with_const(
        &self,
        lhs: ValueId,
        rhs: ValueId,
        map: &DenseValMap<ValueId>,
        expected: u64,
    ) -> Option<ValueId> {
        map.get(lhs)
            .filter(|_| self.try_const_bit(rhs, expected))
            .or_else(|| map.get(rhs).filter(|_| self.try_const_bit(lhs, expected)))
    }

    fn emit_opaque_lane_bit(
        &mut self,
        block: BlockId,
        mask: ValueId,
        out: &mut Vec<IrInst>,
    ) -> Option<ValueId> {
        let IrType::Scalar(scalar @ (ScalarType::U32 | ScalarType::U64)) =
            self.val_types.get(mask)?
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
        let cmp = IrOp::Compare {
            predicate: ComparePredicate::Ne,
            lhs: bit,
            rhs: zero,
        };
        let pred = self.push_scalar(ScalarType::Bool, cmp, out);
        self.block_lane_bits.insert(mask, (block, pred));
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
        if let Some((cached_blk, cached)) = self.block_lane_bits.get(mask)
            && cached_blk == block
        {
            return Some(cached);
        }
        if depth > 64 {
            return self.emit_opaque_lane_bit(block, mask, out);
        }
        let computed = match self.mask_defs.get(mask) {
            Some((MaskDef::ConstBool(true), _)) => Some(self.const_true),
            Some((MaskDef::ConstBool(false), _)) => Some(self.const_false),
            Some((MaskDef::Ballot(pred), _)) => Some(self.resolve(pred)),
            Some((MaskDef::Not(inner), true)) => {
                let b = self.materialize_lane_bit(block, inner, depth + 1, out)?;
                Some(self.emit_bool_not(b, out))
            }
            Some((MaskDef::Bin(op, lhs, rhs), true)) => {
                let lb = self.materialize_lane_bit(block, lhs, depth + 1, out)?;
                let rb = self.materialize_lane_bit(block, rhs, depth + 1, out)?;
                Some(self.emit_bool_bin(op, lb, rb, out))
            }
            Some((MaskDef::Select(cond, t, f), true)) => {
                let tb = self.materialize_lane_bit(block, t, depth + 1, out)?;
                let fb = self.materialize_lane_bit(block, f, depth + 1, out)?;
                Some(if tb == fb {
                    tb
                } else {
                    let sel = IrOp::Select {
                        cond: self.resolve(cond),
                        if_true: tb,
                        if_false: fb,
                    };
                    self.push_scalar(ScalarType::Bool, sel, out)
                })
            }
            _ => self.emit_opaque_lane_bit(block, mask, out),
        }?;
        self.block_lane_bits.insert(mask, (block, computed));
        Some(computed)
    }

    fn record_const(&mut self, res: ValueId, scalar: ScalarType, bits: u64) {
        self.const_ints.insert(res, (scalar, bits));
        match (scalar, bits) {
            (ScalarType::Bool, 0) => self.record_replacement(res, self.const_false),
            (ScalarType::Bool, _) => self.record_replacement(res, self.const_true),
            (ScalarType::U32, 0) => {
                set_if_none(&mut self.cache.u32_0, res);
                self.record_mask_def(res, MaskDef::ConstBool(false), false);
            }
            (ScalarType::U32, 1) => set_if_none(&mut self.cache.u32_1, res),
            (ScalarType::U64, 0) => {
                set_if_none(&mut self.cache.u64_0, res);
                self.record_mask_def(res, MaskDef::ConstBool(false), false);
            }
            (ScalarType::U64, 1) => set_if_none(&mut self.cache.u64_1, res),
            (ScalarType::U32, b) if b == u64::from(u32::MAX) => {
                self.record_mask_def(res, MaskDef::ConstBool(true), false);
            }
            (ScalarType::U64, u64::MAX) => {
                self.record_mask_def(res, MaskDef::ConstBool(true), false);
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
        if op == BinaryOp::ShrLogical && self.lane_ids.contains(r) {
            self.shift_by_lane.insert(res, l);
            return;
        }
        if !matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor) {
            return;
        }
        if op == BinaryOp::BitAnd
            && let Some(mask) = self.match_mapped_with_const(l, r, &self.shift_by_lane, 1)
        {
            self.bit_of_mask.insert(res, mask);
        }
        if is_mask_scalar(result_type) {
            let ballot = self.has_ballot(l) || self.has_ballot(r);
            self.record_mask_def(res, MaskDef::Bin(op, l, r), ballot);
        }
    }

    fn record_not(&mut self, res: ValueId, result_type: IrType, value: ValueId) {
        let v = self.resolve(value);
        if is_mask_scalar(result_type) {
            self.record_mask_def(res, MaskDef::Not(v), self.has_ballot(v));
        } else if result_type == IrType::Scalar(ScalarType::Bool) {
            if let Some(folded) = self.fold_bool_not(v) {
                self.record_replacement(res, folded);
            } else {
                self.bool_not.insert(res, v);
            }
        }
    }

    fn record_select(&mut self, res: ValueId, ty: IrType, cond: ValueId, t: ValueId, f: ValueId) {
        let (c, t, f) = (self.resolve(cond), self.resolve(t), self.resolve(f));
        if c == self.const_true || t == f {
            self.record_replacement(res, t);
        } else if c == self.const_false {
            self.record_replacement(res, f);
        } else if is_mask_scalar(ty) {
            let ballot = self.has_ballot(t) || self.has_ballot(f);
            self.record_mask_def(res, MaskDef::Select(c, t, f), ballot);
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
        let Some(mask) = self
            .match_mapped_with_const(l, r, &self.bit_of_mask, 0)
            .map(|m| self.resolve(m))
        else {
            return;
        };
        if !self.has_ballot(mask) {
            if pred == ComparePredicate::Ne {
                self.block_lane_bits.insert(mask, (block, res));
            }
            return;
        }
        if let Some(b) = self.materialize_lane_bit(block, mask, 0, out) {
            let folded = if pred == ComparePredicate::Ne {
                b
            } else {
                self.emit_bool_not(b, out)
            };
            self.record_replacement(res, folded);
        }
    }

    fn inspect_and_fold(&mut self, block: BlockId, inst: &IrInst, out: &mut Vec<IrInst>) {
        let Some(res) = inst.result else {
            return;
        };
        self.val_types.insert(res, inst.result_type);
        match &inst.op {
            IrOp::Const { bits } => {
                if let IrType::Scalar(s) = inst.result_type {
                    self.record_const(res, s, *bits);
                }
            }
            IrOp::Subgroup { op, args } => match (op, args.as_slice()) {
                (SubgroupOp::LaneId, _) => {
                    self.lane_ids.insert(res);
                    set_if_none(&mut self.cache.lane_u32, res);
                }
                (SubgroupOp::Ballot, [pred]) => {
                    let pred = self.resolve(*pred);
                    if self.val_types.get(pred) == Some(IrType::Scalar(ScalarType::Bool)) {
                        let is_const = self.const_ints.get(pred).is_some();
                        if !is_const || (self.all_lanes_active_at_entry && pred == self.const_true)
                        {
                            self.record_mask_def(res, MaskDef::Ballot(pred), true);
                        }
                    }
                }
                _ => {}
            },
            IrOp::Convert { value } if self.lane_ids.contains(self.resolve(*value)) => {
                self.lane_ids.insert(res);
                if inst.result_type == IrType::Scalar(ScalarType::U64) {
                    set_if_none(&mut self.cache.lane_u64, res);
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
            let ty = IrType::Scalar(ScalarType::Bool);
            for (id, bits) in [(ctx.const_false, 0), (ctx.const_true, 1)] {
                new_insts.push(IrInst {
                    result: Some(id),
                    result_type: ty,
                    op: IrOp::Const { bits },
                });
                ctx.val_types.insert(id, ty);
                ctx.const_ints.insert(id, (ScalarType::Bool, bits));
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
    if ctx.has_replacements {
        for inst in module.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
            map_uses_in_op(&mut inst.op, &mut |u| *u = ctx.resolve(*u));
        }
    }
}
