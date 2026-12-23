// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{
    BinaryOp, BlockId, CodeDataTable, IrBlock, IrInst, IrModule, IrOp, IrType, ScalarType, ValueId,
};
use crate::ir_cfg::{is_dce_root, is_int_scalar, type_scalar};
use crate::ir_const_eval::{ConstValue, eval_binary, eval_const_op, eval_select, scalar_mask};
use crate::ir_opt_cfg::{can_fold_cond_branch, fold_cond_branch_in_block, normalize_cfg};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lattice {
    Top,
    Constant(ConstValue),
    Bottom,
}

impl Lattice {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Constant(a), Self::Constant(b)) if a == b => Self::Constant(a),
            _ => Self::Bottom,
        }
    }
}

const fn is_const_foldable_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Const { .. }
            | IrOp::Unary { .. }
            | IrOp::Fma { .. }
            | IrOp::BitFieldExtract { .. }
            | IrOp::BitFieldInsert { .. }
            | IrOp::Compare { .. }
            | IrOp::Convert { .. }
            | IrOp::Bitcast { .. }
            | IrOp::Construct { .. }
            | IrOp::Extract { .. }
            | IrOp::Insert { .. }
    )
}

struct SccpState<'a> {
    code_data: Option<&'a CodeDataTable>,
    by_id: BTreeMap<BlockId, &'a IrBlock>,
    users: BTreeMap<ValueId, Vec<(BlockId, usize)>>,
    values: BTreeMap<ValueId, Lattice>,
    exec_blocks: BTreeSet<BlockId>,
    exec_edges: BTreeSet<(BlockId, BlockId)>,
    cfg_worklist: VecDeque<(Option<BlockId>, BlockId)>,
    ssa_worklist: VecDeque<ValueId>,
}

impl<'a> SccpState<'a> {
    fn new(module: &'a IrModule) -> Self {
        let by_id: BTreeMap<BlockId, &'a IrBlock> =
            module.blocks.iter().map(|b| (b.id, b)).collect();
        let mut users: BTreeMap<ValueId, Vec<(BlockId, usize)>> = BTreeMap::new();
        for block in &module.blocks {
            for (idx, inst) in block.instructions.iter().enumerate() {
                inst.op.visit_uses(&mut |val| {
                    users.entry(val).or_default().push((block.id, idx));
                });
            }
        }
        let mut cfg_worklist = VecDeque::new();
        if by_id.contains_key(&module.entry_block) {
            cfg_worklist.push_back((None, module.entry_block));
        }
        Self {
            code_data: module.code_data.as_ref(),
            by_id,
            users,
            values: BTreeMap::new(),
            exec_blocks: BTreeSet::new(),
            exec_edges: BTreeSet::new(),
            cfg_worklist,
            ssa_worklist: VecDeque::new(),
        }
    }

    fn lattice(&self, val: ValueId) -> Lattice {
        self.values.get(&val).copied().unwrap_or(Lattice::Top)
    }

    fn update_value(&mut self, val: ValueId, next: Lattice) {
        let prev = self.lattice(val);
        let merged = prev.meet(next);
        if merged != prev {
            self.values.extend([(val, merged)]);
            self.ssa_worklist.push_back(val);
        }
    }

    fn eval_phi(&self, block_id: BlockId, incoming: &[(BlockId, ValueId)]) -> Lattice {
        let mut acc = Lattice::Top;
        for &(pred, val) in incoming {
            if self.exec_edges.contains(&(pred, block_id)) {
                acc = acc.meet(self.lattice(val));
            }
        }
        acc
    }

    fn eval_binary_lattice(&self, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> Lattice {
        let l = self.lattice(lhs);
        let r = self.lattice(rhs);
        match (l, r) {
            (Lattice::Constant(a), Lattice::Constant(b)) => {
                eval_binary(op, a, b).map_or(Lattice::Bottom, Lattice::Constant)
            }
            (Lattice::Constant(c), Lattice::Bottom) | (Lattice::Bottom, Lattice::Constant(c)) => {
                if let Some(scalar) = type_scalar(c.ty)
                    && (is_int_scalar(scalar) || scalar == ScalarType::Bool)
                    && let Some(bits) = c.splat_bits()
                {
                    let mask = scalar_mask(scalar);
                    if op == BinaryOp::BitAnd && bits == 0 {
                        return Lattice::Constant(c);
                    }
                    if op == BinaryOp::BitOr && bits == mask {
                        return Lattice::Constant(c);
                    }
                    if op == BinaryOp::Mul && is_int_scalar(scalar) && bits == 0 {
                        return Lattice::Constant(c);
                    }
                }
                Lattice::Bottom
            }
            (Lattice::Bottom, Lattice::Bottom) => Lattice::Bottom,
            _ => Lattice::Top,
        }
    }

    fn eval_select_lattice(&self, cond: ValueId, if_true: ValueId, if_false: ValueId) -> Lattice {
        let true_arm = self.lattice(if_true);
        let false_arm = self.lattice(if_false);
        match self.lattice(cond) {
            Lattice::Top => Lattice::Top,
            Lattice::Constant(mask) => match (mask.as_bool(), true_arm, false_arm) {
                (Some(true), arm, _) | (Some(false), _, arm) => arm,
                (None, Lattice::Constant(t), Lattice::Constant(f)) => {
                    eval_select(mask, t, f).map_or(Lattice::Bottom, Lattice::Constant)
                }
                (None, Lattice::Bottom, _) | (None, _, Lattice::Bottom) => Lattice::Bottom,
                (None, Lattice::Top, _) | (None, _, Lattice::Top) => Lattice::Top,
            },
            Lattice::Bottom => true_arm.meet(false_arm),
        }
    }

    fn eval_code_data_load(&self, result_type: IrType, byte_offset: ValueId) -> Lattice {
        match self.lattice(byte_offset) {
            Lattice::Constant(offset) => self
                .code_data
                .zip(offset.as_u64().and_then(|bits| u32::try_from(bits).ok()))
                .and_then(|(table, byte)| {
                    ConstValue::from_const_op(result_type, u64::from(table.load(byte)))
                })
                .map_or(Lattice::Bottom, Lattice::Constant),
            unresolved => unresolved,
        }
    }

    fn eval_inst_lattice(&self, block_id: BlockId, inst: &IrInst) -> Lattice {
        match &inst.op {
            IrOp::Phi { incoming } => self.eval_phi(block_id, incoming),
            IrOp::Binary { op, lhs, rhs } => self.eval_binary_lattice(*op, *lhs, *rhs),
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => self.eval_select_lattice(*cond, *if_true, *if_false),
            IrOp::LoadCodeData { byte_offset } => {
                self.eval_code_data_load(inst.result_type, *byte_offset)
            }
            op if is_const_foldable_op(op) => {
                let mut saw_bottom = false;
                let mut saw_top = false;
                op.visit_uses(&mut |id| match self.lattice(id) {
                    Lattice::Bottom => saw_bottom = true,
                    Lattice::Top => saw_top = true,
                    Lattice::Constant(_) => {}
                });
                if saw_bottom {
                    return Lattice::Bottom;
                }
                if saw_top {
                    return Lattice::Top;
                }
                eval_const_op(op, inst.result_type, |id| match self.lattice(id) {
                    Lattice::Constant(c) => Some(c),
                    Lattice::Top | Lattice::Bottom => None,
                })
                .map_or(Lattice::Bottom, Lattice::Constant)
            }
            _ => Lattice::Bottom,
        }
    }

    fn visit_inst(&mut self, block_id: BlockId, inst: &IrInst) {
        if let Some(res_id) = inst.result {
            let next = self.eval_inst_lattice(block_id, inst);
            self.update_value(res_id, next);
            return;
        }
        match inst.op {
            IrOp::Branch { target } => {
                self.cfg_worklist.push_back((Some(block_id), target));
            }
            IrOp::BranchConditional {
                cond,
                true_target,
                false_target,
                ..
            } => match self.lattice(cond) {
                Lattice::Top => {}
                Lattice::Constant(c) => match c.as_bool() {
                    Some(true) => self.cfg_worklist.push_back((Some(block_id), true_target)),
                    Some(false) => self.cfg_worklist.push_back((Some(block_id), false_target)),
                    None => {
                        self.cfg_worklist.push_back((Some(block_id), true_target));
                        self.cfg_worklist.push_back((Some(block_id), false_target));
                    }
                },
                Lattice::Bottom => {
                    self.cfg_worklist.push_back((Some(block_id), true_target));
                    self.cfg_worklist.push_back((Some(block_id), false_target));
                }
            },
            _ => {}
        }
    }

    fn run(&mut self) {
        while !self.cfg_worklist.is_empty() || !self.ssa_worklist.is_empty() {
            while let Some((from, to)) = self.cfg_worklist.pop_front() {
                if let Some(pred) = from
                    && !self.exec_edges.insert((pred, to))
                {
                    continue;
                }
                let first_visit = self.exec_blocks.insert(to);
                let Some(&block) = self.by_id.get(&to) else {
                    continue;
                };
                if first_visit {
                    for inst in &block.instructions {
                        self.visit_inst(to, inst);
                    }
                } else {
                    for inst in &block.instructions {
                        if matches!(inst.op, IrOp::Phi { .. }) {
                            self.visit_inst(to, inst);
                        } else {
                            break;
                        }
                    }
                }
            }

            while let Some(val) = self.ssa_worklist.pop_front() {
                let Some(use_sites) = self.users.get(&val).cloned() else {
                    continue;
                };
                for (blk_id, idx) in use_sites {
                    if !self.exec_blocks.contains(&blk_id) {
                        continue;
                    }
                    if let Some(&block) = self.by_id.get(&blk_id)
                        && let Some(inst) = block.instructions.get(idx)
                    {
                        self.visit_inst(blk_id, inst);
                    }
                }
            }
        }
    }
}

pub(crate) fn run_sccp(module: &mut IrModule) -> bool {
    let (constants, exec_blocks) = {
        let mut state = SccpState::new(module);
        state.run();
        let mut consts = BTreeMap::new();
        for (val, lat) in state.values {
            if let Lattice::Constant(cv) = lat
                && let Some(bits) = cv.splat_bits()
            {
                consts.extend([(val, bits)]);
            }
        }
        (consts, state.exec_blocks)
    };

    let mut branch_folds: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    for block in &module.blocks {
        if !exec_blocks.contains(&block.id) {
            continue;
        }
        if let Some(IrOp::BranchConditional {
            cond,
            true_target,
            false_target,
            merge_block,
        }) = block.instructions.last().map(|i| &i.op)
            && let Some(&bits) = constants.get(cond)
        {
            let target = if (bits & 1) != 0 {
                *true_target
            } else {
                *false_target
            };
            if can_fold_cond_branch(module, block.id, target, *merge_block) {
                branch_folds.extend([(block.id, target)]);
            }
        }
    }

    let mut changed = false;
    for block in &mut module.blocks {
        if !exec_blocks.contains(&block.id) {
            continue;
        }
        let old_insts = std::mem::take(&mut block.instructions);
        let mut phis = Vec::new();
        let mut folded_phi_consts = Vec::new();
        let mut body = Vec::with_capacity(old_insts.len());

        for mut inst in old_insts {
            if let Some(res_id) = inst.result
                && !is_dce_root(&inst)
                && !matches!(inst.op, IrOp::Const { .. })
                && let Some(&bits) = constants.get(&res_id)
            {
                let was_phi = matches!(inst.op, IrOp::Phi { .. });
                inst.op = IrOp::Const { bits };
                changed = true;
                if was_phi {
                    folded_phi_consts.push(inst);
                    continue;
                }
            }
            if matches!(inst.op, IrOp::Phi { .. }) {
                phis.push(inst);
            } else {
                body.push(inst);
            }
        }
        block.instructions = phis;
        block.instructions.extend(folded_phi_consts);
        block.instructions.extend(body);

        if let Some(&target) = branch_folds.get(&block.id)
            && fold_cond_branch_in_block(block, target)
        {
            changed = true;
        }
    }

    if normalize_cfg(module) {
        changed = true;
    }
    changed
}
