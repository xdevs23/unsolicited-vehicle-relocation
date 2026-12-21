// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{
    BinaryOp, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};
use crate::ir_cfg::{CfgAnalysis, is_int_scalar, next_value_id, type_scalar};
use crate::ir_const_eval::ConstValue;
use crate::ir_opt_algebra_bits::{simplify_bitfield, simplify_bitwise_binary};
use crate::ir_rewrite::{remap_op_uses, resolve_replacement, substitute_values};

pub(crate) enum SimplifyAction {
    Keep,
    ReplaceWithValue(ValueId),
    ReplaceOp(IrOp),
    EmitConstBinary {
        op: BinaryOp,
        lhs: ValueId,
        const_bits: u64,
        const_ty: IrType,
    },
}

pub(crate) struct InstContext {
    defs: BTreeMap<ValueId, IrInst>,
    consts: BTreeMap<ValueId, ConstValue>,
}

impl InstContext {
    pub(crate) fn const_u64(&self, id: ValueId) -> Option<u64> {
        self.consts.get(&id)?.as_u64()
    }

    pub(crate) fn const_splat(&self, id: ValueId) -> Option<u64> {
        self.consts.get(&id)?.splat_bits()
    }

    pub(crate) fn const_bool(&self, id: ValueId) -> Option<bool> {
        self.consts.get(&id)?.as_bool()
    }

    pub(crate) fn def_op(&self, id: ValueId) -> Option<&IrOp> {
        self.defs.get(&id).map(|i| &i.op)
    }

    pub(crate) fn def_ty(&self, id: ValueId) -> Option<IrType> {
        self.defs.get(&id).map(|i| i.result_type)
    }
}

fn simplify_unary(ctx: &InstContext, op: UnaryOp, value: ValueId) -> SimplifyAction {
    match (op, ctx.def_op(value)) {
        (
            UnaryOp::Not,
            Some(IrOp::Unary {
                op: UnaryOp::Not,
                value: inner,
            }),
        )
        | (
            UnaryOp::Neg,
            Some(IrOp::Unary {
                op: UnaryOp::Neg,
                value: inner,
            }),
        ) => SimplifyAction::ReplaceWithValue(*inner),
        (
            UnaryOp::Abs,
            Some(IrOp::Unary {
                op: UnaryOp::Abs, ..
            }),
        )
        | (
            UnaryOp::Saturate,
            Some(IrOp::Unary {
                op: UnaryOp::Saturate,
                ..
            }),
        ) => SimplifyAction::ReplaceWithValue(value),
        _ => SimplifyAction::Keep,
    }
}

fn simplify_int_arith(
    ctx: &InstContext,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    inst: &IrInst,
    scalar: ScalarType,
) -> SimplifyAction {
    let lc = ctx.const_splat(lhs);
    let rc = ctx.const_splat(rhs);
    match op {
        BinaryOp::Add => {
            if rc == Some(0) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(0) {
                return SimplifyAction::ReplaceWithValue(rhs);
            }
        }
        BinaryOp::Sub => {
            if rc == Some(0) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lhs == rhs {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
        }
        BinaryOp::Mul => {
            if rc == Some(1) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
            if lc == Some(1) {
                return SimplifyAction::ReplaceWithValue(rhs);
            }
            if rc == Some(0) || lc == Some(0) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
        }
        BinaryOp::Div => {
            if rc == Some(1) {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
        }
        BinaryOp::Rem => {
            if rc == Some(1) {
                return SimplifyAction::ReplaceOp(IrOp::Const { bits: 0 });
            }
        }
        BinaryOp::Min | BinaryOp::Max => {
            if lhs == rhs {
                return SimplifyAction::ReplaceWithValue(lhs);
            }
        }
        BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::BitXor
        | BinaryOp::Shl
        | BinaryOp::ShrLogical
        | BinaryOp::ShrArith => {
            return simplify_bitwise_binary(ctx, op, lhs, rhs, inst, scalar);
        }
        _ => {}
    }
    SimplifyAction::Keep
}

fn simplify_compare(
    ctx: &InstContext,
    predicate: ComparePredicate,
    lhs: ValueId,
    rhs: ValueId,
) -> SimplifyAction {
    if lhs == rhs
        && let Some(ty) = ctx.def_ty(lhs)
        && let Some(scalar) = type_scalar(ty)
        && (is_int_scalar(scalar) || scalar == ScalarType::Bool)
    {
        let res = match predicate {
            ComparePredicate::Eq
            | ComparePredicate::OrderedEq
            | ComparePredicate::UnorderedEq
            | ComparePredicate::Le
            | ComparePredicate::OrderedLe
            | ComparePredicate::UnorderedLe
            | ComparePredicate::Ge
            | ComparePredicate::OrderedGe
            | ComparePredicate::UnorderedGe => 1,
            ComparePredicate::Ne
            | ComparePredicate::OrderedNe
            | ComparePredicate::UnorderedNe
            | ComparePredicate::Lt
            | ComparePredicate::OrderedLt
            | ComparePredicate::UnorderedLt
            | ComparePredicate::Gt
            | ComparePredicate::OrderedGt
            | ComparePredicate::UnorderedGt => 0,
        };
        return SimplifyAction::ReplaceOp(IrOp::Const { bits: res });
    }
    SimplifyAction::Keep
}

fn simplify_select(
    ctx: &InstContext,
    cond: ValueId,
    if_true: ValueId,
    if_false: ValueId,
    result_type: IrType,
) -> SimplifyAction {
    if if_true == if_false {
        return SimplifyAction::ReplaceWithValue(if_true);
    }
    if let Some(b) = ctx.const_bool(cond) {
        return SimplifyAction::ReplaceWithValue(if b { if_true } else { if_false });
    }
    if let Some(IrOp::Unary {
        op: UnaryOp::Not,
        value: inner_cond,
    }) = ctx.def_op(cond)
    {
        return SimplifyAction::ReplaceOp(IrOp::Select {
            cond: *inner_cond,
            if_true: if_false,
            if_false: if_true,
        });
    }
    if result_type == IrType::Scalar(ScalarType::Bool)
        && ctx.def_ty(cond) == Some(IrType::Scalar(ScalarType::Bool))
    {
        if ctx.const_bool(if_true) == Some(true) && ctx.const_bool(if_false) == Some(false) {
            return SimplifyAction::ReplaceWithValue(cond);
        }
        if ctx.const_bool(if_true) == Some(false) && ctx.const_bool(if_false) == Some(true) {
            return SimplifyAction::ReplaceOp(IrOp::Unary {
                op: UnaryOp::Not,
                value: cond,
            });
        }
    }
    SimplifyAction::Keep
}

fn simplify_inst(ctx: &InstContext, inst: &IrInst) -> SimplifyAction {
    match &inst.op {
        IrOp::Unary { op, value } => simplify_unary(ctx, *op, *value),
        IrOp::Binary { op, lhs, rhs } => {
            let Some(scalar) = type_scalar(inst.result_type) else {
                return SimplifyAction::Keep;
            };
            if is_int_scalar(scalar) || scalar == ScalarType::Bool {
                simplify_int_arith(ctx, *op, *lhs, *rhs, inst, scalar)
            } else if matches!(op, BinaryOp::Min | BinaryOp::Max) && lhs == rhs {
                SimplifyAction::ReplaceWithValue(*lhs)
            } else {
                SimplifyAction::Keep
            }
        }
        IrOp::BitFieldExtract { .. } | IrOp::BitFieldInsert { .. } => simplify_bitfield(ctx, inst),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => simplify_compare(ctx, *predicate, *lhs, *rhs),
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => simplify_select(ctx, *cond, *if_true, *if_false, inst.result_type),
        IrOp::Convert { value } => {
            if ctx.def_ty(*value) == Some(inst.result_type) {
                SimplifyAction::ReplaceWithValue(*value)
            } else {
                SimplifyAction::Keep
            }
        }
        IrOp::Bitcast { value } => {
            if ctx.def_ty(*value) == Some(inst.result_type) {
                return SimplifyAction::ReplaceWithValue(*value);
            }
            if let Some(IrOp::Bitcast { value: inner }) = ctx.def_op(*value)
                && ctx.def_ty(*inner) == Some(inst.result_type)
            {
                return SimplifyAction::ReplaceWithValue(*inner);
            }
            SimplifyAction::Keep
        }
        IrOp::Extract { vector, index } => {
            let Ok(idx) = usize::try_from(*index) else {
                return SimplifyAction::Keep;
            };
            match ctx.def_op(*vector) {
                Some(IrOp::Construct { elements }) => elements
                    .get(idx)
                    .copied()
                    .map_or(SimplifyAction::Keep, SimplifyAction::ReplaceWithValue),
                Some(IrOp::Insert {
                    vector: base,
                    element,
                    index: ins_idx,
                }) => {
                    if *ins_idx == *index {
                        SimplifyAction::ReplaceWithValue(*element)
                    } else {
                        SimplifyAction::ReplaceOp(IrOp::Extract {
                            vector: *base,
                            index: *index,
                        })
                    }
                }
                _ => SimplifyAction::Keep,
            }
        }
        _ => SimplifyAction::Keep,
    }
}

pub(crate) fn run_algebraic_simplify(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let mut ctx = InstContext {
        defs: BTreeMap::new(),
        consts: BTreeMap::new(),
    };
    let mut next_id = next_value_id(module);
    let mut replacements = BTreeMap::new();
    let mut changed = false;

    let pos_by_id: BTreeMap<_, _> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    for &block_id in &cfg.rpo {
        let Some(&blk_idx) = pos_by_id.get(&block_id) else {
            continue;
        };
        let old_insts = std::mem::take(&mut module.blocks[blk_idx].instructions);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            remap_op_uses(&mut inst.op, &mut |id| {
                let rep = resolve_replacement(&replacements, id);
                if rep != id {
                    changed = true;
                }
                rep
            });
            if let Some(res_id) = inst.result {
                if let IrOp::Const { bits } = inst.op
                    && let Some(cv) = ConstValue::from_const_op(inst.result_type, bits)
                {
                    ctx.consts.extend([(res_id, cv)]);
                }
                match simplify_inst(&ctx, &inst) {
                    SimplifyAction::Keep => {
                        ctx.defs.extend([(res_id, inst.clone())]);
                        new_insts.push(inst);
                    }
                    SimplifyAction::ReplaceWithValue(src) => {
                        replacements.extend([(res_id, src)]);
                        changed = true;
                    }
                    SimplifyAction::ReplaceOp(new_op) => {
                        inst.op = new_op;
                        if let IrOp::Const { bits } = inst.op
                            && let Some(cv) = ConstValue::from_const_op(inst.result_type, bits)
                        {
                            ctx.consts.extend([(res_id, cv)]);
                        }
                        ctx.defs.extend([(res_id, inst.clone())]);
                        new_insts.push(inst);
                        changed = true;
                    }
                    SimplifyAction::EmitConstBinary {
                        op,
                        lhs,
                        const_bits,
                        const_ty,
                    } => {
                        let const_id = ValueId(next_id);
                        next_id = next_id.saturating_add(1);
                        let const_inst = IrInst {
                            result: Some(const_id),
                            result_type: const_ty,
                            op: IrOp::Const { bits: const_bits },
                        };
                        if let Some(cv) = ConstValue::from_const_op(const_ty, const_bits) {
                            ctx.consts.extend([(const_id, cv)]);
                        }
                        ctx.defs.extend([(const_id, const_inst.clone())]);
                        new_insts.push(const_inst);
                        inst.op = IrOp::Binary {
                            op,
                            lhs,
                            rhs: const_id,
                        };
                        ctx.defs.extend([(res_id, inst.clone())]);
                        new_insts.push(inst);
                        changed = true;
                    }
                }
            } else {
                new_insts.push(inst);
            }
        }
        module.blocks[blk_idx].instructions = new_insts;
    }

    if substitute_values(module, &replacements) {
        changed = true;
    }
    changed
}
