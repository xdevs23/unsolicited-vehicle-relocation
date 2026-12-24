// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use crate::ir::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, IrInst, IrModule, IrOp, IrType, ResourceRef,
    UnaryOp, ValueId,
};
use crate::ir_cfg::{CfgAnalysis, is_gvn_eligible, is_int_scalar, type_scalar};
use crate::ir_rewrite::{remap_op_uses, resolve_replacement, substitute_values};
use crate::stage::InterpolationMode;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GvnExpr {
    Const {
        ty: IrType,
        bits: u64,
    },
    Unary {
        ty: IrType,
        op: UnaryOp,
        value: ValueId,
    },
    Binary {
        ty: IrType,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Fma {
        ty: IrType,
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    BitFieldExtract {
        ty: IrType,
        value: ValueId,
        offset: ValueId,
        count: ValueId,
        signed: bool,
    },
    BitFieldInsert {
        ty: IrType,
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    Compare {
        ty: IrType,
        predicate: ComparePredicate,
        lhs: ValueId,
        rhs: ValueId,
    },
    Select {
        ty: IrType,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    Convert {
        ty: IrType,
        value: ValueId,
    },
    Bitcast {
        ty: IrType,
        value: ValueId,
    },
    Construct {
        ty: IrType,
        elements: Vec<ValueId>,
    },
    Extract {
        ty: IrType,
        vector: ValueId,
        index: u32,
    },
    Insert {
        ty: IrType,
        vector: ValueId,
        element: ValueId,
        index: u32,
    },
    BufferStride {
        ty: IrType,
        buffer: ResourceRef,
        fallback_stride: u32,
    },
    BufferByteLength {
        ty: IrType,
        buffer: ResourceRef,
    },
    BufferGuestAddress {
        ty: IrType,
        buffer: ResourceRef,
    },
    LoadRootConstant {
        ty: IrType,
        parameter: u32,
        dword: u32,
    },
    LoadCodeData {
        ty: IrType,
        byte_offset: ValueId,
    },
    LoadInput {
        ty: IrType,
        location: u32,
        interpolation: InterpolationMode,
    },
    LoadBuiltIn {
        ty: IrType,
        kind: BuiltInKind,
    },
}

fn is_commutative_binary(op: BinaryOp, ty: IrType) -> bool {
    match op {
        BinaryOp::Add
        | BinaryOp::Mul
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::BitXor
        | BinaryOp::MulLegacy
        | BinaryOp::MulHigh => true,
        BinaryOp::Min | BinaryOp::Max => type_scalar(ty).is_some_and(is_int_scalar),
        _ => false,
    }
}

const fn is_symmetric_compare(pred: ComparePredicate) -> bool {
    matches!(
        pred,
        ComparePredicate::Eq
            | ComparePredicate::Ne
            | ComparePredicate::OrderedEq
            | ComparePredicate::OrderedNe
            | ComparePredicate::UnorderedEq
            | ComparePredicate::UnorderedNe
    )
}

fn canonical_pair(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a <= b { (a, b) } else { (b, a) }
}

fn expr_for_pure_resource(ty: IrType, op: &IrOp) -> Option<GvnExpr> {
    match op {
        IrOp::Convert { value } => Some(GvnExpr::Convert { ty, value: *value }),
        IrOp::Bitcast { value } => Some(GvnExpr::Bitcast { ty, value: *value }),
        IrOp::Construct { elements } => Some(GvnExpr::Construct {
            ty,
            elements: elements.clone(),
        }),
        IrOp::Extract { vector, index } => Some(GvnExpr::Extract {
            ty,
            vector: *vector,
            index: *index,
        }),
        IrOp::Insert {
            vector,
            element,
            index,
        } => Some(GvnExpr::Insert {
            ty,
            vector: *vector,
            element: *element,
            index: *index,
        }),
        IrOp::BufferStride {
            buffer,
            fallback_stride,
        } => Some(GvnExpr::BufferStride {
            ty,
            buffer: *buffer,
            fallback_stride: *fallback_stride,
        }),
        IrOp::BufferByteLength { buffer } => Some(GvnExpr::BufferByteLength {
            ty,
            buffer: *buffer,
        }),
        IrOp::BufferGuestAddress { buffer } => Some(GvnExpr::BufferGuestAddress {
            ty,
            buffer: *buffer,
        }),
        IrOp::LoadRootConstant { parameter, dword } => Some(GvnExpr::LoadRootConstant {
            ty,
            parameter: *parameter,
            dword: *dword,
        }),
        IrOp::LoadCodeData { byte_offset } => Some(GvnExpr::LoadCodeData {
            ty,
            byte_offset: *byte_offset,
        }),
        IrOp::LoadInput {
            location,
            interpolation,
        } => Some(GvnExpr::LoadInput {
            ty,
            location: *location,
            interpolation: *interpolation,
        }),
        IrOp::LoadBuiltIn(kind) => Some(GvnExpr::LoadBuiltIn { ty, kind: *kind }),
        _ => None,
    }
}

fn expr_for_inst(inst: &IrInst) -> Option<GvnExpr> {
    if !is_gvn_eligible(inst) {
        return None;
    }
    let ty = inst.result_type;
    match &inst.op {
        IrOp::Const { bits } => Some(GvnExpr::Const { ty, bits: *bits }),
        IrOp::Unary { op, value } => Some(GvnExpr::Unary {
            ty,
            op: *op,
            value: *value,
        }),
        IrOp::Binary { op, lhs, rhs } => {
            let (l, r) = if is_commutative_binary(*op, ty) {
                canonical_pair(*lhs, *rhs)
            } else {
                (*lhs, *rhs)
            };
            Some(GvnExpr::Binary {
                ty,
                op: *op,
                lhs: l,
                rhs: r,
            })
        }
        IrOp::Fma { a, b, c } => {
            let (x, y) = canonical_pair(*a, *b);
            Some(GvnExpr::Fma {
                ty,
                a: x,
                b: y,
                c: *c,
            })
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => Some(GvnExpr::BitFieldExtract {
            ty,
            value: *value,
            offset: *offset,
            count: *count,
            signed: *signed,
        }),
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => Some(GvnExpr::BitFieldInsert {
            ty,
            base: *base,
            insert: *insert,
            offset: *offset,
            count: *count,
        }),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (l, r) = if is_symmetric_compare(*predicate) {
                canonical_pair(*lhs, *rhs)
            } else {
                (*lhs, *rhs)
            };
            Some(GvnExpr::Compare {
                ty,
                predicate: *predicate,
                lhs: l,
                rhs: r,
            })
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => Some(GvnExpr::Select {
            ty,
            cond: *cond,
            if_true: *if_true,
            if_false: *if_false,
        }),
        other => expr_for_pure_resource(ty, other),
    }
}

struct GvnWalker<'a> {
    module: &'a mut IrModule,
    cfg: &'a CfgAnalysis,
    pos_by_id: BTreeMap<BlockId, usize>,
    table: HashMap<GvnExpr, ValueId>,
    replacements: BTreeMap<ValueId, ValueId>,
    changed: bool,
}

enum GvnFrame {
    Enter(BlockId),
    Exit(Vec<GvnExpr>),
}

impl GvnWalker<'_> {
    fn walk_dom_tree(&mut self, entry: BlockId) {
        let mut stack = vec![GvnFrame::Enter(entry)];
        while let Some(frame) = stack.pop() {
            match frame {
                GvnFrame::Enter(block_id) => {
                    let Some(&blk_idx) = self.pos_by_id.get(&block_id) else {
                        continue;
                    };
                    let mut inserted_keys = Vec::new();
                    let old_insts = std::mem::take(&mut self.module.blocks[blk_idx].instructions);
                    let mut new_insts = Vec::with_capacity(old_insts.len());

                    for mut inst in old_insts {
                        remap_op_uses(&mut inst.op, &mut |id| {
                            let rep = resolve_replacement(&self.replacements, id);
                            if rep != id {
                                self.changed = true;
                            }
                            rep
                        });
                        if let Some(res_id) = inst.result
                            && let Some(expr) = expr_for_inst(&inst)
                        {
                            if let Some(&existing) = self.table.get(&expr) {
                                self.replacements.extend([(res_id, existing)]);
                                self.changed = true;
                                continue;
                            }
                            self.table.extend([(expr.clone(), res_id)]);
                            inserted_keys.push(expr);
                        }
                        new_insts.push(inst);
                    }
                    self.module.blocks[blk_idx].instructions = new_insts;

                    stack.push(GvnFrame::Exit(inserted_keys));
                    if let Some(children) = self.cfg.dom_children.get(&block_id) {
                        for &child in children.iter().rev() {
                            stack.push(GvnFrame::Enter(child));
                        }
                    }
                }
                GvnFrame::Exit(inserted_keys) => {
                    for key in inserted_keys {
                        if self.table.remove(&key).is_none() {
                            break;
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn run_gvn(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    if !cfg.is_reachable(module.entry_block) {
        return false;
    }
    let pos_by_id: BTreeMap<BlockId, usize> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let entry = module.entry_block;
    let (replacements, mut changed) = {
        let mut walker = GvnWalker {
            module,
            cfg: &cfg,
            pos_by_id,
            table: HashMap::new(),
            replacements: BTreeMap::new(),
            changed: false,
        };
        walker.walk_dom_tree(entry);
        (walker.replacements, walker.changed)
    };
    if substitute_values(module, &replacements) {
        changed = true;
    }
    changed
}
