// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BinaryOp, IrBlock, IrInst, IrOp, IrType, ResourceRef, ScalarType, SubgroupOp, ValueId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExprId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ExprKey {
    Const {
        ty: IrType,
        bits: u64,
    },
    LoadRootConstant {
        ty: IrType,
        parameter: u32,
        dword: u32,
    },
    Bitcast {
        ty: IrType,
        value: ExprId,
    },
    Convert {
        ty: IrType,
        value: ExprId,
    },
    Binary {
        ty: IrType,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    BufferLoad {
        ty: IrType,
        binding: u32,
        byte_offset: ExprId,
    },
}

enum JoinInputs {
    Pair([ValueId; 2]),
    Many(Vec<ValueId>),
}

impl JoinInputs {
    fn as_slice(&self) -> &[ValueId] {
        match self {
            Self::Pair(pair) => pair.as_slice(),
            Self::Many(list) => list.as_slice(),
        }
    }
}

const fn const_uint_bits(ty: IrType, bits: u64) -> Option<u64> {
    let IrType::Scalar(scalar) = ty else {
        return None;
    };
    match scalar {
        ScalarType::U16 | ScalarType::I16 => Some(bits & 0xFFFF),
        ScalarType::U32 | ScalarType::I32 => Some(bits & 0xFFFF_FFFF),
        ScalarType::U64 | ScalarType::I64 => Some(bits),
        _ => None,
    }
}

fn children_of(inst: &IrInst) -> [Option<ValueId>; 2] {
    match &inst.op {
        IrOp::Subgroup {
            op: SubgroupOp::BroadcastFirst,
            args,
        } => [args.first().copied(), None],
        IrOp::Bitcast { value }
        | IrOp::Convert { value }
        | IrOp::BufferLoad {
            buffer: ResourceRef::Binding(_),
            byte_offset: value,
            coherent: false,
        } => [Some(*value), None],
        IrOp::Binary { lhs, rhs, .. } => [Some(*lhs), Some(*rhs)],
        _ => [None, None],
    }
}

struct Interner<'a> {
    defs: HashMap<ValueId, &'a IrInst>,
    written_bindings: HashSet<u32>,
    writes_any_buffer: bool,
    intern: HashMap<ExprKey, ExprId>,
    exprs: HashMap<ValueId, ExprId>,
    const_uints: HashMap<ValueId, u64>,
    on_stack: HashSet<ValueId>,
    stack: Vec<ValueId>,
    next_id: u64,
}

impl Interner<'_> {
    fn is_pure_buffer_binding(&self, binding: u32) -> bool {
        !self.writes_any_buffer && !self.written_bindings.contains(&binding)
    }

    fn children_of(&self, inst: &IrInst) -> [Option<ValueId>; 2] {
        match &inst.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding),
                byte_offset,
                coherent: false,
            } if self.is_pure_buffer_binding(*binding) => [Some(*byte_offset), None],
            IrOp::BufferLoad { .. } => [None, None],
            _ => children_of(inst),
        }
    }

    fn fresh_id(&mut self) -> ExprId {
        let id = ExprId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn intern_key(&mut self, key: ExprKey) -> ExprId {
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = self.fresh_id();
        self.intern.extend([(key, id)]);
        id
    }

    fn child_expr(&self, val: ValueId) -> ExprId {
        self.exprs
            .get(&val)
            .copied()
            .unwrap_or(ExprId((1u64 << 32) | u64::from(val.0)))
    }

    fn intern_inst(&mut self, cur: ValueId, inst: &IrInst) -> ExprId {
        let ty = inst.result_type;
        match &inst.op {
            IrOp::Subgroup {
                op: SubgroupOp::BroadcastFirst,
                args,
            } => {
                if let Some(&src) = args.first()
                    && let Some(&src_expr) = self.exprs.get(&src)
                {
                    if let Some(&bits) = self.const_uints.get(&src) {
                        self.const_uints.extend([(cur, bits)]);
                    }
                    src_expr
                } else {
                    self.fresh_id()
                }
            }
            IrOp::Const { bits } => {
                if let Some(u) = const_uint_bits(ty, *bits) {
                    self.const_uints.extend([(cur, u)]);
                }
                self.intern_key(ExprKey::Const { ty, bits: *bits })
            }
            IrOp::LoadRootConstant { parameter, dword } => {
                self.intern_key(ExprKey::LoadRootConstant {
                    ty,
                    parameter: *parameter,
                    dword: *dword,
                })
            }
            IrOp::Bitcast { value } => {
                let value = self.child_expr(*value);
                self.intern_key(ExprKey::Bitcast { ty, value })
            }
            IrOp::Convert { value } => {
                let value = self.child_expr(*value);
                self.intern_key(ExprKey::Convert { ty, value })
            }
            IrOp::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (self.child_expr(*lhs), self.child_expr(*rhs));
                self.intern_key(ExprKey::Binary {
                    ty,
                    op: *op,
                    lhs,
                    rhs,
                })
            }
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding),
                byte_offset,
                coherent: false,
            } if self.is_pure_buffer_binding(*binding) => {
                let byte_offset = self.child_expr(*byte_offset);
                self.intern_key(ExprKey::BufferLoad {
                    ty,
                    binding: *binding,
                    byte_offset,
                })
            }
            _ => self.fresh_id(),
        }
    }

    fn resolve(&mut self, root: ValueId) {
        if self.exprs.contains_key(&root) {
            return;
        }
        self.on_stack.clear();
        self.stack.clear();
        self.stack.push(root);
        while let Some(&cur) = self.stack.last() {
            if self.exprs.contains_key(&cur) {
                self.stack.truncate(self.stack.len() - 1);
                if !self.on_stack.is_empty() {
                    self.on_stack.retain(|&v| v != cur);
                }
                continue;
            }
            let Some(&inst) = self.defs.get(&cur) else {
                let id = self.fresh_id();
                self.exprs.extend([(cur, id)]);
                self.stack.truncate(self.stack.len() - 1);
                continue;
            };
            let [c0, c1] = self.children_of(inst);
            if (c0.is_some() || c1.is_some()) && !self.on_stack.contains(&cur) {
                let mut pushed = false;
                for child in [c0, c1].into_iter().flatten() {
                    if !self.exprs.contains_key(&child) && !self.on_stack.contains(&child) {
                        self.stack.push(child);
                        pushed = true;
                    }
                }
                if pushed {
                    self.on_stack.extend([cur]);
                    continue;
                }
            }
            self.stack.truncate(self.stack.len() - 1);
            if !self.on_stack.is_empty() {
                self.on_stack.retain(|&v| v != cur);
            }
            let expr = self.intern_inst(cur, inst);
            self.exprs.extend([(cur, expr)]);
        }
    }
}

#[derive(Default)]
pub struct ValueEquiv {
    exprs: HashMap<ValueId, ExprId>,
    joins: HashMap<ValueId, JoinInputs>,
    const_uints: HashMap<ValueId, u64>,
}

impl ValueEquiv {
    #[must_use]
    pub fn of_blocks(blocks: &[IrBlock]) -> Self {
        let mut defs = HashMap::new();
        let mut joins = HashMap::new();
        let mut ordered = Vec::new();
        let mut written_bindings = HashSet::new();
        let mut writes_any_buffer = false;
        for block in blocks {
            for inst in &block.instructions {
                match &inst.op {
                    IrOp::BufferStore { buffer, .. }
                    | IrOp::BufferMaskedStore { buffer, .. }
                    | IrOp::BufferFormatStore { buffer, .. }
                    | IrOp::BufferAtomic { buffer, .. }
                    | IrOp::BufferAtomicCompareExchange { buffer, .. } => match *buffer {
                        ResourceRef::Binding(binding) => {
                            written_bindings.extend([binding]);
                        }
                        ResourceRef::Heap { .. } => {
                            writes_any_buffer = true;
                        }
                    },
                    IrOp::GlobalStore { .. }
                    | IrOp::GlobalAtomic { .. }
                    | IrOp::GlobalAtomicCompareExchange { .. } => {
                        writes_any_buffer = true;
                    }
                    _ => {}
                }
                let Some(id) = inst.result else {
                    continue;
                };
                defs.extend([(id, inst)]);
                ordered.push(id);
                match &inst.op {
                    IrOp::Phi { incoming } => {
                        joins.extend([(
                            id,
                            JoinInputs::Many(incoming.iter().map(|&(_, src)| src).collect()),
                        )]);
                    }
                    &IrOp::Select {
                        if_true, if_false, ..
                    } => {
                        joins.extend([(id, JoinInputs::Pair([if_true, if_false]))]);
                    }
                    _ => {}
                }
            }
        }
        let mut interner = Interner {
            defs,
            written_bindings,
            writes_any_buffer,
            intern: HashMap::with_capacity(ordered.len()),
            exprs: HashMap::with_capacity(ordered.len()),
            const_uints: HashMap::new(),
            on_stack: HashSet::new(),
            stack: Vec::new(),
            next_id: 0,
        };
        for id in ordered {
            interner.resolve(id);
        }
        Self {
            exprs: interner.exprs,
            joins,
            const_uints: interner.const_uints,
        }
    }

    #[must_use]
    pub fn expr_of(&self, value: ValueId) -> ExprId {
        self.exprs
            .get(&value)
            .copied()
            .unwrap_or(ExprId((1u64 << 32) | u64::from(value.0)))
    }

    #[must_use]
    pub fn const_uint(&self, value: ValueId) -> Option<u64> {
        self.const_uints.get(&value).copied()
    }

    #[must_use]
    pub fn join_inputs(&self, value: ValueId) -> &[ValueId] {
        self.joins.get(&value).map_or(&[], JoinInputs::as_slice)
    }

    pub fn join_entries(&self) -> impl Iterator<Item = (ValueId, &[ValueId])> {
        self.joins
            .iter()
            .map(|(&result, inputs)| (result, inputs.as_slice()))
    }

    #[must_use]
    pub fn joined_sources(&self, value: ValueId) -> Vec<ValueId> {
        let mut reached = HashSet::new();
        let mut sources = Vec::new();
        let mut pending = vec![value];
        while let Some(cur) = pending.pop() {
            if !reached.insert(cur) {
                continue;
            }
            sources.push(cur);
            if let Some(inputs) = self.joins.get(&cur) {
                pending.extend(inputs.as_slice().iter().copied());
            }
        }
        sources
    }
}

#[cfg(test)]
mod tests {
    use super::ValueEquiv;
    use crate::ir::{BlockId, IrBlock, IrInst, IrOp, IrType, ResourceRef, ScalarType, ValueId};

    fn inst(id: Option<u32>, result_type: IrType, op: IrOp) -> IrInst {
        IrInst {
            result: id.map(ValueId),
            result_type,
            op,
        }
    }

    #[test]
    fn buffer_loads_on_written_binding_get_distinct_expr_ids() {
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
                inst(Some(1), u32_ty, IrOp::Const { bits: 42 }),
                inst(
                    Some(2),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::BufferStore {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        value: ValueId(1),
                        predicate: None,
                        coherent: false,
                    },
                ),
                inst(
                    Some(3),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(
                    Some(4),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(1),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(
                    Some(5),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(1),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];
        let equiv = ValueEquiv::of_blocks(&blocks);
        assert_ne!(equiv.expr_of(ValueId(2)), equiv.expr_of(ValueId(3)));
        assert_eq!(equiv.expr_of(ValueId(4)), equiv.expr_of(ValueId(5)));
    }

    #[test]
    fn global_store_prevents_equating_binding_buffer_loads() {
        let u32_ty = IrType::Scalar(ScalarType::U32);
        let u64_ty = IrType::Scalar(ScalarType::U64);
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
                inst(Some(1), u64_ty, IrOp::Const { bits: 0x1000 }),
                inst(
                    Some(2),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::GlobalStore {
                        addr: ValueId(1),
                        value: ValueId(0),
                        predicate: None,
                        coherent: false,
                    },
                ),
                inst(
                    Some(3),
                    u32_ty,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];
        let equiv = ValueEquiv::of_blocks(&blocks);
        assert_ne!(equiv.expr_of(ValueId(2)), equiv.expr_of(ValueId(3)));
    }
}
