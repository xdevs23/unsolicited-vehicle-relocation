// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BinaryOp, BlockId, IrBlock, IrInst, IrModule, IrOp, IrType, ScalarType, ValueId};

pub(crate) const fn is_terminator(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Branch { .. } | IrOp::BranchConditional { .. } | IrOp::Return | IrOp::Unreachable
    )
}

pub(crate) const fn scalar_bit_width(scalar: ScalarType) -> u32 {
    match scalar {
        ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => 16,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 32,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 64,
    }
}

pub(crate) const fn is_int_scalar(scalar: ScalarType) -> bool {
    matches!(
        scalar,
        ScalarType::I16
            | ScalarType::U16
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::I64
            | ScalarType::U64
    )
}

pub(crate) const fn is_signed_int_scalar(scalar: ScalarType) -> bool {
    matches!(scalar, ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
}

pub(crate) const fn is_float_scalar(scalar: ScalarType) -> bool {
    matches!(scalar, ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
}

pub(crate) const fn type_scalar(ty: IrType) -> Option<ScalarType> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) | IrType::Vector { scalar: s, .. } => Some(s),
    }
}

pub(crate) const fn type_lanes(ty: IrType) -> Option<u8> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(_) => Some(1),
        IrType::Vector { lanes, .. } => Some(lanes),
    }
}

pub(crate) const fn type_bit_width(ty: IrType) -> Option<u32> {
    match ty {
        IrType::Void => None,
        IrType::Scalar(s) => Some(scalar_bit_width(s)),
        IrType::Vector { lanes, scalar } => Some(scalar_bit_width(scalar) * (lanes as u32)),
    }
}

pub(crate) const fn type_byte_size(ty: IrType) -> Option<u64> {
    match type_bit_width(ty) {
        Some(bits) => Some((bits as u64).div_ceil(8)),
        None => None,
    }
}

pub(crate) const fn is_dce_root(inst: &IrInst) -> bool {
    matches!(
        inst.op,
        IrOp::BufferStore { .. }
            | IrOp::BufferMaskedStore { .. }
            | IrOp::BufferFormatStore { .. }
            | IrOp::BufferAtomic { .. }
            | IrOp::BufferAtomicCompareExchange { .. }
            | IrOp::GlobalStore { .. }
            | IrOp::GlobalAtomic { .. }
            | IrOp::GlobalAtomicCompareExchange { .. }
            | IrOp::ImageStore { .. }
            | IrOp::ImageAtomic { .. }
            | IrOp::ImageAtomicCompareExchange { .. }
            | IrOp::SharedStore { .. }
            | IrOp::SharedAtomic { .. }
            | IrOp::SharedAtomicCompareExchange { .. }
            | IrOp::StoreOutput { .. }
            | IrOp::StoreBuiltIn { .. }
            | IrOp::SetMeshOutputs { .. }
            | IrOp::StoreMeshPosition { .. }
            | IrOp::StoreMeshOutput { .. }
            | IrOp::StoreMeshPrimitive { .. }
            | IrOp::Barrier { .. }
            | IrOp::LoopMerge { .. }
            | IrOp::Branch { .. }
            | IrOp::BranchConditional { .. }
            | IrOp::Demote { .. }
            | IrOp::Return
            | IrOp::Unreachable
    )
}

pub(crate) fn is_gvn_eligible(inst: &IrInst) -> bool {
    if inst.result.is_none() {
        return false;
    }
    matches!(
        inst.op,
        IrOp::Const { .. }
            | IrOp::Unary { .. }
            | IrOp::Binary { .. }
            | IrOp::Fma { .. }
            | IrOp::BitFieldExtract { .. }
            | IrOp::BitFieldInsert { .. }
            | IrOp::Compare { .. }
            | IrOp::Select { .. }
            | IrOp::Convert { .. }
            | IrOp::Bitcast { .. }
            | IrOp::Construct { .. }
            | IrOp::Extract { .. }
            | IrOp::Insert { .. }
            | IrOp::BufferStride { .. }
            | IrOp::BufferByteLength { .. }
            | IrOp::BufferGuestAddress { .. }
            | IrOp::LoadRootConstant { .. }
            | IrOp::LoadCodeData { .. }
            | IrOp::LoadInput { .. }
            | IrOp::LoadBuiltIn(_)
    )
}

pub(crate) fn is_pure_trap_free(inst: &IrInst) -> bool {
    if !is_gvn_eligible(inst) {
        return false;
    }
    if let IrOp::Binary { op, .. } = inst.op
        && matches!(op, BinaryOp::Div | BinaryOp::Rem)
        && type_scalar(inst.result_type).is_some_and(is_int_scalar)
    {
        return false;
    }
    true
}

pub(crate) fn trivial_phi_value(
    phi_id: ValueId,
    incoming: &[(BlockId, ValueId)],
) -> Option<ValueId> {
    let mut unique: Option<ValueId> = None;
    for &(_, val) in incoming {
        if val == phi_id {
            continue;
        }
        match unique {
            None => unique = Some(val),
            Some(prev) if prev == val => {}
            Some(_) => return None,
        }
    }
    unique
}

#[must_use]
pub fn block_successors(block: &IrBlock) -> Vec<BlockId> {
    let Some(last) = block.instructions.last() else {
        return Vec::new();
    };
    match last.op {
        IrOp::Branch { target } => vec![target],
        IrOp::BranchConditional {
            true_target,
            false_target,
            ..
        } => {
            if true_target == false_target {
                vec![true_target]
            } else {
                vec![true_target, false_target]
            }
        }
        _ => Vec::new(),
    }
}

pub(crate) fn block_loop_merge(block: &IrBlock) -> Option<(BlockId, BlockId)> {
    block.instructions.iter().find_map(|inst| match inst.op {
        IrOp::LoopMerge {
            merge_block,
            continue_block,
        } => Some((merge_block, continue_block)),
        _ => None,
    })
}

pub(crate) fn next_value_id(module: &IrModule) -> u32 {
    module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter_map(|i| i.result.map(|v| v.0))
        .max()
        .map_or(0, |m| m.saturating_add(1))
}

#[derive(Debug, Clone)]
pub(crate) struct NaturalLoop {
    pub header: BlockId,
    pub body: BTreeSet<BlockId>,
    pub preheader: Option<BlockId>,
}

#[derive(Debug, Clone)]
pub(crate) struct CfgAnalysis {
    pub entry: BlockId,
    pub rpo: Vec<BlockId>,
    pub rpo_pos: BTreeMap<BlockId, usize>,
    pub preds: BTreeMap<BlockId, Vec<BlockId>>,
    pub succs: BTreeMap<BlockId, Vec<BlockId>>,
    pub idom: BTreeMap<BlockId, BlockId>,
    pub dom_children: BTreeMap<BlockId, Vec<BlockId>>,
}

impl CfgAnalysis {
    pub(crate) fn analyze(module: &IrModule) -> Self {
        let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
        let mut visited = BTreeSet::new();
        let mut postorder = Vec::with_capacity(module.blocks.len());
        let mut stack: Vec<(BlockId, bool)> = Vec::new();
        if by_id.contains_key(&module.entry_block) {
            stack.push((module.entry_block, false));
        }
        while let Some((id, expanded)) = stack.pop() {
            if expanded {
                postorder.push(id);
                continue;
            }
            if !visited.insert(id) {
                continue;
            }
            stack.push((id, true));
            if let Some(block) = by_id.get(&id) {
                for succ in block_successors(block) {
                    if by_id.contains_key(&succ) && !visited.contains(&succ) {
                        stack.push((succ, false));
                    }
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;
        let rpo_pos: BTreeMap<BlockId, usize> =
            rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();

        let mut preds: BTreeMap<BlockId, Vec<BlockId>> =
            rpo.iter().map(|&b| (b, Vec::new())).collect();
        let mut succs: BTreeMap<BlockId, Vec<BlockId>> =
            rpo.iter().map(|&b| (b, Vec::new())).collect();
        for &id in &rpo {
            if let Some(block) = by_id.get(&id) {
                for succ in block_successors(block) {
                    if rpo_pos.contains_key(&succ) {
                        if let Some(s_list) = succs.get_mut(&id) {
                            s_list.push(succ);
                        }
                        if let Some(p_list) = preds.get_mut(&succ) {
                            p_list.push(id);
                        }
                    }
                }
            }
        }

        let idom = compute_idom(module.entry_block, &rpo, &rpo_pos, &preds);
        let mut dom_children: BTreeMap<BlockId, Vec<BlockId>> =
            rpo.iter().map(|&b| (b, Vec::new())).collect();
        for &b in &rpo {
            if b == module.entry_block {
                continue;
            }
            if let Some(&parent) = idom.get(&b)
                && let Some(children) = dom_children.get_mut(&parent)
            {
                children.push(b);
            }
        }

        Self {
            entry: module.entry_block,
            rpo,
            rpo_pos,
            preds,
            succs,
            idom,
            dom_children,
        }
    }

    pub(crate) fn is_reachable(&self, block: BlockId) -> bool {
        self.rpo_pos.contains_key(&block)
    }

    pub(crate) fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        let mut curr = b;
        loop {
            if curr == a {
                return true;
            }
            let Some(&parent) = self.idom.get(&curr) else {
                return false;
            };
            if parent == curr {
                return false;
            }
            curr = parent;
        }
    }

    pub(crate) fn natural_loops(&self, module: &IrModule) -> Vec<NaturalLoop> {
        let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
        let mut latches_by_header: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        for &u in &self.rpo {
            if let Some(s_list) = self.succs.get(&u) {
                for &v in s_list {
                    if self.dominates(v, u) {
                        latches_by_header.entry(v).or_default().push(u);
                    }
                }
            }
        }

        let mut loops = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            let mut body = BTreeSet::from([header]);
            let mut worklist = Vec::new();
            for latch in latches {
                if body.insert(latch) {
                    worklist.push(latch);
                }
            }
            while let Some(node) = worklist.pop() {
                if let Some(p_list) = self.preds.get(&node) {
                    for &p in p_list {
                        if body.insert(p) {
                            worklist.push(p);
                        }
                    }
                }
            }

            let outside_preds: Vec<BlockId> = self
                .preds
                .get(&header)
                .into_iter()
                .flatten()
                .copied()
                .filter(|p| !body.contains(p))
                .collect();
            let preheader = if outside_preds.len() == 1 {
                let candidate = outside_preds[0];
                let valid_preheader = by_id.get(&candidate).is_some_and(|b| {
                    block_loop_merge(b).is_none()
                        && matches!(
                            b.instructions.last().map(|i| &i.op),
                            Some(IrOp::Branch { target }) if *target == header
                        )
                        && self.dominates(candidate, header)
                });
                valid_preheader.then_some(candidate)
            } else {
                None
            };

            loops.push(NaturalLoop {
                header,
                body,
                preheader,
            });
        }
        loops.sort_by_key(|l| (l.body.len(), l.header));
        loops
    }
}

fn intersect_dom(
    mut b1: BlockId,
    mut b2: BlockId,
    rpo_pos: &BTreeMap<BlockId, usize>,
    idom: &BTreeMap<BlockId, BlockId>,
) -> BlockId {
    while b1 != b2 {
        let (Some(mut p1), Some(mut p2)) = (rpo_pos.get(&b1).copied(), rpo_pos.get(&b2).copied())
        else {
            break;
        };
        while p1 > p2 {
            let Some(&next) = idom.get(&b1) else {
                return b2;
            };
            b1 = next;
            let Some(next_p1) = rpo_pos.get(&b1).copied() else {
                return b2;
            };
            p1 = next_p1;
        }
        while p2 > p1 {
            let Some(&next) = idom.get(&b2) else {
                return b1;
            };
            b2 = next;
            let Some(next_p2) = rpo_pos.get(&b2).copied() else {
                return b1;
            };
            p2 = next_p2;
        }
    }
    b1
}

fn compute_idom(
    entry: BlockId,
    rpo: &[BlockId],
    rpo_pos: &BTreeMap<BlockId, usize>,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
) -> BTreeMap<BlockId, BlockId> {
    let mut idom = BTreeMap::new();
    if rpo.is_empty() {
        return idom;
    }
    idom.extend([(entry, entry)]);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let Some(p_list) = preds.get(&b) else {
                continue;
            };
            let mut new_idom: Option<BlockId> = None;
            for &p in p_list {
                if idom.contains_key(&p) {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(curr) => intersect_dom(p, curr, rpo_pos, &idom),
                    });
                }
            }
            if let Some(d) = new_idom
                && idom.get(&b).copied() != Some(d)
            {
                idom.extend([(b, d)]);
                changed = true;
            }
        }
    }
    idom
}

pub(crate) fn value_types(module: &IrModule) -> BTreeMap<ValueId, IrType> {
    let mut map = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result {
                map.extend([(id, inst.result_type)]);
            }
        }
    }
    map
}
