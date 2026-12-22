// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_shader_core::{BlockId, IndexUniformity, IrBlock, IrOp, ResourceRef, SamplerRef, ValueId};

struct ControlDependence {
    block_to_idx: HashMap<BlockId, usize>,
    branch_cond: Vec<Option<ValueId>>,
    direct_cd: Vec<Vec<usize>>,
}

fn mark_reaching_exit(start: usize, rev_succs: &[Vec<usize>], reaches_exit: &mut [bool]) {
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        for &pred in &rev_succs[node] {
            if !reaches_exit[pred] {
                reaches_exit[pred] = true;
                stack.push(pred);
            }
        }
    }
}

fn compute_reverse_rpo(exit_idx: usize, rev_succs: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    let total = rev_succs.len();
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack = vec![(exit_idx, 0usize)];
    visited[exit_idx] = true;
    while let Some((node, next_child)) = stack.pop() {
        if next_child < rev_succs[node].len() {
            let child = rev_succs[node][next_child];
            stack.push((node, next_child + 1));
            if !visited[child] {
                visited[child] = true;
                stack.push((child, 0));
            }
        } else {
            postorder.push(node);
        }
    }
    postorder.reverse();
    let mut rpo_pos = vec![usize::MAX; total];
    for (pos, &node) in postorder.iter().enumerate() {
        rpo_pos[node] = pos;
    }
    (postorder, rpo_pos)
}

fn intersect_post_dom(mut a: usize, mut b: usize, ipdom: &[usize], rpo_pos: &[usize]) -> usize {
    while a != b {
        while rpo_pos[a] > rpo_pos[b] {
            a = ipdom[a];
        }
        while rpo_pos[b] > rpo_pos[a] {
            b = ipdom[b];
        }
    }
    a
}

impl ControlDependence {
    fn build(blocks: &[IrBlock]) -> Self {
        let count = blocks.len();
        let exit_idx = count;
        let mut block_to_idx = HashMap::with_capacity(count);
        for (idx, block) in blocks.iter().enumerate() {
            let prev = block_to_idx.insert(block.id, idx);
            debug_assert!(prev.is_none());
        }

        let mut succs = vec![Vec::new(); count + 1];
        let mut rev_succs = vec![Vec::new(); count + 1];
        let mut branch_cond = vec![None; count];

        for (idx, block) in blocks.iter().enumerate() {
            let term = block.instructions.last().map(|inst| &inst.op);
            match term {
                Some(&IrOp::Branch { target }) => {
                    let target_idx = block_to_idx.get(&target).copied().unwrap_or(exit_idx);
                    succs[idx].push(target_idx);
                }
                Some(&IrOp::BranchConditional {
                    cond,
                    true_target,
                    false_target,
                    ..
                }) => {
                    branch_cond[idx] = Some(cond);
                    let t_idx = block_to_idx.get(&true_target).copied().unwrap_or(exit_idx);
                    let f_idx = block_to_idx.get(&false_target).copied().unwrap_or(exit_idx);
                    succs[idx].push(t_idx);
                    if f_idx != t_idx {
                        succs[idx].push(f_idx);
                    }
                }
                _ => succs[idx].push(exit_idx),
            }
            for &s in &succs[idx] {
                rev_succs[s].push(idx);
            }
        }

        let mut reaches_exit = vec![false; count + 1];
        reaches_exit[exit_idx] = true;
        mark_reaching_exit(exit_idx, &rev_succs, &mut reaches_exit);
        for idx in (0..count).rev() {
            if !reaches_exit[idx] {
                succs[idx].push(exit_idx);
                rev_succs[exit_idx].push(idx);
                reaches_exit[idx] = true;
                mark_reaching_exit(idx, &rev_succs, &mut reaches_exit);
            }
        }

        let (rpo, rpo_pos) = compute_reverse_rpo(exit_idx, &rev_succs);
        let mut ipdom = vec![usize::MAX; count + 1];
        ipdom[exit_idx] = exit_idx;
        let mut changed = true;
        while changed {
            changed = false;
            for &node in rpo.iter().skip(1) {
                let mut new_dom = usize::MAX;
                for &s in &succs[node] {
                    if ipdom[s] == usize::MAX {
                        continue;
                    }
                    new_dom = if new_dom == usize::MAX {
                        s
                    } else {
                        intersect_post_dom(new_dom, s, &ipdom, &rpo_pos)
                    };
                }
                if new_dom != usize::MAX && ipdom[node] != new_dom {
                    ipdom[node] = new_dom;
                    changed = true;
                }
            }
        }

        let mut direct_cd = vec![Vec::new(); count];
        for x in 0..count {
            if branch_cond[x].is_none() {
                continue;
            }
            let stop = ipdom[x];
            for &s in &succs[x] {
                let mut runner = s;
                while runner != exit_idx && runner != stop {
                    if !direct_cd[runner].contains(&x) {
                        direct_cd[runner].push(x);
                    }
                    runner = ipdom[runner];
                }
            }
        }

        Self {
            block_to_idx,
            branch_cond,
            direct_cd,
        }
    }

    fn push_controlling_conditions(
        &self,
        pred: BlockId,
        visited_blocks: &mut HashSet<usize>,
        val_stack: &mut Vec<ValueId>,
    ) -> bool {
        let Some(&pred_idx) = self.block_to_idx.get(&pred) else {
            return false;
        };
        let mut worklist = Vec::new();
        if visited_blocks.insert(pred_idx) {
            if let Some(cond) = self.branch_cond[pred_idx] {
                val_stack.push(cond);
            }
            worklist.push(pred_idx);
        }
        while let Some(block_idx) = worklist.pop() {
            for &ctrl in &self.direct_cd[block_idx] {
                if let Some(cond) = self.branch_cond[ctrl] {
                    val_stack.push(cond);
                }
                if visited_blocks.insert(ctrl) {
                    worklist.push(ctrl);
                }
            }
        }
        true
    }
}

fn is_draw_uniform_value(
    root: ValueId,
    defs: &HashMap<ValueId, &IrOp>,
    cd: &ControlDependence,
) -> bool {
    let mut stack = vec![root];
    let mut visited_vals = HashSet::new();
    let mut visited_cd_blocks = HashSet::new();
    while let Some(val) = stack.pop() {
        if !visited_vals.insert(val) {
            continue;
        }
        let Some(op) = defs.get(&val) else {
            return false;
        };
        match op {
            IrOp::Const { .. } | IrOp::LoadRootConstant { .. } => {}
            IrOp::Unary { value, .. }
            | IrOp::Convert { value }
            | IrOp::Bitcast { value }
            | IrOp::Extract { vector: value, .. } => stack.push(*value),
            IrOp::Binary { lhs, rhs, .. }
            | IrOp::Compare { lhs, rhs, .. }
            | IrOp::Insert {
                vector: lhs,
                element: rhs,
                ..
            } => {
                stack.push(*lhs);
                stack.push(*rhs);
            }
            IrOp::Fma { a, b, c }
            | IrOp::Select {
                cond: a,
                if_true: b,
                if_false: c,
            }
            | IrOp::BitFieldExtract {
                value: a,
                offset: b,
                count: c,
                ..
            } => {
                stack.push(*a);
                stack.push(*b);
                stack.push(*c);
            }
            IrOp::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                stack.push(*base);
                stack.push(*insert);
                stack.push(*offset);
                stack.push(*count);
            }
            IrOp::Construct { elements } => stack.extend(elements.iter().copied()),
            IrOp::Phi { incoming } => {
                if incoming.is_empty() {
                    return false;
                }
                for &(pred, inc_val) in incoming {
                    stack.push(inc_val);
                    if incoming.len() > 1
                        && !cd.push_controlling_conditions(pred, &mut visited_cd_blocks, &mut stack)
                    {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn resolve_heap_index_uniformity(
    index: ValueId,
    uniformity: &mut IndexUniformity,
    def_refs: &HashMap<ValueId, &IrOp>,
    cd: &ControlDependence,
) {
    *uniformity = if is_draw_uniform_value(index, def_refs, cd) {
        IndexUniformity::DrawUniform
    } else {
        IndexUniformity::NonUniform
    };
}

pub fn resolve_heap_uniformity(blocks: &mut [IrBlock]) {
    let cd = ControlDependence::build(blocks);
    let mut defs: HashMap<ValueId, IrOp> = HashMap::new();
    let mut duplicate_defs: HashSet<ValueId> = HashSet::new();
    for block in blocks.iter() {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && defs.insert(id, inst.op.clone()).is_some()
            {
                let inserted = duplicate_defs.insert(id);
                debug_assert!(inserted || duplicate_defs.contains(&id));
            }
        }
    }
    for id in duplicate_defs {
        let removed = defs.remove(&id);
        debug_assert!(removed.is_some());
    }
    let def_refs: HashMap<ValueId, &IrOp> = defs.iter().map(|(&k, v)| (k, v)).collect();
    for block in blocks.iter_mut() {
        for inst in &mut block.instructions {
            let (res_ref, samp_ref) = match &mut inst.op {
                IrOp::BufferLoad { buffer, .. }
                | IrOp::BufferStride { buffer, .. }
                | IrOp::BufferStore { buffer, .. }
                | IrOp::BufferAtomic { buffer, .. }
                | IrOp::BufferAtomicCompareExchange { buffer, .. } => (Some(buffer), None),
                IrOp::ImageSample {
                    texture, sampler, ..
                }
                | IrOp::ImageGather {
                    texture, sampler, ..
                }
                | IrOp::ImageQueryLod {
                    texture, sampler, ..
                } => (Some(texture), Some(sampler)),
                IrOp::ImageQuerySize { texture, .. }
                | IrOp::ImageLoad { texture, .. }
                | IrOp::ImageStore { texture, .. }
                | IrOp::ImageAtomic { texture, .. }
                | IrOp::ImageAtomicCompareExchange { texture, .. } => (Some(texture), None),
                _ => (None, None),
            };
            if let Some(ResourceRef::Heap { index, uniformity }) = res_ref {
                resolve_heap_index_uniformity(*index, uniformity, &def_refs, &cd);
            }
            if let Some(SamplerRef::Heap { index, uniformity }) = samp_ref {
                resolve_heap_index_uniformity(*index, uniformity, &def_refs, &cd);
            }
        }
    }
}
