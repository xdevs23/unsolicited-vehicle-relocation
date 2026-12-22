// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IndexUniformity, IrBlock, IrOp, ResourceRef, SamplerRef, ValueId};

use crate::ir_dce::val_idx;

fn block_id_idx(block: BlockId) -> Option<usize> {
    usize::try_from(block.0).ok()
}

#[derive(Clone, Copy)]
enum DefSlot {
    Empty,
    Unique(usize, usize),
    Duplicate,
}

struct ControlDependence {
    block_to_idx: Vec<Option<usize>>,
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

fn build_block_index_map(blocks: &[IrBlock]) -> Vec<Option<usize>> {
    let max_blk = blocks
        .iter()
        .filter_map(|b| block_id_idx(b.id).map(|i| i.saturating_add(1)))
        .max()
        .unwrap_or(0);
    let mut block_to_idx = vec![None; max_blk];
    for (idx, block) in blocks.iter().enumerate() {
        if let Some(b_idx) = block_id_idx(block.id) {
            debug_assert!(block_to_idx[b_idx].is_none());
            block_to_idx[b_idx] = Some(idx);
        }
    }
    block_to_idx
}

impl ControlDependence {
    fn build(blocks: &[IrBlock]) -> Self {
        let count = blocks.len();
        let exit_idx = count;
        let block_to_idx = build_block_index_map(blocks);
        let lookup_blk = |id: BlockId| {
            block_id_idx(id)
                .and_then(|i| block_to_idx.get(i).copied().flatten())
                .unwrap_or(exit_idx)
        };

        let mut succs = vec![Vec::new(); count + 1];
        let mut rev_succs = vec![Vec::new(); count + 1];
        let mut branch_cond = vec![None; count];

        for (idx, block) in blocks.iter().enumerate() {
            let term = block.instructions.last().map(|inst| &inst.op);
            match term {
                Some(&IrOp::Branch { target }) => succs[idx].push(lookup_blk(target)),
                Some(&IrOp::BranchConditional {
                    cond,
                    true_target,
                    false_target,
                    ..
                }) => {
                    branch_cond[idx] = Some(cond);
                    let t_idx = lookup_blk(true_target);
                    let f_idx = lookup_blk(false_target);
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
        visited_blocks: &mut [u32],
        stamp: u32,
        val_stack: &mut Vec<ValueId>,
    ) -> bool {
        let Some(pred_idx) =
            block_id_idx(pred).and_then(|i| self.block_to_idx.get(i).copied().flatten())
        else {
            return false;
        };
        let mut worklist = Vec::new();
        if visited_blocks[pred_idx] != stamp {
            visited_blocks[pred_idx] = stamp;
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
                if visited_blocks[ctrl] != stamp {
                    visited_blocks[ctrl] = stamp;
                    worklist.push(ctrl);
                }
            }
        }
        true
    }
}

struct UniformityScratch {
    visited_vals: Vec<u32>,
    visited_cd_blocks: Vec<u32>,
    stamp: u32,
}

impl UniformityScratch {
    fn new(val_count: usize, block_count: usize) -> Self {
        Self {
            visited_vals: vec![0; val_count],
            visited_cd_blocks: vec![0; block_count],
            stamp: 0,
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.visited_vals.fill(0);
            self.visited_cd_blocks.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

fn is_draw_uniform_value(
    root: ValueId,
    blocks: &[IrBlock],
    defs: &[DefSlot],
    cd: &ControlDependence,
    scratch: &mut UniformityScratch,
) -> bool {
    let stamp = scratch.next_stamp();
    let mut stack = vec![root];
    while let Some(val) = stack.pop() {
        let Some(idx) = val_idx(val) else {
            return false;
        };
        let Some(&slot) = defs.get(idx) else {
            return false;
        };
        if scratch.visited_vals[idx] == stamp {
            continue;
        }
        scratch.visited_vals[idx] = stamp;
        let DefSlot::Unique(b_idx, i_idx) = slot else {
            return false;
        };
        match &blocks[b_idx].instructions[i_idx].op {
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
                        && !cd.push_controlling_conditions(
                            pred,
                            &mut scratch.visited_cd_blocks,
                            stamp,
                            &mut stack,
                        )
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

fn heap_indices_of(op: &IrOp) -> (Option<ValueId>, Option<ValueId>) {
    let (res, samp) = match op {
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
    let res_idx = match res {
        Some(ResourceRef::Heap { index, .. }) => Some(*index),
        _ => None,
    };
    let samp_idx = match samp {
        Some(SamplerRef::Heap { index, .. }) => Some(*index),
        _ => None,
    };
    (res_idx, samp_idx)
}

fn set_heap_uniformity(
    op: &mut IrOp,
    res_uni: Option<IndexUniformity>,
    samp_uni: Option<IndexUniformity>,
) {
    let (res, samp) = match op {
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
    if let (Some(ResourceRef::Heap { uniformity, .. }), Some(u)) = (res, res_uni) {
        *uniformity = u;
    }
    if let (Some(SamplerRef::Heap { uniformity, .. }), Some(u)) = (samp, samp_uni) {
        *uniformity = u;
    }
}

pub fn resolve_heap_uniformity(blocks: &mut [IrBlock]) {
    let mut heap_sites = Vec::new();
    let mut max_val = 0usize;
    for (b_idx, block) in blocks.iter().enumerate() {
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if let Some(id) = inst.result
                && let Some(idx) = val_idx(id)
            {
                max_val = max_val.max(idx.saturating_add(1));
            }
            let (res_idx, samp_idx) = heap_indices_of(&inst.op);
            if res_idx.is_some() || samp_idx.is_some() {
                heap_sites.push((b_idx, i_idx, res_idx, samp_idx));
            }
        }
    }
    if heap_sites.is_empty() {
        return;
    }

    let cd = ControlDependence::build(blocks);
    let mut defs = vec![DefSlot::Empty; max_val];
    for (b_idx, block) in blocks.iter().enumerate() {
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if let Some(id) = inst.result
                && let Some(idx) = val_idx(id)
            {
                defs[idx] = match defs[idx] {
                    DefSlot::Empty => DefSlot::Unique(b_idx, i_idx),
                    DefSlot::Unique(_, _) | DefSlot::Duplicate => DefSlot::Duplicate,
                };
            }
        }
    }

    let mut scratch = UniformityScratch::new(max_val, blocks.len());
    let mut resolved = Vec::with_capacity(heap_sites.len());
    for (b_idx, i_idx, res_idx, samp_idx) in heap_sites {
        let classify = |index: ValueId, sc: &mut UniformityScratch| {
            if is_draw_uniform_value(index, blocks, &defs, &cd, sc) {
                IndexUniformity::DrawUniform
            } else {
                IndexUniformity::NonUniform
            }
        };
        let res_uni = res_idx.map(|id| classify(id, &mut scratch));
        let samp_uni = samp_idx.map(|id| classify(id, &mut scratch));
        resolved.push((b_idx, i_idx, res_uni, samp_uni));
    }

    for (b_idx, i_idx, res_uni, samp_uni) in resolved {
        set_heap_uniformity(&mut blocks[b_idx].instructions[i_idx].op, res_uni, samp_uni);
    }
}
