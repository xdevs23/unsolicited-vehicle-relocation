// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::ir_cfg::block_successors;
use uvr_shader_core::{
    BlockId, BuiltInKind, IndexUniformity, IrBlock, IrModule, IrOp, MemoryScope, ResourceRef,
    SamplerRef, SubgroupOp, ValueId,
};

use crate::cfg_order::order_reachable_blocks_rpo;

struct ReachableCfg<'a> {
    blocks: Vec<&'a IrBlock>,
    id_to_idx: BTreeMap<BlockId, usize>,
    succs: Vec<Vec<usize>>,
    cond_branches: Vec<Option<ValueId>>,
}

fn block_has_workgroup_exec_barrier(block: &IrBlock) -> bool {
    block.instructions.iter().any(|inst| {
        matches!(
            inst.op,
            IrOp::Barrier {
                execution: Some(MemoryScope::Workgroup),
                ..
            }
        )
    })
}

fn build_reachable_cfg(module: &IrModule) -> ReachableCfg<'_> {
    let blocks = order_reachable_blocks_rpo(module);
    let id_to_idx: BTreeMap<BlockId, usize> = blocks
        .iter()
        .enumerate()
        .map(|(idx, block)| (block.id, idx))
        .collect();

    let mut succs = Vec::with_capacity(blocks.len());
    let mut cond_branches = Vec::with_capacity(blocks.len());
    for block in &blocks {
        let s_list: Vec<usize> = block_successors(block)
            .into_iter()
            .filter_map(|target| id_to_idx.get(&target).copied())
            .collect();
        let cond = match block.instructions.last().map(|inst| &inst.op) {
            Some(IrOp::BranchConditional {
                cond,
                true_target,
                false_target,
                ..
            }) if true_target != false_target => Some(*cond),
            _ => None,
        };
        succs.push(s_list);
        cond_branches.push(cond);
    }

    ReachableCfg {
        blocks,
        id_to_idx,
        succs,
        cond_branches,
    }
}

fn reverse_rpo(exit_node: usize, rev_succs: &[Vec<usize>]) -> Vec<usize> {
    let mut visited = vec![false; exit_node + 1];
    let mut postorder = Vec::with_capacity(exit_node + 1);
    let mut stack = vec![(exit_node, false)];
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            postorder.push(node);
            continue;
        }
        if visited[node] {
            continue;
        }
        visited[node] = true;
        stack.push((node, true));
        for &next in &rev_succs[node] {
            if !visited[next] {
                stack.push((next, false));
            }
        }
    }
    postorder.reverse();
    postorder
}

fn intersect_pdom(mut b1: usize, mut b2: usize, rpo_pos: &[usize], ipdom: &[usize]) -> usize {
    while b1 != b2 {
        while rpo_pos[b1] > rpo_pos[b2] {
            let next = ipdom[b1];
            if next == usize::MAX || next == b1 || rpo_pos[next] >= rpo_pos[b1] {
                return b2;
            }
            b1 = next;
        }
        while rpo_pos[b2] > rpo_pos[b1] {
            let next = ipdom[b2];
            if next == usize::MAX || next == b2 || rpo_pos[next] >= rpo_pos[b2] {
                return b1;
            }
            b2 = next;
        }
    }
    b1
}

fn find_sink_scc_header(n: usize, seen: &[bool], succs: &[Vec<usize>]) -> Option<usize> {
    let start = (0..n).find(|&idx| !seen[idx])?;
    let mut index = vec![usize::MAX; n];
    let mut lowlink = vec![usize::MAX; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack = Vec::new();
    let mut dfs_stack = vec![(start, 0usize)];
    let mut next_index = 0usize;

    index[start] = next_index;
    lowlink[start] = next_index;
    next_index += 1;
    on_stack[start] = true;
    tarjan_stack.push(start);

    while let Some((u, edge_idx)) = dfs_stack.pop() {
        if edge_idx < succs[u].len() {
            dfs_stack.push((u, edge_idx + 1));
            let v = succs[u][edge_idx];
            if seen[v] {
                continue;
            }
            if index[v] == usize::MAX {
                index[v] = next_index;
                lowlink[v] = next_index;
                next_index += 1;
                on_stack[v] = true;
                tarjan_stack.push(v);
                dfs_stack.push((v, 0));
            } else if on_stack[v] {
                lowlink[u] = lowlink[u].min(index[v]);
            }
        } else {
            if let Some(&(parent, _)) = dfs_stack.last() {
                lowlink[parent] = lowlink[parent].min(lowlink[u]);
            }
            if lowlink[u] == index[u] {
                let mut min_node = u;
                while let Some(member) = tarjan_stack.pop() {
                    on_stack[member] = false;
                    min_node = min_node.min(member);
                    if member == u {
                        break;
                    }
                }
                return Some(min_node);
            }
        }
    }
    Some(start)
}

fn compute_real_stop(
    succs: &[usize],
    rpo_pos: &[usize],
    ipdom: &[usize],
    exit_node: usize,
) -> usize {
    let mut iter = succs.iter().copied();
    let Some(mut stop) = iter.next() else {
        return exit_node;
    };
    for succ in iter {
        stop = intersect_pdom(stop, succ, rpo_pos, ipdom);
    }
    stop
}

fn compute_immediate_post_dominators(cfg: &ReachableCfg<'_>) -> (Vec<usize>, Vec<usize>) {
    let n = cfg.blocks.len();
    let exit_node = n;
    let mut fwd_succs: Vec<Vec<usize>> = cfg.succs.clone();
    fwd_succs.push(Vec::new());
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];

    for (u, s_list) in cfg.succs.iter().enumerate() {
        if s_list.is_empty() {
            fwd_succs[u].push(exit_node);
            rev_succs[exit_node].push(u);
        } else {
            for &v in s_list {
                rev_succs[v].push(u);
            }
        }
    }

    let mut rpo = reverse_rpo(exit_node, &rev_succs);
    while rpo.len() <= n {
        let mut seen = vec![false; n + 1];
        for &node in &rpo {
            seen[node] = true;
        }
        let Some(unreached) = find_sink_scc_header(n, &seen, &cfg.succs) else {
            break;
        };
        fwd_succs[unreached].push(exit_node);
        rev_succs[exit_node].push(unreached);
        rpo = reverse_rpo(exit_node, &rev_succs);
    }

    let mut rpo_pos = vec![usize::MAX; n + 1];
    for (pos, &node) in rpo.iter().enumerate() {
        rpo_pos[node] = pos;
    }

    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[exit_node] = exit_node;
    let mut changed = true;
    while changed {
        changed = false;
        for &node in &rpo {
            if node == exit_node {
                continue;
            }
            let mut new_ipdom = usize::MAX;
            for &succ in &fwd_succs[node] {
                if ipdom[succ] != usize::MAX {
                    new_ipdom = if new_ipdom == usize::MAX {
                        succ
                    } else {
                        intersect_pdom(succ, new_ipdom, &rpo_pos, &ipdom)
                    };
                }
            }
            if new_ipdom != usize::MAX && ipdom[node] != new_ipdom {
                ipdom[node] = new_ipdom;
                changed = true;
            }
        }
    }

    for entry in &mut ipdom {
        if *entry == usize::MAX {
            *entry = exit_node;
        }
    }
    (ipdom, rpo_pos)
}

fn compute_control_dependences(
    cfg: &ReachableCfg<'_>,
    ipdom: &[usize],
    rpo_pos: &[usize],
) -> Vec<Vec<usize>> {
    let n = cfg.blocks.len();
    let exit_node = n;
    let mut cd_targets = vec![Vec::new(); n];
    for (branch_idx, cond) in cfg.cond_branches.iter().enumerate() {
        if cond.is_none() {
            continue;
        }
        let stop = compute_real_stop(&cfg.succs[branch_idx], rpo_pos, ipdom, exit_node);
        let mut targets = BTreeSet::new();
        for &succ in &cfg.succs[branch_idx] {
            let mut cur = succ;
            while cur != stop && cur != exit_node {
                if !targets.insert(cur) {
                    break;
                }
                let next = ipdom[cur];
                if next == cur {
                    break;
                }
                cur = next;
            }
        }
        cd_targets[branch_idx] = targets.into_iter().collect();
    }
    cd_targets
}

const fn resource_is_non_uniform(resource: ResourceRef) -> bool {
    matches!(
        resource,
        ResourceRef::Heap {
            uniformity: IndexUniformity::NonUniform,
            ..
        }
    )
}

const fn sampler_is_non_uniform(sampler: SamplerRef) -> bool {
    matches!(
        sampler,
        SamplerRef::Heap {
            uniformity: IndexUniformity::NonUniform,
            ..
        }
    )
}

fn has_non_uniform_heap_ref(op: &IrOp) -> bool {
    match op {
        IrOp::BufferLoad { buffer, .. }
        | IrOp::BufferFormatLoad { buffer, .. }
        | IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => resource_is_non_uniform(*buffer),
        IrOp::ImageSample {
            texture, sampler, ..
        }
        | IrOp::ImageGather {
            texture, sampler, ..
        }
        | IrOp::ImageQueryLod {
            texture, sampler, ..
        } => resource_is_non_uniform(*texture) || sampler_is_non_uniform(*sampler),
        IrOp::ImageQuerySize { texture, .. } | IrOp::ImageLoad { texture, .. } => {
            resource_is_non_uniform(*texture)
        }
        _ => false,
    }
}

fn phi_is_non_uniform(
    incoming: &[(BlockId, ValueId)],
    cfg: &ReachableCfg<'_>,
    non_uniform_values: &BTreeSet<ValueId>,
    non_uniform_blocks: &[bool],
) -> bool {
    let mut distinct_vals: Option<ValueId> = None;
    let mut has_multiple_distinct_vals = false;
    let mut has_non_uniform_pred = false;

    for &(pred, val) in incoming {
        let Some(&pred_idx) = cfg.id_to_idx.get(&pred) else {
            continue;
        };
        if non_uniform_values.contains(&val) {
            return true;
        }
        match distinct_vals {
            None => distinct_vals = Some(val),
            Some(first) if first != val => has_multiple_distinct_vals = true,
            Some(_) => {}
        }
        if non_uniform_blocks[pred_idx]
            || cfg.cond_branches[pred_idx].is_some_and(|cond| non_uniform_values.contains(&cond))
        {
            has_non_uniform_pred = true;
        }
    }

    has_multiple_distinct_vals && has_non_uniform_pred
}

fn op_is_non_uniform(
    op: &IrOp,
    cfg: &ReachableCfg<'_>,
    non_uniform_values: &BTreeSet<ValueId>,
    non_uniform_blocks: &[bool],
) -> bool {
    match op {
        IrOp::LoadBuiltIn(kind) => *kind != BuiltInKind::WorkgroupId,
        IrOp::LoadInput { .. }
        | IrOp::IsHelperInvocation
        | IrOp::Subgroup {
            op:
                SubgroupOp::LaneId
                | SubgroupOp::Ballot
                | SubgroupOp::Shuffle
                | SubgroupOp::IntraHalfShuffle
                | SubgroupOp::QuadSwapX
                | SubgroupOp::QuadSwapY
                | SubgroupOp::QuadSwapDiagonal
                | SubgroupOp::QuadBroadcast,
            ..
        }
        | IrOp::SharedAtomic { .. }
        | IrOp::SharedAtomicCompareExchange { .. }
        | IrOp::BufferAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => true,
        IrOp::Phi { incoming } => {
            phi_is_non_uniform(incoming, cfg, non_uniform_values, non_uniform_blocks)
        }
        _ => {
            if has_non_uniform_heap_ref(op) {
                return true;
            }
            let mut any_non_uniform = false;
            op.visit_uses(&mut |used| {
                if non_uniform_values.contains(&used) {
                    any_non_uniform = true;
                }
            });
            any_non_uniform
        }
    }
}

#[must_use]
pub fn compute_non_uniform_barrier_blocks(module: &IrModule) -> BTreeSet<BlockId> {
    if !module.blocks.iter().any(block_has_workgroup_exec_barrier) {
        return BTreeSet::new();
    }

    let cfg = build_reachable_cfg(module);
    let n = cfg.blocks.len();
    if n == 0 {
        return BTreeSet::new();
    }

    let (ipdom, rpo_pos) = compute_immediate_post_dominators(&cfg);
    let cd_targets = compute_control_dependences(&cfg, &ipdom, &rpo_pos);

    let mut non_uniform_values = BTreeSet::new();
    let mut non_uniform_blocks = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for block in &cfg.blocks {
            for inst in &block.instructions {
                if let Some(res_id) = inst.result
                    && !non_uniform_values.contains(&res_id)
                    && op_is_non_uniform(&inst.op, &cfg, &non_uniform_values, &non_uniform_blocks)
                {
                    changed |= non_uniform_values.insert(res_id);
                }
            }
        }
        for (branch_idx, cond) in cfg.cond_branches.iter().enumerate() {
            let Some(cond_val) = cond else {
                continue;
            };
            if non_uniform_blocks[branch_idx] || non_uniform_values.contains(cond_val) {
                for &target_idx in &cd_targets[branch_idx] {
                    if !non_uniform_blocks[target_idx] {
                        non_uniform_blocks[target_idx] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    cfg.blocks
        .iter()
        .enumerate()
        .filter_map(|(idx, block)| {
            (non_uniform_blocks[idx] && block_has_workgroup_exec_barrier(block)).then_some(block.id)
        })
        .collect()
}
