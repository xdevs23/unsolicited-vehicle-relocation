// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{IrErrorKind, ShaderError};

use crate::cfg::block_id_from_usize;

fn intersect_dom(idom: &[Option<usize>], mut a: usize, mut b: usize) -> Option<usize> {
    while a != b {
        while a > b {
            a = idom[a]?;
        }
        while b > a {
            b = idom[b]?;
        }
    }
    Some(a)
}

pub fn compute_dominators(
    num_blocks: usize,
    preds: &[Vec<usize>],
) -> Result<Vec<usize>, ShaderError> {
    let mut idom: Vec<Option<usize>> = vec![None; num_blocks];
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..num_blocks {
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = match new_idom {
                        None => Some(p),
                        Some(curr) => intersect_dom(&idom, p, curr),
                    };
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    let mut resolved = Vec::with_capacity(num_blocks);
    for (idx, opt) in idom.into_iter().enumerate() {
        let parent = opt.ok_or(ShaderError::InvalidIr {
            block: block_id_from_usize(idx)?,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
        resolved.push(parent);
    }
    Ok(resolved)
}

#[must_use]
pub fn dominates(idom: &[usize], dominator: usize, mut node: usize) -> bool {
    loop {
        if node == dominator {
            return true;
        }
        if node == 0 {
            return false;
        }
        let next = idom[node];
        if next == node {
            return false;
        }
        node = next;
    }
}

pub struct DomTree {
    children: Vec<Vec<usize>>,
    tin: Vec<usize>,
    tout: Vec<usize>,
}

impl DomTree {
    #[must_use]
    pub fn build(idom: &[usize]) -> Self {
        let n = idom.len();
        let mut children = vec![Vec::new(); n];
        for (node, &parent) in idom.iter().enumerate().skip(1) {
            if parent != node {
                children[parent].push(node);
            }
        }
        let mut tin = vec![0usize; n];
        let mut tout = vec![0usize; n];
        let mut timer = 0usize;
        if n > 0 {
            let mut stack = vec![(0usize, false)];
            while let Some((node, exiting)) = stack.pop() {
                if exiting {
                    tout[node] = timer;
                    continue;
                }
                tin[node] = timer;
                timer += 1;
                stack.push((node, true));
                for &child in children[node].iter().rev() {
                    stack.push((child, false));
                }
            }
        }
        Self {
            children,
            tin,
            tout,
        }
    }

    #[must_use]
    pub fn dominates(&self, dominator: usize, node: usize) -> bool {
        self.tin[dominator] <= self.tin[node] && self.tout[node] <= self.tout[dominator]
    }

    pub fn for_each_dominated_excluding(
        &self,
        header: usize,
        excluded: Option<usize>,
        mut visit: impl FnMut(usize),
    ) {
        let mut stack = vec![header];
        while let Some(u) = stack.pop() {
            if excluded == Some(u) {
                continue;
            }
            visit(u);
            for &child in &self.children[u] {
                if excluded != Some(child) {
                    stack.push(child);
                }
            }
        }
    }
}

pub fn verify_reducible(succs: &[Vec<usize>], idom: &[usize]) -> Result<(), ShaderError> {
    let mut state = vec![0u8; succs.len()];
    let mut stack = vec![(0usize, 0usize)];
    state[0] = 1;
    while let Some((node, edge_idx)) = stack.last_mut() {
        let u = *node;
        if *edge_idx < succs[u].len() {
            let v = succs[u][*edge_idx];
            *edge_idx += 1;
            if state[v] == 0 {
                state[v] = 1;
                stack.push((v, 0));
            } else if state[v] == 1 && !dominates(idom, v, u) {
                return Err(ShaderError::InvalidIr {
                    block: block_id_from_usize(v)?,
                    reason: IrErrorKind::IrreducibleControlFlow,
                });
            }
        } else {
            state[u] = 2;
            let popped = stack.pop();
            debug_assert!(popped.is_some());
        }
    }
    Ok(())
}

pub fn compute_post_dominators(
    num_blocks: usize,
    succs: &[Vec<usize>],
) -> Result<Vec<Option<usize>>, ShaderError> {
    let exit = num_blocks;
    let total = num_blocks + 1;
    let mut rev_succs = vec![Vec::new(); total];
    for (u, edges) in succs.iter().enumerate() {
        if edges.is_empty() {
            rev_succs[exit].push(u);
        } else {
            for &v in edges {
                rev_succs[v].push(u);
            }
        }
    }

    let mut visited = vec![false; total];
    let mut postorder = Vec::new();
    let mut stack = vec![(exit, false)];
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

    let mut rev_rpo_index = vec![None; total];
    for (rpo_idx, &orig) in postorder.iter().enumerate() {
        rev_rpo_index[orig] = Some(rpo_idx);
    }

    let rpo_len = postorder.len();
    let mut rev_preds = vec![Vec::new(); rpo_len];
    for (orig, edges) in rev_succs.iter().enumerate() {
        if let Some(u_rpo) = rev_rpo_index[orig] {
            for &v in edges {
                if let Some(v_rpo) = rev_rpo_index[v] {
                    rev_preds[v_rpo].push(u_rpo);
                }
            }
        }
    }

    let pdom_rpo = compute_dominators(rpo_len, &rev_preds)?;
    let mut ipdom = vec![None; num_blocks];
    for b in 0..num_blocks {
        if let Some(rpo_idx) = rev_rpo_index[b] {
            let parent_orig = postorder[pdom_rpo[rpo_idx]];
            if parent_orig < num_blocks && parent_orig != b {
                ipdom[b] = Some(parent_orig);
            }
        }
    }
    Ok(ipdom)
}

#[must_use]
pub fn collect_loop_body(header: usize, latches: &[usize], preds: &[Vec<usize>]) -> Vec<bool> {
    let mut in_body = vec![false; preds.len()];
    in_body[header] = true;
    let mut worklist = Vec::new();
    for &latch in latches {
        if !in_body[latch] {
            in_body[latch] = true;
            worklist.push(latch);
        }
    }
    while let Some(node) = worklist.pop() {
        for &p in &preds[node] {
            if !in_body[p] {
                in_body[p] = true;
                worklist.push(p);
            }
        }
    }
    in_body
}

#[must_use]
pub fn find_back_edges_by_header(
    succs_idx: &[Vec<usize>],
    idom: &[usize],
) -> BTreeMap<usize, Vec<usize>> {
    let mut by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, edges) in succs_idx.iter().enumerate() {
        for &h in edges {
            if dominates(idom, h, u) {
                by_header.entry(h).or_default().push(u);
            }
        }
    }
    by_header
}

pub(crate) fn find_loop_merge_outside(
    header: usize,
    in_body: &[bool],
    succs_idx: &[Vec<usize>],
    post_dom: &[Option<usize>],
) -> Option<usize> {
    let mut exits = BTreeSet::new();
    for (member, &present) in in_body.iter().enumerate() {
        if !present {
            continue;
        }
        for &succ in &succs_idx[member] {
            if !in_body[succ] {
                let inserted = exits.insert(succ);
                debug_assert!(inserted || exits.contains(&succ));
            }
        }
    }
    if exits.is_empty() {
        return None;
    }
    if exits.len() == 1 {
        return exits.into_iter().next();
    }
    let mut cursor = post_dom[header];
    let mut steps = 0usize;
    while let Some(candidate) = cursor {
        if !in_body[candidate] {
            return Some(candidate);
        }
        steps += 1;
        if steps > post_dom.len() {
            return None;
        }
        cursor = post_dom[candidate];
    }
    None
}
