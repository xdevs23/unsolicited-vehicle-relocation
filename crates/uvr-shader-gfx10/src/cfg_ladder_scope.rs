// SPDX-License-Identifier: MIT

use crate::cfg_dom::{DomTree, find_back_edges_by_header};
use crate::cfg_graph::compute_rpo_from_succs;

pub(crate) struct LoopData {
    pub(crate) header: usize,
    parent: Option<usize>,
    pub(crate) continue_block: Option<usize>,
    exits: Vec<usize>,
}

pub(crate) struct LoopForest {
    pub(crate) loops: Vec<LoopData>,
    pub(crate) loop_of_header: Vec<Option<usize>>,
    innermost_loop: Vec<Option<usize>>,
    loop_tin: Vec<usize>,
    loop_tout: Vec<usize>,
    rpo_pos: Vec<usize>,
}

fn index_loop_forest(loops: &[LoopData]) -> (Vec<usize>, Vec<usize>) {
    let num_loops = loops.len();
    let mut children = vec![Vec::new(); num_loops];
    let mut stack = Vec::new();
    for (idx, info) in loops.iter().enumerate() {
        match info.parent {
            Some(p) => children[p].push(idx),
            None => stack.push((idx, false)),
        }
    }
    stack.reverse();
    let mut tin = vec![0usize; num_loops];
    let mut tout = vec![0usize; num_loops];
    let mut timer = 0usize;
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
    (tin, tout)
}

impl LoopForest {
    pub(crate) fn build(
        num_blocks: usize,
        preds_idx: &[Vec<usize>],
        succs_idx: &[Vec<usize>],
        idom: &[usize],
    ) -> Self {
        let rpo = compute_rpo_from_succs(succs_idx);
        let mut rpo_pos = vec![usize::MAX; num_blocks];
        for (pos, &node) in rpo.iter().enumerate() {
            rpo_pos[node] = pos;
        }
        let mut by_header: Vec<(usize, Vec<usize>)> = find_back_edges_by_header(succs_idx, idom)
            .into_iter()
            .collect();
        by_header.sort_unstable_by_key(|&(header, _)| (rpo_pos[header], header));
        let mut loops = Vec::with_capacity(by_header.len());
        let mut loop_of_header = vec![None; num_blocks];
        let mut innermost_loop = vec![None; num_blocks];
        let mut stamp = vec![0u32; num_blocks];
        let mut epoch = 0u32;
        let mut worklist = Vec::new();
        let mut body_nodes = Vec::new();

        for (header, latches) in by_header {
            if latches.is_empty() {
                continue;
            }
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                stamp.fill(0);
                epoch = 1;
            }
            let loop_idx = loops.len();
            let parent = innermost_loop[header];
            loop_of_header[header] = Some(loop_idx);
            let continue_block = match latches.as_slice() {
                [latch] if *latch != header && succs_idx[*latch].as_slice() == [header] => {
                    Some(*latch)
                }
                _ => None,
            };

            body_nodes.clear();
            worklist.clear();
            stamp[header] = epoch;
            body_nodes.push(header);
            for &latch in &latches {
                if stamp[latch] != epoch {
                    stamp[latch] = epoch;
                    body_nodes.push(latch);
                    worklist.push(latch);
                }
            }
            while let Some(node) = worklist.pop() {
                for &pred in &preds_idx[node] {
                    if stamp[pred] != epoch {
                        stamp[pred] = epoch;
                        body_nodes.push(pred);
                        worklist.push(pred);
                    }
                }
            }

            let mut exits = Vec::new();
            for &member in &body_nodes {
                innermost_loop[member] = Some(loop_idx);
                exits.extend(
                    succs_idx[member]
                        .iter()
                        .copied()
                        .filter(|&s| stamp[s] != epoch),
                );
            }
            exits.sort_unstable();
            exits.dedup();
            loops.push(LoopData {
                header,
                parent,
                continue_block,
                exits,
            });
        }

        let (loop_tin, loop_tout) = index_loop_forest(&loops);
        Self {
            loops,
            loop_of_header,
            innermost_loop,
            loop_tin,
            loop_tout,
            rpo_pos,
        }
    }

    fn is_in_loop(&self, node: usize, loop_idx: usize) -> bool {
        self.innermost_loop[node].is_some_and(|inner| {
            self.loop_tin[loop_idx] <= self.loop_tin[inner]
                && self.loop_tout[inner] <= self.loop_tout[loop_idx]
        })
    }

    fn outermost_exited_loop(&self, dominator: usize, node: usize) -> Option<usize> {
        let mut top = None;
        let mut cur = self.innermost_loop[dominator];
        while let Some(loop_idx) = cur {
            if self.is_in_loop(node, loop_idx) {
                break;
            }
            top = Some(loop_idx);
            cur = self.loops[loop_idx].parent;
        }
        top
    }
}

pub(crate) struct GuardPlan {
    pub(crate) needs_guard: Vec<Vec<bool>>,
    pub(crate) loop_construct_exits: Vec<Vec<usize>>,
    pub(crate) loop_uses_outer_exit: Vec<bool>,
}

pub(crate) struct ScopeTree {
    num_blocks: usize,
    pub(crate) entry_scope: Vec<usize>,
    pub(crate) is_join: Vec<bool>,
    join_owner: Vec<usize>,
    join_pos: Vec<usize>,
    pub(crate) scope_joins: Vec<Vec<usize>>,
    pub(crate) scope_seg0_children: Vec<Vec<usize>>,
    pub(crate) enclosing_loop: Vec<Option<usize>>,
    stin: Vec<usize>,
    stout: Vec<usize>,
    depth: Vec<usize>,
    pub(crate) preorder: Vec<usize>,
    postorder: Vec<usize>,
}

fn mark_join_blocks(
    num_blocks: usize,
    preds_idx: &[Vec<usize>],
    dom_tree: &DomTree,
    loop_forest: &LoopForest,
) -> Vec<bool> {
    let mut is_join = vec![false; num_blocks];
    for (node, preds) in preds_idx.iter().enumerate().skip(1) {
        if dom_tree.is_forward_join(node, preds) {
            is_join[node] = true;
        }
    }
    for info in &loop_forest.loops {
        let single_exit = info.exits.len() == 1;
        for &exit in &info.exits {
            if exit != 0 && (single_exit || loop_forest.innermost_loop[exit].is_some()) {
                is_join[exit] = true;
            }
        }
    }
    is_join
}

impl ScopeTree {
    fn build_tour(&mut self, root: usize) {
        let mut timer = 0usize;
        let mut stack = vec![(root, 0usize, None, false)];
        while let Some((scope, scope_depth, cur_loop, exiting)) = stack.pop() {
            if exiting {
                self.stout[scope] = timer;
                self.postorder.push(scope);
                continue;
            }
            self.stin[scope] = timer;
            timer += 1;
            self.depth[scope] = scope_depth;
            self.enclosing_loop[scope] = cur_loop;
            self.preorder.push(scope);
            stack.push((scope, scope_depth, cur_loop, true));
            let child_depth = scope_depth + 1;
            let seg0_loop = if scope >= self.num_blocks {
                Some(scope - self.num_blocks)
            } else {
                cur_loop
            };
            for &join in self.scope_joins[scope].iter().rev() {
                stack.push((self.entry_scope[join], child_depth, cur_loop, false));
            }
            for &child in self.scope_seg0_children[scope].iter().rev() {
                stack.push((child, child_depth, seg0_loop, false));
            }
        }
    }

    pub(crate) fn build(
        num_blocks: usize,
        preds_idx: &[Vec<usize>],
        idom: &[usize],
        dom_tree: &DomTree,
        loop_forest: &LoopForest,
    ) -> Self {
        let scope_count = num_blocks + loop_forest.loops.len();
        let entry_scope: Vec<usize> = (0..num_blocks)
            .map(|u| loop_forest.loop_of_header[u].map_or(u, |l| num_blocks + l))
            .collect();
        let is_join = mark_join_blocks(num_blocks, preds_idx, dom_tree, loop_forest);
        let rpo_pos = &loop_forest.rpo_pos;

        let mut join_owner = vec![0usize; num_blocks];
        let mut join_pos = vec![0usize; num_blocks];
        let mut scope_joins = vec![Vec::new(); scope_count];
        let mut scope_seg0_children = vec![Vec::new(); scope_count];

        for node in 1..num_blocks {
            let dom_parent = idom[node];
            if is_join[node] {
                let owner = loop_forest
                    .outermost_exited_loop(dom_parent, node)
                    .map_or(dom_parent, |top_loop| num_blocks + top_loop);
                join_owner[node] = owner;
                scope_joins[owner].push(node);
            } else {
                join_owner[node] = dom_parent;
                scope_seg0_children[dom_parent].push(entry_scope[node]);
            }
        }
        for joins in &mut scope_joins {
            joins.sort_unstable_by_key(|&node| (rpo_pos[node], node));
            for (idx, &node) in joins.iter().enumerate() {
                join_pos[node] = idx + 1;
            }
        }
        for (loop_idx, info) in loop_forest.loops.iter().enumerate() {
            scope_seg0_children[num_blocks + loop_idx].push(info.header);
        }

        let root = entry_scope[0];
        let mut tree = Self {
            num_blocks,
            entry_scope,
            is_join,
            join_owner,
            join_pos,
            scope_joins,
            scope_seg0_children,
            enclosing_loop: vec![None; scope_count],
            stin: vec![0usize; scope_count],
            stout: vec![0usize; scope_count],
            depth: vec![0usize; scope_count],
            preorder: Vec::with_capacity(scope_count),
            postorder: Vec::with_capacity(scope_count),
        };
        tree.build_tour(root);
        tree
    }
}

struct GuardState {
    seg_max_join: Vec<Vec<usize>>,
    loop_construct_exits: Vec<Vec<usize>>,
    loop_seg0_escapes: Vec<Vec<usize>>,
    subtree_min_depth: Vec<usize>,
    needs_guard: Vec<Vec<bool>>,
}

impl ScopeTree {
    pub(crate) fn is_in_loop_construct(
        &self,
        node: usize,
        loop_idx: usize,
        loop_forest: &LoopForest,
    ) -> bool {
        let header = loop_forest.loops[loop_idx].header;
        self.stin[header] <= self.stin[node] && self.stout[node] <= self.stout[header]
    }

    fn segment_of_scope(&self, owner: usize, scope: usize) -> usize {
        let joins = &self.scope_joins[owner];
        let scope_tin = self.stin[scope];
        let pos = joins.partition_point(|&y| self.stin[self.entry_scope[y]] <= scope_tin);
        if pos > 0 && scope_tin < self.stout[self.entry_scope[joins[pos - 1]]] {
            pos
        } else {
            0
        }
    }

    fn record_loop_break(&self, loop_idx: usize, target: usize, state: &mut GuardState) {
        state.loop_construct_exits[loop_idx].push(target);
        let loop_scope = self.num_blocks + loop_idx;
        let owner = self.join_owner[target];
        if owner == loop_scope {
            state.seg_max_join[loop_scope][0] =
                state.seg_max_join[loop_scope][0].max(self.join_pos[target]);
        } else {
            state.loop_seg0_escapes[loop_idx].push(target);
        }
    }

    fn mark_join_guards(&self, scope: usize, seg0_min: usize, state: &mut GuardState) -> usize {
        let mut min_depth = usize::MAX;
        let mut prefix_escapes = seg0_min < self.depth[scope];
        let mut prefix_max_join = state.seg_max_join[scope][0];
        for (idx, &join) in self.scope_joins[scope].iter().enumerate() {
            state.needs_guard[scope][idx] = prefix_escapes || prefix_max_join > idx + 1;
            let entry_depth = state.subtree_min_depth[self.entry_scope[join]];
            min_depth = min_depth.min(entry_depth);
            prefix_escapes |= entry_depth < self.depth[scope];
            prefix_max_join = prefix_max_join.max(state.seg_max_join[scope][idx + 1]);
        }
        min_depth
    }

    pub(crate) fn compute_needed_guards(
        &self,
        succs_idx: &[Vec<usize>],
        dom_tree: &DomTree,
        loop_forest: &LoopForest,
    ) -> GuardPlan {
        let num_loops = loop_forest.loops.len();
        let mut state = GuardState {
            seg_max_join: self
                .scope_joins
                .iter()
                .map(|joins| vec![0usize; joins.len() + 1])
                .collect(),
            loop_construct_exits: vec![Vec::new(); num_loops],
            loop_seg0_escapes: vec![Vec::new(); num_loops],
            subtree_min_depth: vec![usize::MAX; self.scope_joins.len()],
            needs_guard: self
                .scope_joins
                .iter()
                .map(|joins| vec![false; joins.len()])
                .collect(),
        };
        let mut node_min_depth = vec![usize::MAX; self.num_blocks];

        for (u, edges) in succs_idx.iter().enumerate() {
            let u_loop = self.enclosing_loop[u];
            for &t in edges {
                if dom_tree.dominates(t, u) || !self.is_join[t] {
                    continue;
                }
                if let Some(l) = u_loop {
                    if loop_forest.loops[l].continue_block == Some(t) {
                        continue;
                    }
                    if !self.is_in_loop_construct(t, l, loop_forest) {
                        self.record_loop_break(l, t, &mut state);
                        continue;
                    }
                }
                let owner = self.join_owner[t];
                let seg = self.segment_of_scope(owner, u);
                state.seg_max_join[owner][seg] =
                    state.seg_max_join[owner][seg].max(self.join_pos[t]);
                node_min_depth[u] = node_min_depth[u].min(self.depth[owner]);
            }
        }

        let mut loop_uses_outer_exit = vec![false; num_loops];
        for &scope in &self.postorder {
            if scope >= self.num_blocks {
                let loop_idx = scope - self.num_blocks;
                let outer_loop = self.enclosing_loop[scope];
                let mut seg0_min = usize::MAX;
                let mut seg0_has_outer_break = false;
                let mut seg0_has_in_outer_escape = false;

                for t in std::mem::take(&mut state.loop_seg0_escapes[loop_idx]) {
                    let owner = self.join_owner[t];
                    seg0_min = seg0_min.min(self.depth[owner]);
                    if let Some(outer) = outer_loop {
                        if self.is_in_loop_construct(t, outer, loop_forest) {
                            seg0_has_in_outer_escape = true;
                        } else {
                            seg0_has_outer_break = true;
                            self.record_loop_break(outer, t, &mut state);
                        }
                    }
                    let seg = self.segment_of_scope(owner, scope);
                    state.seg_max_join[owner][seg] =
                        state.seg_max_join[owner][seg].max(self.join_pos[t]);
                }

                let joins_min = self.mark_join_guards(scope, seg0_min, &mut state);
                let direct_outer = outer_loop.is_some()
                    && seg0_has_outer_break
                    && !seg0_has_in_outer_escape
                    && joins_min >= self.depth[scope];
                loop_uses_outer_exit[loop_idx] = direct_outer;
                state.subtree_min_depth[scope] = if direct_outer {
                    joins_min
                } else {
                    seg0_min.min(joins_min)
                };
                continue;
            }

            let mut seg0_min = node_min_depth[scope];
            for &child in &self.scope_seg0_children[scope] {
                seg0_min = seg0_min.min(state.subtree_min_depth[child]);
            }
            let joins_min = self.mark_join_guards(scope, seg0_min, &mut state);
            state.subtree_min_depth[scope] = seg0_min.min(joins_min);
        }

        for exits in &mut state.loop_construct_exits {
            exits.sort_unstable();
            exits.dedup();
        }
        GuardPlan {
            needs_guard: state.needs_guard,
            loop_construct_exits: state.loop_construct_exits,
            loop_uses_outer_exit,
        }
    }
}
