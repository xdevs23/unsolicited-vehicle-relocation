// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_dom::DomTree;
use crate::cfg_graph::{
    BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, block_id_from_usize,
};
use crate::cfg_ladder_scope::{LoopForest, ScopeTree};
use crate::cfg_ladder_selector::LadderSelectorCodes;
use crate::cfg_route::{allocate_route_slot, redirect_block_routed_edges};

struct LadderEmitter<'a> {
    blocks: &'a mut Vec<CfgBlock>,
    next_route_slot: &'a mut u32,
    ladder_slot: Option<u32>,
    selector_codes: &'a LadderSelectorCodes,
    changed: bool,
}

fn ensure_ladder_slot(
    next_route_slot: &mut u32,
    ladder_slot: &mut Option<u32>,
    block: BlockId,
) -> Result<u32, ShaderError> {
    if let Some(slot) = *ladder_slot {
        return Ok(slot);
    }
    let slot = allocate_route_slot(next_route_slot, block)?;
    *ladder_slot = Some(slot);
    Ok(slot)
}

impl LadderEmitter<'_> {
    fn slot(&mut self, block: BlockId) -> Result<u32, ShaderError> {
        ensure_ladder_slot(self.next_route_slot, &mut self.ladder_slot, block)
    }

    fn push_synthetic(
        &mut self,
        terminator: CfgTerminator,
        cfg_route_writes: Vec<CfgRouteWrite>,
    ) -> Result<BlockId, ShaderError> {
        let id = block_id_from_usize(self.blocks.len())?;
        let mut block = CfgBlock::synthetic(id, terminator);
        block.cfg_route_writes = cfg_route_writes;
        self.blocks.push(block);
        self.changed = true;
        Ok(id)
    }

    fn push_guard(
        &mut self,
        target: BlockId,
        false_target: BlockId,
    ) -> Result<BlockId, ShaderError> {
        let guard_id = block_id_from_usize(self.blocks.len())?;
        let slot = self.slot(guard_id)?;
        let term = CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq {
                slot,
                value: self.selector_codes.code_of(target)?,
            },
            true_target: target,
            false_target,
            merge_block: None,
        };
        self.push_synthetic(term, Vec::new())
    }

    fn resolve_loop_exit(
        &mut self,
        header: usize,
        construct_exits: &[usize],
        joins_empty: bool,
        next_target: Option<BlockId>,
    ) -> Result<Option<BlockId>, ShaderError> {
        if construct_exits.is_empty() {
            return Ok(None);
        }
        if !joins_empty {
            return Ok(next_target);
        }
        let Some(fallthrough) = next_target else {
            return Err(ShaderError::InvalidIr {
                block: block_id_from_usize(header)?,
                reason: IrErrorKind::IrreducibleControlFlow,
            });
        };
        if construct_exits.len() == 1 {
            let exit_id = block_id_from_usize(construct_exits[0])?;
            if exit_id == fallthrough {
                return Ok(Some(fallthrough));
            }
            let slot = self.slot(exit_id)?;
            let value = self.selector_codes.code_of(exit_id)?;
            return self
                .push_synthetic(
                    CfgTerminator::Branch {
                        target: fallthrough,
                    },
                    vec![CfgRouteWrite::Always { slot, value }],
                )
                .map(Some);
        }
        self.push_synthetic(
            CfgTerminator::Branch {
                target: fallthrough,
            },
            Vec::new(),
        )
        .map(Some)
    }
}

fn resolve_routed_dest(
    u: usize,
    target: BlockId,
    orig_len: usize,
    dom_tree: &DomTree,
    scope_tree: &ScopeTree,
    loop_forest: &LoopForest,
    scope_seg0_exit: &[Option<BlockId>],
) -> Option<BlockId> {
    let t_idx = usize::try_from(target.0)
        .ok()
        .filter(|&idx| idx < orig_len)?;
    if dom_tree.dominates(t_idx, u) || !scope_tree.is_join[t_idx] {
        return None;
    }
    let dest = if let Some(l) = scope_tree.enclosing_loop[u] {
        if loop_forest.loops[l].continue_block == Some(t_idx) {
            return None;
        }
        if scope_tree.is_in_loop_construct(t_idx, l, loop_forest) {
            scope_seg0_exit[u]
        } else {
            scope_seg0_exit[orig_len + l]
        }
    } else {
        scope_seg0_exit[u]
    }?;
    (target != dest).then_some(dest)
}

pub(crate) fn structurize_with_guard_ladders(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    next_route_slot: &mut u32,
) -> Result<bool, ShaderError> {
    let orig_len = blocks.len();
    if orig_len <= 1 {
        return Ok(false);
    }

    let dom_tree = DomTree::build(idom);
    let loop_forest = LoopForest::build(orig_len, preds_idx, succs_idx, idom);
    let scope_tree = ScopeTree::build(orig_len, preds_idx, idom, &dom_tree, &loop_forest);
    let guard_plan = scope_tree.compute_needed_guards(succs_idx, &dom_tree, &loop_forest);

    let selector_codes = LadderSelectorCodes::assign(orig_len, &scope_tree)?;
    let scope_count = scope_tree.scope_joins.len();
    let mut parent_fallthrough: Vec<Option<BlockId>> = vec![None; scope_count];
    let mut scope_seg0_exit: Vec<Option<BlockId>> = vec![None; scope_count];
    let mut emitter = LadderEmitter {
        blocks,
        next_route_slot,
        ladder_slot: None,
        selector_codes: &selector_codes,
        changed: false,
    };

    for &scope in &scope_tree.preorder {
        let joins = &scope_tree.scope_joins[scope];
        let mut next_target =
            if scope >= orig_len && guard_plan.loop_uses_outer_exit[scope - orig_len] {
                scope_tree.enclosing_loop[scope].and_then(|outer| scope_seg0_exit[orig_len + outer])
            } else {
                parent_fallthrough[scope]
            };
        for (idx, &join) in joins.iter().enumerate().rev() {
            let join_fallthrough = if idx + 1 == joins.len() {
                parent_fallthrough[scope]
            } else {
                next_target
            };
            parent_fallthrough[scope_tree.entry_scope[join]] = join_fallthrough;
            let join_id = block_id_from_usize(join)?;
            next_target = if guard_plan.needs_guard[scope][idx] {
                let Some(false_target) = next_target else {
                    return Err(ShaderError::InvalidIr {
                        block: join_id,
                        reason: IrErrorKind::IrreducibleControlFlow,
                    });
                };
                Some(emitter.push_guard(join_id, false_target)?)
            } else {
                Some(join_id)
            };
        }

        if scope >= orig_len {
            let loop_idx = scope - orig_len;
            let info = &loop_forest.loops[loop_idx];
            let loop_exit = emitter.resolve_loop_exit(
                info.header,
                &guard_plan.loop_construct_exits[loop_idx],
                joins.is_empty(),
                next_target,
            )?;
            scope_seg0_exit[scope] = loop_exit;
            parent_fallthrough[info.header] = loop_exit;
        } else {
            scope_seg0_exit[scope] = next_target;
            for &child in &scope_tree.scope_seg0_children[scope] {
                parent_fallthrough[child] = next_target;
            }
        }
    }

    let LadderEmitter {
        blocks,
        next_route_slot,
        mut ladder_slot,
        selector_codes,
        mut changed,
    } = emitter;
    for u in 0..orig_len {
        changed |= redirect_block_routed_edges(blocks, u, |target| {
            let Some(dest) = resolve_routed_dest(
                u,
                target,
                orig_len,
                &dom_tree,
                &scope_tree,
                &loop_forest,
                &scope_seg0_exit,
            ) else {
                return Ok(None);
            };
            let slot = ensure_ladder_slot(next_route_slot, &mut ladder_slot, target)?;
            Ok(Some((dest, slot, selector_codes.code_of(target)?)))
        })?;
    }
    Ok(changed)
}
