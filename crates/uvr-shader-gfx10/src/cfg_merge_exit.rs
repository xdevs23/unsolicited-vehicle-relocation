// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_dom::DomTree;
use crate::cfg_graph::block_id_from_usize;
use crate::cfg_merge::{LoopMergeInfo, MergeContext};

#[derive(Clone, Copy)]
pub(crate) enum AssignedConstruct {
    Selection {
        orig_merge: Option<usize>,
        effective_merge: BlockId,
    },
    Loop {
        orig_merge: Option<usize>,
        effective_merge: BlockId,
        continue_block: BlockId,
    },
}

impl AssignedConstruct {
    const fn orig_merge(self) -> Option<usize> {
        match self {
            Self::Selection { orig_merge, .. } | Self::Loop { orig_merge, .. } => orig_merge,
        }
    }

    const fn exit_targets(self) -> EnclosingExitTargets {
        match self {
            Self::Selection {
                effective_merge, ..
            } => EnclosingExitTargets::Selection {
                merge: effective_merge,
            },
            Self::Loop {
                effective_merge,
                continue_block,
                ..
            } => EnclosingExitTargets::Loop {
                merge: effective_merge,
                continue_block,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnclosingExitTargets {
    Selection {
        merge: BlockId,
    },
    Loop {
        merge: BlockId,
        continue_block: BlockId,
    },
}

impl EnclosingExitTargets {
    #[must_use]
    pub(crate) const fn contains(self, target: BlockId) -> bool {
        match self {
            Self::Selection { merge } => target.0 == merge.0,
            Self::Loop {
                merge,
                continue_block,
            } => target.0 == merge.0 || target.0 == continue_block.0,
        }
    }
}

#[must_use]
pub(crate) fn innermost_enclosing_exit_targets(
    idx: usize,
    idom: &[usize],
    dom_tree: &DomTree,
    constructs: &[Option<AssignedConstruct>],
) -> Option<EnclosingExitTargets> {
    let mut walk = idx;
    while walk != 0 {
        let anc = idom[walk];
        if anc == walk {
            break;
        }
        if let Some(construct) = constructs[anc] {
            let past_merge = construct
                .orig_merge()
                .is_some_and(|m| dom_tree.dominates(anc, m) && dom_tree.dominates(m, idx));
            if !past_merge {
                return Some(construct.exit_targets());
            }
        }
        walk = anc;
    }
    None
}

#[must_use]
pub(crate) fn can_elide_selection_merge(
    idx: usize,
    true_target: BlockId,
    false_target: BlockId,
    idom: &[usize],
    dom_tree: &DomTree,
    constructs: &[Option<AssignedConstruct>],
) -> bool {
    innermost_enclosing_exit_targets(idx, idom, dom_tree, constructs)
        .is_some_and(|targets| targets.contains(true_target) || targets.contains(false_target))
}

fn find_enclosing_loop<'a>(idx: usize, ctx: &'a MergeContext<'_>) -> Option<&'a LoopMergeInfo> {
    let mut walk = idx;
    while walk != 0 {
        let parent = ctx.idom[walk];
        if parent == walk {
            break;
        }
        if let Some(info) = ctx.loops.get(&parent) {
            let past_merge = info.merge.is_some_and(|m| {
                ctx.dom_tree.dominates(parent, m) && ctx.dom_tree.dominates(m, idx)
            });
            if !past_merge {
                return Some(info);
            }
        }
        walk = parent;
    }
    None
}

pub(crate) fn choose_selection_merge(
    idx: usize,
    ctx: &MergeContext<'_>,
) -> Result<Option<usize>, ShaderError> {
    let pdom = ctx.post_dom[idx];
    let Some(enclosing) = find_enclosing_loop(idx, ctx) else {
        return Ok(pdom);
    };
    let loop_merge = enclosing.merge;
    let loop_continue = enclosing.continue_block;
    let mut non_loop_exit = None;
    let mut ambiguous_non_loop_exit = false;
    let mut has_nested_join = false;
    ctx.dom_tree.for_each_dominated_excluding(idx, pdom, |u| {
        if u != idx && u != loop_continue && ctx.dom_tree.is_forward_join(u, &ctx.preds_idx[u]) {
            has_nested_join = true;
        }
        for &v in &ctx.succs_idx[u] {
            if !ctx.dom_tree.dominates(v, u)
                && !ctx.dom_tree.dominates(idx, v)
                && Some(v) != loop_merge
                && v != loop_continue
            {
                match non_loop_exit {
                    None => non_loop_exit = Some(v),
                    Some(prev) if prev != v => ambiguous_non_loop_exit = true,
                    Some(_) => {}
                }
            }
        }
    });
    if ambiguous_non_loop_exit {
        return Err(ShaderError::InvalidIr {
            block: block_id_from_usize(idx)?,
            reason: IrErrorKind::IrreducibleControlFlow,
        });
    }
    if let Some(exit) = non_loop_exit {
        return Ok(Some(exit));
    }
    if let Some(m) = pdom {
        let is_loop_break_target = Some(m) == loop_merge;
        let is_hijacked_continue =
            m == loop_continue && (!ctx.dom_tree.dominates(idx, m) || has_nested_join);
        if is_loop_break_target || is_hijacked_continue {
            return Ok(None);
        }
    }
    Ok(pdom)
}
