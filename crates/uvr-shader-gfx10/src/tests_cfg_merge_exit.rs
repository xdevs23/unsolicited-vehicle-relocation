// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, WaveSize};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, build_cfg};
use crate::cfg_dom::{DomTree, compute_dominators, compute_post_dominators};
use crate::cfg_merge::annotate_loops_and_selections;
use crate::cfg_merge_exit::{
    AssignedConstruct, EnclosingExitTargets, can_elide_selection_merge,
    innermost_enclosing_exit_targets,
};
use crate::cfg_struct::rebuild_edges;
use crate::decoder::decode_program;
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};
use crate::tests_cfg_route::{SOPC_OP_CMP_EQ_U32, sopc, words_to_bytes};
use crate::tests_cfg_support::{block_index, build_and_verify, sopp};
use crate::tests_exec_waterfall::{SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword};
use crate::tests_ir_eval::{eval_module, stored, vop1_mov_lit};

fn branch_offset(branch_word: usize, target_word: usize) -> i16 {
    let Ok(from_i64) = i64::try_from(branch_word + 1) else {
        panic!("branch word index overflow");
    };
    let Ok(to_i64) = i64::try_from(target_word) else {
        panic!("target word index overflow");
    };
    let Ok(offset) = i16::try_from(to_i64 - from_i64) else {
        panic!("branch offset out of i16 range");
    };
    offset
}

fn patch_sopp(words: &mut [u32], branch_word: usize, op: u8, target_word: usize) {
    words[branch_word] = sopp(op, branch_offset(branch_word, target_word));
}

#[test]
fn nested_selections_sharing_merge_elide_inner_merge_and_preserve_runtime_results() {
    let cases = [
        (true, false, 10u32),
        (true, true, 10u32),
        (false, true, 20u32),
        (false, false, 30u32),
    ];
    for (c0, c1, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 10));
        words.push(sopc(
            SOPC_OP_CMP_EQ_U32,
            SRC_INLINE_0,
            if c0 { SRC_INLINE_0 } else { SRC_INLINE_1 },
        ));
        let br0 = words.len();
        words.push(0);

        words.extend_from_slice(&vop1_mov_lit(0, 20));
        words.push(sopc(
            SOPC_OP_CMP_EQ_U32,
            SRC_INLINE_0,
            if c1 { SRC_INLINE_0 } else { SRC_INLINE_1 },
        ));
        let br1 = words.len();
        words.push(0);

        words.extend_from_slice(&vop1_mov_lit(0, 30));

        let merge_word = words.len();
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        patch_sopp(&mut words, br0, SOPP_OP_CBRANCH_SCC1, merge_word);
        patch_sopp(&mut words, br1, SOPP_OP_CBRANCH_SCC1, merge_word);

        let bytes = words_to_bytes(&words);
        let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("nested selection program must decode");
        };
        let Ok(cfg) = build_cfg(&prog) else {
            panic!("nested selection CFG must build");
        };

        assert_eq!(cfg.blocks.len(), 4);
        assert!(cfg.blocks.iter().all(|b| b.inst_start < b.inst_end));
        let merges: Vec<(BlockId, BlockId)> = cfg
            .blocks
            .iter()
            .filter_map(|b| match b.terminator {
                CfgTerminator::CondBranch {
                    merge_block: Some(m),
                    ..
                } => Some((b.id, m)),
                _ => None,
            })
            .collect();
        assert_eq!(merges, vec![(BlockId(0), BlockId(3))]);
        assert!(matches!(
            cfg.blocks[1].terminator,
            CfgTerminator::CondBranch {
                true_target: BlockId(3),
                false_target: BlockId(2),
                merge_block: None,
                ..
            }
        ));

        let module = lift_compute(&words, WaveSize::Wave32);
        let stores = eval_module(&module);
        assert_eq!(stored(&stores, 0), u64::from(expected));
    }
}

#[test]
fn cascading_early_exit_chain_emits_single_outer_merge_and_zero_landing_pads() {
    let stages = 64i16;
    let Ok(stage_count) = usize::try_from(stages) else {
        panic!("stages must fit in usize");
    };
    let mut words = Vec::with_capacity(stage_count + 2);
    for idx in 0..stages {
        words.push(sopp(SOPP_OP_CBRANCH_SCC0, stages - idx));
    }
    words.push(sopp(SOPP_OP_NOP, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let cfg = build_and_verify(&words);
    assert_eq!(cfg.blocks.len(), stage_count + 2);
    assert!(cfg.blocks.iter().all(|b| b.inst_start < b.inst_end));

    let merge_owners: Vec<BlockId> = cfg
        .blocks
        .iter()
        .filter_map(|b| match b.terminator {
            CfgTerminator::CondBranch {
                merge_block: Some(_),
                ..
            } => Some(b.id),
            _ => None,
        })
        .collect();
    assert_eq!(merge_owners, vec![BlockId(0)]);
}

#[test]
fn loop_interior_break_and_continue_branches_elide_selection_merges_without_unreachable_blocks() {
    let mut words = Vec::new();
    let header_word = words.len();
    words.push(sopp(SOPP_OP_NOP, 0));
    let br_break = words.len();
    words.push(0);
    let br_continue = words.len();
    words.push(0);
    words.push(sopp(SOPP_OP_NOP, 0));
    let latch_word = words.len();
    words.push(0);
    let exit_word = words.len();
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    patch_sopp(&mut words, br_break, SOPP_OP_CBRANCH_SCC0, exit_word);
    patch_sopp(&mut words, br_continue, SOPP_OP_CBRANCH_SCC1, latch_word);
    patch_sopp(&mut words, latch_word, SOPP_OP_BRANCH, header_word);

    let cfg = build_and_verify(&words);
    assert!(
        cfg.blocks
            .iter()
            .all(|b| !matches!(b.terminator, CfgTerminator::Unreachable))
    );
    let selection_merges: Vec<BlockId> = cfg
        .blocks
        .iter()
        .filter_map(|b| match b.terminator {
            CfgTerminator::CondBranch {
                merge_block: Some(m),
                ..
            } => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(selection_merges, Vec::new());

    let Some(loop_info) = cfg.blocks.iter().find_map(|b| b.loop_header) else {
        panic!("loop must have loop header info");
    };
    let unmerged_conds: Vec<(BlockId, BlockId)> = cfg
        .blocks
        .iter()
        .filter_map(|b| match b.terminator {
            CfgTerminator::CondBranch {
                true_target,
                false_target,
                merge_block: None,
                ..
            } if b.loop_header.is_none() => Some((true_target, false_target)),
            _ => None,
        })
        .collect();
    assert_eq!(unmerged_conds.len(), 1);
    assert!(
        unmerged_conds[0].0 == loop_info.continue_block
            || unmerged_conds[0].1 == loop_info.continue_block
    );

    let mut two_interior = Vec::new();
    let h2 = two_interior.len();
    two_interior.push(sopp(SOPP_OP_NOP, 0));
    let split_br = two_interior.len();
    two_interior.push(0);
    let interior_break = two_interior.len();
    two_interior.push(0);
    let interior_continue = two_interior.len();
    two_interior.push(0);
    two_interior.push(sopp(SOPP_OP_NOP, 0));
    let latch2 = two_interior.len();
    two_interior.push(0);
    let exit2 = two_interior.len();
    two_interior.push(sopp(SOPP_OP_ENDPGM, 0));

    patch_sopp(&mut two_interior, split_br, SOPP_OP_BRANCH, interior_break);
    patch_sopp(
        &mut two_interior,
        interior_break,
        SOPP_OP_CBRANCH_SCC0,
        exit2,
    );
    patch_sopp(
        &mut two_interior,
        interior_continue,
        SOPP_OP_CBRANCH_SCC1,
        latch2,
    );
    patch_sopp(&mut two_interior, latch2, SOPP_OP_BRANCH, h2);

    let cfg2 = build_and_verify(&two_interior);
    assert!(
        cfg2.blocks
            .iter()
            .all(|b| !matches!(b.terminator, CfgTerminator::Unreachable))
    );
    assert!(cfg2.blocks.iter().all(|b| !matches!(
        b.terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(_),
            ..
        }
    )));
}

fn synth_branch(id: u32, target: u32) -> CfgBlock {
    CfgBlock::synthetic(
        BlockId(id),
        CfgTerminator::Branch {
            target: BlockId(target),
        },
    )
}

fn synth_cond(id: u32, cond: BranchCondKind, true_target: u32, false_target: u32) -> CfgBlock {
    CfgBlock::synthetic(
        BlockId(id),
        CfgTerminator::CondBranch {
            cond,
            true_target: BlockId(true_target),
            false_target: BlockId(false_target),
            merge_block: None,
        },
    )
}

fn annotate_synthetic(blocks: &mut Vec<CfgBlock>) {
    let (preds, succs) = rebuild_edges(blocks);
    let Ok(doms) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators must compute");
    };
    let Ok(post_doms) = compute_post_dominators(blocks.len(), &succs) else {
        panic!("post-dominators must compute");
    };
    let Ok(_) = annotate_loops_and_selections(blocks, &preds, &succs, &doms, &post_doms) else {
        panic!("synthetic CFG must annotate");
    };
}

#[test]
fn branch_after_construct_merge_does_not_falsely_elide() {
    let mut blocks = vec![
        synth_cond(0, BranchCondKind::Scc0, 1, 2),
        synth_branch(1, 2),
        synth_cond(2, BranchCondKind::Scc1, 3, 4),
        synth_branch(3, 4),
        CfgBlock::synthetic(BlockId(4), CfgTerminator::Endpgm),
    ];
    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(idom) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators must compute");
    };
    let Ok(post_dom) = compute_post_dominators(blocks.len(), &succs) else {
        panic!("post-dominators must compute");
    };
    let Ok(_) = annotate_loops_and_selections(&mut blocks, &preds, &succs, &idom, &post_dom) else {
        panic!("sequential selections must annotate");
    };
    assert!(matches!(
        blocks[0].terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(BlockId(2)),
            ..
        }
    ));
    assert!(matches!(
        blocks[2].terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(BlockId(4)),
            ..
        }
    ));

    let dom_tree = DomTree::build(&idom);
    let constructs = vec![
        Some(AssignedConstruct::Selection {
            orig_merge: Some(2),
            effective_merge: BlockId(99),
        }),
        None,
        None,
        None,
        None,
    ];
    assert_eq!(
        innermost_enclosing_exit_targets(1, &idom, &dom_tree, &constructs),
        Some(EnclosingExitTargets::Selection { merge: BlockId(99) })
    );
    assert_eq!(
        innermost_enclosing_exit_targets(2, &idom, &dom_tree, &constructs),
        None
    );
    assert_eq!(
        innermost_enclosing_exit_targets(3, &idom, &dom_tree, &constructs),
        None
    );
}

#[test]
fn inner_selection_branch_targeting_outer_selection_merge_does_not_elide() {
    let idom = [0usize, 0, 1, 2, 1, 0];
    let dom_tree = DomTree::build(&idom);
    let constructs = vec![
        Some(AssignedConstruct::Selection {
            orig_merge: Some(5),
            effective_merge: BlockId(5),
        }),
        Some(AssignedConstruct::Selection {
            orig_merge: Some(4),
            effective_merge: BlockId(4),
        }),
        None,
        None,
        None,
        None,
    ];
    assert_eq!(
        innermost_enclosing_exit_targets(2, &idom, &dom_tree, &constructs),
        Some(EnclosingExitTargets::Selection { merge: BlockId(4) })
    );
    assert!(!can_elide_selection_merge(
        2,
        BlockId(3),
        BlockId(5),
        &idom,
        &dom_tree,
        &constructs
    ));
    assert!(can_elide_selection_merge(
        2,
        BlockId(3),
        BlockId(4),
        &idom,
        &dom_tree,
        &constructs
    ));
    assert_eq!(
        innermost_enclosing_exit_targets(4, &idom, &dom_tree, &constructs),
        Some(EnclosingExitTargets::Selection { merge: BlockId(5) })
    );
}

#[test]
fn branch_inside_selection_targeting_enclosing_loop_merge_does_not_elide() {
    let mut blocks = vec![
        synth_branch(0, 1),
        synth_branch(1, 2),
        synth_cond(2, BranchCondKind::Scc0, 3, 4),
        synth_cond(3, BranchCondKind::Scc1, 7, 8),
        synth_cond(4, BranchCondKind::Scc0, 5, 7),
        synth_branch(5, 6),
        synth_branch(6, 1),
        CfgBlock::synthetic(BlockId(7), CfgTerminator::Endpgm),
        synth_branch(8, 5),
    ];
    annotate_synthetic(&mut blocks);
    let CfgTerminator::CondBranch {
        merge_block: Some(sel_merge),
        ..
    } = blocks[2].terminator
    else {
        panic!("selection inside loop must have a merge block");
    };
    assert_eq!(
        blocks[block_index(sel_merge)].terminator,
        CfgTerminator::Unreachable
    );
    let CfgTerminator::CondBranch {
        merge_block: Some(inner_merge),
        ..
    } = blocks[3].terminator
    else {
        panic!("branch inside selection targeting enclosing loop merge must not elide");
    };
    assert_eq!(
        blocks[block_index(inner_merge)].terminator,
        CfgTerminator::Branch { target: BlockId(5) }
    );
    assert_eq!(
        blocks[8].terminator,
        CfgTerminator::Branch {
            target: inner_merge
        }
    );
    let CfgTerminator::CondBranch {
        true_target: b4_true,
        false_target: b4_false,
        merge_block: Some(b4_merge),
        ..
    } = blocks[4].terminator
    else {
        panic!("sibling branch inside selection targeting enclosing loop merge must not elide");
    };
    assert_eq!(b4_true, b4_merge);
    assert_eq!(b4_false, BlockId(7));
    assert_eq!(
        blocks[block_index(b4_merge)].terminator,
        CfgTerminator::Branch { target: BlockId(5) }
    );
}

#[test]
fn inner_branch_elides_merge_when_enclosing_selection_uses_redirected_landing_pad() {
    let mut blocks = vec![
        synth_cond(0, BranchCondKind::Scc0, 1, 5),
        synth_cond(1, BranchCondKind::Scc1, 2, 4),
        synth_cond(2, BranchCondKind::Scc0, 3, 5),
        synth_branch(3, 5),
        synth_branch(4, 5),
        CfgBlock::synthetic(BlockId(5), CfgTerminator::Endpgm),
    ];
    annotate_synthetic(&mut blocks);
    assert_eq!(blocks.len(), 7);
    assert!(matches!(
        blocks[0].terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(BlockId(5)),
            ..
        }
    ));
    let CfgTerminator::CondBranch {
        merge_block: Some(landing_pad),
        ..
    } = blocks[1].terminator
    else {
        panic!("middle selection must get a redirected landing pad");
    };
    assert_eq!(landing_pad, BlockId(6));
    assert_eq!(
        blocks[block_index(landing_pad)].terminator,
        CfgTerminator::Branch { target: BlockId(5) }
    );
    assert_eq!(
        blocks[2].terminator,
        CfgTerminator::CondBranch {
            cond: BranchCondKind::Scc0,
            true_target: BlockId(3),
            false_target: landing_pad,
            merge_block: None,
        }
    );
}
