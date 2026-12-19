// SPDX-License-Identifier: MIT

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator};
use crate::cfg_dom::compute_dominators;
use crate::cfg_ladder::structurize_with_guard_ladders;
use crate::cfg_struct::rebuild_edges;
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};
use crate::tests_cfg_support::{
    EdgeSide, assert_route, assert_route_in_blocks, block_id, build_and_verify, cfg_block, sopp,
};

#[test]
fn adds_zero_blocks_for_already_structured_diamond_and_while_loop() {
    let diamond = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(diamond.blocks.len(), 4);
    assert!(diamond.blocks.iter().all(|b| b.cfg_route_writes.is_empty()));

    let simple_while = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_BRANCH, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(simple_while.blocks.len(), 4);
    assert!(
        simple_while
            .blocks
            .iter()
            .all(|b| b.cfg_route_writes.is_empty())
    );
    assert_eq!(simple_while.back_edge_preds.len(), 1);

    let while_with_diamond = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(while_with_diamond.blocks.len(), 7);
    assert!(
        while_with_diamond
            .blocks
            .iter()
            .all(|b| b.cfg_route_writes.is_empty())
    );
    assert_eq!(while_with_diamond.back_edge_preds.len(), 1);
}

#[test]
fn structurizes_four_exit_overlapping_shared_tail_dag() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
        sopp(SOPP_OP_BRANCH, 7),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
        sopp(SOPP_OP_BRANCH, 7),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_BRANCH, 3),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    assert_route(&cfg, (2, 3), EdgeSide::True, (10, 11), true);
    assert_route(&cfg, (4, 5), EdgeSide::True, (12, 13), true);
    assert_route(&cfg, (7, 8), EdgeSide::True, (10, 11), true);
    assert_route(&cfg, (9, 10), EdgeSide::True, (11, 12), true);
    assert_route(&cfg, (9, 10), EdgeSide::False, (10, 11), true);
}

#[test]
fn structurizes_nested_multi_exit_loops_and_in_loop_join_with_break() {
    let multi_level = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 6),
        sopp(SOPP_OP_CBRANCH_SCC1, 5),
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, -6),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(multi_level.back_edge_preds.len(), 2);
    assert_route(&multi_level, (2, 3), EdgeSide::True, (8, 9), true);
    assert_route(&multi_level, (3, 4), EdgeSide::True, (9, 10), false);
    assert_route(&multi_level, (4, 5), EdgeSide::False, (5, 7), true);

    let in_loop_join_break = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 4),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(in_loop_join_break.back_edge_preds.len(), 1);
    assert_route(&in_loop_join_break, (2, 3), EdgeSide::True, (7, 8), false);
    assert!(
        in_loop_join_break
            .blocks
            .iter()
            .all(|b| b.cfg_route_writes.is_empty())
    );
}

fn build_cascading_shared_tail_blocks(stages: usize) -> Vec<CfgBlock> {
    let total_blocks = 3 * stages + 2;
    let mut blocks = Vec::with_capacity(total_blocks);
    let end_id = block_id(total_blocks - 1);

    for stage in 0..stages {
        let base = 3 * stage;
        let next_join = block_id(base + 3);
        let skip_target = if stage + 2 <= stages {
            block_id(base + 6)
        } else {
            end_id
        };
        blocks.push(cfg_block(
            block_id(base).0,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc0,
                true_target: block_id(base + 1),
                false_target: block_id(base + 2),
                merge_block: None,
            },
        ));
        blocks.push(cfg_block(
            block_id(base + 1).0,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: next_join,
                false_target: skip_target,
                merge_block: None,
            },
        ));
        blocks.push(cfg_block(
            block_id(base + 2).0,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: next_join,
                false_target: end_id,
                merge_block: None,
            },
        ));
    }
    blocks.push(cfg_block(
        block_id(3 * stages).0,
        CfgTerminator::Branch { target: end_id },
    ));
    blocks.push(cfg_block(end_id.0, CfgTerminator::Endpgm));
    blocks
}

#[test]
fn keeps_linear_block_bound_on_220_cascading_shared_tails() {
    let stages = 220usize;
    let total_blocks = 3 * stages + 2;
    let end_id = block_id(total_blocks - 1);
    let mut blocks = build_cascading_shared_tail_blocks(stages);

    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(idom) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators must compute for 220-stage shared-tail DAG");
    };
    let mut next_route_slot = 0u32;
    let Ok(changed) =
        structurize_with_guard_ladders(&mut blocks, &preds, &succs, &idom, &mut next_route_slot)
    else {
        panic!("220-stage shared-tail DAG must structurize in one pass");
    };
    assert!(changed);
    assert_eq!(next_route_slot, 1);
    assert!(
        blocks.len() <= total_blocks * 4,
        "block count {} exceeded linear bound for {total_blocks} input blocks",
        blocks.len()
    );
    for stage in 0..stages {
        let base = 3 * stage;
        let next_join = block_id(base + 3);
        let skip_target = if stage + 2 <= stages {
            block_id(base + 6)
        } else {
            end_id
        };
        assert_route_in_blocks(
            &blocks,
            &blocks[base],
            EdgeSide::True,
            block_id(base + 1),
            false,
        );
        assert_route_in_blocks(
            &blocks,
            &blocks[base],
            EdgeSide::False,
            block_id(base + 2),
            false,
        );
        assert_route_in_blocks(&blocks, &blocks[base + 1], EdgeSide::True, next_join, true);
        assert_route_in_blocks(
            &blocks,
            &blocks[base + 1],
            EdgeSide::False,
            skip_target,
            true,
        );
        assert_route_in_blocks(&blocks, &blocks[base + 2], EdgeSide::True, next_join, true);
        assert_route_in_blocks(&blocks, &blocks[base + 2], EdgeSide::False, end_id, true);
    }
    assert_route_in_blocks(
        &blocks,
        &blocks[3 * stages],
        EdgeSide::Unconditional,
        end_id,
        false,
    );
}
