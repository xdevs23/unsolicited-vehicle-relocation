// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::BlockId;

use crate::cfg::{BranchCondKind, CfgRouteWrite, CfgTerminator};
use crate::cfg_dom::compute_dominators;
use crate::cfg_ladder::structurize_with_guard_ladders;
use crate::cfg_route::emit_route_dispatch;
use crate::cfg_struct::rebuild_edges;
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};
use crate::tests_cfg_support::{
    EdgeSide, assert_route, assert_route_in_blocks, block_index, build_and_verify, cfg_block,
    find_lifted_block, sopp,
};

#[test]
fn structures_two_entry_loop_with_exact_route_values() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(cfg.back_edge_preds.len(), 1);
    assert_eq!(find_lifted_block(&cfg, 1, 2).cfg_route_writes.len(), 1);
    assert_route(&cfg, (0, 1), EdgeSide::True, (2, 3), true);
    assert_route(&cfg, (0, 1), EdgeSide::False, (1, 2), true);
    assert_route(&cfg, (1, 2), EdgeSide::Unconditional, (2, 3), true);
    assert_route(&cfg, (2, 3), EdgeSide::True, (1, 2), true);
    assert_route(&cfg, (2, 3), EdgeSide::False, (3, 4), false);
}

#[test]
fn structures_two_entry_cycle_inside_reducible_loop() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_CBRANCH_SCC1, -4),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(cfg.back_edge_preds.len(), 2);
    assert_route(&cfg, (1, 2), EdgeSide::True, (3, 4), true);
    assert_route(&cfg, (1, 2), EdgeSide::False, (2, 3), true);
    assert_route(&cfg, (2, 3), EdgeSide::Unconditional, (3, 4), true);
    assert_route(&cfg, (3, 4), EdgeSide::True, (2, 3), true);
    assert_route(&cfg, (3, 4), EdgeSide::False, (4, 5), false);
}

#[test]
fn structures_cycle_created_by_shared_tail_restructuring() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_route(&cfg, (0, 1), EdgeSide::True, (3, 4), true);
    assert_route(&cfg, (0, 1), EdgeSide::False, (1, 2), false);
    assert_route(&cfg, (1, 2), EdgeSide::True, (3, 4), true);
    assert_route(&cfg, (1, 2), EdgeSide::False, (2, 3), true);
    assert_route(&cfg, (2, 3), EdgeSide::Unconditional, (4, 5), false);
    assert_route(&cfg, (3, 4), EdgeSide::True, (2, 3), true);
    assert_route(&cfg, (3, 4), EdgeSide::False, (4, 5), true);
}

#[test]
fn structures_loop_with_exits_that_never_rejoin_and_multi_level_breaks() {
    let exits_cfg = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(exits_cfg.back_edge_preds.len(), 1);
    assert_route(&exits_cfg, (1, 2), EdgeSide::True, (4, 5), false);
    assert_route(&exits_cfg, (2, 3), EdgeSide::False, (3, 4), false);

    let nested_cfg = build_and_verify(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 4),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -5),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(nested_cfg.back_edge_preds.len(), 2);
    assert_route(&nested_cfg, (1, 2), EdgeSide::True, (6, 7), false);
    assert_route(&nested_cfg, (2, 3), EdgeSide::True, (6, 7), true);
    assert_route(&nested_cfg, (3, 4), EdgeSide::False, (4, 6), true);
}

#[test]
fn structures_three_entry_irreducible_cycle_with_exact_routes() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
        sopp(SOPP_OP_CBRANCH_SCC0, -3),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(cfg.back_edge_preds.len(), 1);
    assert_route(&cfg, (0, 1), EdgeSide::True, (3, 4), true);
    assert_route(&cfg, (1, 2), EdgeSide::True, (4, 5), true);
    assert_route(&cfg, (1, 2), EdgeSide::False, (2, 3), true);
    assert_route(&cfg, (2, 3), EdgeSide::Unconditional, (3, 4), true);
    assert_route(&cfg, (3, 4), EdgeSide::True, (5, 6), false);
    assert_route(&cfg, (3, 4), EdgeSide::False, (4, 5), true);
    assert_route(&cfg, (4, 5), EdgeSide::True, (2, 3), true);
    assert_route(&cfg, (4, 5), EdgeSide::False, (5, 6), false);
    assert_route(&cfg, (5, 6), EdgeSide::True, (3, 4), true);
    assert_route(&cfg, (5, 6), EdgeSide::False, (6, 7), false);
}

#[test]
fn structures_zero_exit_loop_selection_with_join_merge_block() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_BRANCH, -6),
    ]);
    assert_eq!(cfg.back_edge_preds.len(), 1);
    let sel_block = find_lifted_block(&cfg, 0, 1);
    let join_block = find_lifted_block(&cfg, 4, 5);
    let latch_block = find_lifted_block(&cfg, 5, 6);
    assert!(matches!(
        sel_block.terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(merge),
            ..
        } if merge == join_block.id
    ));
    let Some(loop_info) = cfg.blocks.iter().find_map(|b| b.loop_header) else {
        panic!("zero-exit loop must have a loop header");
    };
    assert_eq!(loop_info.continue_block, latch_block.id);
    assert_eq!(
        cfg.blocks[block_index(loop_info.merge_block)].terminator,
        CfgTerminator::Unreachable
    );

    let cfg2 = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -5),
    ]);
    let sel2 = find_lifted_block(&cfg2, 0, 1);
    let latch2 = find_lifted_block(&cfg2, 4, 5);
    let CfgTerminator::CondBranch {
        merge_block: Some(landing),
        ..
    } = sel2.terminator
    else {
        panic!("interior selection must have a merge block");
    };
    assert_eq!(
        cfg2.blocks[block_index(landing)].terminator,
        CfgTerminator::Branch { target: latch2.id }
    );
}

#[test]
fn structurizes_multiple_disjoint_shared_tail_regions_in_single_round() {
    let cond = |c, t, f| CfgTerminator::CondBranch {
        cond: c,
        true_target: BlockId(t),
        false_target: BlockId(f),
        merge_block: None,
    };
    let mut blocks = vec![
        cfg_block(0, cond(BranchCondKind::Scc0, 2, 1)),
        cfg_block(1, cond(BranchCondKind::Scc1, 3, 4)),
        cfg_block(2, cond(BranchCondKind::Scc1, 3, 4)),
        cfg_block(3, CfgTerminator::Branch { target: BlockId(4) }),
        cfg_block(4, CfgTerminator::Branch { target: BlockId(5) }),
        cfg_block(5, cond(BranchCondKind::Scc0, 7, 6)),
        cfg_block(6, cond(BranchCondKind::Scc1, 8, 9)),
        cfg_block(7, cond(BranchCondKind::Scc1, 8, 9)),
        cfg_block(8, CfgTerminator::Branch { target: BlockId(9) }),
        cfg_block(9, CfgTerminator::Endpgm),
    ];
    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(idom) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators must compute");
    };
    let mut next_route_slot = 0u32;
    let Ok(changed) =
        structurize_with_guard_ladders(&mut blocks, &preds, &succs, &idom, &mut next_route_slot)
    else {
        panic!("disjoint shared-tail regions must structurize");
    };
    assert!(changed);
    assert_eq!(next_route_slot, 1);
    let guarded_targets: BTreeSet<BlockId> = blocks
        .iter()
        .filter_map(|b| match b.terminator {
            CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { slot: 0, .. },
                true_target,
                ..
            } => Some(true_target),
            _ => None,
        })
        .collect();
    assert_eq!(guarded_targets, BTreeSet::from([BlockId(3), BlockId(8)]));
    for (src, side, dst, expect_dispatch) in [
        (1, EdgeSide::True, BlockId(3), true),
        (1, EdgeSide::False, BlockId(4), true),
        (2, EdgeSide::True, BlockId(3), true),
        (2, EdgeSide::False, BlockId(4), true),
        (3, EdgeSide::Unconditional, BlockId(4), false),
        (4, EdgeSide::Unconditional, BlockId(5), false),
        (6, EdgeSide::True, BlockId(8), true),
        (6, EdgeSide::False, BlockId(9), true),
        (7, EdgeSide::True, BlockId(8), true),
        (7, EdgeSide::False, BlockId(9), true),
        (8, EdgeSide::Unconditional, BlockId(9), false),
    ] {
        assert_route_in_blocks(&blocks, &blocks[src], side, dst, expect_dispatch);
    }
}

#[test]
fn places_direct_route_writes_without_trampolines_across_multiple_rounds() {
    let mut blocks = vec![
        cfg_block(0, CfgTerminator::Branch { target: BlockId(2) }),
        cfg_block(1, CfgTerminator::Branch { target: BlockId(3) }),
        cfg_block(2, CfgTerminator::Endpgm),
        cfg_block(3, CfgTerminator::Endpgm),
        cfg_block(4, CfgTerminator::Branch { target: BlockId(5) }),
        cfg_block(5, CfgTerminator::Endpgm),
    ];
    if let Err(err) = emit_route_dispatch(&mut blocks, &[0, 1], &[2, 3], 0) {
        panic!("first route dispatch round must succeed: {err}");
    }
    assert_eq!(blocks.len(), 7);
    if let Err(err) = emit_route_dispatch(&mut blocks, &[1, 4], &[6, 5], 1) {
        panic!("second route dispatch round must succeed: {err}");
    }
    assert_eq!(blocks.len(), 8);
    assert_eq!(
        blocks[0].cfg_route_writes,
        vec![CfgRouteWrite::Always { slot: 0, value: 0 }]
    );
    assert_eq!(
        blocks[0].terminator,
        CfgTerminator::Branch { target: BlockId(6) }
    );
    assert_eq!(
        blocks[1].cfg_route_writes,
        vec![
            CfgRouteWrite::Always { slot: 0, value: 1 },
            CfgRouteWrite::Always { slot: 1, value: 0 },
        ]
    );
    assert_eq!(
        blocks[1].terminator,
        CfgTerminator::Branch { target: BlockId(7) }
    );
    assert_eq!(
        blocks[4].cfg_route_writes,
        vec![CfgRouteWrite::Always { slot: 1, value: 1 }]
    );
    assert_eq!(
        blocks[4].terminator,
        CfgTerminator::Branch { target: BlockId(7) }
    );
    assert_eq!(
        blocks[6].terminator,
        CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq { slot: 0, value: 0 },
            true_target: BlockId(2),
            false_target: BlockId(3),
            merge_block: None,
        }
    );
    assert_eq!(
        blocks[7].terminator,
        CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq { slot: 1, value: 0 },
            true_target: BlockId(6),
            false_target: BlockId(5),
            merge_block: None,
        }
    );
    assert_route_in_blocks(
        &blocks,
        &blocks[0],
        EdgeSide::Unconditional,
        BlockId(2),
        true,
    );
    assert_route_in_blocks(
        &blocks,
        &blocks[1],
        EdgeSide::Unconditional,
        BlockId(3),
        true,
    );
    assert_route_in_blocks(
        &blocks,
        &blocks[4],
        EdgeSide::Unconditional,
        BlockId(5),
        true,
    );

    assert!(emit_route_dispatch(&mut blocks, &[0], &[], 2).is_err());
    assert!(emit_route_dispatch(&mut blocks, &[0], &[2], 2).is_err());
}
