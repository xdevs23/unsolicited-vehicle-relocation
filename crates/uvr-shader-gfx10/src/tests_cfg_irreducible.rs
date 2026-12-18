// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, DecodedContainer, IrOp, RegisterContract, ShaderStage, WaveSize};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, ControlFlowGraph, build_cfg};
use crate::cfg_dom::{compute_dominators, compute_post_dominators, dominates, verify_reducible};
use crate::cfg_route::emit_route_dispatch_and_trampolines;
use crate::cfg_struct::{rebuild_edges, structurize_shared_tails};
use crate::decoder::decode_program;
use crate::lift::lift_module;
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn build_and_verify(words: &[u32]) -> ControlFlowGraph {
    let mut bytecode = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytecode.extend_from_slice(&w.to_le_bytes());
    }
    let Ok(prog) = decode_program(&bytecode, WaveSize::Wave32) else {
        panic!("test program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("test program CFG must build");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode,
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 1,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        content_digest: [0u8; 32],
    };
    assert_dense_reducible_cfg(&cfg);
    let Ok(module) = lift_module(&container, &prog, &cfg) else {
        panic!("restructured CFG must lift to IR");
    };
    for (&header, latches) in &cfg.back_edge_preds {
        let Some(info) = cfg.blocks[block_index(header)].loop_header else {
            panic!("loop header {header:?} must carry loop merge info");
        };
        assert_eq!(latches.as_slice(), &[info.continue_block]);
        let ops = &module.blocks[block_index(header)].instructions;
        let [.., merge_inst, terminator] = ops.as_slice() else {
            panic!("loop header {header:?} must end in a loop merge and a branch");
        };
        assert!(matches!(
            merge_inst.op,
            IrOp::LoopMerge {
                merge_block,
                continue_block
            } if merge_block == info.merge_block && continue_block == info.continue_block
        ));
        assert!(matches!(
            terminator.op,
            IrOp::Branch { .. } | IrOp::BranchConditional { .. }
        ));
    }
    cfg
}

fn cfg_block(id: u32, terminator: CfgTerminator) -> CfgBlock {
    let inst = usize::try_from(id).unwrap_or(0);
    CfgBlock {
        id: BlockId(id),
        inst_start: inst,
        inst_end: inst + 1,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator,
        loop_header: None,
        cfg_route_write: None,
    }
}

fn block_index(id: BlockId) -> usize {
    usize::try_from(id.0).unwrap_or(usize::MAX)
}

#[derive(Clone, Copy)]
enum EdgeSide {
    Unconditional,
    True,
    False,
}

fn find_lifted_block(cfg: &ControlFlowGraph, inst_start: usize, inst_end: usize) -> &CfgBlock {
    let owners: Vec<&CfgBlock> = cfg
        .blocks
        .iter()
        .filter(|b| b.inst_start == inst_start && b.inst_end == inst_end)
        .collect();
    let [owner] = owners.as_slice() else {
        panic!("block {inst_start}..{inst_end} must be lifted exactly once");
    };
    owner
}

fn follow_routed_edge(
    cfg: &ControlFlowGraph,
    start: BlockId,
    initial_write: Option<(u32, u32)>,
) -> (BlockId, bool) {
    let mut routes: BTreeMap<u32, u32> = BTreeMap::new();
    if let Some((slot, value)) = initial_write {
        routes.extend([(slot, value)]);
    }
    let mut current = start;
    let mut saw_dispatch = false;
    let max_steps = cfg.blocks.len().saturating_mul(2).max(1);
    for _ in 0..max_steps {
        let block = &cfg.blocks[block_index(current)];
        if block.inst_start < block.inst_end {
            return (current, saw_dispatch);
        }
        if let Some((slot, value)) = block.cfg_route_write {
            routes.extend([(slot, value)]);
        }
        match block.terminator {
            CfgTerminator::Branch { target } => {
                current = target;
            }
            CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { slot, value },
                true_target,
                false_target,
                ..
            } => {
                let Some(&stored) = routes.get(&slot) else {
                    panic!("route dispatch on slot {slot} reached without stored route value");
                };
                saw_dispatch = true;
                current = if stored == value {
                    true_target
                } else {
                    false_target
                };
            }
            CfgTerminator::Endpgm => return (current, saw_dispatch),
            CfgTerminator::CondBranch { .. } | CfgTerminator::Unreachable => {
                panic!("unexpected synthetic terminator on block {current:?}");
            }
        }
    }
    panic!("routed edge from {start:?} did not resolve within {max_steps} steps");
}

type BlockSpan = (usize, usize);

fn assert_route(
    cfg: &ControlFlowGraph,
    src: BlockSpan,
    side: EdgeSide,
    dst: BlockSpan,
    expect_dispatch: bool,
) {
    let src_block = find_lifted_block(cfg, src.0, src.1);
    let dst_block = find_lifted_block(cfg, dst.0, dst.1);
    let next = match (src_block.terminator, side) {
        (CfgTerminator::Branch { target }, EdgeSide::Unconditional) => target,
        (CfgTerminator::CondBranch { true_target, .. }, EdgeSide::True) => true_target,
        (CfgTerminator::CondBranch { false_target, .. }, EdgeSide::False) => false_target,
        _ => panic!(
            "block {:?} terminator {:?} does not match expected edge side",
            src_block.id, src_block.terminator
        ),
    };
    let (reached, saw_dispatch) = follow_routed_edge(cfg, next, src_block.cfg_route_write);
    assert_eq!(reached, dst_block.id);
    assert_eq!(saw_dispatch, expect_dispatch);
}

fn assert_dense_reducible_cfg(cfg: &ControlFlowGraph) {
    let count = cfg.blocks.len();
    assert!(count > 0);
    assert_eq!(cfg.blocks[0].preds, Vec::new());

    let mut check_blocks = cfg.blocks.clone();
    let (preds, succs) = rebuild_edges(&mut check_blocks);
    for (idx, block) in cfg.blocks.iter().enumerate() {
        assert_eq!(block_index(block.id), idx);
        assert_eq!(block.preds, check_blocks[idx].preds);
        assert_eq!(block.succs, check_blocks[idx].succs);
        for &p in &block.preds {
            assert!(block_index(p) < count);
        }
        for &s in &block.succs {
            assert!(block_index(s) < count);
        }
    }

    let reachable_len = preds
        .iter()
        .enumerate()
        .take_while(|&(idx, p)| idx == 0 || !p.is_empty())
        .count();
    let reachable_preds: Vec<Vec<usize>> = preds[..reachable_len].to_vec();
    let reachable_succs: Vec<Vec<usize>> = succs[..reachable_len].to_vec();
    let Ok(idom) = compute_dominators(reachable_len, &reachable_preds) else {
        panic!("dominators must compute without panicking");
    };
    if let Err(err) = verify_reducible(&reachable_succs, &idom) {
        panic!("structured CFG must be reducible: {err}");
    }

    let mut seen_merges = BTreeSet::new();
    let mut continue_blocks = BTreeSet::new();
    let mut check_merge = |owner: BlockId, merge: BlockId| {
        assert_ne!(merge, owner);
        assert!(seen_merges.insert(merge));
        let m_idx = block_index(merge);
        assert!(m_idx < count);
        if m_idx < reachable_len {
            assert!(dominates(&idom, block_index(owner), m_idx));
        }
    };
    for block in &cfg.blocks {
        if let Some(info) = block.loop_header {
            check_merge(block.id, info.merge_block);
            continue_blocks.extend([info.continue_block]);
        }
        if let CfgTerminator::CondBranch {
            merge_block: Some(merge),
            ..
        } = block.terminator
        {
            check_merge(block.id, merge);
        }
    }
    assert!(seen_merges.is_disjoint(&continue_blocks));
}

#[test]
fn structures_two_entry_loop_with_exact_route_values() {
    let cfg = build_and_verify(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(cfg.back_edge_preds.len(), 1);
    assert!(find_lifted_block(&cfg, 1, 2).cfg_route_write.is_some());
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
    let Ok(post_dom) = compute_post_dominators(blocks.len(), &succs) else {
        panic!("post-dominators must compute");
    };
    let mut next_route_slot = 0u32;
    let Ok(changed) = structurize_shared_tails(
        &mut blocks,
        &preds,
        &succs,
        &idom,
        &post_dom,
        &mut next_route_slot,
    ) else {
        panic!("disjoint shared-tail regions must structurize");
    };
    assert!(changed);
    assert_eq!(next_route_slot, 2);
}

#[test]
fn places_direct_route_write_on_plain_unconditional_branch_source() {
    let mut blocks = vec![
        cfg_block(0, CfgTerminator::Branch { target: BlockId(2) }),
        cfg_block(1, CfgTerminator::Branch { target: BlockId(3) }),
        cfg_block(2, CfgTerminator::Endpgm),
        cfg_block(3, CfgTerminator::Endpgm),
    ];
    blocks[1].cfg_route_write = Some((7, 9));
    if let Err(err) = emit_route_dispatch_and_trampolines(&mut blocks, &[0, 1], &[2, 3], 0) {
        panic!("route dispatch emission must succeed: {err}");
    }
    assert_eq!(blocks[0].cfg_route_write, Some((0, 0)));
    assert_eq!(
        blocks[0].terminator,
        CfgTerminator::Branch { target: BlockId(4) }
    );
    assert_eq!(blocks[1].cfg_route_write, Some((7, 9)));
    assert_eq!(
        blocks[1].terminator,
        CfgTerminator::Branch { target: BlockId(5) }
    );
    assert_eq!(blocks[5].cfg_route_write, Some((0, 1)));
    assert_eq!(
        blocks[5].terminator,
        CfgTerminator::Branch { target: BlockId(4) }
    );
    assert_eq!(
        blocks[4].terminator,
        CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq { slot: 0, value: 0 },
            true_target: BlockId(2),
            false_target: BlockId(3),
            merge_block: None,
        }
    );
}
