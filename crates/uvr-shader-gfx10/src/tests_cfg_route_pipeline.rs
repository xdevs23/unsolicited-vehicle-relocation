// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_shader_core::{BlockId, IrErrorKind, IrOp, ShaderError, WaveSize};

use crate::cfg::{BranchCondKind, CfgRouteWrite, CfgTerminator, build_cfg};
use crate::cfg_dom::{compute_dominators, verify_reducible};
use crate::cfg_ladder::structurize_with_guard_ladders;
use crate::cfg_reduce::dispatch_cycle_entries;
use crate::cfg_route::redirect_block_routed_edges;
use crate::cfg_struct::{rebuild_edges, reindex_blocks_rpo};
use crate::decoder::decode_program;
use crate::lift::lift_module;
use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM};
use crate::tests_cfg_route::{
    SOPC_OP_CMP_EQ_U32, append_store_const, build_cfg_from_blocks, cond_block, endpgm_block,
    make_block, route_eq_block, scc_set, sopc, test_container, words_to_bytes,
};
use crate::tests_cfg_support::{
    EdgeSide, assert_route_in_blocks, block_index, cfg_block, find_lifted_block,
};
use crate::tests_exec_waterfall::{SRC_INLINE_0, SRC_INLINE_1, mubuf_store_dword, sop1, sopp};
use crate::tests_ir_eval::{as_u32, eval_module, stored, vop1_mov_lit};

#[test]
fn cond_branch_evaluates_route_eq_before_overwriting_same_slot() {
    for (initial_route, expected) in [(0u32, 111u32), (1u32, 222u32)] {
        let mut words = Vec::new();
        for val in [111, 999, 222, 888] {
            append_store_const(&mut words, val, 0);
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("test program must decode");
        };
        let mut blocks = vec![
            make_block(
                0,
                0,
                0,
                CfgTerminator::Branch { target: BlockId(1) },
                vec![CfgRouteWrite::Always {
                    slot: 0,
                    value: initial_route,
                }],
            ),
            route_eq_block(1, 0, 0, 4, 6),
            route_eq_block(2, 0, 1, 4, 5),
            route_eq_block(3, 0, 0, 6, 7),
            endpgm_block(4, 0, 3),
            endpgm_block(5, 3, 6),
            endpgm_block(6, 6, 9),
            endpgm_block(7, 9, 12),
        ];
        let Ok(changed) = redirect_block_routed_edges(&mut blocks, 1, |target| {
            Ok(match target {
                BlockId(4) => Some((BlockId(2), 0, 1)),
                BlockId(6) => Some((BlockId(3), 0, 0)),
                _ => None,
            })
        }) else {
            panic!("routing CondBranch on its own CfgRouteEq slot must succeed");
        };
        assert!(changed);
        assert_eq!(
            blocks[1].cfg_route_writes,
            vec![CfgRouteWrite::CondEdge {
                slot: 0,
                true_value: Some(1),
                false_value: Some(0),
            }]
        );

        let cfg = build_cfg_from_blocks(blocks);
        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("lifted module must succeed");
        };
        let insts = &module.blocks[1].instructions;
        let Some((cmp_pos, cmp_val)) = insts.iter().enumerate().find_map(|(pos, inst)| {
            matches!(inst.op, IrOp::Compare { .. }).then_some((pos, inst.result?))
        }) else {
            panic!("block 1 must evaluate CfgRouteEq compare");
        };
        let Some((sel_pos, sel_cond)) = insts.iter().enumerate().find_map(|(pos, inst)| {
            if let IrOp::Select { cond, .. } = inst.op {
                Some((pos, cond))
            } else {
                None
            }
        }) else {
            panic!("block 1 must emit Select for CondEdge route write");
        };
        assert!(cmp_pos < sel_pos);
        assert_eq!(sel_cond, cmp_val);
        assert!(matches!(
            insts.last().map(|i| &i.op),
            Some(IrOp::BranchConditional { cond, .. }) if *cond == cmp_val
        ));

        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected);
    }
}

#[test]
fn cond_branch_routing_true_and_false_arms_separately_on_same_slot() {
    for (cond, expected) in [(true, 111u32), (false, 222u32)] {
        let mut words = vec![scc_set(cond), sopp(SOPP_OP_CBRANCH_SCC1, 0)];
        for val in [111, 222, 999] {
            append_store_const(&mut words, val, 0);
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("test program must decode");
        };
        let mut blocks = vec![
            make_block(
                0,
                0,
                0,
                CfgTerminator::Branch { target: BlockId(1) },
                vec![CfgRouteWrite::Always { slot: 0, value: 99 }],
            ),
            cond_block(1, 0, 2, BranchCondKind::Scc1, 4, 5),
            route_eq_block(2, 0, 11, 4, 3),
            route_eq_block(3, 0, 22, 5, 6),
            endpgm_block(4, 2, 5),
            endpgm_block(5, 5, 8),
            endpgm_block(6, 8, 11),
        ];

        let Ok(first) = redirect_block_routed_edges(&mut blocks, 1, |target| {
            Ok((target == BlockId(4)).then_some((BlockId(2), 0, 11)))
        }) else {
            panic!("routing true arm must succeed");
        };
        assert!(first);

        let Ok(second) = redirect_block_routed_edges(&mut blocks, 1, |target| {
            Ok((target == BlockId(5)).then_some((BlockId(2), 0, 22)))
        }) else {
            panic!("routing false arm must succeed");
        };
        assert!(second);

        assert_eq!(
            blocks[1].cfg_route_writes,
            vec![
                CfgRouteWrite::CondEdge {
                    slot: 0,
                    true_value: Some(11),
                    false_value: None,
                },
                CfgRouteWrite::CondEdge {
                    slot: 0,
                    true_value: None,
                    false_value: Some(22),
                },
            ]
        );
        assert_eq!(
            blocks[1].terminator,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(2),
                false_target: BlockId(2),
                merge_block: None,
            }
        );

        let cfg = build_cfg_from_blocks(blocks);
        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("lifted module must succeed");
        };
        let select_count = module.blocks[1]
            .instructions
            .iter()
            .filter(|inst| matches!(inst.op, IrOp::Select { .. }))
            .count();
        assert_eq!(select_count, 1);
        assert!(matches!(
            module.blocks[1].instructions.last().map(|i| &i.op),
            Some(IrOp::Branch { target: BlockId(2) })
        ));

        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected);
    }
}

#[test]
fn pipeline_dispatch_cycle_entries_reindex_and_guard_ladders_combined() {
    let cond = |c, t, f| CfgTerminator::CondBranch {
        cond: c,
        true_target: BlockId(t),
        false_target: BlockId(f),
        merge_block: None,
    };
    let mut blocks = vec![
        cfg_block(0, cond(BranchCondKind::Scc1, 1, 2)),
        cfg_block(1, cond(BranchCondKind::Scc0, 2, 3)),
        cfg_block(2, cond(BranchCondKind::Scc0, 1, 4)),
        cfg_block(3, CfgTerminator::Branch { target: BlockId(5) }),
        cfg_block(4, cond(BranchCondKind::Scc1, 3, 5)),
        cfg_block(5, CfgTerminator::Endpgm),
    ];
    let mut next_route_slot = 0u32;

    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(reduced) = dispatch_cycle_entries(&mut blocks, &preds, &succs, &mut next_route_slot)
    else {
        panic!("irreducible cycle dispatch must succeed");
    };
    assert!(reduced);
    assert_eq!(next_route_slot, 1);

    let Ok(reindexed) = reindex_blocks_rpo(&blocks, BTreeMap::new(), HashSet::new()) else {
        panic!("RPO reindex after cycle dispatch must succeed");
    };
    blocks = reindexed.blocks;
    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(idom) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators after cycle dispatch must compute");
    };
    if let Err(err) = verify_reducible(&succs, &idom) {
        panic!("CFG must be reducible after cycle dispatch: {err}");
    }

    let Ok(guarded) =
        structurize_with_guard_ladders(&mut blocks, &preds, &succs, &idom, &mut next_route_slot)
    else {
        panic!("guard ladder structurization must succeed");
    };
    assert!(guarded);
    assert_eq!(next_route_slot, 2);

    let Ok(final_cfg) = reindex_blocks_rpo(&blocks, BTreeMap::new(), HashSet::new()) else {
        panic!("final RPO reindex must succeed");
    };
    let mut final_blocks = final_cfg.blocks;
    let (final_preds, final_succs) = rebuild_edges(&mut final_blocks);
    let Ok(final_idom) = compute_dominators(final_blocks.len(), &final_preds) else {
        panic!("final dominators must compute");
    };
    if let Err(err) = verify_reducible(&final_succs, &final_idom) {
        panic!("final CFG must remain reducible: {err}");
    }

    let by_orig = |orig: usize| {
        let Some(block) = final_blocks
            .iter()
            .find(|b| b.inst_start == orig && b.inst_end == orig + 1)
        else {
            panic!("original block {orig} must be present after pipeline");
        };
        block
    };
    let has_both_slots = [1usize, 2].iter().any(|&orig| {
        let writes = &by_orig(orig).cfg_route_writes;
        let has_slot = |slot| {
            writes.iter().any(|w| match *w {
                CfgRouteWrite::Always { slot: s, .. } | CfgRouteWrite::CondEdge { slot: s, .. } => {
                    s == slot
                }
            })
        };
        has_slot(0) && has_slot(1)
    });
    assert!(has_both_slots);

    for (src, side, dst, expect_dispatch) in [
        (0usize, EdgeSide::True, 1usize, true),
        (0, EdgeSide::False, 2, true),
        (1, EdgeSide::True, 2, true),
        (1, EdgeSide::False, 3, true),
        (2, EdgeSide::True, 1, true),
        (2, EdgeSide::False, 4, false),
        (3, EdgeSide::Unconditional, 5, false),
        (4, EdgeSide::True, 3, true),
        (4, EdgeSide::False, 5, true),
    ] {
        assert_route_in_blocks(
            &final_blocks,
            by_orig(src),
            side,
            by_orig(dst).id,
            expect_dispatch,
        );
    }
}

#[test]
fn split_selection_loop_header_moves_cond_route_writes_into_body_and_evaluates() {
    for (init_s0, expect_a_store) in [(SRC_INLINE_0, true), (SRC_INLINE_1, false)] {
        let mut words = Vec::new();
        words.push(sop1(SOP1_OP_MOV_B32, 0, init_s0));
        words.push(sopc(SOPC_OP_CMP_EQ_U32, 0, SRC_INLINE_0));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, 13));
        words.extend_from_slice(&vop1_mov_lit(1, 200));
        words.extend_from_slice(&mubuf_store_dword(1, 4));
        words.push(scc_set(false));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, 14));
        words.extend_from_slice(&vop1_mov_lit(2, 300));
        words.extend_from_slice(&mubuf_store_dword(2, 8));
        words.push(scc_set(false));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, 1));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        words.extend_from_slice(&vop1_mov_lit(0, 100));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sop1(SOP1_OP_MOV_B32, 0, SRC_INLINE_1));
        words.push(scc_set(false));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, -14));
        words.push(sopp(SOPP_OP_BRANCH, -23));

        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("selection loop header shader must decode");
        };
        let Ok(cfg) = build_cfg(&program) else {
            panic!("selection loop header CFG must build");
        };
        let body = find_lifted_block(&cfg, 1, 3);
        assert!(
            body.cfg_route_writes
                .iter()
                .any(|w| matches!(w, CfgRouteWrite::CondEdge { .. }))
        );
        let Some(split_header) = cfg.blocks.iter().find(|b| {
            b.loop_header.is_some()
                && b.inst_start == b.inst_end
                && b.terminator == CfgTerminator::Branch { target: body.id }
        }) else {
            panic!("selection loop header must split into empty header branching to body");
        };
        assert_eq!(split_header.cfg_route_writes, Vec::new());
        assert_eq!(cfg.blocks[block_index(split_header.id)].id, split_header.id);

        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("split selection loop header CFG must lift");
        };
        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 4)), 200);
        assert_eq!(as_u32(stored(&stores, 8)), 300);
        if expect_a_store {
            assert_eq!(as_u32(stored(&stores, 0)), 100);
        } else {
            assert!(!stores.contains_key(&0));
        }
    }
}

#[test]
fn collapsed_cond_branch_with_merge_block_returns_invalid_branch_target() {
    let words = vec![
        scc_set(true),
        sopp(SOPP_OP_CBRANCH_SCC1, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let bytes = words_to_bytes(&words);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("test program must decode");
    };
    let blocks = vec![
        make_block(
            0,
            0,
            2,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(1),
                false_target: BlockId(1),
                merge_block: Some(BlockId(1)),
            },
            Vec::new(),
        ),
        endpgm_block(1, 2, 3),
    ];
    let cfg = build_cfg_from_blocks(blocks);
    let err = lift_module(&test_container(bytes), &program, &cfg, None);
    assert!(matches!(
        err,
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::InvalidBranchTarget {
                target_block: BlockId(1)
            },
        })
    ));
}
