// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{BlockId, DecodedContainer, IrOp, RegisterContract, ShaderStage, WaveSize};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, build_cfg};
use crate::cfg_dom::{compute_dominators, dominates};
use crate::cfg_merge::annotate_loops_and_selections;
use crate::cfg_struct::rebuild_edges;
use crate::decoder::decode_program;
use crate::lift::lift_module;
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

#[test]
fn builds_structured_if_else_cfg_with_postdominator_merge_block() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("if/else program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("reducible if/else CFG must build");
    };
    assert_eq!(cfg.blocks.len(), 4);
    let CfgTerminator::CondBranch { merge_block, .. } = cfg.blocks[0].terminator else {
        panic!("entry block must end in conditional branch");
    };
    assert_eq!(merge_block, Some(BlockId(3)));
}

#[test]
fn inserts_entry_preheader_and_keeps_loop_header_without_selection_merge() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("loop program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("reducible loop CFG must build");
    };
    assert_eq!(cfg.blocks[0].preds, Vec::new());
    assert_eq!(cfg.blocks.len(), 3);
    let Some(loop_info) = cfg.blocks[1].loop_header else {
        panic!("loop header must be annotated on block 1 after entry preheader");
    };
    assert_eq!(loop_info.continue_block, BlockId(1));
    assert_eq!(loop_info.merge_block, BlockId(2));
    assert!(matches!(
        cfg.blocks[1].terminator,
        CfgTerminator::CondBranch {
            merge_block: None,
            ..
        }
    ));
}

#[test]
fn assigns_unique_merge_blocks_for_nested_selections_sharing_ipdom() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("nested selection must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("nested selection CFG must build");
    };
    let mut seen_merges = BTreeSet::new();
    for block in &cfg.blocks {
        if let CfgTerminator::CondBranch {
            merge_block: Some(m),
            ..
        } = block.terminator
        {
            assert!(
                seen_merges.insert(m),
                "duplicate selection merge block {m:?}"
            );
        }
    }
    assert_eq!(seen_merges.len(), 2);
}

#[test]
fn normalizes_multi_latch_loop_to_single_continue_block() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -4),
        sopp(SOPP_OP_CBRANCH_SCC1, -5),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("multi-latch loop must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("multi-latch loop CFG must build");
    };
    assert_eq!(cfg.back_edge_preds.len(), 1);
    for (&header, latches) in &cfg.back_edge_preds {
        assert_eq!(latches.len(), 1);
        let h_idx = usize::try_from(header.0).unwrap_or(0);
        let Some(info) = cfg.blocks[h_idx].loop_header else {
            panic!("header must have loop_header info");
        };
        assert_eq!(info.continue_block, latches[0]);
        assert_ne!(info.merge_block, header);
    }
}

#[test]
fn annotates_nested_selections_in_rpo_even_with_out_of_order_block_indices() {
    let mut blocks = vec![
        CfgBlock {
            id: BlockId(0),
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::Branch { target: BlockId(3) },
            loop_header: None,
            cfg_route_writes: Vec::new(),
        },
        CfgBlock {
            id: BlockId(1),
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(2),
                false_target: BlockId(4),
                merge_block: None,
            },
            loop_header: None,
            cfg_route_writes: Vec::new(),
        },
        CfgBlock {
            id: BlockId(2),
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::Branch { target: BlockId(4) },
            loop_header: None,
            cfg_route_writes: Vec::new(),
        },
        CfgBlock {
            id: BlockId(3),
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc0,
                true_target: BlockId(1),
                false_target: BlockId(4),
                merge_block: None,
            },
            loop_header: None,
            cfg_route_writes: Vec::new(),
        },
        CfgBlock {
            id: BlockId(4),
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::Endpgm,
            loop_header: None,
            cfg_route_writes: Vec::new(),
        },
    ];
    let (preds, succs) = rebuild_edges(&mut blocks);
    let idom = [0usize, 3, 1, 0, 3];
    let post_dom = [Some(3usize), Some(4), Some(4), Some(4), None];
    let Ok(_) = annotate_loops_and_selections(&mut blocks, &preds, &succs, &idom, &post_dom) else {
        panic!("out-of-order nested selections must annotate cleanly");
    };

    let CfgTerminator::CondBranch {
        merge_block: Some(outer_merge),
        ..
    } = blocks[3].terminator
    else {
        panic!("outer selection header must get a merge block");
    };
    let CfgTerminator::CondBranch {
        merge_block: Some(inner_merge),
        ..
    } = blocks[1].terminator
    else {
        panic!("inner selection header must get a merge block");
    };
    assert_eq!(outer_merge, BlockId(4));
    assert_ne!(inner_merge, outer_merge);
    let inner_landing_idx = usize::try_from(inner_merge.0).unwrap_or(0);
    assert_eq!(
        blocks[inner_landing_idx].terminator,
        CfgTerminator::Branch {
            target: outer_merge
        }
    );
}

#[test]
fn skips_selection_merge_for_degenerate_identical_target_branch() {
    let bytes = words_to_bytes(&[sopp(SOPP_OP_CBRANCH_SCC0, 0), sopp(SOPP_OP_ENDPGM, 0)]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("degenerate branch must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("degenerate branch CFG must build");
    };
    assert!(matches!(
        cfg.blocks[0].terminator,
        CfgTerminator::CondBranch {
            true_target,
            false_target,
            merge_block: None,
            ..
        } if true_target == false_target
    ));
}

#[test]
fn structurizes_diamond_crossing_shared_tail_and_lifts_cleanly() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 5),
        sopp(SOPP_OP_BRANCH, 3),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("shared-tail program must decode");
    };
    let Ok(mut cfg) = build_cfg(&prog) else {
        panic!("shared-tail CFG must structurize");
    };

    let (preds, succs) = rebuild_edges(&mut cfg.blocks);
    let Ok(idom) = compute_dominators(cfg.blocks.len(), &preds) else {
        panic!("structurized CFG dominators must compute");
    };
    let mut seen_merges = BTreeSet::new();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        let CfgTerminator::CondBranch {
            true_target,
            false_target,
            merge_block,
            ..
        } = block.terminator
        else {
            continue;
        };
        assert_ne!(true_target, false_target);
        let Some(merge_id) = merge_block else {
            panic!("selection header {idx} must have a merge block");
        };
        assert_ne!(merge_id, block.id);
        assert!(seen_merges.insert(merge_id));
        let m_idx = usize::try_from(merge_id.0).unwrap_or(0);
        assert!(dominates(&idom, idx, m_idx));
        for (u, u_succs) in succs.iter().enumerate() {
            if !dominates(&idom, idx, u) || dominates(&idom, m_idx, u) {
                continue;
            }
            for &v in u_succs {
                assert!(
                    dominates(&idom, idx, v) || v == m_idx,
                    "block {u} exits selection {idx} (merge {m_idx}) via unstructured target {v}"
                );
            }
        }
    }

    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: bytes,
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
    let Ok(module) = lift_module(&container, &prog, &cfg) else {
        panic!("structurized shared-tail CFG must lift to IR");
    };
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::Phi { .. }))
    }));
}

#[test]
fn linearized_cfg_merge_assigns_unique_merges_for_deep_shared_merge_chain() {
    let depth = 256i16;
    let Ok(expected_merges) = usize::try_from(depth) else {
        panic!("depth must fit in usize");
    };
    let mut words = Vec::with_capacity(expected_merges + 2);
    for idx in 0..depth {
        let offset = depth - idx;
        words.push(sopp(SOPP_OP_CBRANCH_SCC0, offset));
    }
    words.push(sopp(SOPP_OP_NOP, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let bytes = words_to_bytes(&words);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("deep shared-merge chain must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("deep shared-merge chain CFG must build");
    };
    let mut seen_merges = BTreeSet::new();
    for block in &cfg.blocks {
        if let CfgTerminator::CondBranch {
            merge_block: Some(merge),
            ..
        } = block.terminator
        {
            assert!(seen_merges.insert(merge));
        }
    }
    assert_eq!(seen_merges.len(), expected_merges);
}
