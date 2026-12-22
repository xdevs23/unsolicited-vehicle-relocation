// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_shader_core::{BlockId, DecodedContainer, IrOp, RegisterContract, ShaderStage, WaveSize};

use crate::cfg::{
    BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, ControlFlowGraph, build_cfg,
};
use crate::cfg_route::redirect_block_routed_edges;
use crate::cfg_struct::rebuild_edges;
use crate::decoder::decode_program;
use crate::lift::lift_module;
use crate::opcodes::{SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP};
use crate::tests_exec_waterfall::{SRC_INLINE_0, SRC_INLINE_1, mubuf_store_dword, sopp};
use crate::tests_ir_eval::{as_u32, eval_module, stored, vop1_mov_lit};

pub(super) const SOPC_OP_CMP_EQ_U32: u8 = 6;

pub(super) fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17Eu32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

pub(super) fn scc_set(value: bool) -> u32 {
    sopc(
        SOPC_OP_CMP_EQ_U32,
        SRC_INLINE_0,
        if value { SRC_INLINE_0 } else { SRC_INLINE_1 },
    )
}

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn test_container(bytecode: Vec<u8>) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode,
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x33u8; 32],
    }
}

pub(super) fn make_block(
    id: u32,
    inst_start: usize,
    inst_end: usize,
    terminator: CfgTerminator,
    cfg_route_writes: Vec<CfgRouteWrite>,
) -> CfgBlock {
    let body_end = if matches!(terminator, CfgTerminator::Branch { .. }) {
        inst_end
    } else {
        inst_end.saturating_sub(1).max(inst_start)
    };
    CfgBlock {
        id: BlockId(id),
        inst_start,
        inst_end,
        body_end,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator,
        loop_header: None,
        cfg_route_writes,
    }
}

pub(super) fn cond_block(
    id: u32,
    inst_start: usize,
    inst_end: usize,
    cond: BranchCondKind,
    true_target: u32,
    false_target: u32,
) -> CfgBlock {
    make_block(
        id,
        inst_start,
        inst_end,
        CfgTerminator::CondBranch {
            cond,
            true_target: BlockId(true_target),
            false_target: BlockId(false_target),
            merge_block: None,
        },
        Vec::new(),
    )
}

pub(super) fn route_eq_block(
    id: u32,
    slot: u32,
    value: u32,
    true_target: u32,
    false_target: u32,
) -> CfgBlock {
    cond_block(
        id,
        0,
        0,
        BranchCondKind::CfgRouteEq { slot, value },
        true_target,
        false_target,
    )
}

pub(super) fn endpgm_block(id: u32, inst_start: usize, inst_end: usize) -> CfgBlock {
    make_block(id, inst_start, inst_end, CfgTerminator::Endpgm, Vec::new())
}

pub(super) fn append_store_const(words: &mut Vec<u32>, value: u32, offset: u16) {
    words.extend_from_slice(&vop1_mov_lit(0, value));
    words.extend_from_slice(&mubuf_store_dword(0, offset));
    words.push(sopp(SOPP_OP_NOP, 0));
}

pub(super) fn build_cfg_from_blocks(mut blocks: Vec<CfgBlock>) -> ControlFlowGraph {
    let (preds, succs) = rebuild_edges(&mut blocks);
    assert_eq!(preds.len(), blocks.len());
    assert_eq!(succs.len(), blocks.len());
    ControlFlowGraph {
        blocks,
        back_edge_preds: BTreeMap::new(),
        folded_execz_pcs: HashSet::new(),
    }
}

#[test]
fn cond_branch_routing_both_edges_to_different_targets_emits_select_without_trampolines() {
    for (cond, expected) in [(true, 111u32), (false, 222u32)] {
        let mut words = vec![scc_set(cond), sopp(SOPP_OP_CBRANCH_SCC1, 0)];
        for val in [111, 999, 222, 888] {
            append_store_const(&mut words, val, 0);
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("test program must decode");
        };
        let mut blocks = vec![
            cond_block(0, 0, 2, BranchCondKind::Scc1, 3, 5),
            route_eq_block(1, 0, 11, 3, 4),
            route_eq_block(2, 0, 22, 5, 6),
            endpgm_block(3, 2, 5),
            endpgm_block(4, 5, 8),
            endpgm_block(5, 8, 11),
            endpgm_block(6, 11, 14),
        ];
        let before_len = blocks.len();
        let Ok(changed) = redirect_block_routed_edges(&mut blocks, 0, |target| {
            Ok(match target {
                BlockId(3) => Some((BlockId(1), 0, 11)),
                BlockId(5) => Some((BlockId(2), 0, 22)),
                _ => None,
            })
        }) else {
            panic!("routing both edges of CondBranch must succeed");
        };
        assert!(changed);
        assert_eq!(blocks.len(), before_len);
        assert_eq!(
            blocks[0].cfg_route_writes,
            vec![CfgRouteWrite::CondEdge {
                slot: 0,
                true_value: Some(11),
                false_value: Some(22),
            }]
        );
        assert_eq!(
            blocks[0].terminator,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(1),
                false_target: BlockId(2),
                merge_block: None,
            }
        );

        let cfg = build_cfg_from_blocks(blocks);
        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("lifted module must succeed");
        };
        assert!(
            module.blocks[0]
                .instructions
                .iter()
                .any(|inst| matches!(inst.op, IrOp::Select { .. }))
        );
        assert!(matches!(
            module.blocks[0].instructions.last().map(|i| &i.op),
            Some(IrOp::BranchConditional {
                true_target: BlockId(1),
                false_target: BlockId(2),
                ..
            })
        ));
        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected);
    }
}

#[test]
fn cond_branch_routing_single_edge_preserves_other_arm_route_via_select() {
    for (cond, initial_route, expected) in [
        (true, 42u32, 770u32),
        (false, 42u32, 420u32),
        (false, 99u32, 990u32),
    ] {
        let mut words = vec![scc_set(cond), sopp(SOPP_OP_CBRANCH_SCC1, 0)];
        for val in [770, 420, 990] {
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
            cond_block(1, 0, 2, BranchCondKind::Scc1, 4, 2),
            route_eq_block(2, 0, 77, 4, 3),
            route_eq_block(3, 0, 42, 5, 6),
            endpgm_block(4, 2, 5),
            endpgm_block(5, 5, 8),
            endpgm_block(6, 8, 11),
        ];
        let before_len = blocks.len();
        let Ok(changed) = redirect_block_routed_edges(&mut blocks, 1, |target| {
            Ok((target == BlockId(4)).then_some((BlockId(2), 0, 77)))
        }) else {
            panic!("routing single edge of CondBranch must succeed");
        };
        assert!(changed);
        assert_eq!(blocks.len(), before_len);
        assert_eq!(
            blocks[1].cfg_route_writes,
            vec![CfgRouteWrite::CondEdge {
                slot: 0,
                true_value: Some(77),
                false_value: None,
            }]
        );

        let cfg = build_cfg_from_blocks(blocks);
        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("lifted module must succeed");
        };
        assert!(
            module.blocks[1]
                .instructions
                .iter()
                .any(|inst| matches!(inst.op, IrOp::Select { .. }))
        );
        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected);
    }
}

#[test]
fn cond_branch_collapsing_both_routed_edges_to_same_dest_emits_branch_with_select() {
    for enter_second in [false, true] {
        let mut words = Vec::new();
        words.push(scc_set(enter_second));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, 5));
        words.extend_from_slice(&vop1_mov_lit(0, 100));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_BRANCH, 0));
        words.extend_from_slice(&vop1_mov_lit(1, 200));
        words.extend_from_slice(&mubuf_store_dword(1, 4));
        words.push(scc_set(false));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, -11));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("irreducible two-entry loop must decode");
        };
        let Ok(cfg) = build_cfg(&program) else {
            panic!("irreducible two-entry loop CFG must build");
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
        assert!(matches!(
            cfg.blocks[0].cfg_route_writes.as_slice(),
            [CfgRouteWrite::CondEdge {
                true_value: Some(_),
                false_value: Some(_),
                ..
            }]
        ));

        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("irreducible two-entry loop must lift");
        };
        assert!(
            module.blocks[0]
                .instructions
                .iter()
                .any(|inst| matches!(inst.op, IrOp::Select { .. }))
        );
        assert!(matches!(
            module.blocks[0].instructions.last().map(|i| &i.op),
            Some(IrOp::Branch { .. })
        ));
        for block in &module.blocks {
            for inst in &block.instructions {
                if let IrOp::BranchConditional {
                    true_target,
                    false_target,
                    ..
                } = inst.op
                {
                    assert_ne!(true_target, false_target);
                }
            }
        }

        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 4)), 200);
        if enter_second {
            assert!(!stores.contains_key(&0));
        } else {
            assert_eq!(as_u32(stored(&stores, 0)), 100);
        }
    }
}

#[test]
fn multiple_routing_rounds_accumulate_writes_on_same_cond_branch_without_trampolines() {
    for (cond, expected) in [(true, 101u32), (false, 202u32)] {
        let mut words = vec![scc_set(cond), sopp(SOPP_OP_CBRANCH_SCC1, 0)];
        for val in [101, 202, 999] {
            append_store_const(&mut words, val, 0);
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let bytes = words_to_bytes(&words);
        let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
            panic!("test program must decode");
        };
        let mut blocks = vec![
            cond_block(0, 0, 2, BranchCondKind::Scc1, 3, 4),
            route_eq_block(1, 1, 30, 2, 5),
            route_eq_block(2, 0, 10, 3, 4),
            endpgm_block(3, 2, 5),
            endpgm_block(4, 5, 8),
            endpgm_block(5, 8, 11),
        ];
        let before_len = blocks.len();

        let Ok(round1) = redirect_block_routed_edges(&mut blocks, 0, |target| {
            Ok(match target {
                BlockId(3) => Some((BlockId(2), 0, 10)),
                BlockId(4) => Some((BlockId(2), 0, 20)),
                _ => None,
            })
        }) else {
            panic!("round 1 routing must succeed");
        };
        assert!(round1);

        let Ok(round2) = redirect_block_routed_edges(&mut blocks, 0, |target| {
            Ok((target == BlockId(2)).then_some((BlockId(1), 1, 30)))
        }) else {
            panic!("round 2 routing must succeed");
        };
        assert!(round2);
        assert_eq!(blocks.len(), before_len);
        assert_eq!(
            blocks[0].cfg_route_writes,
            vec![
                CfgRouteWrite::CondEdge {
                    slot: 0,
                    true_value: Some(10),
                    false_value: Some(20),
                },
                CfgRouteWrite::Always { slot: 1, value: 30 },
            ]
        );
        assert_eq!(
            blocks[0].terminator,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(1),
                false_target: BlockId(1),
                merge_block: None,
            }
        );

        let cfg = build_cfg_from_blocks(blocks);
        let Ok(module) = lift_module(&test_container(bytes), &program, &cfg, None) else {
            panic!("multi-round routed CFG must lift");
        };
        assert!(matches!(
            module.blocks[0].instructions.last().map(|i| &i.op),
            Some(IrOp::Branch { target: BlockId(1) })
        ));
        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected);
    }
}
