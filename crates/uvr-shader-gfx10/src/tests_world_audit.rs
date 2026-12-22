// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract,
    ShaderStage, SubgroupOp, UnaryOp, WaveSize,
};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, build_cfg};
use crate::cfg_dom::{compute_dominators, compute_post_dominators};
use crate::cfg_merge::annotate_loops_and_selections;
use crate::cfg_struct::{rebuild_edges, reindex_blocks_rpo};
use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_CODE_END, SOPP_OP_ENDPGM, SOPP_OP_NOP,
};
use crate::register;
use crate::tests_exec_waterfall::{mubuf_store_dword, sop1};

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

fn lift_compute(bytecode: &[u8]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: bytecode.to_vec(),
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
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

#[test]
fn lifts_newly_observed_3d_world_vop_sop_ds_mimg_and_vop3p_opcodes() {
    let mut bytecode: Vec<u8> = vec![
        0x05, 0x00, 0x40, 0xd5, 0x01, 0x05, 0x0e, 0x04, 0x01, 0x77, 0x0c, 0x7e, 0x01, 0x85, 0x08,
        0x7e, 0x04, 0x87, 0x02, 0x7e, 0x00, 0x00, 0x61, 0xd7, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00,
        0x65, 0xd7, 0xc1, 0x00, 0x01, 0x00, 0x00, 0x00, 0x66, 0xd7, 0xc1, 0x00, 0x02, 0x00, 0x07,
        0x00, 0x77, 0xd7, 0x01, 0x05, 0x0c, 0x00, 0x00, 0x00, 0x78, 0xd7, 0x01, 0x05, 0x0c, 0x00,
        0x00, 0x03, 0x10, 0x7d, 0x00, 0xd4, 0x20, 0xcc, 0x01, 0x05, 0x0e, 0x54, 0x10, 0x00, 0x80,
        0xd8, 0x01, 0x02, 0x00, 0x00, 0x08, 0x00, 0x40, 0xd8, 0x00, 0x01, 0x02, 0x00, 0x01, 0x02,
        0x3c, 0xd8, 0x00, 0x01, 0x02, 0x00, 0x08, 0x21, 0x3c, 0xf0, 0x00, 0x00, 0x00, 0x00, 0x08,
        0x23, 0x40, 0xf0, 0x02, 0x00, 0x00, 0x00, 0x02, 0x10, 0x80, 0xbe, 0x02, 0x04, 0x0f, 0xbf,
    ];
    for (idx, reg) in [5u8, 6, 7].into_iter().enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("store offset overflow");
        };
        bytecode.extend_from_slice(&words_to_bytes(&mubuf_store_dword(reg, off)));
    }
    bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf, 0xff, 0xff, 0xff, 0xff]);
    let module = lift_compute(&bytecode);
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::MulLegacy,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::FindMsb,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Subgroup {
            op: SubgroupOp::IntraHalfShuffle,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::SharedAtomic {
            op: AtomicOp::Add,
            ..
        }
    )));
    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::SharedAtomicCompareExchange { .. }))
    );
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageAtomic {
            op: AtomicOp::Exchange,
            ..
        }
    )));
    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::ImageAtomicCompareExchange { .. }))
    );
}

#[test]
fn stops_decoding_at_code_end_and_trailing_all_ones_padding_after_endpgm() {
    let after_code_end = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_CODE_END, 0),
        0xFFFF_FFFF,
        0xDEAD_BEEF,
    ]);
    let Ok(prog) = decode_program(&after_code_end, WaveSize::Wave32) else {
        panic!("s_code_end followed by 0xffffffff padding must decode");
    };
    assert_eq!(prog.instructions.len(), 2);

    let after_endpgm = words_to_bytes(&[sopp(SOPP_OP_ENDPGM, 0), 0xFFFF_FFFF, 0xFFFF_FFFF]);
    let Ok(prog2) = decode_program(&after_endpgm, WaveSize::Wave32) else {
        panic!("s_endpgm followed by unreachable 0xffffffff padding must decode");
    };
    assert_eq!(prog2.instructions.len(), 1);

    let constant_table = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        0x0000_0008,
        0x0000_0001,
        0xFFFF_FFFF,
        0x3F80_0000,
    ]);
    let Ok(prog3) = decode_program(&constant_table, WaveSize::Wave32) else {
        panic!("constant table after the final s_endpgm must not be decoded");
    };
    assert_eq!(prog3.instructions.len(), 4);

    let indirect_with_constant_table = words_to_bytes(&[
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
        sop1(SOP1_OP_SWAPPC_B64, 2, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
        0x0000_0008,
        0x0000_0001,
        0xFFFF_FFFF,
        0x0000_0000,
    ]);
    let Ok(prog4) = decode_program(&indirect_with_constant_table, WaveSize::Wave32) else {
        panic!("constant table after final s_endpgm with indirect jumps must not be decoded");
    };
    assert_eq!(prog4.instructions.len(), 2);

    let branch_over_embedded_data = words_to_bytes(&[
        sopp(SOPP_OP_BRANCH, 5),
        0x0000_0000,
        0xE250_4AF8,
        0xC224_6952,
        0xA570_E70A,
        0x9DF9_4AE6,
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog5) = decode_program(&branch_over_embedded_data, WaveSize::Wave32) else {
        panic!("unconditional branch must skip unreachable embedded metadata bytes");
    };
    assert_eq!(prog5.instructions.len(), 2);
    assert_eq!(prog5.instructions[0].pc, 0);
    assert_eq!(prog5.instructions[1].pc, 24);
}

fn cfg_block(id: u32, terminator: CfgTerminator) -> CfgBlock {
    CfgBlock::synthetic(BlockId(id), terminator)
}

#[test]
fn reindexes_post_loop_selection_sharing_outer_merge_without_unknown_block_error() {
    let mut blocks = vec![
        cfg_block(
            0,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc0,
                true_target: BlockId(1),
                false_target: BlockId(6),
                merge_block: None,
            },
        ),
        cfg_block(
            1,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(2),
                false_target: BlockId(3),
                merge_block: None,
            },
        ),
        cfg_block(
            2,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc0,
                true_target: BlockId(1),
                false_target: BlockId(4),
                merge_block: None,
            },
        ),
        cfg_block(
            3,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::Scc1,
                true_target: BlockId(5),
                false_target: BlockId(6),
                merge_block: None,
            },
        ),
        cfg_block(4, CfgTerminator::Branch { target: BlockId(6) }),
        cfg_block(5, CfgTerminator::Branch { target: BlockId(6) }),
        cfg_block(6, CfgTerminator::Endpgm),
    ];
    let (preds, succs) = rebuild_edges(&mut blocks);
    let Ok(idom) = compute_dominators(blocks.len(), &preds) else {
        panic!("dominators must compute");
    };
    let Ok(post_dom) = compute_post_dominators(blocks.len(), &succs) else {
        panic!("post-dominators must compute");
    };
    let Ok(back_edges) =
        annotate_loops_and_selections(&mut blocks, &preds, &succs, &idom, &post_dom)
    else {
        panic!("multi-exit loop with post-loop selection must annotate");
    };
    let Ok(cfg) = reindex_blocks_rpo(&blocks, back_edges, HashSet::new()) else {
        panic!("reindexing after synthetic merge insertion must not fail with unknown block");
    };
    assert!(cfg.blocks.len() >= 7);
}

#[test]
fn structures_early_return_two_endpgm_compute_shader_and_conditional_latch_loop() {
    let early_ret = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&early_ret, WaveSize::Wave32) else {
        panic!("early return shader must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("early return shader CFG must build");
    };
    assert!(matches!(
        cfg.blocks[0].terminator,
        CfgTerminator::CondBranch {
            merge_block: Some(_),
            ..
        }
    ));

    let cond_latch = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -4),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog2) = decode_program(&cond_latch, WaveSize::Wave32) else {
        panic!("conditional latch loop must decode");
    };
    let Ok(cfg2) = build_cfg(&prog2) else {
        panic!("conditional latch loop CFG must build");
    };
    let loop_hdr = cfg2
        .blocks
        .iter()
        .find_map(|b| b.loop_header)
        .unwrap_or_else(|| panic!("must contain loop header"));
    let Ok(cont_idx) = usize::try_from(loop_hdr.continue_block.0) else {
        panic!("continue block index overflow");
    };
    assert!(matches!(
        cfg2.blocks[cont_idx].terminator,
        CfgTerminator::Branch { .. }
    ));
}
