// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, DecodedContainer, IrOp, RegisterContract, ShaderStage, WaveSize};

use crate::cfg::{
    BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, ControlFlowGraph, build_cfg,
};
use crate::cfg_dom::{compute_dominators, dominates, verify_reducible};
use crate::cfg_struct::rebuild_edges;
use crate::decoder::decode_program;
use crate::lift::lift_module;

pub(super) fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub(super) fn block_id(idx: usize) -> BlockId {
    let Ok(raw) = u32::try_from(idx) else {
        panic!("block index {idx} must fit in u32");
    };
    BlockId(raw)
}

pub(super) fn block_index(id: BlockId) -> usize {
    let Ok(idx) = usize::try_from(id.0) else {
        panic!("block id {id:?} must fit in usize");
    };
    idx
}

pub(super) fn cfg_block(id: u32, terminator: CfgTerminator) -> CfgBlock {
    let Ok(inst) = usize::try_from(id) else {
        panic!("block id {id} must fit in usize");
    };
    CfgBlock {
        id: BlockId(id),
        inst_start: inst,
        inst_end: inst + 1,
        body_end: inst,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator,
        loop_header: None,
        cfg_route_writes: Vec::new(),
    }
}

#[derive(Clone, Copy)]
pub(super) enum EdgeSide {
    Unconditional,
    True,
    False,
}

type BlockSpan = (usize, usize);

pub(super) fn find_lifted_block(
    cfg: &ControlFlowGraph,
    inst_start: usize,
    inst_end: usize,
) -> &CfgBlock {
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

fn apply_route_writes(routes: &mut BTreeMap<u32, u32>, writes: &[CfgRouteWrite], side: EdgeSide) {
    for &write in writes {
        match write {
            CfgRouteWrite::Always { slot, value } => {
                routes.extend([(slot, value)]);
            }
            CfgRouteWrite::CondEdge {
                slot,
                true_value,
                false_value,
            } => {
                let edge_val = match side {
                    EdgeSide::True => true_value,
                    EdgeSide::False => false_value,
                    EdgeSide::Unconditional => {
                        panic!("CondEdge route write on unconditional edge")
                    }
                };
                if let Some(value) = edge_val {
                    routes.extend([(slot, value)]);
                }
            }
        }
    }
}

fn follow_routed_edge(
    blocks: &[CfgBlock],
    start: BlockId,
    initial_writes: &[CfgRouteWrite],
    initial_side: EdgeSide,
) -> (BlockId, bool) {
    let mut routes: BTreeMap<u32, u32> = BTreeMap::new();
    apply_route_writes(&mut routes, initial_writes, initial_side);
    let mut current = start;
    let mut saw_dispatch = false;
    let max_steps = blocks.len().saturating_mul(2).max(1);
    for _ in 0..max_steps {
        let block = &blocks[block_index(current)];
        if block.inst_start < block.inst_end {
            return (current, saw_dispatch);
        }
        match block.terminator {
            CfgTerminator::Branch { target } => {
                apply_route_writes(
                    &mut routes,
                    &block.cfg_route_writes,
                    EdgeSide::Unconditional,
                );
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
                let taken = stored == value;
                let side = if taken {
                    EdgeSide::True
                } else {
                    EdgeSide::False
                };
                apply_route_writes(&mut routes, &block.cfg_route_writes, side);
                current = if taken { true_target } else { false_target };
            }
            CfgTerminator::Endpgm => return (current, saw_dispatch),
            CfgTerminator::CondBranch { .. } | CfgTerminator::Unreachable => {
                panic!("unexpected synthetic terminator on block {current:?}");
            }
        }
    }
    panic!("routed edge from {start:?} did not resolve within {max_steps} steps");
}

pub(super) fn routed_destination(
    blocks: &[CfgBlock],
    src_block: &CfgBlock,
    side: EdgeSide,
) -> (BlockId, bool) {
    let next = match (src_block.terminator, side) {
        (CfgTerminator::Branch { target }, EdgeSide::Unconditional) => target,
        (CfgTerminator::CondBranch { true_target, .. }, EdgeSide::True) => true_target,
        (CfgTerminator::CondBranch { false_target, .. }, EdgeSide::False) => false_target,
        _ => panic!(
            "block {:?} terminator {:?} does not match expected edge side",
            src_block.id, src_block.terminator
        ),
    };
    follow_routed_edge(blocks, next, &src_block.cfg_route_writes, side)
}

pub(super) fn assert_route_in_blocks(
    blocks: &[CfgBlock],
    src_block: &CfgBlock,
    side: EdgeSide,
    expected_dst: BlockId,
    expect_dispatch: bool,
) {
    let (reached, saw_dispatch) = routed_destination(blocks, src_block, side);
    assert_eq!(reached, expected_dst);
    assert_eq!(saw_dispatch, expect_dispatch);
}

pub(super) fn assert_route(
    cfg: &ControlFlowGraph,
    src: BlockSpan,
    side: EdgeSide,
    dst: BlockSpan,
    expect_dispatch: bool,
) {
    let src_block = find_lifted_block(cfg, src.0, src.1);
    let dst_block = find_lifted_block(cfg, dst.0, dst.1);
    assert_route_in_blocks(&cfg.blocks, src_block, side, dst_block.id, expect_dispatch);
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

pub(super) fn build_and_verify(words: &[u32]) -> ControlFlowGraph {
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
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0u8; 32],
    };
    assert_dense_reducible_cfg(&cfg);
    let Ok(module) = lift_module(&container, &prog, &cfg, None) else {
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
