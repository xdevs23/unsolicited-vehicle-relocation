// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashSet};

use uvr_shader_core::{BlockId, WaveSize};

use crate::cfg_dom::{DomTree, compute_dominators};
use crate::cfg_graph::{BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator};
use crate::cfg_ladder::structurize_with_guard_ladders;
use crate::cfg_ladder_scope::{LoopForest, ScopeTree};
use crate::cfg_ladder_selector::LadderSelectorCodes;
use crate::cfg_struct::{rebuild_edges, reindex_blocks_rpo};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOP2_OP_AND_B32, SOP2_OP_LSHR_B32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, VOP_MOV_B32,
};
use crate::tests_cfg_support::{EdgeSide, block_id, cfg_block, routed_destination};
use crate::tests_exec_waterfall::{
    SRC_INLINE_0, SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};
use crate::tests_ir_eval::{as_u32, eval_module, stored};

const GRAPH_COUNT: u32 = 400;

struct Lcg(u32);

impl Lcg {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let Ok(value) = usize::try_from(self.0 >> 8) else {
            panic!("generated value must fit in usize");
        };
        value % bound
    }
}

fn cond(true_target: usize, false_target: usize) -> CfgTerminator {
    CfgTerminator::CondBranch {
        cond: BranchCondKind::Scc1,
        true_target: block_id(true_target),
        false_target: block_id(false_target),
        merge_block: None,
    }
}

fn nested_loop_ranges(rng: &mut Lcg, start: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    if end < start + 4 {
        return;
    }
    let header = start + rng.below(end - start - 3);
    let latch = header + 2 + rng.below(end - header - 2);
    out.push((header, latch));
    nested_loop_ranges(rng, header + 1, latch, out);
    nested_loop_ranges(rng, latch + 1, end, out);
}

fn random_reducible_blocks(seed: u32) -> Vec<CfgBlock> {
    let mut rng = Lcg(seed);
    let count = 8 + rng.below(40);
    let last = count - 1;
    let mut loops = Vec::new();
    nested_loop_ranges(&mut rng, 1, last, &mut loops);
    let enter_through_header = |from: usize, target: usize| {
        loops
            .iter()
            .filter(|&&(header, latch)| {
                (header..=latch).contains(&target) && !(header..=latch).contains(&from)
            })
            .map(|&(header, _)| header)
            .min()
            .unwrap_or(target)
    };
    let raw: Vec<CfgBlock> = (0..count)
        .map(|from| {
            let latched = loops.iter().find(|&&(_, latch)| latch == from);
            let terminator = if from == last {
                CfgTerminator::Endpgm
            } else if let Some(&(header, _)) = latched {
                CfgTerminator::Branch {
                    target: block_id(header),
                }
            } else {
                let near = enter_through_header(from, from + 1);
                let far = enter_through_header(from, from + 1 + rng.below(last - from));
                if rng.below(5) == 0 {
                    CfgTerminator::Branch {
                        target: block_id(near),
                    }
                } else {
                    cond(far, near)
                }
            };
            cfg_block(block_id(from).0, terminator)
        })
        .collect();
    match reindex_blocks_rpo(&raw, BTreeMap::new(), HashSet::new()) {
        Ok(cfg) => cfg.blocks,
        Err(err) => panic!("graph {seed} must reindex: {err}"),
    }
}

fn dominators(count: usize, preds: &[Vec<usize>]) -> Vec<usize> {
    match compute_dominators(count, preds) {
        Ok(idom) => idom,
        Err(err) => panic!("dominators must compute: {err}"),
    }
}

fn code_of(codes: &LadderSelectorCodes, join: usize) -> u32 {
    match codes.code_of(block_id(join)) {
        Ok(code) => code,
        Err(err) => panic!("join {join} has no selector code: {err}"),
    }
}

fn joins_by_code_on_each_chain(
    scope_tree: &ScopeTree,
    codes: &LadderSelectorCodes,
) -> Vec<BTreeMap<u32, usize>> {
    let mut chains = vec![BTreeMap::new(); scope_tree.scope_joins.len()];
    for &scope in &scope_tree.preorder {
        let mut chain: BTreeMap<u32, usize> = chains[scope].clone();
        for &join in &scope_tree.scope_joins[scope] {
            let code = code_of(codes, join);
            assert_ne!(code, 0, "join {join} uses the unset selector");
            assert_eq!(chain.insert(code, join), None, "code {code} collides");
        }
        let children = scope_tree.scope_joins[scope]
            .iter()
            .map(|&join| scope_tree.entry_scope[join])
            .chain(scope_tree.scope_seg0_children[scope].iter().copied());
        for child in children {
            chains[child].clone_from(&chain);
        }
        chains[scope] = chain;
    }
    chains
}

#[test]
fn every_routed_target_and_loop_exit_has_a_unique_code_on_its_scope_chain() {
    let mut routed_edges = 0usize;
    let mut loop_exits = 0usize;
    for seed in 0..GRAPH_COUNT {
        let mut blocks = random_reducible_blocks(seed);
        let count = blocks.len();
        let (preds, succs) = rebuild_edges(&mut blocks);
        let idom = dominators(count, &preds);
        let dom_tree = DomTree::build(&idom);
        let forest = LoopForest::build(count, &preds, &succs, &idom);
        let scope_tree = ScopeTree::build(count, &preds, &idom, &dom_tree, &forest);
        let codes = match LadderSelectorCodes::assign(count, &scope_tree) {
            Ok(codes) => codes,
            Err(err) => panic!("graph {seed} must get selector codes: {err}"),
        };
        let chains = joins_by_code_on_each_chain(&scope_tree, &codes);
        for (from, targets) in succs.iter().enumerate() {
            for &target in targets {
                if scope_tree.is_join[target] && !dom_tree.dominates(target, from) {
                    let code = code_of(&codes, target);
                    assert_eq!(chains[from].get(&code), Some(&target), "graph {seed}");
                    routed_edges += 1;
                }
            }
        }
        let plan = scope_tree.compute_needed_guards(&succs, &dom_tree, &forest);
        for (loop_idx, exits) in plan.loop_construct_exits.iter().enumerate() {
            for &exit in exits {
                let code = code_of(&codes, exit);
                let chain = &chains[count + loop_idx];
                assert_eq!(chain.get(&code), Some(&exit), "graph {seed}");
                loop_exits += 1;
            }
        }
    }
    assert!(routed_edges > 0);
    assert!(loop_exits > 0);
}

#[test]
fn ladders_deliver_every_edge_to_its_original_target() {
    let mut dispatched = 0usize;
    for seed in 0..GRAPH_COUNT {
        let original = random_reducible_blocks(seed);
        let mut blocks = original.clone();
        let (preds, succs) = rebuild_edges(&mut blocks);
        let idom = dominators(blocks.len(), &preds);
        let mut next_route_slot = 0u32;
        if let Err(err) =
            structurize_with_guard_ladders(&mut blocks, &preds, &succs, &idom, &mut next_route_slot)
        {
            panic!("graph {seed} must structurize: {err}");
        }
        for (before, after) in original.iter().zip(&blocks) {
            let edges = match before.terminator {
                CfgTerminator::Branch { target } => vec![(EdgeSide::Unconditional, target)],
                CfgTerminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => vec![
                    (EdgeSide::True, true_target),
                    (EdgeSide::False, false_target),
                ],
                CfgTerminator::Endpgm | CfgTerminator::Unreachable => Vec::new(),
            };
            for (side, target) in edges {
                let (reached, saw_dispatch) = routed_destination(&blocks, after, side);
                assert_eq!(reached, target, "graph {seed} block {:?}", before.id);
                dispatched += usize::from(saw_dispatch);
            }
        }
    }
    assert!(dispatched > 0);
}

fn selector_constants(blocks: &[CfgBlock]) -> BTreeSet<u32> {
    let compared = blocks.iter().filter_map(|block| match block.terminator {
        CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq { value, .. },
            ..
        } => Some(value),
        _ => None,
    });
    let written = blocks
        .iter()
        .flat_map(|block| &block.cfg_route_writes)
        .flat_map(|write| match *write {
            CfgRouteWrite::Always { value, .. } => [Some(value), None],
            CfgRouteWrite::CondEdge {
                true_value,
                false_value,
                ..
            } => [true_value, false_value],
        })
        .flatten();
    compared.chain(written).collect()
}

fn append_shared_tail_region(blocks: &mut Vec<CfgBlock>, exit: BlockId) {
    let base = blocks.len();
    let terminators = [
        cond(base + 1, base + 2),
        cond(base + 3, base + 4),
        cond(base + 3, base + 4),
        CfgTerminator::Branch {
            target: block_id(base + 4),
        },
        CfgTerminator::Branch { target: exit },
    ];
    for (offset, terminator) in terminators.into_iter().enumerate() {
        blocks.push(cfg_block(block_id(base + offset).0, terminator));
    }
}

#[test]
fn sibling_scopes_reuse_the_same_selector_codes() {
    let selectors_for = |sibling_count: usize| {
        let exit = block_id(sibling_count * 6);
        let mut blocks: Vec<CfgBlock> = (0..sibling_count)
            .map(|idx| {
                let region = sibling_count + idx * 5;
                let next = if idx + 1 == sibling_count {
                    block_id(region)
                } else {
                    block_id(idx + 1)
                };
                let terminator = CfgTerminator::CondBranch {
                    cond: BranchCondKind::Scc0,
                    true_target: block_id(region),
                    false_target: next,
                    merge_block: None,
                };
                cfg_block(block_id(idx).0, terminator)
            })
            .collect();
        for _ in 0..sibling_count {
            append_shared_tail_region(&mut blocks, exit);
        }
        blocks.push(cfg_block(exit.0, CfgTerminator::Endpgm));
        let (preds, succs) = rebuild_edges(&mut blocks);
        let idom = dominators(blocks.len(), &preds);
        let mut next_route_slot = 0u32;
        match structurize_with_guard_ladders(
            &mut blocks,
            &preds,
            &succs,
            &idom,
            &mut next_route_slot,
        ) {
            Ok(changed) => assert!(changed),
            Err(err) => panic!("sibling regions must structurize: {err}"),
        }
        selector_constants(&blocks)
    };
    let few = selectors_for(2);
    assert!(!few.is_empty());
    assert!(!few.contains(&0));
    assert_eq!(selectors_for(200), few);
}

const SGPR_TRACE: u8 = 0;
const SGPR_INPUT: u8 = 1;
const SGPR_CONDITION: u8 = 2;
const SRC_LITERAL: u8 = 255;
const BLOCK_WORDS: usize = 5;
const PROLOGUE_WORDS: usize = 3;

enum TraceEdge {
    Jump(usize),
    WhenInputBitSet(usize),
}

fn random_trace_program(seed: u32) -> Vec<TraceEdge> {
    let mut rng = Lcg(seed);
    let count = 6 + rng.below(30);
    (0..count)
        .map(|from| {
            let forward = from + 1 + rng.below(count - from);
            match rng.below(8) {
                0 => TraceEdge::Jump(forward),
                1 | 2 => TraceEdge::WhenInputBitSet(1 + rng.below(count)),
                _ => TraceEdge::WhenInputBitSet(forward),
            }
        })
        .collect()
}

fn inline_constant(value: usize) -> u8 {
    let Ok(encoded) = u8::try_from(usize::from(SRC_INLINE_0) + value) else {
        panic!("inline constant {value} must encode");
    };
    encoded
}

fn assemble_trace_program(program: &[TraceEdge], input: u32) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SGPR_TRACE, SRC_INLINE_0),
        sop1(SOP1_OP_MOV_B32, SGPR_INPUT, SRC_LITERAL),
        input,
    ];
    for (from, edge) in program.iter().enumerate() {
        let (op, target) = match *edge {
            TraceEdge::Jump(target) => (SOPP_OP_BRANCH, target),
            TraceEdge::WhenInputBitSet(target) => (SOPP_OP_CBRANCH_SCC1, target),
        };
        let source = PROLOGUE_WORDS + (from + 1) * BLOCK_WORDS;
        let destination = PROLOGUE_WORDS + target * BLOCK_WORDS;
        let (Ok(source), Ok(destination)) = (i16::try_from(source), i16::try_from(destination))
        else {
            panic!("branch offsets must encode");
        };
        words.extend([
            sop2(SOP2_OP_ADD_U32, SGPR_TRACE, SGPR_TRACE, SGPR_TRACE),
            sop2(
                SOP2_OP_ADD_U32,
                SGPR_TRACE,
                SGPR_TRACE,
                inline_constant(from + 1),
            ),
            sop2(SOP2_OP_LSHR_B32, SGPR_INPUT, SGPR_INPUT, SRC_INLINE_1),
            sop2(SOP2_OP_AND_B32, SGPR_CONDITION, SGPR_INPUT, SRC_INLINE_1),
            sopp(op, destination - source),
        ]);
    }
    words.push(vop1(VOP_MOV_B32, 0, u16::from(SGPR_TRACE)));
    words.extend(mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn trace_directly(program: &[TraceEdge], mut input: u32) -> u32 {
    let mut trace = 0u32;
    let mut at = 0usize;
    while let Some(edge) = program.get(at) {
        let Ok(id) = u32::try_from(at + 1) else {
            panic!("block index must fit in u32");
        };
        trace = trace.wrapping_mul(2).wrapping_add(id);
        input >>= 1;
        at = match *edge {
            TraceEdge::Jump(target) => target,
            TraceEdge::WhenInputBitSet(target) if input & 1 != 0 => target,
            TraceEdge::WhenInputBitSet(_) => at + 1,
        };
    }
    trace
}

#[test]
fn lifted_programs_visit_blocks_in_the_same_order_as_the_original() {
    let mut inputs = Lcg(7);
    for seed in 0..60 {
        let program = random_trace_program(seed);
        for _ in 0..4 {
            let Ok(input) = u32::try_from(inputs.below(1 << 24)) else {
                panic!("input must fit in u32");
            };
            let words = assemble_trace_program(&program, input);
            let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
            assert_eq!(
                as_u32(stored(&stores, 0)),
                trace_directly(&program, input),
                "program {seed} input {input:#x}"
            );
        }
    }
}
