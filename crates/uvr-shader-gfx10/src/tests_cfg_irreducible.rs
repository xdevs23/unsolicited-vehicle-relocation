// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::io::Write;
use std::process::{Command, Stdio};

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BlockId, DecodedContainer, IrModule, IrOp, LoweringFeatureFlags, LoweringTarget,
    RegisterContract, ShaderStage, SpirvEmitterSlot, WaveSize,
};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, ControlFlowGraph, build_cfg};
use crate::cfg_dom::{compute_dominators, dominates, verify_reducible};
use crate::cfg_struct::rebuild_edges;
use crate::decoder::{DecodedProgram, decode_program};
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

fn compute_container(bytecode: Vec<u8>) -> DecodedContainer {
    DecodedContainer {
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
    }
}

fn block_index(id: BlockId) -> usize {
    usize::try_from(id.0).unwrap_or(usize::MAX)
}

fn is_route_dispatch(block: &CfgBlock) -> bool {
    matches!(
        block.terminator,
        CfgTerminator::CondBranch {
            cond: BranchCondKind::CfgRouteEq { .. },
            ..
        }
    )
}

fn validate_spirv(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| std::ffi::OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            assert!(
                explicit_bin.is_none(),
                "failed spawning SPIRV_VAL_BIN ({}): {err}",
                program.to_string_lossy()
            );
            return;
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if let Err(err) = stdin.write_all(&bytes) {
            panic!("failed writing SPIR-V to spirv-val: {err}");
        }
    }
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

fn emit_and_validate_spirv(module: &IrModule) {
    let mut store = LayerStore::new();
    uvr_shader_spirv::register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("SPIR-V emitter must register cleanly");
    };
    let target = LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(32),
        subgroup_max_size: Some(64),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 65536,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    };
    let Ok(spv) = emitter.emit(module, &target) else {
        panic!("structured IR module must emit valid SPIR-V");
    };
    validate_spirv(&spv.words);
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
    for block in &cfg.blocks {
        if let Some(info) = block.loop_header {
            assert_ne!(info.merge_block, block.id);
            assert!(seen_merges.insert(info.merge_block));
            continue_blocks.extend([info.continue_block]);
            let m_idx = block_index(info.merge_block);
            assert!(m_idx < count);
            if m_idx < reachable_len {
                assert!(dominates(&idom, block_index(block.id), m_idx));
            }
        }
        if let CfgTerminator::CondBranch {
            merge_block: Some(merge),
            ..
        } = block.terminator
        {
            assert_ne!(merge, block.id);
            assert!(seen_merges.insert(merge));
            let m_idx = block_index(merge);
            assert!(m_idx < count);
            if m_idx < reachable_len {
                assert!(dominates(&idom, block_index(block.id), m_idx));
            }
        }
    }
    assert!(seen_merges.is_disjoint(&continue_blocks));
}

fn assert_lifted_exactly_once(cfg: &ControlFlowGraph, inst_start: usize, inst_end: usize) {
    let owners = cfg
        .blocks
        .iter()
        .filter(|b| b.inst_start == inst_start && b.inst_end == inst_end)
        .count();
    assert_eq!(
        owners, 1,
        "block {inst_start}..{inst_end} must be lifted exactly once"
    );
}

fn assert_reached_only_from_route_dispatch(
    cfg: &ControlFlowGraph,
    inst_start: usize,
    inst_end: usize,
) {
    let owners: Vec<&CfgBlock> = cfg
        .blocks
        .iter()
        .filter(|b| b.inst_start == inst_start && b.inst_end == inst_end)
        .collect();
    let [owner] = owners.as_slice() else {
        panic!("block {inst_start}..{inst_end} must be lifted exactly once");
    };
    let [pred] = owner.preds.as_slice() else {
        panic!("block {inst_start}..{inst_end} must have a single predecessor");
    };
    assert!(is_route_dispatch(&cfg.blocks[block_index(*pred)]));
}

fn verify_cfg_lift_and_spirv(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) {
    assert_dense_reducible_cfg(cfg);
    let Ok(module) = lift_module(container, program, cfg) else {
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
    emit_and_validate_spirv(&module);
}

#[test]
fn structures_two_entry_loop_behind_one_loop_header() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("irreducible program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("two-entry loop must be restructured");
    };
    assert_eq!(cfg.back_edge_preds.len(), 1);
    assert_reached_only_from_route_dispatch(&cfg, 1, 2);
    assert_reached_only_from_route_dispatch(&cfg, 2, 3);
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_two_entry_cycle_inside_reducible_loop() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_CBRANCH_SCC1, -4),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("nested irreducible program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("two-entry cycle inside a loop must be restructured");
    };
    assert_eq!(cfg.back_edge_preds.len(), 2);
    assert_reached_only_from_route_dispatch(&cfg, 2, 3);
    assert_reached_only_from_route_dispatch(&cfg, 3, 4);
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_cycle_created_by_shared_tail_restructuring() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("crossing shared-tail program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("crossing shared-tail CFG must be restructured");
    };
    for inst in 0..prog.instructions.len() {
        assert_lifted_exactly_once(&cfg, inst, inst + 1);
    }
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_loop_with_exits_that_never_rejoin() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("loop with two exits must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("loop with two exits that never rejoin must be restructured");
    };
    assert_eq!(cfg.back_edge_preds.len(), 1);
    assert_lifted_exactly_once(&cfg, 3, 4);
    assert_lifted_exactly_once(&cfg, 4, 5);
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_three_entry_irreducible_cycle_and_validates_spirv() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
        sopp(SOPP_OP_CBRANCH_SCC0, -3),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("three-entry irreducible program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("three-entry irreducible CFG must be restructured");
    };
    assert_eq!(cfg.back_edge_preds.len(), 1);
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_shared_tail_crossing_multiple_endpgm_exits() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("multi-endpgm shared-tail program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("multi-endpgm shared-tail CFG must be restructured");
    };
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}

#[test]
fn structures_nested_loops_with_multi_level_break_to_outer_exit() {
    let bytes = words_to_bytes(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 4),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -5),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("multi-level break loop program must decode");
    };
    let Ok(cfg) = build_cfg(&prog) else {
        panic!("nested loops with multi-level break must be restructured");
    };
    assert_eq!(cfg.back_edge_preds.len(), 2);
    verify_cfg_lift_and_spirv(&compute_container(bytes), &prog, &cfg);
}
