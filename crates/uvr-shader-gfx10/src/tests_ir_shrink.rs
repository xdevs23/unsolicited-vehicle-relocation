// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{
    AtomicOp, BinaryOp, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::ir_dce::eliminate_dead_instructions;
use crate::ir_select_fold::fold_select_chains;
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_ADD_U32, SOPP_OP_BARRIER,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, VOP_ADD_F32, VOP_ADD_NC_U32, VOP_MOV_B32, VOP_MUL_F32,
    VOP2_BASE,
};
use crate::ssa_rewrite::map_uses_in_op;
use crate::tests_exec_waterfall::{
    SRC_INLINE_1, lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1,
};
use crate::tests_ir_eval::{as_f32, as_u32, eval_module, stored, vop1_mov_lit};

const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
const SRC_LIT_U8: u8 = 255;

fn vop2(op: u16, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    let op_off = u32::from(op - VOP2_BASE);
    (op_off << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn mubuf_atomic_add(vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x32u32 << 18) | u32::from(offset & 0x0FFF);
    let w1 = (128u32 << 24) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn compute_dominators(
    module: &IrModule,
    block_idx: &BTreeMap<BlockId, usize>,
) -> (Vec<bool>, Vec<BTreeSet<usize>>) {
    let count = module.blocks.len();
    let mut succs = vec![Vec::new(); count];
    let mut preds = vec![Vec::new(); count];
    for (idx, block) in module.blocks.iter().enumerate() {
        let targets: Vec<BlockId> = match block.instructions.last().map(|i| &i.op) {
            Some(IrOp::Branch { target }) => vec![*target],
            Some(IrOp::BranchConditional {
                true_target,
                false_target,
                ..
            }) => vec![*true_target, *false_target],
            _ => Vec::new(),
        };
        for target in targets {
            if let Some(&t_idx) = block_idx.get(&target) {
                succs[idx].push(t_idx);
                preds[t_idx].push(idx);
            }
        }
    }

    let Some(&entry) = block_idx.get(&module.entry_block) else {
        panic!("missing entry block {:?}", module.entry_block);
    };
    let mut reachable = vec![false; count];
    let mut stack = vec![entry];
    while let Some(cur) = stack.pop() {
        if reachable[cur] {
            continue;
        }
        reachable[cur] = true;
        stack.extend(succs[cur].iter().copied());
    }

    let all_reachable: BTreeSet<usize> = (0..count).filter(|&i| reachable[i]).collect();
    let mut dom: Vec<BTreeSet<usize>> = (0..count)
        .map(|i| {
            if i == entry {
                BTreeSet::from([entry])
            } else if reachable[i] {
                all_reachable.clone()
            } else {
                BTreeSet::new()
            }
        })
        .collect();
    loop {
        let mut changed = false;
        for b in 0..count {
            if !reachable[b] || b == entry {
                continue;
            }
            let mut pred_iter = preds[b].iter().copied().filter(|&p| reachable[p]);
            let Some(first) = pred_iter.next() else {
                continue;
            };
            let mut next = dom[first].clone();
            for p in pred_iter {
                next.retain(|id| dom[p].contains(id));
            }
            next.extend([b]);
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (reachable, dom)
}

fn assert_all_uses_defined(module: &IrModule) {
    let mut block_idx: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut defined: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
    for (b_idx, block) in module.blocks.iter().enumerate() {
        let prev = block_idx.insert(block.id, b_idx);
        assert!(prev.is_none(), "duplicate block id {:?}", block.id);
        let mut seen_non_phi = false;
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if matches!(inst.op, IrOp::Phi { .. }) {
                assert!(!seen_non_phi, "phi after non-phi in {:?}", block.id);
            } else {
                seen_non_phi = true;
            }
            if let Some(id) = inst.result {
                let prev_def = defined.insert(id, (b_idx, i_idx));
                assert!(prev_def.is_none(), "duplicate SSA definition {id:?}");
            }
        }
    }

    let (reachable, dom) = compute_dominators(module, &block_idx);
    for (b_idx, block) in module.blocks.iter().enumerate() {
        if !reachable[b_idx] {
            continue;
        }
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if let IrOp::Phi { incoming } = &inst.op {
                for &(pred_block, used) in incoming {
                    let Some(&(def_b, _)) = defined.get(&used) else {
                        panic!("dangling phi reference {used:?} in {:?}", block.id);
                    };
                    if let Some(&pred_idx) = block_idx.get(&pred_block)
                        && reachable[pred_idx]
                    {
                        assert!(
                            dom[pred_idx].contains(&def_b),
                            "phi operand {used:?} defined in block {def_b} does not dominate predecessor {pred_block:?}"
                        );
                    }
                }
                continue;
            }
            let mut op = inst.op.clone();
            map_uses_in_op(&mut op, &mut |used| {
                let Some(&(def_b, def_i)) = defined.get(used) else {
                    panic!("dangling SSA reference {used:?} in {:?}", block.id);
                };
                if def_b == b_idx {
                    assert!(
                        def_i < i_idx,
                        "value {used:?} used at {i_idx} before definition at {def_i} in {:?}",
                        block.id
                    );
                } else {
                    assert!(
                        dom[b_idx].contains(&def_b),
                        "value {used:?} defined in block {def_b} does not dominate use in {:?}",
                        block.id
                    );
                }
            });
        }
    }
}

#[test]
fn caches_active_lane_predicate_and_entry_lane_id_until_exec_changes() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LIT_U8),
        0x0000_0005,
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, SRC_LIT_U8),
        0x0000_0000,
    ];
    words.extend_from_slice(&vop1_mov_lit(0, 10));
    words.extend_from_slice(&vop1_mov_lit(1, 20));
    words.extend_from_slice(&vop1_mov_lit(2, 30));
    words.push(vop2(VOP_ADD_NC_U32, 3, 1, 256));
    words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LIT_U8));
    words.push(0x0000_0001);
    words.push(vop2(VOP_ADD_NC_U32, 3, 2, 259));
    words.push(vop2(VOP_ADD_NC_U32, 4, 3, 256));
    words.extend_from_slice(&mubuf_store_dword(4, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave64);
    assert_all_uses_defined(&module);

    let lane_ids: Vec<_> = module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(move |i| (b.id, i)))
        .filter(|(_, i)| {
            matches!(
                i.op,
                IrOp::Subgroup {
                    op: SubgroupOp::LaneId,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(lane_ids.len(), 1);
    assert_eq!(lane_ids[0].0, BlockId(0));

    let active_preds = module.blocks[0]
        .instructions
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Compare {
                    predicate: ComparePredicate::Ne,
                    ..
                }
            )
        })
        .count();
    assert_eq!(active_preds, 2);

    let stores = eval_module(&module);
    assert_eq!(as_u32(stored(&stores, 0)), 70);
}

#[test]
fn skips_predicated_select_in_entry_block_before_first_exec_write() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 11));
    words.extend_from_slice(&vop1_mov_lit(1, 22));
    words.push(vop2(VOP_ADD_NC_U32, 2, 1, 256));
    words.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_INLINE_1));
    words.push(vop2(VOP_ADD_NC_U32, 3, 2, 257));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert_all_uses_defined(&module);

    let select_count = module.blocks[0]
        .instructions
        .iter()
        .filter(|i| matches!(i.op, IrOp::Select { .. }))
        .count();
    assert_eq!(select_count, 1);

    let stores = eval_module(&module);
    assert_eq!(as_u32(stored(&stores, 0)), 55);
}

#[test]
fn folds_redundant_scalar_bitcasts_and_u64_pair_round_trips() {
    let mut f32_words = Vec::new();
    f32_words.extend_from_slice(&vop1_mov_lit(0, 1.5f32.to_bits()));
    f32_words.extend_from_slice(&vop1_mov_lit(1, 2.5f32.to_bits()));
    f32_words.extend_from_slice(&vop1_mov_lit(2, 3.0f32.to_bits()));
    f32_words.push(vop2(VOP_ADD_F32, 3, 1, 256));
    f32_words.push(vop2(VOP_MUL_F32, 4, 2, 259));
    f32_words.push(vop2(VOP_ADD_F32, 5, 4, 256));
    f32_words.extend_from_slice(&mubuf_store_dword(5, 0));
    f32_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let f32_mod = lift_compute(&f32_words, WaveSize::Wave32);
    assert_all_uses_defined(&f32_mod);
    let ops = &f32_mod.blocks[0].instructions;
    let f32_bitcasts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32) && matches!(i.op, IrOp::Bitcast { .. })
        })
        .count();
    assert_eq!(f32_bitcasts, 3);
    let u32_bitcasts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::U32) && matches!(i.op, IrOp::Bitcast { .. })
        })
        .count();
    assert_eq!(u32_bitcasts, 1);
    let stores = eval_module(&f32_mod);
    assert!((as_f32(stored(&stores, 0)) - 13.5).abs() < 1e-6);

    let mut pair_words = vec![
        sop1(SOP1_OP_MOV_B32, 4, SRC_LIT_U8),
        0x0000_0003,
        sop1(SOP1_OP_MOV_B32, 5, SRC_LIT_U8),
        0x0000_0000,
        sop1(SOP1_OP_AND_SAVEEXEC_B64, 6, 4),
        sop1(SOP1_OP_MOV_B64, 8, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 6),
        vop1(VOP_MOV_B32, 0, 8),
    ];
    pair_words.extend_from_slice(&mubuf_store_dword(0, 0));
    pair_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let pair_mod = lift_compute(&pair_words, WaveSize::Wave64);
    assert_all_uses_defined(&pair_mod);
    let u64_bitor_count = pair_mod.blocks[0]
        .instructions
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::U64)
                && matches!(
                    i.op,
                    IrOp::Binary {
                        op: BinaryOp::BitOr,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(u64_bitor_count, 1);
    let pair_stores = eval_module(&pair_mod);
    assert_eq!(as_u32(stored(&pair_stores, 0)), 1);
}

#[test]
fn eliminates_dead_scc_alu_phis_while_preserving_side_effects_and_ssa() {
    let mut words = vec![
        sop2(SOP2_OP_ADD_U32, 2, SRC_INLINE_1, SRC_INLINE_1),
        sop2(SOP2_OP_ADD_U32, 3, 2, SRC_INLINE_1),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sop2(SOP2_OP_ADD_U32, 6, SRC_INLINE_1, SRC_INLINE_1),
        vop1(VOP_MOV_B32, 1, 6),
        sopp(SOPP_OP_BARRIER, 0),
    ];
    words.extend_from_slice(&vop1_mov_lit(0, 7));
    words.extend_from_slice(&mubuf_atomic_add(0, 4));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert_all_uses_defined(&module);

    let all_ops: Vec<&IrOp> = module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| &i.op))
        .collect();
    assert!(all_ops.iter().any(|op| matches!(op, IrOp::Barrier { .. })));
    assert!(all_ops.iter().any(|op| matches!(
        op,
        IrOp::BufferAtomic {
            op: AtomicOp::Add,
            ..
        }
    )));
    assert!(
        all_ops
            .iter()
            .any(|op| matches!(op, IrOp::BufferStore { .. }))
    );
    assert!(!all_ops.iter().any(|op| matches!(op, IrOp::Phi { .. })));
    let u32_adds = module
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::U32)
                && matches!(
                    i.op,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(u32_adds, 2);
}

#[test]
fn folds_integer_bitor_identities_and_all_ones_saveexec() {
    let mk = |id, sc, op| IrInst {
        result: Some(ValueId(id)),
        result_type: IrType::Scalar(sc),
        op,
    };
    let bitor = |id, sc, l, r| {
        mk(
            id,
            sc,
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs: ValueId(l),
                rhs: ValueId(r),
            },
        )
    };
    let store = |val, off| IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(off),
            value: ValueId(val),
            predicate: None,
            coherent: false,
        },
    };
    let mut module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave64,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                mk(0, ScalarType::U32, IrOp::Const { bits: 0 }),
                mk(1, ScalarType::U32, IrOp::Const { bits: 4 }),
                mk(
                    2,
                    ScalarType::U32,
                    IrOp::Const {
                        bits: u64::from(u32::MAX),
                    },
                ),
                mk(3, ScalarType::U64, IrOp::Const { bits: 0 }),
                mk(4, ScalarType::U64, IrOp::Const { bits: u64::MAX }),
                mk(
                    5,
                    ScalarType::U32,
                    IrOp::LoadRootConstant {
                        parameter: 0,
                        dword: 0,
                    },
                ),
                mk(6, ScalarType::U64, IrOp::Convert { value: ValueId(5) }),
                bitor(7, ScalarType::U64, 4, 6),
                bitor(8, ScalarType::U64, 6, 3),
                bitor(9, ScalarType::U32, 5, 2),
                bitor(10, ScalarType::U32, 5, 5),
                mk(11, ScalarType::U32, IrOp::Convert { value: ValueId(7) }),
                mk(12, ScalarType::U32, IrOp::Convert { value: ValueId(8) }),
                store(11, 0),
                store(12, 1),
                store(9, 0),
                store(10, 1),
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    };
    fold_select_chains(&mut module);
    eliminate_dead_instructions(&mut module);
    assert!(!module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::Binary {
            op: BinaryOp::BitOr,
            ..
        }
    )));
}

#[test]
fn folds_or_saveexec_all_ones_without_u64_bitor() {
    let mut words = vec![
        sop1(SOP1_OP_AND_SAVEEXEC_B64 + 1, 6, 193),
        sop1(SOP1_OP_MOV_B64, 8, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 6),
        vop1(VOP_MOV_B32, 0, 8),
    ];
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let lifted = lift_compute(&words, WaveSize::Wave64);
    assert_all_uses_defined(&lifted);
    assert!(!lifted.blocks[0].instructions.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::U64)
            && matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::BitOr,
                    ..
                }
            )
    }));
    assert_eq!(as_u32(stored(&eval_module(&lifted), 0)), u32::MAX);
}
