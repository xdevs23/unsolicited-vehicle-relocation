// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BinaryOp, BlockId, IrBlock, IrOp, IrType, ScalarType, ValueId, WaveSize};

use crate::ssa::{RegKey, SsaBuilder};
use crate::ssa_rewrite::map_uses_in_op;

fn assert_valid_ssa(blocks: &mut [IrBlock]) {
    let mut defined: BTreeMap<ValueId, (BlockId, usize)> = BTreeMap::new();
    for block in blocks.iter() {
        let mut seen_non_phi = false;
        for (inst_idx, inst) in block.instructions.iter().enumerate() {
            if matches!(inst.op, IrOp::Phi { .. }) {
                assert!(
                    !seen_non_phi,
                    "phi appeared after non-phi in block {:?}",
                    block.id
                );
            } else {
                seen_non_phi = true;
            }
            if let Some(id) = inst.result {
                assert!(
                    defined.insert(id, (block.id, inst_idx)).is_none(),
                    "duplicate definition of {id:?}"
                );
            }
        }
    }

    for block in blocks.iter_mut() {
        let block_id = block.id;
        for (inst_idx, inst) in block.instructions.iter_mut().enumerate() {
            let is_phi = matches!(inst.op, IrOp::Phi { .. });
            if let IrOp::Phi { incoming } = &inst.op {
                let mut distinct = BTreeSet::new();
                for &(_, val) in incoming {
                    if Some(val) != inst.result {
                        distinct.extend([val]);
                    }
                }
                assert!(
                    distinct.len() >= 2,
                    "trivial phi {:?} survived in block {block_id:?}",
                    inst.result,
                );
            }
            map_uses_in_op(&mut inst.op, &mut |val| {
                let Some(&(def_block, def_idx)) = defined.get(val) else {
                    panic!("dangling reference to {val:?} in block {block_id:?}");
                };
                if !is_phi && def_block == block_id {
                    assert!(
                        def_idx < inst_idx,
                        "value {val:?} used at {inst_idx} before definition at {def_idx} in block {block_id:?}"
                    );
                }
            });
        }
    }
}

#[test]
fn collapses_transitive_trivial_phi_cascade_and_resolves_const_bits() {
    let preds = vec![
        vec![],
        vec![BlockId(0), BlockId(2)],
        vec![BlockId(1), BlockId(2)],
        vec![BlockId(2), BlockId(0)],
        vec![BlockId(3)],
    ];
    let mut ssa = SsaBuilder::new(preds, WaveSize::Wave32);
    ssa.seal_block(BlockId(0));

    let const_val = ssa.emit_const(BlockId(0), ScalarType::U32, 0xCAFE_BABE);
    ssa.write_reg(RegKey::Sgpr(0), BlockId(0), const_val);

    let phi1 = ssa.read_reg(RegKey::Sgpr(0), BlockId(1));
    let phi2 = ssa.read_reg(RegKey::Sgpr(0), BlockId(2));

    ssa.seal_block(BlockId(3));
    let phi3 = ssa.read_reg(RegKey::Sgpr(0), BlockId(3));
    assert_ne!(phi3, const_val);

    ssa.seal_block(BlockId(4));
    let one = ssa.emit_const(BlockId(4), ScalarType::U32, 1);
    let read_in_exit = ssa.read_reg(RegKey::Sgpr(0), BlockId(4));
    let sum = ssa.emit(
        BlockId(4),
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs: read_in_exit,
            rhs: one,
        },
    );
    ssa.emit_void(BlockId(4), IrOp::Return);

    ssa.seal_block(BlockId(2));
    ssa.seal_block(BlockId(1));

    assert_eq!(ssa.const_bits(phi1), Some(0xCAFE_BABE));
    assert_eq!(ssa.const_bits(phi2), Some(0xCAFE_BABE));
    assert_eq!(ssa.const_bits(phi3), Some(0xCAFE_BABE));
    assert_eq!(ssa.read_reg(RegKey::Sgpr(0), BlockId(4)), const_val);

    let mut blocks = ssa.finish();
    assert_valid_ssa(&mut blocks);

    for block in &blocks {
        assert!(
            !block
                .instructions
                .iter()
                .any(|inst| matches!(inst.op, IrOp::Phi { .. })),
            "expected all trivial phis removed in block {:?}",
            block.id
        );
    }

    let add_inst = blocks[4]
        .instructions
        .iter()
        .find(|inst| inst.result == Some(sum));
    assert_eq!(
        add_inst.map(|inst| &inst.op),
        Some(&IrOp::Binary {
            op: BinaryOp::Add,
            lhs: const_val,
            rhs: one,
        })
    );
}

fn build_diamond_loop_preds(stages: usize) -> Vec<Vec<BlockId>> {
    let total_blocks = 1 + stages * 3;
    let mut preds = vec![Vec::new(); total_blocks];
    for stage in 0..stages {
        let base_idx = 1 + stage * 3;
        let Ok(base) = u32::try_from(base_idx) else {
            panic!("stage block id overflow");
        };
        let prev = if stage == 0 { 0 } else { base - 1 };
        preds[base_idx] = vec![BlockId(prev)];
        preds[base_idx + 1] = vec![BlockId(prev), BlockId(base + 1)];
        preds[base_idx + 2] = vec![BlockId(base), BlockId(base + 1)];
    }
    preds
}

fn populate_diamond_stage(
    ssa: &mut SsaBuilder,
    stage: usize,
    stages: usize,
    one: ValueId,
) -> BlockId {
    let Ok(base) = u32::try_from(1 + stage * 3) else {
        panic!("stage block id overflow");
    };
    let left = BlockId(base);
    let right = BlockId(base + 1);
    let merge = BlockId(base + 2);

    ssa.seal_block(left);
    for reg in 0..16u8 {
        let cur = ssa.read_reg(RegKey::Vgpr(reg), left);
        let next = ssa.emit(
            left,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: cur,
                rhs: one,
            },
        );
        ssa.write_reg(RegKey::Vgpr(reg), left, next);
    }

    for reg in 0..32u8 {
        let cur = ssa.read_reg(RegKey::Vgpr(reg), right);
        if reg == 0 {
            let bumped = ssa.emit(
                right,
                IrType::Scalar(ScalarType::U32),
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: cur,
                    rhs: one,
                },
            );
            assert_ne!(bumped, cur);
        }
    }

    ssa.seal_block(merge);
    for reg in 0..32u8 {
        let merged = ssa.read_reg(RegKey::Vgpr(reg), merge);
        if reg == 31 && stage + 1 == stages {
            let undef_reg = ssa.read_reg(RegKey::Vgpr(200), merge);
            let exec = ssa.read_reg(RegKey::ExecLo, merge);
            let combined = ssa.emit(
                merge,
                IrType::Scalar(ScalarType::U32),
                IrOp::Binary {
                    op: BinaryOp::BitOr,
                    lhs: merged,
                    rhs: undef_reg,
                },
            );
            let masked = ssa.emit(
                merge,
                IrType::Scalar(ScalarType::U32),
                IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    lhs: combined,
                    rhs: exec,
                },
            );
            ssa.emit_void(
                merge,
                IrOp::StoreOutput {
                    location: 0,
                    value: masked,
                    predicate: None,
                },
            );
        }
    }
    right
}

#[test]
fn handles_large_cfg_with_valid_ssa_and_no_dead_phi_references() {
    let stages: usize = 80;
    let mut ssa = SsaBuilder::new(build_diamond_loop_preds(stages), WaveSize::Wave32);
    ssa.seal_block(BlockId(0));

    let mut init_vals = Vec::new();
    for reg in 0..32u8 {
        let val = ssa.emit_const(BlockId(0), ScalarType::U32, u64::from(reg) + 100);
        ssa.write_reg(RegKey::Vgpr(reg), BlockId(0), val);
        init_vals.push(val);
    }

    let one = ssa.emit_const(BlockId(0), ScalarType::U32, 1);
    let mut unsealed_loops = Vec::new();
    for stage in 0..stages {
        unsealed_loops.push(populate_diamond_stage(&mut ssa, stage, stages, one));
    }

    for loop_block in unsealed_loops {
        ssa.seal_block(loop_block);
    }

    let Ok(last_block_id) = u32::try_from(stages * 3) else {
        panic!("last block id overflow");
    };
    let last_block = BlockId(last_block_id);
    for (idx, &init_val) in init_vals.iter().enumerate().skip(16) {
        let Ok(reg) = u8::try_from(idx) else {
            panic!("register index overflow");
        };
        assert_eq!(ssa.read_reg(RegKey::Vgpr(reg), last_block), init_val);
    }

    let mut blocks = ssa.finish();
    assert_valid_ssa(&mut blocks);

    let live_phis: usize = blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|inst| matches!(inst.op, IrOp::Phi { .. }))
        .count();
    assert_eq!(live_phis, stages * 16);
}

#[test]
fn wave64_entry_exec_prefix_precedes_uses_and_mutual_phis_terminate() {
    let preds = vec![
        vec![],
        vec![BlockId(2), BlockId(1)],
        vec![BlockId(1), BlockId(2)],
    ];
    let mut ssa = SsaBuilder::new(preds, WaveSize::Wave64);
    ssa.seal_block(BlockId(0));

    let body_const = ssa.emit_const(BlockId(0), ScalarType::U32, 7);
    let exec_lo = ssa.read_reg(RegKey::ExecLo, BlockId(0));
    let exec_hi = ssa.read_reg(RegKey::ExecHi, BlockId(0));
    let combined = ssa.emit(
        BlockId(0),
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::BitXor,
            lhs: exec_lo,
            rhs: exec_hi,
        },
    );
    let tagged = ssa.emit(
        BlockId(0),
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::BitOr,
            lhs: combined,
            rhs: body_const,
        },
    );
    ssa.emit_void(
        BlockId(0),
        IrOp::StoreOutput {
            location: 0,
            value: tagged,
            predicate: None,
        },
    );

    let phi_a = ssa.read_reg(RegKey::Sgpr(9), BlockId(1));
    let phi_b = ssa.read_reg(RegKey::Sgpr(9), BlockId(2));
    assert_ne!(phi_a, phi_b);
    ssa.seal_block(BlockId(1));
    ssa.seal_block(BlockId(2));

    let mut blocks = ssa.finish();
    assert_valid_ssa(&mut blocks[..1]);
    let lo_pos = blocks[0]
        .instructions
        .iter()
        .position(|inst| inst.result == Some(exec_lo));
    let hi_pos = blocks[0]
        .instructions
        .iter()
        .position(|inst| inst.result == Some(exec_hi));
    let use_pos = blocks[0]
        .instructions
        .iter()
        .position(|inst| inst.result == Some(combined));
    assert!(lo_pos < use_pos && hi_pos < use_pos);
}
