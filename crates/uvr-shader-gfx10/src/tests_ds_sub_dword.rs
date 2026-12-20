// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{AtomicOp, IrInst, IrOp, WaveSize};

use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP_LSHLREV_B32};
use crate::tests_cfg_long_jump::vop2;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sopp};
use crate::tests_ir_eval::{LaneEval, as_u32, eval_module_with_shared, stored, vop1_mov_lit};

const SRC_LITERAL: u8 = 255;
const DS_WRITE_B32: u8 = 0x0D;
const DS_WRITE_B8: u8 = 0x1E;
const DS_WRITE_B16: u8 = 0x1F;
const DS_READ_B32: u8 = 0x36;
const DS_READ_I8: u8 = 0x39;
const DS_READ_U8: u8 = 0x3A;
const DS_READ_I16: u8 = 0x3B;
const DS_READ_U16: u8 = 0x3C;
const DS_WRITE_B8_D16_HI: u8 = 0xA0;
const DS_WRITE_B16_D16_HI: u8 = 0xA1;
const DS_READ_U8_D16: u8 = 0xA2;
const DS_READ_U8_D16_HI: u8 = 0xA3;
const DS_READ_I8_D16: u8 = 0xA4;
const DS_READ_I8_D16_HI: u8 = 0xA5;
const DS_READ_U16_D16: u8 = 0xA6;
const DS_READ_U16_D16_HI: u8 = 0xA7;

fn ds_inst(op: u8, vdst: u8, addr: u8, data0: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | u32::from(offset);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn shared_atomic_ops(ops: &[IrInst]) -> Vec<(AtomicOp, bool)> {
    ops.iter()
        .filter_map(|inst| match inst.op {
            IrOp::SharedAtomic { op, predicate, .. } => Some((op, predicate.is_some())),
            _ => None,
        })
        .collect()
}

#[test]
fn lifts_ds_write_b8_and_reads_signed_and_unsigned_bytes_across_all_lanes() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0100));
    words.extend_from_slice(&vop1_mov_lit(1, 0x1122_3344));
    words.extend_from_slice(&ds_inst(DS_WRITE_B32, 0, 0, 1, 0x0004));
    words.extend_from_slice(&vop1_mov_lit(2, 0xDEAD_BE85));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8, 0, 0, 2, 0x0004));
    words.extend_from_slice(&vop1_mov_lit(3, 0xCAFE_BA7F));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8, 0, 0, 3, 0x0005));
    words.extend_from_slice(&vop1_mov_lit(4, 0xBEEF_00F0));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8, 0, 0, 4, 0x0007));

    words.extend_from_slice(&ds_inst(DS_READ_B32, 5, 0, 0, 0x0004));
    words.extend_from_slice(&ds_inst(DS_READ_U8, 6, 0, 0, 0x0004));
    words.extend_from_slice(&ds_inst(DS_READ_I8, 7, 0, 0, 0x0004));
    words.extend_from_slice(&ds_inst(DS_READ_I8, 8, 0, 0, 0x0005));
    words.extend_from_slice(&ds_inst(DS_READ_U8, 9, 0, 0, 0x0006));
    words.extend_from_slice(&ds_inst(DS_READ_I8, 10, 0, 0, 0x0007));
    for (idx, reg) in (5u8..=10).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert_eq!(
        shared_atomic_ops(&module.blocks[0].instructions),
        vec![
            (AtomicOp::And, false),
            (AtomicOp::Or, false),
            (AtomicOp::And, false),
            (AtomicOp::Or, false),
            (AtomicOp::And, false),
            (AtomicOp::Or, false),
        ]
    );
    let (stores, shared) = eval_module_with_shared(&module);
    assert_eq!(shared.get(&0x0104), Some(&0xF022_7F85));
    assert_eq!(as_u32(stored(&stores, 0)), 0xF022_7F85);
    assert_eq!(as_u32(stored(&stores, 4)), 0x0000_0085);
    assert_eq!(as_u32(stored(&stores, 8)), 0xFFFF_FF85);
    assert_eq!(as_u32(stored(&stores, 12)), 0x0000_007F);
    assert_eq!(as_u32(stored(&stores, 16)), 0x0000_0022);
    assert_eq!(as_u32(stored(&stores, 20)), 0xFFFF_FFF0);
}

#[test]
fn lifts_ds_write_b16_and_reads_signed_and_unsigned_halfwords() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0008));
    words.extend_from_slice(&vop1_mov_lit(1, 0xAAAA_8001));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16, 0, 0, 1, 0x0100));
    words.extend_from_slice(&vop1_mov_lit(2, 0xBBBB_7FFE));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16, 0, 0, 2, 0x0102));

    words.extend_from_slice(&ds_inst(DS_READ_B32, 3, 0, 0, 0x0100));
    words.extend_from_slice(&ds_inst(DS_READ_U16, 4, 0, 0, 0x0100));
    words.extend_from_slice(&ds_inst(DS_READ_I16, 5, 0, 0, 0x0100));
    words.extend_from_slice(&ds_inst(DS_READ_U16, 6, 0, 0, 0x0102));
    words.extend_from_slice(&ds_inst(DS_READ_I16, 7, 0, 0, 0x0102));
    for (idx, reg) in (3u8..=7).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert!(
        !module.blocks[0]
            .instructions
            .iter()
            .any(|inst| matches!(inst.op, IrOp::SharedStore { .. }))
    );
    assert_eq!(
        shared_atomic_ops(&module.blocks[0].instructions),
        vec![
            (AtomicOp::And, false),
            (AtomicOp::Or, false),
            (AtomicOp::And, false),
            (AtomicOp::Or, false),
        ]
    );
    let (stores, shared) = eval_module_with_shared(&module);
    assert_eq!(shared.get(&0x0108), Some(&0x7FFE_8001));
    assert_eq!(as_u32(stored(&stores, 0)), 0x7FFE_8001);
    assert_eq!(as_u32(stored(&stores, 4)), 0x0000_8001);
    assert_eq!(as_u32(stored(&stores, 8)), 0xFFFF_8001);
    assert_eq!(as_u32(stored(&stores, 12)), 0x0000_7FFE);
    assert_eq!(as_u32(stored(&stores, 16)), 0x0000_7FFE);
}

#[test]
fn lifts_d16_hi_writes_and_d16_preserving_reads() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0));
    words.extend_from_slice(&vop1_mov_lit(1, 0xDEAD_8511));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8_D16_HI, 0, 0, 1, 0));
    words.extend_from_slice(&vop1_mov_lit(2, 0xFF3A_9999));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8_D16_HI, 0, 0, 2, 1));
    words.extend_from_slice(&vop1_mov_lit(3, 0xCAFE_1234));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16_D16_HI, 0, 0, 3, 2));

    for reg in 4u8..=9 {
        words.extend_from_slice(&vop1_mov_lit(reg, 0x1234_5678));
    }
    words.extend_from_slice(&ds_inst(DS_READ_U8_D16, 4, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_U8_D16_HI, 5, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_I8_D16, 6, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_I8_D16_HI, 7, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_U16_D16, 8, 0, 0, 2));
    words.extend_from_slice(&ds_inst(DS_READ_U16_D16_HI, 9, 0, 0, 2));
    for (idx, reg) in (4u8..=9).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    let (stores, shared) = eval_module_with_shared(&module);
    assert_eq!(shared.get(&0), Some(&0xCAFE_3AAD));
    assert_eq!(as_u32(stored(&stores, 0)), 0x1234_00AD);
    assert_eq!(as_u32(stored(&stores, 4)), 0x00AD_5678);
    assert_eq!(as_u32(stored(&stores, 8)), 0x1234_FFAD);
    assert_eq!(as_u32(stored(&stores, 12)), 0xFFAD_5678);
    assert_eq!(as_u32(stored(&stores, 16)), 0x1234_CAFE);
    assert_eq!(as_u32(stored(&stores, 20)), 0xCAFE_5678);
}

#[test]
fn predicates_sub_dword_ds_writes_when_exec_disables_lane() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0));
    words.extend_from_slice(&vop1_mov_lit(1, 0x1122_3344));
    words.extend_from_slice(&vop1_mov_lit(2, 0x0000_FFFF));
    words.extend_from_slice(&ds_inst(DS_WRITE_B32, 0, 0, 1, 0));
    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, 126, SRC_LITERAL), 0]);
    words.extend_from_slice(&ds_inst(DS_WRITE_B16, 0, 0, 2, 0));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8, 0, 0, 2, 2));
    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, 126, SRC_LITERAL), 1]);
    words.extend_from_slice(&ds_inst(DS_READ_B32, 3, 0, 0, 0));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert_eq!(
        shared_atomic_ops(&module.blocks[0].instructions),
        vec![
            (AtomicOp::And, true),
            (AtomicOp::Or, true),
            (AtomicOp::And, true),
            (AtomicOp::Or, true),
        ]
    );
    let (stores, shared) = eval_module_with_shared(&module);
    assert_eq!(shared.get(&0), Some(&0x1122_3344));
    assert_eq!(as_u32(stored(&stores, 0)), 0x1122_3344);
}

#[test]
fn disjoint_lanes_writing_low_and_high_halfwords_preserve_each_other_under_interleaving() {
    let mut words = vec![
        vop2(VOP_LSHLREV_B32, 1, 0, 128 + 1),
        vop2(VOP_LSHLREV_B32, 2, 0, 128 + 12),
    ];
    words.extend_from_slice(&vop1_mov_lit(3, 0x0000_A501));
    words.push(vop2(VOP_ADD_NC_U32, 2, 2, 256 + 3));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16, 0, 1, 2, 0));
    words.extend_from_slice(&vop1_mov_lit(4, 0));
    words.extend_from_slice(&ds_inst(DS_READ_B32, 5, 4, 0, 0));
    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words, WaveSize::Wave32);
    assert_eq!(
        shared_atomic_ops(&module.blocks[0].instructions),
        vec![(AtomicOp::And, false), (AtomicOp::Or, false)]
    );

    let mut solo_lo = BTreeMap::from([(0u32, 0xDEAD_BEEFu32)]);
    let mut lane0_only = LaneEval::new(module.entry_block, 0);
    lane0_only.run(&module, &mut solo_lo);
    assert_eq!(solo_lo.get(&0), Some(&0xDEAD_A501));

    let mut solo_hi = BTreeMap::from([(0u32, 0xDEAD_BEEFu32)]);
    let mut lane1_only = LaneEval::new(module.entry_block, 1);
    lane1_only.run(&module, &mut solo_hi);
    assert_eq!(solo_hi.get(&0), Some(&0xB501_BEEF));

    let schedules = [
        [0usize, 0, 1, 1],
        [1, 1, 0, 0],
        [0, 1, 0, 1],
        [0, 1, 1, 0],
        [1, 0, 0, 1],
        [1, 0, 1, 0],
    ];
    for schedule in schedules {
        let mut shared = BTreeMap::from([(0u32, 0xDEAD_BEEFu32)]);
        let mut lanes = [
            LaneEval::new(module.entry_block, 0),
            LaneEval::new(module.entry_block, 1),
        ];
        let mut expected_op = [AtomicOp::And, AtomicOp::And];
        for lane_idx in schedule {
            let op = lanes[lane_idx].step_until_shared_atomic(&module, &mut shared);
            assert_eq!(op, Some(expected_op[lane_idx]));
            expected_op[lane_idx] = AtomicOp::Or;
        }
        assert_eq!(
            lanes[0].step_until_shared_atomic(&module, &mut shared),
            None
        );
        assert_eq!(
            lanes[1].step_until_shared_atomic(&module, &mut shared),
            None
        );
        assert_eq!(shared.get(&0), Some(&0xB501_A501));
        assert_eq!(as_u32(stored(lanes[0].stores(), 0)), 0xB501_A501);
        assert_eq!(as_u32(stored(lanes[1].stores(), 0)), 0xB501_A501);
    }
}
