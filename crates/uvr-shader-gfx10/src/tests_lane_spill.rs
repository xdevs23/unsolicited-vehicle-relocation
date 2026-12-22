// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrModule, IrOp, SubgroupOp, WaveSize};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOPC_OP_CMP_EQ_U32, SOPC_OP_CMP_LE_U32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, VOP_MOV_B32, VOP_READFIRSTLANE_B32, VOP3_READLANE_B32,
    VOP3_WRITELANE_B32,
};
use crate::tests_exec_waterfall::{mubuf_store_dword, sop1, sop2, sopp, vop1};
use crate::tests_ir_eval::{as_u32, eval_module, stored};
use crate::tests_wave_reduce::{lift_fragment, subgroup_ops, vop3};

const SPILL_VGPR: u8 = 31;
const INLINE_0: u8 = 128;

fn inline(value: u8) -> u8 {
    INLINE_0 + value
}

fn write_lane(sgpr: u8, lane: u8) -> [u32; 2] {
    vop3(
        VOP3_WRITELANE_B32,
        SPILL_VGPR,
        [u16::from(sgpr), u16::from(inline(lane)), 0],
    )
}

fn read_lane(sgpr: u8, lane: u8) -> [u32; 2] {
    vop3(
        VOP3_READLANE_B32,
        sgpr,
        [256 + u16::from(SPILL_VGPR), u16::from(inline(lane)), 0],
    )
}

fn store_sgpr(sgpr: u8, offset: u16) -> Vec<u32> {
    let mut words = vec![vop1(VOP_MOV_B32, 1, u16::from(sgpr))];
    words.extend(mubuf_store_dword(1, offset));
    words
}

fn sopc(op: u8, lhs: u8, rhs: u8) -> u32 {
    (0x17E_u32 << 23) | (u32::from(op) << 16) | (u32::from(rhs) << 8) | u32::from(lhs)
}

fn sopc_eq(lhs: u8, rhs: u8) -> u32 {
    sopc(SOPC_OP_CMP_EQ_U32, lhs, rhs)
}

fn stored_u32(module: &IrModule, offset: u32) -> u32 {
    as_u32(stored(&eval_module(module), offset))
}

#[test]
fn constant_lane_spills_are_forwarded_without_subgroup_operations() {
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let mut words = vec![
            sop1(SOP1_OP_MOV_B32, 2, inline(11)),
            sop1(SOP1_OP_MOV_B32, 3, inline(22)),
        ];
        words.extend(write_lane(2, 0));
        words.extend(write_lane(3, 5));
        words.push(sop1(SOP1_OP_MOV_B32, 2, inline(0)));
        words.push(sop1(SOP1_OP_MOV_B32, 3, inline(0)));
        words.extend(read_lane(6, 5));
        words.extend(read_lane(7, 0));
        words.extend(store_sgpr(6, 0));
        words.extend(store_sgpr(7, 4));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_fragment(&words, wave_size);
        assert_eq!(subgroup_ops(&module), Vec::new());
        assert_eq!(stored_u32(&module, 0), 22);
        assert_eq!(stored_u32(&module, 4), 11);
    }
}

#[test]
fn spills_written_on_both_sides_of_a_branch_merge_as_scalars() {
    let lane_write_words = 2;
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, inline(11)),
        sop1(SOP1_OP_MOV_B32, 3, inline(22)),
        sopc_eq(0, inline(0)),
        sopp(SOPP_OP_CBRANCH_SCC1, lane_write_words + 1),
    ];
    words.extend(write_lane(2, 4));
    words.push(sopp(SOPP_OP_BRANCH, lane_write_words));
    words.extend(write_lane(3, 4));
    words.extend(read_lane(6, 4));
    words.extend(store_sgpr(6, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert_eq!(subgroup_ops(&module), Vec::new());
    let merges = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::Phi { .. }))
        .count();
    assert_eq!(merges, 1);
}

#[test]
fn reads_of_registers_with_per_lane_contents_still_broadcast() {
    let mut words = vec![vop1(VOP_MOV_B32, SPILL_VGPR, 256)];
    words.extend(write_lane(2, 0));
    words.extend(read_lane(6, 5));
    words.extend(store_sgpr(6, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert_eq!(subgroup_ops(&module), vec![SubgroupOp::Broadcast]);
}

#[test]
fn overwritten_lane_forwards_latest_write_without_clobbering_other_lanes() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, inline(10)),
        sop1(SOP1_OP_MOV_B32, 3, inline(20)),
        sop1(SOP1_OP_MOV_B32, 4, inline(30)),
    ];
    words.extend(write_lane(2, 4));
    words.extend(write_lane(3, 5));
    words.extend(write_lane(4, 4));
    words.extend(read_lane(6, 4));
    words.extend(read_lane(7, 5));
    words.extend(store_sgpr(6, 0));
    words.extend(store_sgpr(7, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert_eq!(subgroup_ops(&module), Vec::new());
    assert_eq!(stored_u32(&module, 0), 30);
    assert_eq!(stored_u32(&module, 4), 20);
}

#[test]
fn dynamic_lane_write_prevents_stale_constant_lane_forwarding() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, inline(17)),
        vop1(VOP_READFIRSTLANE_B32, 5, 256),
    ];
    words.extend(write_lane(2, 4));
    words.extend(vop3(
        VOP3_WRITELANE_B32,
        SPILL_VGPR,
        [u16::from(inline(9)), 5, 0],
    ));
    words.extend(read_lane(6, 4));
    words.extend(store_sgpr(6, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert!(subgroup_ops(&module).contains(&SubgroupOp::Broadcast));
}

#[test]
fn loop_invariant_and_loop_carried_spills_forward_across_loop_phis() {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, inline(7)),
        sop1(SOP1_OP_MOV_B32, 3, inline(1)),
    ];
    words.extend(write_lane(2, 2));
    words.extend(write_lane(3, 4));
    let loop_start = words.len();
    words.extend(read_lane(6, 4));
    words.push(sop2(SOP2_OP_ADD_U32, 6, 6, inline(1)));
    words.extend(write_lane(6, 4));
    words.push(sopc(SOPC_OP_CMP_LE_U32, 6, inline(4)));
    let back_offset =
        i16::try_from(loop_start.cast_signed() - (words.len() + 1).cast_signed()).unwrap_or(0);
    words.push(sopp(SOPP_OP_CBRANCH_SCC1, back_offset));
    words.extend(read_lane(7, 2));
    words.extend(read_lane(8, 4));
    words.extend(store_sgpr(7, 0));
    words.extend(store_sgpr(8, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert_eq!(subgroup_ops(&module), Vec::new());
    assert_eq!(stored_u32(&module, 0), 7);
    assert_eq!(stored_u32(&module, 4), 5);
}
