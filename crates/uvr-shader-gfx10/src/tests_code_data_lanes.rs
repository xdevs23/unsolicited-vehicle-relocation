// SPDX-License-Identifier: MIT

use uvr_shader_core::{CodeDataErrorKind, IrErrorKind, ShaderError, WaveSize};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64,
    SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32, SOP2_OP_AND_B32, SOP2_OP_CSELECT_B64, SOP2_OP_SUB_U32,
    SOP2_OP_SUBB_U32, SOPC_OP_CMP_EQ_U32, VOP3_READLANE_B32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_cfg_route::sopc;
use crate::tests_code_data_support::{
    GUEST_POINTER_SGPR, TableProgram, VCC_LO, code_data_error, count_global_loads,
    count_table_loads, global, lane_outputs, lift, try_lift,
};
use crate::tests_exec_waterfall::{SRC_INLINE_0, mubuf_store_dword, sop1, sop2};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_sampler_heap::{smem_soff, v_mov_b32_sgpr, v_readfirstlane_b32};

const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const VOPC_OP_CMP_GT_U32: u32 = 0xC4;
const GLOBAL_LOAD_DWORD: u8 = 0x0C;
const GLOBAL_STORE_DWORD: u8 = 0x1C;
const GLOBAL_ATOMIC_ADD: u8 = 0x32;
const TABLE: [u32; 6] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5];

fn compare_inline_gt(limit: u8, vsrc: u8) -> u32 {
    (0x3Eu32 << 25)
        | (VOPC_OP_CMP_GT_U32 << 17)
        | (u32::from(vsrc) << 9)
        | u32::from(SRC_INLINE_0 + limit)
}

fn readlane_inline(sdst: u8, vsrc: u8, lane: u8) -> [u32; 2] {
    [
        (0x35u32 << 26) | (u32::from(VOP3_READLANE_B32) << 16) | u32::from(sdst & 0x7F),
        (u32::from(SRC_INLINE_0 + lane) << 9) | (256u32 + u32::from(vsrc)),
    ]
}

#[test]
fn readlane_from_inactive_lane_is_not_misclassified_as_table_load() {
    let mut program = TableProgram::default();
    program = program
        .push(&[
            v_mov_b32_sgpr(2, GUEST_POINTER_SGPR),
            v_mov_b32_sgpr(3, GUEST_POINTER_SGPR + 1),
        ])
        .load_table_address(0, 0)
        .push(&[
            compare_inline_gt(4, 0),
            sop1(SOP1_OP_AND_SAVEEXEC_B32, 20, VCC_LO),
            v_mov_b32_sgpr(2, 0),
            v_mov_b32_sgpr(3, 1),
        ])
        .push(&readlane_inline(4, 2, 5))
        .push(&readlane_inline(5, 3, 5))
        .push(&smem_soff(0, 12, 4, SMEM_SOFFSET_NULL, 0))
        .push(&[sop1(SOP1_OP_MOV_B32, EXEC_LO, 20), v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (words, _) = program.finish(&TABLE);
    assert_eq!(code_data_error(&words), CodeDataErrorKind::AmbiguousAddress);
}

#[test]
fn readfirstlane_switches_to_active_lanes_for_table_pointer() {
    let mut uniform = TableProgram::default();
    uniform = uniform
        .load_table_address(0, 0)
        .push(&[
            v_mov_b32_sgpr(2, 0),
            v_mov_b32_sgpr(3, 1),
            v_readfirstlane_b32(4, 2),
            v_readfirstlane_b32(5, 3),
        ])
        .push(&smem_soff(0, 12, 4, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (uniform_words, uniform_table_byte) = uniform.finish(&TABLE);
    let uniform_module = lift(&uniform_words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&uniform_module), 1);
    assert_eq!(count_global_loads(&uniform_module), 0);
    assert_eq!(
        uniform_module
            .code_data
            .as_ref()
            .map(|table| (table.base_byte(), table.words())),
        Some((uniform_table_byte, TABLE.as_slice()))
    );

    let mut masked = TableProgram::default();
    masked = masked
        .push(&[
            v_mov_b32_sgpr(2, GUEST_POINTER_SGPR),
            v_mov_b32_sgpr(3, GUEST_POINTER_SGPR + 1),
        ])
        .load_table_address(0, 0)
        .push(&[
            compare_inline_gt(4, 0),
            sop1(SOP1_OP_AND_SAVEEXEC_B32, 20, VCC_LO),
            v_mov_b32_sgpr(2, 0),
            v_mov_b32_sgpr(3, 1),
            v_readfirstlane_b32(4, 2),
            v_readfirstlane_b32(5, 3),
            sop1(SOP1_OP_MOV_B32, EXEC_LO, 20),
        ])
        .push(&smem_soff(0, 12, 4, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (masked_words, masked_table_byte) = masked.finish(&TABLE);
    let masked_module = lift(&masked_words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&masked_module), 1);
    assert_eq!(count_global_loads(&masked_module), 0);
    assert_eq!(
        masked_module
            .code_data
            .as_ref()
            .map(|table| (table.base_byte(), table.words())),
        Some((masked_table_byte, TABLE.as_slice()))
    );
}

#[test]
fn ambiguous_address_on_store_and_atomic_is_rejected() {
    for op in [GLOBAL_STORE_DWORD, GLOBAL_ATOMIC_ADD] {
        let mut program = TableProgram::default();
        program = program
            .load_table_address(0, 0)
            .push(&[
                sopc(SOPC_OP_CMP_EQ_U32, 10, SRC_INLINE_0),
                sop2(SOP2_OP_CSELECT_B64, 2, 0, GUEST_POINTER_SGPR),
                v_mov_b32_sgpr(2, 2),
                v_mov_b32_sgpr(3, 3),
            ])
            .push(&global(op, 4, 2, 0, 0));
        let (words, _) = program.finish(&TABLE);
        assert_eq!(code_data_error(&words), CodeDataErrorKind::AmbiguousAddress);
    }
}

#[test]
fn difference_of_two_code_pointers_is_foreign() {
    let mut load_program = TableProgram::default();
    load_program = load_program
        .load_table_address(0, 0)
        .load_table_address(2, 12)
        .push(&[
            sop2(SOP2_OP_SUB_U32, 4, 2, 0),
            sop2(SOP2_OP_SUBB_U32, 5, 3, 1),
            sop2(SOP2_OP_ADD_U32, 6, GUEST_POINTER_SGPR, 4),
            sop2(SOP2_OP_ADDC_U32, 7, GUEST_POINTER_SGPR + 1, 5),
        ])
        .push(&smem_soff(0, 12, 6, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (load_words, _) = load_program.finish(&TABLE);
    let load_module = lift(&load_words, WaveSize::Wave32);
    assert_eq!(load_module.code_data, None);
    assert_eq!(count_table_loads(&load_module), 0);
    assert_eq!(count_global_loads(&load_module), 1);

    let mut store_program = TableProgram::default();
    store_program = store_program
        .load_table_address(0, 0)
        .load_table_address(2, 12)
        .push(&[
            sop2(SOP2_OP_SUB_U32, 4, 2, 0),
            sop2(SOP2_OP_SUBB_U32, 5, 3, 1),
            sop2(SOP2_OP_ADD_U32, 6, GUEST_POINTER_SGPR, 4),
            sop2(SOP2_OP_ADDC_U32, 7, GUEST_POINTER_SGPR + 1, 5),
            v_mov_b32_sgpr(2, 6),
            v_mov_b32_sgpr(3, 7),
        ])
        .push(&global(GLOBAL_STORE_DWORD, 0, 2, 0, 0));
    let (store_words, _) = store_program.finish(&TABLE);
    let store_module = lift(&store_words, WaveSize::Wave32);
    assert_eq!(store_module.code_data, None);
    assert_eq!(count_table_loads(&store_module), 0);
}

#[test]
fn wave64_high_half_exec_tracks_upper_mask_word() {
    let mut narrowed = TableProgram::default();
    narrowed = narrowed
        .push(&vop1_mov_lit(2, 0x1234_0000))
        .push(&vop1_mov_lit(3, 0))
        .push(&vop1_mov_lit(4, 77))
        .load_table_address(0, 0)
        .push(&[
            sop1(SOP1_OP_MOV_B32, 16, SRC_INLINE_0),
            sop1(SOP1_OP_MOV_B32, 17, SRC_INLINE_0 + 0x0F),
            sop1(SOP1_OP_AND_SAVEEXEC_B64, 20, 16),
            v_mov_b32_sgpr(2, 0),
            v_mov_b32_sgpr(3, 1),
            sop2(SOP2_OP_AND_B32, EXEC_HI, EXEC_HI, SRC_INLINE_0 + 0x03),
        ])
        .push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, 0))
        .push(&[sop1(SOP1_OP_MOV_B64, EXEC_LO, 20)])
        .push(&mubuf_store_dword(4, 0));
    let (narrowed_words, _) = narrowed.finish(&TABLE);
    let module = lift(&narrowed_words, WaveSize::Wave64);
    assert_eq!(count_table_loads(&module), 1);
    assert_eq!(count_global_loads(&module), 0);
    assert_eq!(lane_outputs(&module, 32)[&0], u64::from(TABLE[0]));
    assert_eq!(lane_outputs(&module, 35)[&0], 77);

    let mut widened = TableProgram::default();
    widened = widened
        .push(&[
            v_mov_b32_sgpr(2, GUEST_POINTER_SGPR),
            v_mov_b32_sgpr(3, GUEST_POINTER_SGPR + 1),
        ])
        .load_table_address(0, 0)
        .push(&[
            sop1(SOP1_OP_MOV_B32, 16, SRC_INLINE_0),
            sop1(SOP1_OP_MOV_B32, 17, SRC_INLINE_0 + 0x0F),
            sop1(SOP1_OP_AND_SAVEEXEC_B64, 20, 16),
            v_mov_b32_sgpr(2, 0),
            v_mov_b32_sgpr(3, 1),
            sop1(SOP1_OP_MOV_B32, EXEC_HI, SRC_INLINE_0 + 0x3F),
        ])
        .push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, 0))
        .push(&[sop1(SOP1_OP_MOV_B64, EXEC_LO, 20)])
        .push(&mubuf_store_dword(4, 0));
    let (widened_words, _) = widened.finish(&TABLE);
    assert!(matches!(
        try_lift(&widened_words, WaveSize::Wave64),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::CodeData(CodeDataErrorKind::AmbiguousAddress),
            ..
        })
    ));
}
