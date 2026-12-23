// SPDX-License-Identifier: MIT

use uvr_shader_core::{CodeDataErrorKind, CodeDataTable, IrModule, ResourceKind, WaveSize};

use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SBYTE, FLAT_OP_LOAD_SSHORT, FLAT_OP_LOAD_UBYTE, FLAT_OP_LOAD_USHORT,
    FLAT_OP_STORE_BYTE,
};
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_SETPC_B64, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32,
    SOP2_OP_AND_B32, SOP2_OP_LSHL_B32, SOP2_OP_LSHR_B32, SOPP_OP_ENDPGM, VOP_ADD_NC_U32,
    VOP_ASHRREV_I32, VOP3_ADD_CO_U32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_cfg_long_jump::{SRC_LITERAL_8, vop2};
use crate::tests_code_data_support::{
    TableProgram, VCC_LO, add_table_address, code_data_error, count_global_loads,
    count_table_loads, global, lane_outputs, lift, scale_index,
};
use crate::tests_exec_waterfall::{SRC_INLINE_0, mubuf_store_dword, sop1, sop2, sopp};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_sampler_heap::{smem_soff, v_mov_b32_sgpr};

const GLOBAL_LOAD_DWORD: u8 = 0x0C;
const GLOBAL_LOAD_DWORDX3: u8 = 0x0F;
const GLOBAL_STORE_DWORD: u8 = 0x1C;
const GLOBAL_ATOMIC_CMPSWAP: u8 = 0x31;
const GLOBAL_ATOMIC_ADD: u8 = 0x32;
const SOP2_OP_ANDN2_B32: u8 = SOP2_OP_AND_B32 + 6;
const SRC_VGPR0: u32 = 256;
const VOP3_ADD_CO_CI_U32: u32 = 0x128;
const TABLE: [u32; 6] = [
    0x3F8C_9BA6,
    0x3F80_0000,
    0x3EB6_31F9,
    0x8081_F2F3,
    0x7F01_80FE,
    0x3F53_40F6,
];

fn embedded(module: &IrModule) -> &CodeDataTable {
    match &module.code_data {
        Some(table) => table,
        None => panic!("table loads must embed the table"),
    }
}

fn word_at(index: usize) -> u64 {
    TABLE.get(index).copied().map_or(0, u64::from)
}

fn indexed_vector_load_program(op: u8, index_shift: u8, offset: i16) -> (Vec<u32>, u32) {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 0)
        .push(&[scale_index(1, 0, index_shift)])
        .push(&add_table_address(2, 1, 0))
        .push(&global(op, 4, 2, 0, offset));
    for lane in 0..3u8 {
        program = program.push(&mubuf_store_dword(4 + lane, u16::from(lane) * 4));
    }
    program.finish(&TABLE)
}

#[test]
fn vector_indexed_table_load_reads_the_embedded_words_per_lane() {
    let (words, table_byte) = indexed_vector_load_program(GLOBAL_LOAD_DWORDX3, 2, 0);
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let module = lift(&words, wave_size);
        assert_eq!(count_table_loads(&module), 3);
        assert_eq!(count_global_loads(&module), 0);
        assert!(
            !module
                .bindings
                .iter()
                .any(|binding| binding.kind == ResourceKind::GlobalVaTable)
        );
        assert_eq!(embedded(&module).base_byte(), table_byte);
        assert_eq!(embedded(&module).words(), TABLE);
        for (lane, index) in [(0u32, 0usize), (1, 1), (3, 3), (5, 5), (31, 31)] {
            let outputs = lane_outputs(&module, lane);
            for component in 0..3u32 {
                let Ok(offset) = usize::try_from(component) else {
                    panic!("component {component} exceeds usize");
                };
                assert_eq!(outputs[&(component * 4)], word_at(index + offset));
            }
        }
    }
}

#[test]
fn embedding_starts_at_the_lowest_referenced_table_byte() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 16)
        .push(&smem_soff(0, 12, 0, SMEM_SOFFSET_NULL, 4))
        .load_table_address(2, 8)
        .push(&smem_soff(0, 13, 2, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0))
        .push(&[v_mov_b32_sgpr(1, 13)])
        .push(&mubuf_store_dword(1, 4));
    let (words, table_byte) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(embedded(&module).base_byte(), table_byte + 8);
    assert_eq!(embedded(&module).words(), &TABLE[2..]);
    let outputs = lane_outputs(&module, 0);
    assert_eq!(outputs[&0], word_at(5));
    assert_eq!(outputs[&4], word_at(2));
}

#[test]
fn scalar_loads_of_every_width_read_the_embedded_words() {
    for (op, dwords) in [(0u8, 1u8), (1, 2), (2, 4)] {
        for uses_register_offset in [false, true] {
            let mut program = TableProgram::default();
            program = program.load_table_address(0, 0);
            if uses_register_offset {
                program = program
                    .push(&[sop1(SOP1_OP_MOV_B32, 20, SRC_INLINE_0 + 4)])
                    .push(&smem_soff(op, 12, 0, 20, 0));
            } else {
                program = program.push(&smem_soff(op, 12, 0, SMEM_SOFFSET_NULL, 4));
            }
            for lane in 0..dwords {
                program = program
                    .push(&[v_mov_b32_sgpr(1, 12 + lane)])
                    .push(&mubuf_store_dword(1, u16::from(lane) * 4));
            }
            let (words, _) = program.finish(&TABLE);
            let module = lift(&words, WaveSize::Wave32);
            assert_eq!(count_table_loads(&module), usize::from(dwords));
            assert_eq!(count_global_loads(&module), 0);
            let outputs = lane_outputs(&module, 0);
            for lane in 0..dwords {
                assert_eq!(
                    outputs[&(u32::from(lane) * 4)],
                    word_at(usize::from(lane) + 1)
                );
            }
        }
    }
}

#[test]
fn sub_dword_table_loads_extract_the_addressed_lane() {
    let bytes: Vec<u8> = TABLE.iter().flat_map(|word| word.to_le_bytes()).collect();
    let byte_offset = 12usize;
    for lane in 0..4u32 {
        let Ok(index) = usize::try_from(lane) else {
            panic!("lane {lane} exceeds usize");
        };
        let byte = bytes[byte_offset + index];
        let half_at = byte_offset + index * 2;
        let half = u16::from_le_bytes([bytes[half_at], bytes[half_at + 1]]);
        for (op, index_shift, expected) in [
            (FLAT_OP_LOAD_UBYTE, 0u8, u32::from(byte)),
            (
                FLAT_OP_LOAD_SBYTE,
                0,
                i32::from(byte.cast_signed()).cast_unsigned(),
            ),
            (FLAT_OP_LOAD_USHORT, 1, u32::from(half)),
            (
                FLAT_OP_LOAD_SSHORT,
                1,
                i32::from(half.cast_signed()).cast_unsigned(),
            ),
        ] {
            let (words, _) = indexed_vector_load_program(op, index_shift, 12);
            let module = lift(&words, WaveSize::Wave32);
            assert_eq!(count_table_loads(&module), 1);
            assert_eq!(count_global_loads(&module), 0);
            assert_eq!(
                lane_outputs(&module, lane)[&0] & u64::from(u32::MAX),
                u64::from(expected)
            );
        }
    }
}

#[test]
fn writes_through_a_code_address_are_rejected() {
    for op in [
        GLOBAL_STORE_DWORD,
        FLAT_OP_STORE_BYTE,
        GLOBAL_ATOMIC_ADD,
        GLOBAL_ATOMIC_CMPSWAP,
    ] {
        let mut program = TableProgram::default();
        program = program
            .load_table_address(0, 0)
            .push(&[scale_index(1, 0, 2)])
            .push(&add_table_address(2, 1, 0))
            .push(&global(op, 0, 2, 0, 0));
        let (words, _) = program.finish(&TABLE);
        assert_eq!(code_data_error(&words), CodeDataErrorKind::Write);
    }
}

fn add_signed_offset_address(vdst: u8, voffset: u8, vsign: u8, sbase: u8) -> [u32; 4] {
    [
        (0x35u32 << 26)
            | (u32::from(VOP3_ADD_CO_U32) << 16)
            | (u32::from(VCC_LO) << 8)
            | u32::from(vdst),
        (u32::from(sbase) << 9) | (SRC_VGPR0 + u32::from(voffset)),
        (0x35u32 << 26)
            | (VOP3_ADD_CO_CI_U32 << 16)
            | (u32::from(VCC_LO) << 8)
            | (u32::from(vdst) + 1),
        (u32::from(VCC_LO) << 18) | (u32::from(sbase + 1) << 9) | (SRC_VGPR0 + u32::from(vsign)),
    ]
}

#[test]
fn table_load_past_bytecode_returns_zero_without_embedding_table() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 0x1000)
        .push(&smem_soff(0, 12, 0, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (words, _) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(module.code_data, None);
    assert_eq!(count_table_loads(&module), 0);
    assert_eq!(count_global_loads(&module), 0);
    assert_eq!(lane_outputs(&module, 0)[&0], 0);
}

#[test]
fn wide_scalar_load_straddling_bytecode_end_reads_in_range_and_zero() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 12)
        .push(&smem_soff(2, 12, 0, SMEM_SOFFSET_NULL, 0));
    for lane in 0..4u8 {
        program = program
            .push(&[v_mov_b32_sgpr(1, 12 + lane)])
            .push(&mubuf_store_dword(1, u16::from(lane) * 4));
    }
    let (words, _) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&module), 4);
    assert_eq!(count_global_loads(&module), 0);
    let outputs = lane_outputs(&module, 0);
    assert_eq!(outputs[&0], word_at(3));
    assert_eq!(outputs[&4], word_at(4));
    assert_eq!(outputs[&8], word_at(5));
    assert_eq!(outputs[&12], 0);
}

#[test]
fn signed_negative_dynamic_offset_reads_before_table_base_and_from_bytecode_end() {
    let signed_probe = |base_delta: u32| {
        let mut program = TableProgram::default();
        program = program
            .load_table_address(0, base_delta)
            .push(&[
                scale_index(1, 0, 2),
                vop2(VOP_ADD_NC_U32, 1, 1, u16::from(SRC_LITERAL_8)),
                (-16i32).cast_unsigned(),
                vop2(VOP_ASHRREV_I32, 5, 1, u16::from(SRC_INLINE_0) + 31),
            ])
            .push(&add_signed_offset_address(2, 1, 5, 0))
            .push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, 0))
            .push(&mubuf_store_dword(4, 0));
        let (words, table_byte) = program.finish(&TABLE);
        (lift(&words, WaveSize::Wave32), table_byte)
    };

    let (from_elem_4, elem_4_table_byte) = signed_probe(16);
    assert_eq!(count_table_loads(&from_elem_4), 1);
    assert_eq!(count_global_loads(&from_elem_4), 0);
    assert_eq!(embedded(&from_elem_4).base_byte(), elem_4_table_byte);
    assert_eq!(embedded(&from_elem_4).words().len(), TABLE.len());
    for lane in 0..6u32 {
        let Ok(idx) = usize::try_from(lane) else {
            panic!("lane {lane} exceeds usize");
        };
        assert_eq!(lane_outputs(&from_elem_4, lane)[&0], word_at(idx));
    }

    let (from_bytecode_end, end_table_byte) = signed_probe(24);
    assert_eq!(count_table_loads(&from_bytecode_end), 1);
    assert_eq!(count_global_loads(&from_bytecode_end), 0);
    assert_eq!(embedded(&from_bytecode_end).base_byte(), end_table_byte);
    assert_eq!(embedded(&from_bytecode_end).words().len(), TABLE.len());
    for lane in 0..5u32 {
        let Ok(idx) = usize::try_from(lane) else {
            panic!("lane {lane} exceeds usize");
        };
        assert_eq!(lane_outputs(&from_bytecode_end, lane)[&0], word_at(idx + 2));
    }
}

#[test]
fn negative_immediate_offset_lowers_embedded_table_base() {
    let mut scalar_prog = TableProgram::default();
    scalar_prog = scalar_prog
        .load_table_address(0, 16)
        .push(&smem_soff(
            0,
            12,
            0,
            SMEM_SOFFSET_NULL,
            (-16i32).cast_unsigned() & 0x001F_FFFF,
        ))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (scalar_words, scalar_table_byte) = scalar_prog.finish(&TABLE);
    let scalar_mod = lift(&scalar_words, WaveSize::Wave32);
    assert_eq!(embedded(&scalar_mod).base_byte(), scalar_table_byte);
    assert_eq!(lane_outputs(&scalar_mod, 0)[&0], word_at(0));

    let mut global_prog = TableProgram::default();
    global_prog = global_prog
        .load_table_address(0, 16)
        .push(&[v_mov_b32_sgpr(2, 0), v_mov_b32_sgpr(3, 1)])
        .push(&global(GLOBAL_LOAD_DWORD, 4, 2, 0, -16))
        .push(&mubuf_store_dword(4, 0));
    let (global_words, global_table_byte) = global_prog.finish(&TABLE);
    let global_mod = lift(&global_words, WaveSize::Wave32);
    assert_eq!(embedded(&global_mod).base_byte(), global_table_byte);
    assert_eq!(lane_outputs(&global_mod, 0)[&0], word_at(0));
}

#[test]
fn andn2_low_bit_alignment_keeps_table_load() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 3)
        .push(&[sop2(SOP2_OP_ANDN2_B32, 0, 0, SRC_INLINE_0 + 3)])
        .push(&smem_soff(0, 12, 0, SMEM_SOFFSET_NULL, 0))
        .push(&[v_mov_b32_sgpr(1, 12)])
        .push(&mubuf_store_dword(1, 0));
    let (words, table_byte) = program.finish(&TABLE);
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(count_table_loads(&module), 1);
    assert_eq!(count_global_loads(&module), 0);
    assert_eq!(embedded(&module).base_byte(), table_byte);
    assert_eq!(lane_outputs(&module, 0)[&0], word_at(0));
}

#[test]
fn unmodelled_shift_on_code_pointer_is_rejected_as_ambiguous() {
    let mut program = TableProgram::default();
    program = program
        .load_table_address(0, 0)
        .push(&[
            sop2(SOP2_OP_LSHR_B32, 0, 0, SRC_INLINE_0 + 2),
            sop2(SOP2_OP_LSHL_B32, 0, 0, SRC_INLINE_0 + 2),
        ])
        .push(&smem_soff(0, 12, 0, SMEM_SOFFSET_NULL, 0));
    let (words, _) = program.finish(&TABLE);
    assert_eq!(code_data_error(&words), CodeDataErrorKind::AmbiguousAddress);
}

#[test]
fn long_jump_through_the_program_counter_embeds_no_table() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 11));
    words.extend_from_slice(&[
        sop1(SOP1_OP_GETPC_B64, 0, 0),
        sop2(SOP2_OP_ADD_U32, 0, 0, SRC_LITERAL_8),
        28,
        sop2(SOP2_OP_ADDC_U32, 1, 1, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 0),
    ]);
    words.extend_from_slice(&vop1_mov_lit(0, 99));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift(&words, WaveSize::Wave32);
    assert_eq!(module.code_data, None);
    assert_eq!(lane_outputs(&module, 0)[&0], 11);
}
