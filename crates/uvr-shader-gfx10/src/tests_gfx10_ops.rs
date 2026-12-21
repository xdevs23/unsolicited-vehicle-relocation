// SPDX-License-Identifier: MIT

use uvr_shader_core::WaveSize;

use crate::cfg_scalar_effects::{is_known_sop1, is_known_sop2};
use crate::descriptor_track::{sop1_is_64bit, sop1_src_width, sop2_is_64bit, sop2_src_widths};
use crate::opcodes::{
    DS_MAX_F32, DS_MAX_RTN_F32, DS_MIN_F32, DS_MIN_RTN_F32, SOP1_OP_BITREPLICATE_B64_B32,
    SOP1_OP_FF0_I32_B32, SOP1_OP_FF0_I32_B64, SOP1_OP_FLBIT_I32, SOP1_OP_FLBIT_I32_I64,
    SOP2_OP_BFE_I64, SOP2_OP_BFE_U64, SOP2_OP_CSELECT_B32, SOPP_OP_ENDPGM, VOP_MOV_B32,
    VOP3_CVT_PK_I16_I32, VOP3_CVT_PK_U16_U32, VOP3_CVT_PKNORM_I16_F32, VOP3_CVT_PKNORM_U16_F32,
};
use crate::operand::SRC_LITERAL;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sop2, sopp, vop1};
use crate::tests_ir_eval::{as_u32, eval_module, eval_module_with_shared, stored, vop1_mov_lit};
use crate::vop_arity::vop_src_count;

const SRC_SGPR4: u8 = 4;
const SRC_SGPR6: u8 = 6;
const SRC_INLINE_ZERO: u8 = 128;
const SRC_INLINE_ONE: u8 = 129;

fn sop1_mov_lit(sdst: u8, lit: u32) -> [u32; 2] {
    [
        (0x17Du32 << 23) | (u32::from(sdst) << 16) | (0x03u32 << 8) | u32::from(SRC_LITERAL),
        lit,
    ]
}

fn ds_enc(op: u8, vdst: u8, addr: u8, data0: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | u32::from(offset);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn bitreplicate_ref(val: u32) -> u64 {
    let mut out = 0u64;
    for bit in 0..32u32 {
        if ((val >> bit) & 1) != 0 {
            out |= 0b11u64 << (bit * 2);
        }
    }
    out
}

fn split_u64_le(val: u64) -> (u32, u32) {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    (
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([b4, b5, b6, b7]),
    )
}

fn ff0_u32_ref(val: u32) -> u32 {
    let inv = !val;
    if inv == 0 {
        u32::MAX
    } else {
        inv.trailing_zeros()
    }
}

fn ff0_u64_ref(val: u64) -> u32 {
    let inv = !val;
    if inv == 0 {
        u32::MAX
    } else {
        inv.trailing_zeros()
    }
}

fn flbit_i32_ref(val: i32) -> u32 {
    if val == 0 || val == -1 {
        u32::MAX
    } else {
        (if val >= 0 { val } else { !val }).leading_zeros()
    }
}

fn flbit_i64_ref(val: i64) -> u32 {
    if val == 0 || val == -1 {
        u32::MAX
    } else {
        (if val >= 0 { val } else { !val }).leading_zeros()
    }
}

#[test]
fn scalar_metadata_tables_cover_all_new_ops() {
    assert!(!sop1_is_64bit(SOP1_OP_FF0_I32_B32));
    assert!(!sop1_is_64bit(SOP1_OP_FF0_I32_B64));
    assert!(!sop1_is_64bit(SOP1_OP_FLBIT_I32));
    assert!(!sop1_is_64bit(SOP1_OP_FLBIT_I32_I64));
    assert!(sop1_is_64bit(SOP1_OP_BITREPLICATE_B64_B32));
    assert_eq!(sop1_src_width(SOP1_OP_FF0_I32_B32), 1);
    assert_eq!(sop1_src_width(SOP1_OP_FF0_I32_B64), 2);
    assert_eq!(sop1_src_width(SOP1_OP_FLBIT_I32), 1);
    assert_eq!(sop1_src_width(SOP1_OP_FLBIT_I32_I64), 2);
    assert_eq!(sop1_src_width(SOP1_OP_BITREPLICATE_B64_B32), 1);

    assert!(sop2_is_64bit(SOP2_OP_BFE_U64));
    assert!(sop2_is_64bit(SOP2_OP_BFE_I64));
    assert_eq!(sop2_src_widths(SOP2_OP_BFE_U64), (2, 1));
    assert_eq!(sop2_src_widths(SOP2_OP_BFE_I64), (2, 1));

    for op in [
        SOP1_OP_FF0_I32_B32,
        SOP1_OP_FF0_I32_B64,
        SOP1_OP_FLBIT_I32,
        SOP1_OP_FLBIT_I32_I64,
        SOP1_OP_BITREPLICATE_B64_B32,
    ] {
        assert!(is_known_sop1(op));
    }
    assert!(is_known_sop2(SOP2_OP_BFE_U64));
    assert!(is_known_sop2(SOP2_OP_BFE_I64));

    for op in [
        VOP3_CVT_PKNORM_I16_F32,
        VOP3_CVT_PKNORM_U16_F32,
        VOP3_CVT_PK_U16_U32,
        VOP3_CVT_PK_I16_I32,
    ] {
        assert_eq!(vop_src_count(op), 2);
    }
}

#[test]
fn evaluates_s_bitreplicate_b64_b32() {
    for input in [0u32, 1, 0x8000_0000, 0x0001_8001, 0xA5A5_5A5A, u32::MAX] {
        let mut words = Vec::new();
        words.extend_from_slice(&sop1_mov_lit(4, input));
        words.push(sop1(SOP1_OP_BITREPLICATE_B64_B32, 6, SRC_SGPR4));
        words.push(vop1(VOP_MOV_B32, 0, 6));
        words.push(vop1(VOP_MOV_B32, 1, 7));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.extend_from_slice(&mubuf_store_dword(1, 4));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
        let lo = as_u32(stored(&stores, 0));
        let hi = as_u32(stored(&stores, 4));
        assert_eq!(
            u64::from(lo) | (u64::from(hi) << 32),
            bitreplicate_ref(input)
        );
    }
}

#[test]
fn evaluates_s_ff0_32_and_64() {
    for val in [0u32, 0x0000_00FF, 0x7FFF_FFFF, u32::MAX] {
        let mut words = Vec::new();
        words.extend_from_slice(&sop1_mov_lit(4, val));
        words.push(sop1(SOP1_OP_FF0_I32_B32, 5, SRC_SGPR4));
        words.push(vop1(VOP_MOV_B32, 0, 5));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
        assert_eq!(as_u32(stored(&stores, 0)), ff0_u32_ref(val));
    }

    for val in [
        0u64,
        0x0000_0000_FFFF_FFFF,
        0xFFFF_FFF0_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
        u64::MAX,
    ] {
        let (lo, hi) = split_u64_le(val);
        let mut words = Vec::new();
        words.extend_from_slice(&sop1_mov_lit(4, lo));
        words.extend_from_slice(&sop1_mov_lit(5, hi));
        words.push(sop1(SOP1_OP_FF0_I32_B64, 6, SRC_SGPR4));
        words.push(vop1(VOP_MOV_B32, 0, 6));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
        assert_eq!(as_u32(stored(&stores, 0)), ff0_u64_ref(val));
    }
}

#[test]
fn evaluates_s_flbit_i32_and_i64() {
    for val in [0i32, -1, 1, -2, 0x4000_0000, i32::MIN, i32::MAX] {
        let mut words = Vec::new();
        words.extend_from_slice(&sop1_mov_lit(4, val.cast_unsigned()));
        words.push(sop1(SOP1_OP_FLBIT_I32, 5, SRC_SGPR4));
        words.push(vop1(VOP_MOV_B32, 0, 5));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
        assert_eq!(as_u32(stored(&stores, 0)), flbit_i32_ref(val));
    }

    for val in [
        0i64,
        -1,
        1,
        -2,
        0x0000_0000_8000_0000,
        0x0000_0001_0000_0000,
        0x4000_0000_0000_0000,
        i64::MIN,
        i64::MAX,
    ] {
        let (lo, hi) = split_u64_le(val.cast_unsigned());
        let mut words = Vec::new();
        words.extend_from_slice(&sop1_mov_lit(4, lo));
        words.extend_from_slice(&sop1_mov_lit(5, hi));
        words.push(sop1(SOP1_OP_FLBIT_I32_I64, 6, SRC_SGPR4));
        words.push(vop1(VOP_MOV_B32, 0, 6));
        words.extend_from_slice(&mubuf_store_dword(0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
        assert_eq!(as_u32(stored(&stores, 0)), flbit_i64_ref(val));
    }
}

#[test]
fn evaluates_s_bfe_u64_and_i64_with_scc() {
    let input = 0x89AB_CDEF_1234_5678u64;
    let cases = [
        (
            28u32,
            12u32,
            0x0000_0000_0000_0EF1u64,
            0xFFFF_FFFF_FFFF_FEF1u64,
            1u32,
        ),
        (52, 12, 0x0000_0000_0000_089A, 0xFFFF_FFFF_FFFF_F89A, 1),
        (16, 0, 0, 0, 0),
        (48, 32, 0x0000_0000_0000_89AB, 0xFFFF_FFFF_FFFF_89AB, 1),
    ];
    for (offset, width, exp_u, exp_i, exp_scc) in cases {
        for (op, expected) in [(SOP2_OP_BFE_U64, exp_u), (SOP2_OP_BFE_I64, exp_i)] {
            let (lo, hi) = split_u64_le(input);
            let mut words = Vec::new();
            words.extend_from_slice(&sop1_mov_lit(4, lo));
            words.extend_from_slice(&sop1_mov_lit(5, hi));
            words.extend_from_slice(&sop1_mov_lit(6, (width << 16) | offset));
            words.push(sop2(op, 8, SRC_SGPR4, SRC_SGPR6));
            words.push(sop2(
                SOP2_OP_CSELECT_B32,
                10,
                SRC_INLINE_ONE,
                SRC_INLINE_ZERO,
            ));
            words.push(vop1(VOP_MOV_B32, 0, 8));
            words.push(vop1(VOP_MOV_B32, 1, 9));
            words.push(vop1(VOP_MOV_B32, 2, 10));
            words.extend_from_slice(&mubuf_store_dword(0, 0));
            words.extend_from_slice(&mubuf_store_dword(1, 4));
            words.extend_from_slice(&mubuf_store_dword(2, 8));
            words.push(sopp(SOPP_OP_ENDPGM, 0));
            let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
            let got = u64::from(as_u32(stored(&stores, 0)))
                | (u64::from(as_u32(stored(&stores, 4))) << 32);
            assert_eq!(got, expected);
            assert_eq!(as_u32(stored(&stores, 8)), exp_scc);
        }
    }
}

#[test]
fn evaluates_ds_float_min_max_atomics_and_rtn_variants() {
    let sentinel = 0xCAFE_BABEu32;
    for (op, expected_shared, expected_dst) in [
        (DS_MIN_F32, (-2.5_f32).to_bits(), sentinel),
        (DS_MAX_F32, 3.5_f32.to_bits(), sentinel),
        (DS_MIN_RTN_F32, (-2.5_f32).to_bits(), 1.0_f32.to_bits()),
        (DS_MAX_RTN_F32, 3.5_f32.to_bits(), 1.0_f32.to_bits()),
    ] {
        let seed_val = 1.0_f32.to_bits();
        let test_val = if matches!(op, DS_MIN_F32 | DS_MIN_RTN_F32) {
            (-2.5_f32).to_bits()
        } else {
            3.5_f32.to_bits()
        };
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 0));
        words.extend_from_slice(&vop1_mov_lit(1, seed_val));
        words.extend_from_slice(&vop1_mov_lit(2, test_val));
        words.extend_from_slice(&vop1_mov_lit(3, sentinel));
        words.extend_from_slice(&ds_enc(DS_MAX_F32, 3, 0, 1, 0));
        words.extend_from_slice(&ds_enc(op, 3, 0, 2, 0));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let (stores, shared) = eval_module_with_shared(&lift_compute(&words, WaveSize::Wave32));
        assert_eq!(shared.get(&0).copied(), Some(expected_shared));
        assert_eq!(as_u32(stored(&stores, 0)), expected_dst);
    }
}
