// SPDX-License-Identifier: MIT

use uvr_shader_core::WaveSize;

use crate::opcodes::{
    SOP2_OP_BFM_B32, SOP2_OP_CSELECT_B32, SOPP_OP_ENDPGM, VOP_MOV_B32, VOP3_BFM_B32,
    VOP3_CVT_PK_U8_F32, VOP3_LSHRREV_B16, VOP3_MAX3_F16, VOP3_MED3_F16, VOP3_MIN3_F16,
    VOP3_XAD_U32,
};
use crate::operand::SRC_LITERAL;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop2, sopp, vop1};
use crate::tests_ir_eval::{as_u32, eval_module, f32_to_f16, stored, vop1_mov_lit};

const VGPR0: u16 = 256;
const VGPR1: u16 = 257;
const VGPR2: u16 = 258;
const SRC_INLINE_POS_HALF: u16 = 240;
const SRC_INLINE_NEG_HALF: u16 = 241;

#[derive(Clone, Copy, Default)]
struct Vop3EncMods {
    opsel: u8,
    abs: u8,
    neg: u8,
    omod: u8,
    clamp: bool,
}

fn sop1_mov_lit(sdst: u8, lit: u32) -> [u32; 2] {
    [
        (0x17Du32 << 23) | (u32::from(sdst) << 16) | (0x03u32 << 8) | u32::from(SRC_LITERAL),
        lit,
    ]
}

fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17Eu32 << 23) | (u32::from(op) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

fn vop3_enc(op: u16, vdst: u8, src: [u16; 3], mods: Vop3EncMods) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(mods.clamp) << 15)
        | (u32::from(mods.opsel & 0xF) << 11)
        | (u32::from(mods.abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(mods.neg & 0x7) << 29)
        | (u32::from(mods.omod & 0x3) << 27)
        | (u32::from(src[2] & 0x1FF) << 18)
        | (u32::from(src[1] & 0x1FF) << 9)
        | u32::from(src[0] & 0x1FF);
    [w0, w1]
}

fn run_single_result(words: &[u32]) -> u32 {
    let stores = eval_module(&lift_compute(words, WaveSize::Wave32));
    as_u32(stored(&stores, 0))
}

#[test]
fn lifts_v_xad_u32_xor_and_wrapping_add() {
    for (a, b, c) in [
        (0x1234_5678u32, 0x0F0F_0F0F, 0x0000_0010),
        (0xFFFF_FFFF, 0x0000_0000, 1),
        (0xDEAD_BEEF, 0xCAFE_BABE, 0x8765_4321),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, a));
        words.extend_from_slice(&vop1_mov_lit(1, b));
        words.extend_from_slice(&vop1_mov_lit(2, c));
        words.extend_from_slice(&vop3_enc(
            VOP3_XAD_U32,
            3,
            [VGPR0, VGPR1, VGPR2],
            Vop3EncMods::default(),
        ));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), (a ^ b).wrapping_add(c));
    }
}

#[test]
fn lifts_v_cvt_pk_u8_f32_clamping_nan_lanes_and_modifiers() {
    let base = 0xAABB_CCDDu32;
    let cases = [
        (127.9f32, 0u32, 0u8, 0u8, 0xAABB_CC7Fu32),
        (255.0, 1, 0, 0, 0xAABB_FFDD),
        (300.0, 2, 0, 0, 0xAAFF_CCDD),
        (-5.0, 3, 0, 0, 0x00BB_CCDD),
        (f32::NAN, 1, 0, 0, 0xAABB_00DD),
        (f32::INFINITY, 0, 0, 0, 0xAABB_CCFF),
        (42.5, 5, 0, 0, 0xAABB_2ADD),
        (-42.0, 2, 1, 0, 0xAA2A_CCDD),
        (-64.0, 3, 0, 1, 0x40BB_CCDD),
    ];
    for (src0, lane, abs, neg, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, src0.to_bits()));
        words.extend_from_slice(&vop1_mov_lit(1, lane));
        words.extend_from_slice(&vop1_mov_lit(2, base));
        words.extend_from_slice(&vop3_enc(
            VOP3_CVT_PK_U8_F32,
            3,
            [VGPR0, VGPR1, VGPR2],
            Vop3EncMods {
                abs,
                neg,
                ..Vop3EncMods::default()
            },
        ));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), expected);
    }
}

#[test]
fn lifts_s_bfm_b32_without_clobbering_scc_and_v_bfm_b32() {
    for (width, offset) in [(0u32, 0u32), (8, 0), (8, 16), (31, 0), (32, 0), (33, 35)] {
        let expected = ((1u32 << (width & 31)).wrapping_sub(1)).wrapping_shl(offset & 31);

        let mut v_words = Vec::new();
        v_words.extend_from_slice(&vop1_mov_lit(0, width));
        v_words.extend_from_slice(&vop1_mov_lit(1, offset));
        v_words.extend_from_slice(&vop3_enc(
            VOP3_BFM_B32,
            2,
            [VGPR0, VGPR1, 0x80],
            Vop3EncMods::default(),
        ));
        v_words.extend_from_slice(&mubuf_store_dword(2, 0));
        v_words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&v_words), expected);

        let mut s_words = Vec::new();
        s_words.extend_from_slice(&sop1_mov_lit(4, width));
        s_words.extend_from_slice(&sop1_mov_lit(5, offset));
        s_words.push(sopc(6, 0x81, 0x81));
        s_words.push(sop2(SOP2_OP_BFM_B32, 6, 4, 5));
        s_words.extend_from_slice(&sop1_mov_lit(7, 0xAAAA_5555));
        s_words.extend_from_slice(&sop1_mov_lit(8, 0x1111_2222));
        s_words.push(sop2(SOP2_OP_CSELECT_B32, 9, 7, 8));
        s_words.push(vop1(VOP_MOV_B32, 2, 6));
        s_words.push(vop1(VOP_MOV_B32, 3, 9));
        s_words.extend_from_slice(&mubuf_store_dword(2, 0));
        s_words.extend_from_slice(&mubuf_store_dword(3, 4));
        s_words.push(sopp(SOPP_OP_ENDPGM, 0));
        let stores = eval_module(&lift_compute(&s_words, WaveSize::Wave32));
        assert_eq!(as_u32(stored(&stores, 0)), expected);
        assert_eq!(as_u32(stored(&stores, 4)), 0xAAAA_5555);
    }
}

#[test]
fn lifts_v_min3_f16_with_opsel_modifiers_and_half_preservation() {
    let half_pos = u32::from(f32_to_f16(0.5));
    let two_pos = u32::from(f32_to_f16(2.0));
    let neg_three = u32::from(f32_to_f16(-3.0));
    let quarter = u32::from(f32_to_f16(0.25));

    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, (two_pos << 16) | half_pos));
    words.extend_from_slice(&vop1_mov_lit(1, (neg_three << 16) | two_pos));
    words.extend_from_slice(&vop1_mov_lit(2, (quarter << 16) | two_pos));
    words.extend_from_slice(&vop1_mov_lit(3, 0xBEEF_CAFE));
    words.extend_from_slice(&vop3_enc(
        VOP3_MIN3_F16,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3EncMods {
            opsel: 0b1110,
            abs: 0b010,
            neg: 0,
            omod: 1,
            clamp: true,
        },
    ));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let expected_hi = u32::from(f32_to_f16(0.5));
    assert_eq!(run_single_result(&words), (expected_hi << 16) | 0xCAFE);
}

#[test]
fn lifts_v_min3_f16_inline_float_with_low_and_high_opsel() {
    let half = u32::from(f32_to_f16(0.5));
    let one = u32::from(f32_to_f16(1.0));
    let two = u32::from(f32_to_f16(2.0));

    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, (one << 16) | half));
    words.extend_from_slice(&vop1_mov_lit(1, (two << 16) | one));
    words.extend_from_slice(&vop1_mov_lit(2, 0xDEAD_BEEF));
    words.extend_from_slice(&vop3_enc(
        VOP3_MIN3_F16,
        2,
        [SRC_INLINE_POS_HALF, VGPR0, VGPR1],
        Vop3EncMods {
            opsel: 0b0010,
            ..Vop3EncMods::default()
        },
    ));
    words.extend_from_slice(&vop1_mov_lit(3, 0xCAFE_BABE));
    words.extend_from_slice(&vop3_enc(
        VOP3_MIN3_F16,
        3,
        [SRC_INLINE_POS_HALF, VGPR0, VGPR1],
        Vop3EncMods {
            opsel: 0b0001,
            ..Vop3EncMods::default()
        },
    ));
    words.extend_from_slice(&vop1_mov_lit(4, 0x1234_5678));
    words.extend_from_slice(&vop3_enc(
        VOP3_MIN3_F16,
        4,
        [SRC_INLINE_NEG_HALF, VGPR0, VGPR1],
        Vop3EncMods {
            opsel: 0b1001,
            ..Vop3EncMods::default()
        },
    ));
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.extend_from_slice(&mubuf_store_dword(3, 4));
    words.extend_from_slice(&mubuf_store_dword(4, 8));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
    assert_eq!(as_u32(stored(&stores, 0)), 0xDEAD_0000 | half);
    assert_eq!(as_u32(stored(&stores, 4)), 0xCAFE_0000);
    assert_eq!(as_u32(stored(&stores, 8)), 0x0000_5678);
}

#[test]
fn lifts_v_lshrrev_b16_with_opsel_and_half_preservation() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, (0x0014u32 << 16) | 0x0002));
    words.extend_from_slice(&vop1_mov_lit(1, (0xF0A0u32 << 16) | 0x8420));
    words.extend_from_slice(&vop1_mov_lit(2, 0x1234_5678));
    words.extend_from_slice(&vop3_enc(
        VOP3_LSHRREV_B16,
        2,
        [VGPR0, VGPR1, 0x80],
        Vop3EncMods {
            opsel: 0b0011,
            ..Vop3EncMods::default()
        },
    ));
    words.extend_from_slice(&vop1_mov_lit(3, 0xABCD_EF01));
    words.extend_from_slice(&vop3_enc(
        VOP3_LSHRREV_B16,
        3,
        [VGPR0, VGPR1, 0x80],
        Vop3EncMods {
            opsel: 0b1000,
            ..Vop3EncMods::default()
        },
    ));
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.extend_from_slice(&mubuf_store_dword(3, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
    assert_eq!(as_u32(stored(&stores, 0)), 0x1234_0F0A);
    assert_eq!(as_u32(stored(&stores, 4)), ((0x8420 >> 2) << 16) | 0xEF01);
}

#[test]
fn lifts_v_max3_f16_with_opsel_modifiers_inline_floats_and_half_preservation() {
    let quarter = u32::from(f32_to_f16(0.25));
    let neg_four = u32::from(f32_to_f16(-4.0));
    let half_pos = u32::from(f32_to_f16(0.5));
    let two_pos = u32::from(f32_to_f16(2.0));

    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, (two_pos << 16) | quarter));
    words.extend_from_slice(&vop1_mov_lit(1, (neg_four << 16) | half_pos));
    words.extend_from_slice(&vop1_mov_lit(2, (half_pos << 16) | two_pos));
    words.extend_from_slice(&vop1_mov_lit(3, 0xBEEF_CAFE));
    words.extend_from_slice(&vop3_enc(
        VOP3_MAX3_F16,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3EncMods {
            opsel: 0b1110,
            abs: 0b010,
            neg: 0,
            omod: 3,
            clamp: false,
        },
    ));
    words.extend_from_slice(&vop1_mov_lit(4, 0x1234_5678));
    words.extend_from_slice(&vop3_enc(
        VOP3_MAX3_F16,
        4,
        [SRC_INLINE_POS_HALF, VGPR0, VGPR1],
        Vop3EncMods {
            opsel: 0b0000,
            abs: 0,
            neg: 0b010,
            omod: 1,
            clamp: true,
        },
    ));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.extend_from_slice(&mubuf_store_dword(4, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let stores = eval_module(&lift_compute(&words, WaveSize::Wave32));
    let expected_hi = u32::from(f32_to_f16(2.0));
    let expected_lo = u32::from(f32_to_f16(1.0));
    assert_eq!(as_u32(stored(&stores, 0)), (expected_hi << 16) | 0xCAFE);
    assert_eq!(as_u32(stored(&stores, 4)), 0x1234_0000 | expected_lo);
}

#[test]
fn lifts_v_med3_f16_across_orderings_with_opsel_modifiers_and_half_preservation() {
    let vals = [-2.0f32, 0.25, 3.0];
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for [i, j, k] in perms {
        let a = u32::from(f32_to_f16(vals[i]));
        let b = u32::from(f32_to_f16(vals[j]));
        let c = u32::from(f32_to_f16(vals[k]));
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, (a << 16) | 0x7C00));
        words.extend_from_slice(&vop1_mov_lit(1, (0x7C00 << 16) | b));
        words.extend_from_slice(&vop1_mov_lit(2, (c << 16) | 0x7C00));
        words.extend_from_slice(&vop1_mov_lit(3, 0xABCD_EF01));
        words.extend_from_slice(&vop3_enc(
            VOP3_MED3_F16,
            3,
            [VGPR0, VGPR1, VGPR2],
            Vop3EncMods {
                opsel: 0b0101,
                abs: 0,
                neg: 0,
                omod: 0,
                clamp: false,
            },
        ));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(
            run_single_result(&words),
            0xABCD_0000 | u32::from(f32_to_f16(0.25))
        );
    }

    let neg_half = u32::from(f32_to_f16(-0.5));
    let four = u32::from(f32_to_f16(4.0));
    let quarter = u32::from(f32_to_f16(0.25));
    let mut mod_words = Vec::new();
    mod_words.extend_from_slice(&vop1_mov_lit(0, (neg_half << 16) | four));
    mod_words.extend_from_slice(&vop1_mov_lit(1, (four << 16) | quarter));
    mod_words.extend_from_slice(&vop1_mov_lit(2, (four << 16) | quarter));
    mod_words.extend_from_slice(&vop1_mov_lit(3, 0x5555_AAAA));
    mod_words.extend_from_slice(&vop3_enc(
        VOP3_MED3_F16,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3EncMods {
            opsel: 0b1101,
            abs: 0b001,
            neg: 0,
            omod: 2,
            clamp: true,
        },
    ));
    mod_words.extend_from_slice(&mubuf_store_dword(3, 0));
    mod_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(
        run_single_result(&mod_words),
        (u32::from(f32_to_f16(1.0)) << 16) | 0xAAAA
    );
}

#[test]
fn lifts_v_med3_f16_with_nan_in_each_source_position() {
    let qnan = 0x7E00u32;
    let one = u32::from(f32_to_f16(1.0));
    let two = u32::from(f32_to_f16(2.0));
    for [a, b, c] in [[qnan, one, two], [one, qnan, two], [one, two, qnan]] {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, a));
        words.extend_from_slice(&vop1_mov_lit(1, b));
        words.extend_from_slice(&vop1_mov_lit(2, c));
        words.extend_from_slice(&vop1_mov_lit(3, 0xCAFE_0000));
        words.extend_from_slice(&vop3_enc(
            VOP3_MED3_F16,
            3,
            [VGPR0, VGPR1, VGPR2],
            Vop3EncMods::default(),
        ));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), 0xCAFE_0000 | one);
    }
}
