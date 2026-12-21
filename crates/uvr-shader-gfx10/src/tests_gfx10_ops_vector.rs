// SPDX-License-Identifier: MIT

use uvr_shader_core::WaveSize;

use crate::opcodes::{
    SOPP_OP_ENDPGM, VOP3_CVT_PK_I16_I32, VOP3_CVT_PK_U16_U32, VOP3_CVT_PKNORM_I16_F32,
    VOP3_CVT_PKNORM_U16_F32, VOP3_LERP_U8, VOP3_MAX3_I16, VOP3_MAX3_U16, VOP3_MED3_I16,
    VOP3_MED3_U16, VOP3_MIN3_I16, VOP3_MIN3_U16, VOP3_SAD_HI_U8, VOP3_SAD_U8, VOP3_SAD_U16,
    VOP3_SAD_U32, VOP3P_DOT2_F32_F16, VOP3P_DOT4_I32_I8, VOP3P_DOT4_U32_U8,
};
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sopp};
use crate::tests_ir_eval::{as_f32, as_u32, eval_module, f32_to_f16, stored, vop1_mov_lit};

const VGPR0: u16 = 256;
const VGPR1: u16 = 257;
const VGPR2: u16 = 258;
const SRC_INLINE_F16_ONE: u16 = 242;

fn vop3_enc(op: u16, vdst: u8, src: [u16; 3], opsel: u8, clamp: bool) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(opsel & 0xF) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(src[2] & 0x1FF) << 18)
        | (u32::from(src[1] & 0x1FF) << 9)
        | u32::from(src[0] & 0x1FF);
    [w0, w1]
}

#[derive(Clone, Copy)]
struct Vop3pMods {
    clamp: bool,
    opsel: u8,
    opsel_hi: u8,
    neg: u8,
    neg_hi: u8,
}

fn vop3p_enc(op: u8, vdst: u8, src: [u16; 3], mods: Vop3pMods) -> [u32; 2] {
    let w0 = (0x33u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(mods.clamp) << 15)
        | (u32::from((mods.opsel_hi >> 2) & 1) << 14)
        | (u32::from(mods.opsel & 0x7) << 11)
        | (u32::from(mods.neg_hi & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(mods.neg & 0x7) << 29)
        | (u32::from(mods.opsel_hi & 0x3) << 27)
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
fn evaluates_v_lerp_u8() {
    let a = 0xFF80_0100u32;
    let b = 0xFF40_0204u32;
    let c = 0x0101_0100u32;
    let mut expected = 0u32;
    for lane in 0..4u32 {
        let ba = (a >> (lane * 8)) & 0xFF;
        let bb = (b >> (lane * 8)) & 0xFF;
        let bc = (c >> (lane * 8)) & 1;
        expected |= ((ba + bb + bc) >> 1) << (lane * 8);
    }
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, a));
    words.extend_from_slice(&vop1_mov_lit(1, b));
    words.extend_from_slice(&vop1_mov_lit(2, c));
    words.extend_from_slice(&vop3_enc(VOP3_LERP_U8, 3, [VGPR0, VGPR1, VGPR2], 0, false));
    words.extend_from_slice(&mubuf_store_dword(3, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(run_single_result(&words), expected);
}

#[test]
fn evaluates_all_v_sad_ops_and_overflow_clamp() {
    let a = 0x010A_0304u32;
    let b = 0x0403_0201u32;
    let cases = [
        (VOP3_SAD_U8, 100u32, false, 100 + 3 + 7 + 1 + 3),
        (VOP3_SAD_HI_U8, 100, false, 100 + (14 << 16)),
        (
            VOP3_SAD_U16,
            100,
            false,
            100 + (0x0403 - 0x010A) + (0x0304 - 0x0201),
        ),
        (VOP3_SAD_U32, 100, false, 100 + (b - a)),
        (VOP3_SAD_U8, u32::MAX - 5, true, u32::MAX),
        (VOP3_SAD_U8, u32::MAX - 5, false, 8),
        (VOP3_SAD_HI_U8, u32::MAX - 10, true, u32::MAX),
        (VOP3_SAD_U16, u32::MAX - 10, true, u32::MAX),
        (VOP3_SAD_U32, u32::MAX - 10, true, u32::MAX),
    ];
    for (op, acc, clamp, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, a));
        words.extend_from_slice(&vop1_mov_lit(1, b));
        words.extend_from_slice(&vop1_mov_lit(2, acc));
        words.extend_from_slice(&vop3_enc(op, 3, [VGPR0, VGPR1, VGPR2], 0, clamp));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), expected);
    }
}

#[test]
fn evaluates_v_cvt_pk_int16_and_pknorm_saturation_nan_and_rounding() {
    let cases_int = [
        (VOP3_CVT_PK_U16_U32, 0x0001_0000u32, 42u32, 0x002A_FFFFu32),
        (
            VOP3_CVT_PK_I16_I32,
            (-40_000i32).cast_unsigned(),
            40_000i32.cast_unsigned(),
            0x7FFF_8000,
        ),
        (
            VOP3_CVT_PK_I16_I32,
            (-123i32).cast_unsigned(),
            456i32.cast_unsigned(),
            0x01C8_FF85,
        ),
    ];
    for (op, s0, s1, expected) in cases_int {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, s0));
        words.extend_from_slice(&vop1_mov_lit(1, s1));
        words.extend_from_slice(&vop3_enc(op, 2, [VGPR0, VGPR1, 0x80], 0, false));
        words.extend_from_slice(&mubuf_store_dword(2, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), expected);
    }

    let cases_norm = [
        (VOP3_CVT_PKNORM_U16_F32, -2.0_f32, 2.0_f32, 0xFFFF_0000u32),
        (VOP3_CVT_PKNORM_U16_F32, f32::NAN, 0.5_f32, 0x8000_0000u32),
        (VOP3_CVT_PKNORM_I16_F32, -2.0_f32, 2.0_f32, 0x7FFF_8001u32),
        (VOP3_CVT_PKNORM_I16_F32, f32::NAN, -0.5_f32, 0xC000_0000u32),
    ];
    for (op, s0, s1, expected) in cases_norm {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, s0.to_bits()));
        words.extend_from_slice(&vop1_mov_lit(1, s1.to_bits()));
        words.extend_from_slice(&vop3_enc(op, 2, [VGPR0, VGPR1, 0x80], 0, false));
        words.extend_from_slice(&mubuf_store_dword(2, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), expected);
    }
}

#[test]
fn evaluates_int16_min3_max3_med3_including_high_half_dst() {
    let v0 = 0xFFFF_0003u32;
    let v1 = 0x0002_FFFEu32;
    let v2 = 0x0001_0004u32;
    let initial = 0xABCD_1234u32;
    let cases = [
        (VOP3_MIN3_I16, 0b0000u8, 0xABCD_FFFEu32),
        (VOP3_MIN3_U16, 0b0000, 0xABCD_0003),
        (VOP3_MAX3_I16, 0b0000, 0xABCD_0004),
        (VOP3_MAX3_U16, 0b0000, 0xABCD_FFFE),
        (VOP3_MED3_I16, 0b0000, 0xABCD_0003),
        (VOP3_MED3_U16, 0b0000, 0xABCD_0004),
        (VOP3_MIN3_I16, 0b1111, 0xFFFF_1234),
        (VOP3_MAX3_I16, 0b1111, 0x0002_1234),
        (VOP3_MED3_I16, 0b1111, 0x0001_1234),
        (VOP3_MIN3_U16, 0b1111, 0x0001_1234),
        (VOP3_MAX3_U16, 0b1111, 0xFFFF_1234),
        (VOP3_MED3_U16, 0b1111, 0x0002_1234),
    ];
    for (op, opsel, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, v0));
        words.extend_from_slice(&vop1_mov_lit(1, v1));
        words.extend_from_slice(&vop1_mov_lit(2, v2));
        words.extend_from_slice(&vop1_mov_lit(3, initial));
        words.extend_from_slice(&vop3_enc(op, 3, [VGPR0, VGPR1, VGPR2], opsel, false));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert_eq!(run_single_result(&words), expected);
    }
}

#[test]
fn evaluates_v_dot4_int8_normal_and_overflow_clamp() {
    let a_i8 = u32::from_le_bytes([(-2i8).cast_unsigned(), 3, (-4i8).cast_unsigned(), 5]);
    let b_i8 = u32::from_le_bytes([6, (-7i8).cast_unsigned(), 8, 9]);
    let acc_i = 100i32;
    let exp_i = (-2 * 6) + (3 * -7) + (-4 * 8) + (5 * 9) + acc_i;
    let mut words_i = Vec::new();
    words_i.extend_from_slice(&vop1_mov_lit(0, a_i8));
    words_i.extend_from_slice(&vop1_mov_lit(1, b_i8));
    words_i.extend_from_slice(&vop1_mov_lit(2, acc_i.cast_unsigned()));
    words_i.extend_from_slice(&vop3p_enc(
        VOP3P_DOT4_I32_I8,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3pMods {
            clamp: false,
            opsel: 0,
            opsel_hi: 0b111,
            neg: 0,
            neg_hi: 0,
        },
    ));
    words_i.extend_from_slice(&mubuf_store_dword(3, 0));
    words_i.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(run_single_result(&words_i), exp_i.cast_unsigned());

    let max_i8 = u32::from_le_bytes([127; 4]);
    let mut clamp_i = Vec::new();
    clamp_i.extend_from_slice(&vop1_mov_lit(0, max_i8));
    clamp_i.extend_from_slice(&vop1_mov_lit(1, max_i8));
    clamp_i.extend_from_slice(&vop1_mov_lit(2, (i32::MAX - 10).cast_unsigned()));
    clamp_i.extend_from_slice(&vop3p_enc(
        VOP3P_DOT4_I32_I8,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3pMods {
            clamp: true,
            opsel: 0,
            opsel_hi: 0b111,
            neg: 0,
            neg_hi: 0,
        },
    ));
    clamp_i.extend_from_slice(&mubuf_store_dword(3, 0));
    clamp_i.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(run_single_result(&clamp_i), i32::MAX.cast_unsigned());

    let mut clamp_u = Vec::new();
    clamp_u.extend_from_slice(&vop1_mov_lit(0, u32::MAX));
    clamp_u.extend_from_slice(&vop1_mov_lit(1, u32::MAX));
    clamp_u.extend_from_slice(&vop1_mov_lit(2, u32::MAX - 10));
    clamp_u.extend_from_slice(&vop3p_enc(
        VOP3P_DOT4_U32_U8,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3pMods {
            clamp: true,
            opsel: 0,
            opsel_hi: 0b111,
            neg: 0,
            neg_hi: 0,
        },
    ));
    clamp_u.extend_from_slice(&mubuf_store_dword(3, 0));
    clamp_u.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(run_single_result(&clamp_u), u32::MAX);
}

#[test]
fn evaluates_v_dot2_f32_f16_inline_const_and_neg_hi() {
    let pair = (u32::from(f32_to_f16(2.0)) << 16) | u32::from(f32_to_f16(3.0));
    let mut inline_words = Vec::new();
    inline_words.extend_from_slice(&vop1_mov_lit(1, pair));
    inline_words.extend_from_slice(&vop1_mov_lit(2, 0.5_f32.to_bits()));
    inline_words.extend_from_slice(&vop3p_enc(
        VOP3P_DOT2_F32_F16,
        3,
        [SRC_INLINE_F16_ONE, VGPR1, VGPR2],
        Vop3pMods {
            clamp: false,
            opsel: 0,
            opsel_hi: 0b010,
            neg: 0,
            neg_hi: 0,
        },
    ));
    inline_words.extend_from_slice(&mubuf_store_dword(3, 0));
    inline_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(as_f32(u64::from(run_single_result(&inline_words))), 5.5);

    let mut neg_hi_words = Vec::new();
    neg_hi_words.extend_from_slice(&vop1_mov_lit(0, pair));
    neg_hi_words.extend_from_slice(&vop1_mov_lit(1, pair));
    neg_hi_words.extend_from_slice(&vop1_mov_lit(2, (-2.5_f32).to_bits()));
    neg_hi_words.extend_from_slice(&vop3p_enc(
        VOP3P_DOT2_F32_F16,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3pMods {
            clamp: false,
            opsel: 0,
            opsel_hi: 0b011,
            neg: 0b000,
            neg_hi: 0b101,
        },
    ));
    neg_hi_words.extend_from_slice(&mubuf_store_dword(3, 0));
    neg_hi_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(as_f32(u64::from(run_single_result(&neg_hi_words))), 7.5);

    let mut clamp_words = Vec::new();
    clamp_words.extend_from_slice(&vop1_mov_lit(0, pair));
    clamp_words.extend_from_slice(&vop1_mov_lit(1, pair));
    clamp_words.extend_from_slice(&vop1_mov_lit(2, 0.25_f32.to_bits()));
    clamp_words.extend_from_slice(&vop3p_enc(
        VOP3P_DOT2_F32_F16,
        3,
        [VGPR0, VGPR1, VGPR2],
        Vop3pMods {
            clamp: true,
            opsel: 0,
            opsel_hi: 0b011,
            neg: 0,
            neg_hi: 0,
        },
    ));
    clamp_words.extend_from_slice(&mubuf_store_dword(3, 0));
    clamp_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(as_f32(u64::from(run_single_result(&clamp_words))), 1.0);
}
