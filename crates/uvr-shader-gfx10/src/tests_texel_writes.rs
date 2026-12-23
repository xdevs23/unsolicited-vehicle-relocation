// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrOp, IrType, ScalarType, ShaderStage, WaveSize, verify_module};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP_AND_B32, VOP_ASHRREV_I32,
    VOP_CVT_F16_F32, VOP_CVT_I32_F32, VOP_CVT_PKRTZ_F16_F32, VOP_CVT_U32_F32, VOP_LSHLREV_B32,
    VOP_LSHRREV_B32, VOP_MAX_I32, VOP_MAX_U32, VOP_MIN_I32, VOP_MIN_U32, VOP_MOV_B32, VOP_MUL_F32,
    VOP_NOT_B32, VOP_OR_B32, VOP_SUB_NC_U32, VOP_XOR_B32, VOP3_BFE_U32, VOP3_LSHL_OR_B32,
    VOP3_MIN3_U16,
};
use crate::tests_exec_waterfall::{lift_compute, sop1, sopp, vop1};
use crate::tests_image_dim::mimg;
use crate::tests_image_run::ImageShaderRun;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_mimg_operands::with_d16;
use crate::tests_vop3_ops::vop3;

pub(super) const DIM_2D: u8 = 1;
const OP_STORE: u8 = 0x08;
pub(super) const VALUE: u8 = 8;
const VCC: u8 = 106;
const VOPC_GT_U32: u16 = 0xC4;
pub(super) const V2: u16 = 256 + 2;
pub(super) const V3: u16 = 256 + 3;

pub(super) const fn inline(value: u16) -> u16 {
    128 + value
}

fn define(op: u16, src: [u16; 3]) -> Vec<u32> {
    vop3(op, VALUE, src, 0, 0).to_vec()
}

fn with_literal(op: u16, bits: u32) -> Vec<u32> {
    let mut words = vop1_mov_lit(4, bits).to_vec();
    words.extend(define(op, [256 + 4, V2, 0]));
    words
}

pub(super) fn stored_scalar(producer: &[u32], store: [u32; 2]) -> ScalarType {
    let mut words = producer.to_vec();
    words.extend(store);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_compute(&words, WaveSize::Wave32);
    assert_eq!(verify_module(&module), Ok(()));
    let instructions = || module.blocks.iter().flat_map(|block| &block.instructions);
    let stored = instructions().find_map(|inst| match inst.op {
        IrOp::ImageStore { value, .. } => Some(value),
        _ => None,
    });
    let ty = instructions()
        .find(|inst| inst.result.is_some() && inst.result == stored)
        .map(|inst| inst.result_type);
    let Some(IrType::Vector { lanes: 4, scalar }) = ty else {
        panic!("expected a four-lane image store, got {ty:?}");
    };
    scalar
}

pub(super) fn mubuf_load_dword(vdata: u8) -> [u32; 2] {
    [
        (0x38 << 26) | (0x0C << 18),
        (128 << 24) | (u32::from(vdata) << 8),
    ]
}

pub(super) fn store_dword() -> [u32; 2] {
    mimg(OP_STORE, 0x1, DIM_2D, VALUE, 0, 0, 0)
}

#[test]
fn integer_producers_type_the_stored_image() {
    for (name, producer, expected) in [
        (
            "packed fields",
            define(VOP3_LSHL_OR_B32, [V2, inline(8), V3]),
            ScalarType::U32,
        ),
        (
            "masked field",
            with_literal(VOP_AND_B32, 0x1FF),
            ScalarType::U32,
        ),
        (
            "integer sum",
            define(VOP_ADD_NC_U32, [V2, inline(1), 0]),
            ScalarType::U32,
        ),
        (
            "unsigned conversion",
            vec![vop1(VOP_CVT_U32_F32, VALUE, V2)],
            ScalarType::U32,
        ),
        (
            "signed conversion",
            vec![vop1(VOP_CVT_I32_F32, VALUE, V2)],
            ScalarType::I32,
        ),
        (
            "small integer constant",
            vec![vop1(VOP_MOV_B32, VALUE, inline(1))],
            ScalarType::U32,
        ),
        (
            "f32tof16 non-d16",
            vec![vop1(VOP_CVT_F16_F32, VALUE, V2)],
            ScalarType::U32,
        ),
        (
            "packed f16x2 non-d16",
            define(VOP_CVT_PKRTZ_F16_F32, [V2, V3, 0]),
            ScalarType::U32,
        ),
    ] {
        assert_eq!(stored_scalar(&producer, store_dword()), expected, "{name}");
    }
}

#[test]
fn float_and_untyped_producers_keep_the_stored_image_float() {
    let mut scaled_exponent = vop3(VOP_LSHLREV_B32, 5, [inline(23), V2, 0], 0, 0).to_vec();
    scaled_exponent.extend(define(VOP_ADD_NC_U32, [256 + 5, V3, 0]));
    for (name, producer) in [
        ("product", define(VOP_MUL_F32, [V2, V3, 0])),
        (
            "unit constant",
            vop1_mov_lit(VALUE, 1.0f32.to_bits()).to_vec(),
        ),
        ("zero constant", vec![vop1(VOP_MOV_B32, VALUE, inline(0))]),
        ("untyped memory", mubuf_load_dword(VALUE).to_vec()),
        ("absolute value", with_literal(VOP_AND_B32, 0x7FFF_FFFF)),
        ("negation", with_literal(VOP_XOR_B32, 0x8000_0000)),
        (
            "random mantissa under a unit exponent",
            with_literal(VOP_OR_B32, 1.0f32.to_bits()),
        ),
        ("scaled exponent", scaled_exponent),
    ] {
        assert_eq!(
            stored_scalar(&producer, store_dword()),
            ScalarType::F32,
            "{name}"
        );
    }
}

#[test]
fn stores_ignore_register_contents_replaced_under_their_own_predicate() {
    let mut producer = define(VOP_MUL_F32, [V2, V3, 0]);
    producer.extend(vop3(VOPC_GT_U32, VCC, [inline(12), 256, 0], 0, 0));
    producer.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 10, VCC));
    producer.push(vop1(VOP_MOV_B32, VALUE, inline(1)));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::U32);
}

#[test]
fn a_float_channel_keeps_the_whole_stored_image_float() {
    let mut producer = define(VOP_LSHRREV_B32, [inline(4), V2, 0]);
    producer.extend(vop3(VOP_MUL_F32, VALUE + 1, [V2, V3, 0], 0, 0));
    let two_channels = mimg(OP_STORE, 0x3, DIM_2D, VALUE, 0, 0, 0);
    assert_eq!(stored_scalar(&producer, two_channels), ScalarType::F32);
}

#[test]
fn d16_stores_read_integer_lanes_from_packed_registers() {
    let store = with_d16(mimg(OP_STORE, 0x3, DIM_2D, VALUE, 0, 0, 0));
    let packed_minimum = define(VOP3_MIN3_U16, [V2, V3, V3]);
    assert_eq!(stored_scalar(&packed_minimum, store), ScalarType::U16);
    let untyped = mubuf_load_dword(VALUE);
    assert_eq!(stored_scalar(&untyped, store), ScalarType::F16);

    let mut image = define(VOP3_LSHL_OR_B32, [V2, inline(16), V3]);
    image.extend(define(VOP_ADD_NC_U32, [256 + 8, inline(1), 0]));
    image.extend(store);
    let vgprs = [(0, 0), (1, 0), (2, 0xFFFE), (3, 0x0003)];
    let run = ImageShaderRun::new(ShaderStage::Compute, &vgprs, &image, &[]);
    let &IrOp::ImageStore { value, .. } = run.image_op() else {
        panic!("expected an image store");
    };
    assert_eq!(run.lanes(value), [0x0004, 0xFFFE, 0, 0]);
}

#[test]
fn float_bit_idioms_on_stores_stay_float() {
    let mut load_pair = mubuf_load_dword(5).to_vec();
    load_pair.extend(mubuf_load_dword(6));
    let with_pair = |op: u16| {
        let mut w = load_pair.clone();
        w.extend(define(op, [256 + 5, 256 + 6, 0]));
        w
    };
    let mut fast_sqrt = mubuf_load_dword(5).to_vec();
    fast_sqrt.extend(vop3(VOP_ASHRREV_I32, 6, [inline(1), 256 + 5, 0], 0, 0));
    fast_sqrt.extend(vop1_mov_lit(4, 0x1FBD_1DF5));
    fast_sqrt.extend(define(VOP_ADD_NC_U32, [256 + 4, 256 + 6, 0]));
    let mut fast_rcp = mubuf_load_dword(5).to_vec();
    fast_rcp.extend(vop1_mov_lit(4, 0x7EF3_11C7));
    fast_rcp.extend(define(VOP_SUB_NC_U32, [256 + 4, 256 + 5, 0]));
    let mut float_add = vop3(VOP_MUL_F32, 5, [V2, V3, 0], 0, 0).to_vec();
    float_add.extend(define(VOP_ADD_NC_U32, [256 + 5, inline(1), 0]));
    for (name, producer) in [
        ("umin untyped", with_pair(VOP_MIN_U32)),
        ("umax untyped", with_pair(VOP_MAX_U32)),
        ("smin untyped", with_pair(VOP_MIN_I32)),
        ("smax untyped", with_pair(VOP_MAX_I32)),
        ("fast sqrt", fast_sqrt),
        ("fast rcp", fast_rcp),
        ("add on float bits", float_add),
    ] {
        assert_eq!(
            stored_scalar(&producer, store_dword()),
            ScalarType::F32,
            "{name}"
        );
    }
    let d16_store = with_d16(mimg(OP_STORE, 0x3, DIM_2D, VALUE, 0, 0, 0));
    let d16_with_lit = |op: u16, bits: u32| {
        let mut w = mubuf_load_dword(5).to_vec();
        w.extend(vop1_mov_lit(4, bits));
        w.extend(define(op, [256 + 4, 256 + 5, 0]));
        w
    };
    let d16_bfe = |off: u16, cnt: u16| {
        let mut w = mubuf_load_dword(5).to_vec();
        w.extend(define(VOP3_BFE_U32, [256 + 5, inline(off), inline(cnt)]));
        w
    };
    let d16_ashr = |amt: u16| {
        let mut w = mubuf_load_dword(5).to_vec();
        w.extend(define(VOP_ASHRREV_I32, [inline(amt), 256 + 5, 0]));
        w
    };
    for (name, producer) in [
        ("d16 half mantissa", d16_with_lit(VOP_AND_B32, 0x3FF)),
        ("d16 half sign bfe", d16_bfe(15, 1)),
        ("d16 half mantissa bfe", d16_bfe(0, 10)),
        ("d16 half unit or", d16_with_lit(VOP_OR_B32, 0x3C00)),
        ("d16 ashr 15", d16_ashr(15)),
        ("d16 ashr 31", d16_ashr(31)),
        ("d16 packed xor", d16_with_lit(VOP_XOR_B32, 0x8000_8000)),
        ("d16 f32tof16", vec![vop1(VOP_CVT_F16_F32, VALUE, V2)]),
        ("d16 pkrtz", define(VOP_CVT_PKRTZ_F16_F32, [V2, V3, 0])),
    ] {
        assert_eq!(
            stored_scalar(&producer, d16_store),
            ScalarType::F16,
            "{name}"
        );
    }
}

#[test]
fn constant_folding_handles_diamond_and_deep_chains_without_blowup() {
    let mut diamond = vec![vop1(VOP_MOV_B32, 9, inline(7))];
    for _ in 0..40 {
        diamond.extend(vop3(VOP_AND_B32, 9, [256 + 9, 256 + 9, 0], 0, 0));
    }
    diamond.extend(define(VOP_AND_B32, [256 + 9, V2, 0]));
    assert_eq!(stored_scalar(&diamond, store_dword()), ScalarType::U32);

    let mut deep = vec![vop1(VOP_MOV_B32, 9, inline(7))];
    for _ in 0..120_000 {
        deep.push(vop1(VOP_NOT_B32, 9, 256 + 9));
    }
    deep.extend(define(VOP_AND_B32, [256 + 9, V2, 0]));
    assert_eq!(stored_scalar(&deep, store_dword()), ScalarType::U32);
}
