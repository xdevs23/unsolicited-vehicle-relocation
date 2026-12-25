// SPDX-License-Identifier: MIT

#[path = "tests_texel_gather.rs"]
mod gather;

use uvr_shader_core::{
    IrModule, IrOp, IrType, ResourceRef, ScalarType, ShaderStage, WaveSize, verify_module,
};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_MOV_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC1,
    SOPP_OP_ENDPGM, VOP_ADD_F32, VOP_ADD_NC_U32, VOP_AND_B32, VOP_ASHRREV_I32, VOP_CVT_F16_F32,
    VOP_CVT_F32_F16, VOP_CVT_F32_I32, VOP_CVT_F32_U32, VOP_FFBL_B32, VOP_LSHLREV_B32,
    VOP_LSHRREV_B32, VOP_MAX_F32, VOP_MAX_I32, VOP_MAX_U32, VOP_MIN_I32, VOP_MIN_U32, VOP_MOV_B32,
    VOP_MUL_F32, VOP_OR_B32, VOP_SUB_NC_U32, VOP_XOR_B32, VOP3_BFE_I32, VOP3_BFE_U32, VOP3_FMA_F32,
    VOP3_MIN3_I16, VOP3_MUL_LO_U32, VOP3_WRITELANE_B32,
};
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sopp, vop1};
use crate::tests_image_dim::{lift_words, mimg};
use crate::tests_image_run::{INTEGER_TEXEL, ImageShaderRun, halves};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_mimg_operands::with_d16;
use crate::tests_vop3_ops::vop3;

const DIM_2D: u8 = 1;
const OP_LOAD: u8 = 0x00;
const OP_STORE: u8 = 0x08;
const OP_ATOMIC_SMIN: u8 = 0x14;
const OP_ATOMIC_UMAX: u8 = 0x17;
const OP_ATOMIC_OR: u8 = 0x19;
const OP_SAMPLE_LZ: u8 = 0x27;

const TEXEL: u16 = 256 + 8;
const FLOAT: u16 = 256 + 2;
const RESULT: u8 = 20;
const VCC: u8 = 106;
const EXEC: u8 = 126;
const SAVED_EXEC: u8 = 10;
const VOPC_LT_I32: u16 = 0x81;
const VOPC_GT_I32: u16 = 0x84;
const VOPC_LT_U32: u16 = 0xC1;
const VOPC_EQ_U32: u16 = 0xC2;
const VOPC_GT_U32: u16 = 0xC4;
const VOPC_CNDMASK: u16 = 0x101;

const fn inline(value: u16) -> u16 {
    128 + value
}

fn load(srsrc: u8) -> [u32; 2] {
    mimg(OP_LOAD, 0x1, DIM_2D, 8, 0, srsrc, 0)
}

fn unary(op: u16) -> Vec<u32> {
    vec![vop1(op, RESULT, TEXEL)]
}

fn binary(op: u16, src0: u16, src1: u16) -> Vec<u32> {
    vop3(op, RESULT, [src0, src1, 0], 0, 0).to_vec()
}

fn bfe_u32(offset: u16, count: u16) -> Vec<u32> {
    vop3(
        VOP3_BFE_U32,
        RESULT,
        [TEXEL, inline(offset), inline(count)],
        0,
        0,
    )
    .to_vec()
}

fn masked(op: u16, mask: u32) -> Vec<u32> {
    let mut words = vop1_mov_lit(4, mask).to_vec();
    words.extend(binary(op, 256 + 4, TEXEL));
    words
}

fn compared_regs(op: u16, src0: u16, src1: u16) -> Vec<u32> {
    let mut words = vop3(op, VCC, [src0, src1, 0], 0, 0).to_vec();
    words.extend(vop3(
        VOPC_CNDMASK,
        RESULT,
        [inline(0), inline(1), u16::from(VCC)],
        0,
        0,
    ));
    words
}

fn compared(op: u16, src0: u16) -> Vec<u32> {
    compared_regs(op, src0, TEXEL)
}

fn atomic_use(op: u8) -> Vec<u32> {
    mimg(op, 0x1, DIM_2D, 8, 0, 16, 0).to_vec()
}

fn finish(mut words: Vec<u32>) -> Vec<u32> {
    words.extend(mubuf_store_dword(RESULT, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn texel_scalar(module: &IrModule, srsrc: u8) -> ScalarType {
    assert_eq!(verify_module(module), Ok(()));
    let bindings: Vec<(ResourceRef, IrType)> = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::ImageLoad { texture, .. } => Some((texture, inst.result_type)),
            _ => None,
        })
        .collect();
    let slot = ResourceRef::Binding(u32::from(srsrc / 4));
    let Some(&(_, IrType::Vector { lanes: 4, scalar })) = bindings
        .iter()
        .find(|(texture, _)| *texture == slot || bindings.len() == 1)
    else {
        panic!("expected a four-lane image load from {slot:?}, got {bindings:?}");
    };
    scalar
}

fn scalar_after(image: &[u32], uses: &[u32]) -> ScalarType {
    let mut words = image.to_vec();
    words.extend_from_slice(uses);
    texel_scalar(&lift_compute(&finish(words), WaveSize::Wave32), 0)
}

#[test]
fn integer_operations_on_a_texel_type_the_image_unsigned() {
    let mut bit_test = vop3(VOP_LSHLREV_B32, 5, [256, inline(1), 0], 0, 0).to_vec();
    bit_test.extend(binary(VOP_AND_B32, 256 + 5, TEXEL));
    let mut bit_scan = vec![vop1(VOP_FFBL_B32, RESULT, TEXEL)];
    bit_scan.extend(binary(VOP_ADD_NC_U32, 256 + 20, inline(1)));
    let texel_index = mimg(OP_LOAD, 0x1, DIM_2D, RESULT, 8, 16, 0);
    let mut low_half_unpack = vop1_mov_lit(4, 0xFFFF).to_vec();
    low_half_unpack.extend(vop3(VOP_AND_B32, 5, [256 + 4, TEXEL, 0], 0, 0));
    low_half_unpack.push(vop1(VOP_CVT_F32_F16, RESULT, 256 + 5));
    for (name, uses) in [
        ("small mask", masked(VOP_AND_B32, 0x7)),
        ("bit test", bit_test),
        ("bit scan", bit_scan),
        ("shift", binary(VOP_LSHRREV_B32, inline(4), TEXEL)),
        ("field extract", bfe_u32(3, 5)),
        ("numeric conversion", unary(VOP_CVT_F32_U32)),
        ("half unpack", unary(VOP_CVT_F32_F16)),
        ("masked half unpack", low_half_unpack),
        ("unsigned range", compared(VOPC_GT_U32, inline(12))),
        ("equality", compared(VOPC_EQ_U32, inline(12))),
        ("texel address", texel_index.to_vec()),
    ] {
        assert_eq!(scalar_after(&load(0), &uses), ScalarType::U32, "{name}");
    }
}

#[test]
fn signed_operations_without_unsigned_use_type_the_image_signed() {
    let arithmetic_shift = binary(VOP_ASHRREV_I32, inline(4), TEXEL);
    let mut contradicted = arithmetic_shift.clone();
    contradicted.push(vop1(VOP_CVT_F32_U32, RESULT, TEXEL));
    contradicted.extend(mubuf_store_dword(RESULT, 4));
    contradicted.extend(arithmetic_shift.clone());
    for (name, uses, expected) in [
        ("arithmetic shift", arithmetic_shift, ScalarType::I32),
        (
            "signed range",
            compared(VOPC_LT_I32, inline(12)),
            ScalarType::I32,
        ),
        ("signed conversion", unary(VOP_CVT_F32_I32), ScalarType::I32),
        (
            "signed field extract",
            vop3(VOP3_BFE_I32, RESULT, [TEXEL, inline(3), inline(5)], 0, 0).to_vec(),
            ScalarType::I32,
        ),
        ("mixed signedness", contradicted, ScalarType::U32),
    ] {
        assert_eq!(scalar_after(&load(0), &uses), expected, "{name}");
    }
}

#[test]
fn float_operations_and_float_bit_tricks_keep_the_image_float() {
    for (name, uses) in [
        ("multiply", binary(VOP_MUL_F32, FLOAT, TEXEL)),
        (
            "fused multiply add",
            vop3(VOP3_FMA_F32, RESULT, [FLOAT, FLOAT, TEXEL], 0, 0).to_vec(),
        ),
        ("maximum", binary(VOP_MAX_F32, FLOAT, TEXEL)),
        ("absolute value", masked(VOP_AND_B32, 0x7FFF_FFFF)),
        ("sign bit", masked(VOP_AND_B32, 0x8000_0000)),
        ("negation", masked(VOP_XOR_B32, 0x8000_0000)),
        ("negated magnitude", masked(VOP_OR_B32, 0x8000_0000)),
        ("mantissa", masked(VOP_AND_B32, 0x007F_FFFF)),
        ("exponent mask", masked(VOP_AND_B32, 0x7F80_0000)),
        ("exponent shift", binary(VOP_LSHRREV_B32, inline(23), TEXEL)),
        ("sign shift", binary(VOP_LSHRREV_B32, inline(31), TEXEL)),
        ("exponent extract", bfe_u32(23, 8)),
        ("integer sign test", compared(VOPC_GT_I32, inline(0))),
        ("half conversion", unary(VOP_CVT_F16_F32)),
        ("copy", unary(VOP_MOV_B32)),
    ] {
        assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32, "{name}");
    }
}

fn fast_sqrt_uses() -> Vec<u32> {
    let mut words = vop3(VOP_ASHRREV_I32, 5, [inline(1), TEXEL, 0], 0, 0).to_vec();
    words.extend(vop1_mov_lit(4, 0x1FBD_1DF5));
    words.extend(vop3(VOP_ADD_NC_U32, 5, [256 + 4, 256 + 5, 0], 0, 0));
    words.extend(binary(VOP_MUL_F32, FLOAT, 256 + 5));
    words
}

#[test]
fn float_bit_idioms_on_reads_stay_float() {
    let mut fast_rcp = vop1_mov_lit(4, 0x7EF3_11C7).to_vec();
    fast_rcp.extend(vop3(VOP_SUB_NC_U32, 5, [256 + 4, TEXEL, 0], 0, 0));
    fast_rcp.extend(binary(VOP_MUL_F32, FLOAT, 256 + 5));
    let mut rebias = vop1_mov_lit(4, 0x3800_0000).to_vec();
    rebias.extend(vop3(VOP_SUB_NC_U32, 5, [TEXEL, 256 + 4, 0], 0, 0));
    rebias.extend(binary(VOP_LSHRREV_B32, inline(17), 256 + 5));
    let mut add_to_float = vop3(VOP_ADD_NC_U32, 5, [TEXEL, inline(1), 0], 0, 0).to_vec();
    add_to_float.extend(binary(VOP_MUL_F32, FLOAT, 256 + 5));
    let eq_lit = |bits: u32| {
        let mut w = vop1_mov_lit(4, bits).to_vec();
        w.extend(compared(VOPC_EQ_U32, 256 + 4));
        w
    };
    let mut isnan = vop3(VOP_LSHLREV_B32, 5, [inline(1), TEXEL, 0], 0, 0).to_vec();
    isnan.extend(vop1_mov_lit(4, 0xFF00_0000));
    isnan.extend(compared_regs(VOPC_GT_U32, 256 + 5, 256 + 4));
    for (name, uses) in [
        ("atomic umax value", atomic_use(OP_ATOMIC_UMAX)),
        ("atomic smin value", atomic_use(OP_ATOMIC_SMIN)),
        ("umin", binary(VOP_MIN_U32, FLOAT, TEXEL)),
        ("umax", binary(VOP_MAX_U32, FLOAT, TEXEL)),
        ("smin", binary(VOP_MIN_I32, FLOAT, TEXEL)),
        ("smax", binary(VOP_MAX_I32, FLOAT, TEXEL)),
        ("non-const u32 lt", compared(VOPC_LT_U32, FLOAT)),
        ("non-const i32 lt", compared(VOPC_LT_I32, FLOAT)),
        ("fast sqrt", fast_sqrt_uses()),
        ("fast rcp", fast_rcp),
        ("exponent rebias", rebias),
        ("add feeding float", add_to_float),
        ("isinf +inf", eq_lit(0x7F80_0000)),
        ("isinf -inf", eq_lit(0xFF80_0000)),
        ("isnan shifted", isnan),
        ("fp11 bfe", bfe_u32(17, 11)),
        ("fp10 bfe", bfe_u32(13, 10)),
        ("fp10 mask", masked(VOP_AND_B32, 0x007F_E000)),
        ("packed half xor", masked(VOP_XOR_B32, 0x8000_8000)),
    ] {
        assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32, "{name}");
    }
}

#[test]
fn ambiguous_idioms_do_not_override_overwritten_float_uses() {
    for (name, use_words) in [
        ("fast sqrt", fast_sqrt_uses()),
        ("non-const compare", compared(VOPC_LT_U32, FLOAT)),
        ("single-bit mask", masked(VOP_AND_B32, 1)),
    ] {
        let uses = reuse_texel_register_under_exec(use_words);
        assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32, "{name}");
    }
}

#[test]
fn any_float_use_outweighs_integer_uses_of_the_same_texel() {
    let mut uses = masked(VOP_AND_B32, 0x7);
    uses.extend(mubuf_store_dword(RESULT, 4));
    uses.extend(binary(VOP_ADD_F32, FLOAT, TEXEL));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32);
}

#[test]
fn every_channel_and_every_load_of_a_binding_share_one_type() {
    let both_channels = mimg(OP_LOAD, 0x3, DIM_2D, 8, 0, 0, 0);
    let mut uses = masked(VOP_AND_B32, 0x7);
    uses.extend(mubuf_store_dword(RESULT, 4));
    uses.extend(binary(VOP_MUL_F32, FLOAT, 256 + 9));
    assert_eq!(scalar_after(&both_channels, &uses), ScalarType::F32);

    let mut two_loads = load(0).to_vec();
    two_loads.extend(masked(VOP_AND_B32, 0x7));
    two_loads.extend(mubuf_store_dword(RESULT, 4));
    two_loads.extend(mimg(OP_LOAD, 0x1, DIM_2D, RESULT, 1, 0, 0));
    let module = lift_compute(&finish(two_loads), WaveSize::Wave32);
    let loads: Vec<IrType> = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::ImageLoad { .. }))
        .map(|inst| inst.result_type)
        .collect();
    let unsigned = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    assert_eq!(loads, [unsigned; 2]);
}

#[test]
fn filtered_images_stay_float_despite_integer_uses() {
    let mut words = load(0).to_vec();
    words.extend(masked(VOP_AND_B32, 0x7));
    words.extend(mubuf_store_dword(RESULT, 4));
    words.extend(mimg(OP_SAMPLE_LZ, 0x1, DIM_2D, RESULT, 2, 0, 0));
    let module = lift_words(ShaderStage::Fragment, &finish(words));
    assert_eq!(texel_scalar(&module, 0), ScalarType::F32);
}

#[test]
fn atomically_updated_images_load_unsigned_texels() {
    let mut words = mimg(OP_ATOMIC_OR, 0x1, DIM_2D, 3, 0, 0, 0).to_vec();
    words.extend(load(0));
    words.push(vop1(VOP_MOV_B32, RESULT, TEXEL));
    let module = lift_compute(&finish(words), WaveSize::Wave32);
    assert_eq!(texel_scalar(&module, 0), ScalarType::U32);
}

fn reuse_texel_register_under_exec(texel_use: Vec<u32>) -> Vec<u32> {
    let mut words = texel_use;
    words.extend(mubuf_store_dword(RESULT, 4));
    words.extend(vop3(VOPC_GT_U32, VCC, [inline(12), 256, 0], 0, 0));
    words.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, SAVED_EXEC, VCC));
    words.extend(vop3(VOP_MUL_F32, 8, [FLOAT, FLOAT, 0], 0, 0));
    words.push(sop1(SOP1_OP_MOV_B32, EXEC, SAVED_EXEC));
    words.extend(binary(VOP_ADD_F32, FLOAT, TEXEL));
    words
}

#[test]
fn float_reuse_of_an_overwritten_register_does_not_hide_conclusive_integer_use() {
    let uses = reuse_texel_register_under_exec(masked(VOP_AND_B32, 0x7));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::U32);
}

#[test]
fn float_reuse_of_an_overwritten_register_outweighs_bit_hashing() {
    let uses = reuse_texel_register_under_exec(masked(VOP3_MUL_LO_U32, 0x9E37_79B1));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32);
}

#[test]
fn integer_reuse_of_an_overwritten_register_is_not_integer_evidence() {
    let mut uses = vop3(VOPC_GT_U32, VCC, [inline(12), 256, 0], 0, 0).to_vec();
    uses.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, SAVED_EXEC, VCC));
    uses.push(vop1(VOP_MOV_B32, 8, inline(5)));
    uses.push(sop1(SOP1_OP_MOV_B32, EXEC, SAVED_EXEC));
    uses.extend(masked(VOP_AND_B32, 0x7));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32);
}

#[test]
fn spilling_scalars_into_a_dead_texel_register_is_not_integer_evidence() {
    let mut uses = vop3(VOP3_WRITELANE_B32, 8, [inline(5), inline(3), 0], 0, 0).to_vec();
    uses.extend(masked(VOP_AND_B32, 0x7));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32);
}

#[test]
fn partial_writes_over_a_dead_texel_are_not_integer_evidence() {
    let mut uses = vop3(VOP3_MIN3_I16, 8, [FLOAT, FLOAT, FLOAT], 0, 0).to_vec();
    uses.push(vop1(VOP_MOV_B32, RESULT, TEXEL));
    assert_eq!(scalar_after(&load(0), &uses), ScalarType::F32);
}

#[test]
fn float_use_after_a_control_flow_join_keeps_an_integer_texel_float() {
    let mut words = vec![sopp(SOPP_OP_CBRANCH_SCC1, 11)];
    words.extend(load(0));
    words.extend(masked(VOP_AND_B32, 0x7));
    words.extend(mubuf_store_dword(RESULT, 4));
    let arm_dwords = words.len();
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend(vop3(VOP_MUL_F32, 8, [FLOAT, FLOAT, 0], 0, 0));
    let Ok(skipped) = i16::try_from(arm_dwords) else {
        panic!("branch distance must fit");
    };
    words[0] = sopp(SOPP_OP_CBRANCH_SCC1, skipped);
    words.extend(binary(VOP_ADD_F32, FLOAT, TEXEL));
    let module = lift_compute(&finish(words), WaveSize::Wave32);
    assert_eq!(texel_scalar(&module, 0), ScalarType::F32);
}

#[test]
fn copied_texels_share_the_type_of_their_destination() {
    let copy = mimg(OP_STORE, 0x1, DIM_2D, 8, 0, 16, 0);
    for (name, uses, expected) in [
        ("untyped copy", Vec::new(), ScalarType::F32),
        ("integer copy", masked(VOP_AND_B32, 0x7), ScalarType::U32),
        (
            "float copy",
            binary(VOP_MUL_F32, FLOAT, TEXEL),
            ScalarType::F32,
        ),
    ] {
        let mut words = load(0).to_vec();
        words.extend(copy);
        words.extend(uses);
        let module = lift_compute(&finish(words), WaveSize::Wave32);
        assert_eq!(texel_scalar(&module, 0), expected, "{name} source");
        assert_eq!(stored_scalar(&module), expected, "{name} destination");
    }
}

fn stored_scalar(module: &IrModule) -> ScalarType {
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

#[test]
fn d16_loads_carry_integer_lanes_only_for_integer_images() {
    let halves_load = with_d16(mimg(OP_LOAD, 0x3, DIM_2D, 8, 0, 0, 0));
    let shifted = binary(VOP_ASHRREV_I32, inline(20), TEXEL);
    for (name, uses, expected) in [
        ("mask", masked(VOP_AND_B32, 0x7), ScalarType::U16),
        ("signed shift", shifted, ScalarType::I16),
    ] {
        assert_eq!(scalar_after(&halves_load, &uses), expected, "{name}");
    }
    for (name, uses) in [
        ("half float", unary(VOP_CVT_F32_F16)),
        ("half absolute value", masked(VOP_AND_B32, 0x7FFF)),
        ("copy", unary(VOP_MOV_B32)),
        ("lane select", masked(VOP_AND_B32, 0xFFFF)),
        ("half mantissa", masked(VOP_AND_B32, 0x3FF)),
        ("half sign bfe", bfe_u32(15, 1)),
        ("half mantissa bfe", bfe_u32(0, 10)),
        ("half unit or", masked(VOP_OR_B32, 0x3C00)),
        ("ashr 15", binary(VOP_ASHRREV_I32, inline(15), TEXEL)),
        ("ashr 31", binary(VOP_ASHRREV_I32, inline(31), TEXEL)),
        ("packed xor", masked(VOP_XOR_B32, 0x8000_8000)),
    ] {
        assert_eq!(scalar_after(&halves_load, &uses), ScalarType::F16, "{name}");
    }
    let single_half = with_d16(mimg(OP_LOAD, 0x1, DIM_2D, 8, 0, 0, 0));
    for (name, mask, expected) in [
        ("constant in the other half", 0x1234_0000, ScalarType::F16),
        ("constant in the texel half", 0x0000_1234, ScalarType::U16),
    ] {
        let uses = masked(VOP_OR_B32, mask);
        assert_eq!(scalar_after(&single_half, &uses), expected, "{name}");
    }
}

#[test]
fn repacking_half_float_texels_into_smaller_floats_keeps_the_image_float() {
    let halves_load = with_d16(mimg(OP_LOAD, 0x3, DIM_2D, 8, 0, 0, 0));
    let mut repack = vop3(VOP_LSHRREV_B32, 5, [inline(4), TEXEL, 0], 0, 0).to_vec();
    repack.extend(vop1_mov_lit(6, 0x07FF_07FF));
    repack.extend(vop3(VOP_AND_B32, 5, [256 + 5, 256 + 6, 0], 0, 0));
    repack.extend(vop3(VOP_LSHLREV_B32, 7, [inline(1), TEXEL, 0], 0, 0));
    repack.extend(binary(VOP_OR_B32, 256 + 5, 256 + 7));
    assert_eq!(scalar_after(&halves_load, &repack), ScalarType::F16);
    let exponent_kept = masked(VOP_AND_B32, 0x7FF0_7FF0);
    assert_eq!(scalar_after(&halves_load, &exponent_kept), ScalarType::F16);
}

#[test]
fn d16_integer_texels_reach_registers_without_float_conversion() {
    let [x, y, z, w] = INTEGER_TEXEL;
    let mut image = with_d16(mimg(OP_LOAD, 0xF, DIM_2D, 8, 0, 0, 0)).to_vec();
    image.extend(masked(VOP_AND_B32, 0x7));
    let run = ImageShaderRun::new(ShaderStage::Compute, &[(0, 0), (1, 0)], &image, &[8, 9, 20]);
    assert_eq!(run.registers(), [halves(x, y), halves(z, w), x & 0x7]);
}
