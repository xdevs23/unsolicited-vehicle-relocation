// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrOp, IrType, ScalarType, WaveSize, verify_module};

use super::{
    DIM_2D, FLOAT, OP_SAMPLE_LZ, RESULT, TEXEL, VOP_ADD_NC_U32, VOP_AND_B32, VOP_LSHRREV_B32,
    VOP_MUL_F32, VOP_SUB_NC_U32, binary, finish, inline, load, masked, scalar_after,
};
use crate::opcodes::VOP_CVT_F32_U32;
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, vop1};
use crate::tests_image_dim::mimg;

const OP_GATHER4_LZ: u8 = 0x47;
const OP_GATHER4_C_LZ: u8 = 0x4F;
const GREEN: u8 = 0x2;
const COORDS: u8 = 0;
const SAMPLER: u8 = 8;

fn gathered(op: u8, extra_image: &[u32], uses: &[u32]) -> ScalarType {
    let mut words = mimg(op, GREEN, DIM_2D, 8, COORDS, 0, SAMPLER).to_vec();
    words.extend_from_slice(uses);
    words.extend_from_slice(extra_image);
    let module = lift_compute(&finish(words), WaveSize::Wave32);
    assert_eq!(verify_module(&module), Ok(()));
    let gathers: Vec<IrType> = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::ImageGather { .. }))
        .map(|inst| inst.result_type)
        .collect();
    let [IrType::Vector { lanes: 4, scalar }] = gathers[..] else {
        panic!("expected one four-lane gather, got {gathers:?}");
    };
    scalar
}

#[test]
fn gathered_bits_type_the_image_by_how_the_shader_unpacks_them() {
    let stencil_mask = masked(VOP_AND_B32, 0x7);
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &stencil_mask), ScalarType::U32);
    let byte_stencil = masked(VOP_AND_B32, 0xFF);
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &byte_stencil), ScalarType::U32);
    let cvt_u32 = [vop1(VOP_CVT_F32_U32, RESULT, TEXEL)];
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &cvt_u32), ScalarType::U32);
    let float_use = binary(VOP_MUL_F32, FLOAT, TEXEL);
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &float_use), ScalarType::F32);
}

#[test]
fn float_bit_idioms_on_gathered_texels_stay_float() {
    let shr_16 = binary(VOP_LSHRREV_B32, inline(16), TEXEL);
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &shr_16), ScalarType::F32);

    let shr_20 = binary(VOP_LSHRREV_B32, inline(20), TEXEL);
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &shr_20), ScalarType::F32);

    let nearest_depth_pack = masked(VOP_AND_B32, 0xFFFF_FFFC);
    assert_eq!(
        gathered(OP_GATHER4_LZ, &[], &nearest_depth_pack),
        ScalarType::F32
    );

    let mantissa_trunc = masked(VOP_AND_B32, 0xFFFF_F000);
    assert_eq!(
        gathered(OP_GATHER4_LZ, &[], &mantissa_trunc),
        ScalarType::F32
    );

    let mut half_round = masked(VOP_ADD_NC_U32, 0x0000_0FFF);
    half_round.extend(binary(VOP_LSHRREV_B32, inline(13), 256 + u16::from(RESULT)));
    assert_eq!(gathered(OP_GATHER4_LZ, &[], &half_round), ScalarType::F32);

    let mut fast_sqrt_and_byte_mask = binary(VOP_LSHRREV_B32, inline(1), TEXEL);
    fast_sqrt_and_byte_mask.extend(binary(VOP_ADD_NC_U32, 255, 256 + u16::from(RESULT)));
    fast_sqrt_and_byte_mask.push(0x1FC0_0000);
    fast_sqrt_and_byte_mask.extend(binary(VOP_MUL_F32, FLOAT, 256 + u16::from(RESULT)));
    fast_sqrt_and_byte_mask.extend(masked(VOP_AND_B32, 0xFF));
    assert_eq!(
        gathered(OP_GATHER4_LZ, &[], &fast_sqrt_and_byte_mask),
        ScalarType::F32
    );

    let mut inv_sqrt_and_byte_mask = binary(VOP_LSHRREV_B32, inline(1), TEXEL);
    inv_sqrt_and_byte_mask.extend(binary(VOP_SUB_NC_U32, 255, 256 + u16::from(RESULT)));
    inv_sqrt_and_byte_mask.push(0x5F37_59DF);
    inv_sqrt_and_byte_mask.extend(binary(VOP_MUL_F32, FLOAT, 256 + u16::from(RESULT)));
    inv_sqrt_and_byte_mask.extend(masked(VOP_AND_B32, 0xFF));
    assert_eq!(
        gathered(OP_GATHER4_LZ, &[], &inv_sqrt_and_byte_mask),
        ScalarType::F32
    );
}

#[test]
fn filtered_or_compared_images_stay_float_even_when_their_bits_are_masked() {
    let stencil_mask = masked(VOP_AND_B32, 0x7);
    assert_eq!(
        gathered(OP_GATHER4_C_LZ, &[], &stencil_mask),
        ScalarType::F32
    );
    let mut sample = mimg(OP_SAMPLE_LZ, 0x1, DIM_2D, 12, COORDS, 0, SAMPLER).to_vec();
    sample.extend(mubuf_store_dword(12, 8));
    assert_eq!(
        gathered(OP_GATHER4_LZ, &sample, &stencil_mask),
        ScalarType::F32
    );
}

#[test]
fn a_shifted_field_reused_as_float_does_not_hide_a_direct_integer_mask() {
    let mut shift_feeding_float = binary(VOP_LSHRREV_B32, inline(3), TEXEL);
    shift_feeding_float.extend(binary(VOP_MUL_F32, FLOAT, 256 + u16::from(RESULT)));
    assert_eq!(
        scalar_after(&load(0), &shift_feeding_float),
        ScalarType::F32
    );

    let mut with_mask = shift_feeding_float.clone();
    with_mask.extend(masked(VOP_AND_B32, 0x7));
    assert_eq!(scalar_after(&load(0), &with_mask), ScalarType::U32);

    let mut with_float_use = with_mask;
    with_float_use.extend(binary(VOP_MUL_F32, FLOAT, TEXEL));
    with_float_use.push(vop1(VOP_CVT_F32_U32, RESULT, 256 + u16::from(RESULT)));
    assert_eq!(scalar_after(&load(0), &with_float_use), ScalarType::F32);
}
