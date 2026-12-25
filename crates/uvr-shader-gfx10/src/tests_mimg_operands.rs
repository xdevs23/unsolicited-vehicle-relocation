// SPDX-License-Identifier: MIT

use uvr_shader_core::{ImageConstOffset, ImageOffset, ImageSampleLod, IrOp, ShaderStage};

use crate::decoder_inst::Gfx10InstKind;
use crate::mimg_operands::expected_mimg_addr_count;
use crate::tests_image_dim::mimg;
use crate::tests_image_run::{F16_FOUR, F16_HALF, F16_NEG_TWO, F16_ONE, ImageShaderRun, halves};
use crate::vgpr_effects::{
    VgprWriteRange, inst_is_partial_vgpr_write, inst_reads_vgpr, inst_written_vgpr_range,
};

const DIM_2D: u8 = 1;
const DIM_3D: u8 = 2;
const DIM_2D_ARRAY: u8 = 5;

pub(crate) const fn with_a16([w0, w1]: [u32; 2]) -> [u32; 2] {
    [w0, w1 | (1 << 30)]
}

pub(crate) const fn with_d16([w0, w1]: [u32; 2]) -> [u32; 2] {
    [w0, w1 | (1 << 31)]
}

const fn with_glc([w0, w1]: [u32; 2]) -> [u32; 2] {
    [w0 | (1 << 13), w1]
}

const fn with_nsa([w0, w1]: [u32; 2], rest: [u8; 4]) -> [u32; 3] {
    [w0 | (1 << 1), w1, u32::from_le_bytes(rest)]
}

fn float_bits<const N: usize>(values: [f32; N]) -> Vec<u64> {
    values
        .iter()
        .map(|value| u64::from(value.to_bits()))
        .collect()
}

#[test]
fn a16_packs_only_coordinates_and_level_into_half_dwords() {
    for (op, dim, a16, dwords) in [
        (0x00, DIM_2D, true, 1),
        (0x00, DIM_2D_ARRAY, true, 2),
        (0x01, DIM_2D, true, 2),
        (0x01, DIM_2D_ARRAY, true, 2),
        (0x0E, DIM_2D, true, 1),
        (0x11, DIM_3D, true, 2),
        (0x22, DIM_2D, true, 5),
        (0x22, DIM_3D, true, 8),
        (0x24, DIM_2D, true, 2),
        (0x25, DIM_2D, true, 2),
        (0x3D, DIM_2D, true, 4),
        (0x3D, DIM_2D, false, 5),
        (0x46, DIM_2D, true, 3),
        (0x5F, DIM_2D, true, 3),
        (0x60, DIM_2D_ARRAY, false, 3),
        (0x60, DIM_2D_ARRAY, true, 2),
    ] {
        assert_eq!(
            expected_mimg_addr_count(op, dim, a16),
            Some(dwords),
            "op {op:#x} dim {dim} a16 {a16}"
        );
    }
}

#[test]
fn a16_texel_operations_read_two_coordinates_per_register() {
    let vgprs = [(0, halves(5, 7)), (1, u32::MAX)];
    for (image, observed) in [
        (with_a16(mimg(0x00, 0xF, DIM_2D, 4, 0, 0, 0)), &[4u8][..]),
        (with_a16(mimg(0x08, 0xF, DIM_2D, 4, 0, 0, 0)), &[]),
        (
            with_glc(with_a16(mimg(0x11, 0x1, DIM_2D, 4, 0, 0, 0))),
            &[4],
        ),
    ] {
        let run = ImageShaderRun::new(ShaderStage::Compute, &vgprs, &image, observed);
        let &(IrOp::ImageLoad { coords, .. }
        | IrOp::ImageStore { coords, .. }
        | IrOp::ImageAtomic { coords, .. }) = run.image_op()
        else {
            panic!("expected a texel operation");
        };
        assert_eq!(run.lanes(coords), [5, 7]);
    }
}

#[test]
fn load_mip_reads_the_level_after_the_coordinates() {
    let packed = with_nsa(with_a16(mimg(0x01, 0x1, DIM_3D, 4, 1, 0, 0)), [6, 0, 0, 0]);
    let packed_vgprs = [(1, halves(2, 3)), (6, halves(4, 9))];
    let dwords = with_nsa(mimg(0x01, 0x1, DIM_3D, 4, 1, 0, 0), [6, 2, 7, 0]);
    let dword_vgprs = [(1, 2), (6, 3), (2, 4), (7, 9)];
    for run in [
        ImageShaderRun::new(ShaderStage::Compute, &packed_vgprs, &packed, &[4]),
        ImageShaderRun::new(ShaderStage::Compute, &dword_vgprs, &dwords, &[4]),
    ] {
        let &IrOp::ImageLoad {
            coords,
            lod: Some(lod),
            ..
        } = run.image_op()
        else {
            panic!("image_load_mip must carry its level");
        };
        assert_eq!(run.lanes(coords), [2, 3, 4]);
        assert_eq!(run.lanes(lod), [9]);
    }
}

#[test]
fn a16_resinfo_reads_the_level_from_the_low_half() {
    let image = with_a16(mimg(0x0E, 0x1, DIM_2D, 4, 0, 0, 0));
    let run = ImageShaderRun::new(
        ShaderStage::Compute,
        &[(0, halves(3, 0xFFFF))],
        &image,
        &[4],
    );
    let &IrOp::ImageQuerySize { lod, .. } = run.image_op() else {
        panic!("expected a size query");
    };
    assert_eq!(run.lanes(lod), [3]);
}

#[test]
fn a16_sample_keeps_offset_bias_and_compare_in_their_own_dwords() {
    let image = with_a16(mimg(0x3D, 0x1, DIM_2D, 8, 0, 0, 0));
    let vgprs = [
        (0, 0x0000_3E01),
        (1, halves(F16_NEG_TWO, 0xFFFF)),
        (2, 0.25f32.to_bits()),
        (3, halves(F16_HALF, F16_ONE)),
    ];
    let run = ImageShaderRun::new(ShaderStage::Fragment, &vgprs, &image, &[8]);
    let &IrOp::ImageSample {
        coords,
        lod: ImageSampleLod::Bias(bias),
        dref: Some(dref),
        const_offset: Some(offset),
        ..
    } = run.image_op()
    else {
        panic!("expected a biased compare sample with an offset");
    };
    assert_eq!(offset, ImageConstOffset::D2([1, -2]));
    assert_eq!(run.lanes(bias), float_bits([-2.0]));
    assert_eq!(run.lanes(dref), float_bits([0.25]));
    assert_eq!(run.lanes(coords), float_bits([0.5, 1.0]));
}

#[test]
fn a16_sample_gradients_stay_full_floats_before_packed_coordinates_and_clamp() {
    let image = with_a16(mimg(0x23, 0xF, DIM_2D, 8, 0, 0, 0));
    let vgprs = [
        (0, 0.125f32.to_bits()),
        (1, 0.25f32.to_bits()),
        (2, 0.5f32.to_bits()),
        (3, 0.75f32.to_bits()),
        (4, halves(F16_HALF, F16_ONE)),
        (5, halves(F16_FOUR, 0xFFFF)),
    ];
    let run = ImageShaderRun::new(ShaderStage::Compute, &vgprs, &image, &[8]);
    let &IrOp::ImageSample {
        coords,
        lod: ImageSampleLod::Grad { dx, dy },
        min_lod: Some(min_lod),
        ..
    } = run.image_op()
    else {
        panic!("expected a clamped gradient sample");
    };
    assert_eq!(run.lanes(dx), float_bits([0.125, 0.25]));
    assert_eq!(run.lanes(dy), float_bits([0.5, 0.75]));
    assert_eq!(run.lanes(coords), float_bits([0.5, 1.0]));
    assert_eq!(run.lanes(min_lod), float_bits([4.0]));
}

#[test]
fn a16_sample_level_follows_the_packed_coordinates() {
    for (dim, coords_and_level, coordinates) in [
        (
            DIM_2D,
            [halves(F16_HALF, F16_ONE), F16_FOUR],
            vec![0.5, 1.0],
        ),
        (
            DIM_2D_ARRAY,
            [halves(F16_HALF, F16_ONE), halves(F16_ONE, F16_FOUR)],
            vec![0.5, 1.0, 1.0],
        ),
    ] {
        let image = with_a16(mimg(0x24, 0xF, dim, 8, 0, 0, 0));
        let vgprs = [(0, coords_and_level[0]), (1, coords_and_level[1])];
        let run = ImageShaderRun::new(ShaderStage::Compute, &vgprs, &image, &[8]);
        let &IrOp::ImageSample {
            coords,
            lod: ImageSampleLod::Explicit(level),
            ..
        } = run.image_op()
        else {
            panic!("expected an explicit level sample");
        };
        let expected: Vec<u64> = coordinates
            .iter()
            .map(|value: &f32| u64::from(value.to_bits()))
            .collect();
        assert_eq!(run.lanes(coords), expected);
        assert_eq!(run.lanes(level), float_bits([4.0]));
    }
}

#[test]
fn a16_gather_and_lod_query_widen_packed_coordinates() {
    let gather = with_a16(mimg(0x5F, 0x1, DIM_2D, 8, 0, 0, 0));
    let gather_vgprs = [
        (0, 0x0000_3E01),
        (1, 0.25f32.to_bits()),
        (2, halves(F16_HALF, F16_ONE)),
    ];
    let run = ImageShaderRun::new(ShaderStage::Fragment, &gather_vgprs, &gather, &[8]);
    let &IrOp::ImageGather {
        coords,
        dref: Some(dref),
        offset: ImageOffset::Const([1, -2]),
        ..
    } = run.image_op()
    else {
        panic!("expected a compare gather with an offset");
    };
    assert_eq!(run.lanes(dref), float_bits([0.25]));
    assert_eq!(run.lanes(coords), float_bits([0.5, 1.0]));

    let query = with_a16(mimg(0x60, 0x3, DIM_2D, 8, 0, 0, 0));
    let query_vgprs = [(0, halves(F16_HALF, F16_ONE))];
    let run = ImageShaderRun::new(ShaderStage::Fragment, &query_vgprs, &query, &[8]);
    let &IrOp::ImageQueryLod { coords, .. } = run.image_op() else {
        panic!("expected a level query");
    };
    assert_eq!(run.lanes(coords), float_bits([0.5, 1.0]));
}

#[test]
fn d16_results_pack_two_channels_and_preserve_unwritten_bits() {
    let before = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    let vgprs = [
        (0, 0),
        (1, 0),
        (2, 0),
        (8, before[0]),
        (9, before[1]),
        (10, before[2]),
        (11, before[3]),
    ];
    let full = [
        halves(F16_HALF, F16_ONE),
        halves(F16_NEG_TWO, F16_FOUR),
        before[2],
        before[3],
    ];
    for (op, dmask, expected) in [
        (0x00, 0xF, full),
        (
            0x00,
            0x7,
            [full[0], halves(F16_NEG_TWO, 0x3333), before[2], before[3]],
        ),
        (
            0x27,
            0xA,
            [halves(F16_ONE, F16_FOUR), before[1], before[2], before[3]],
        ),
        (
            0x2F,
            0x1,
            [halves(F16_HALF, 0x1111), before[1], before[2], before[3]],
        ),
        (0x47, 0x1, full),
    ] {
        let image = with_d16(mimg(op, dmask, DIM_2D, 8, 0, 0, 0));
        let run = ImageShaderRun::new(ShaderStage::Fragment, &vgprs, &image, &[8, 9, 10, 11]);
        assert_eq!(run.registers(), expected, "op {op:#x} dmask {dmask:#x}");
    }
}

#[test]
fn stores_place_enabled_channels_and_zero_the_rest() {
    let one = 1.0f32.to_bits();
    let four = 4.0f32.to_bits();
    for (image, vgprs, expected) in [
        (
            with_d16(mimg(0x08, 0xF, DIM_2D, 4, 0, 0, 0)),
            [
                (4, halves(F16_HALF, F16_ONE)),
                (5, halves(F16_NEG_TWO, F16_FOUR)),
            ],
            [F16_HALF, F16_ONE, F16_NEG_TWO, F16_FOUR],
        ),
        (
            with_d16(mimg(0x08, 0x7, DIM_2D, 4, 0, 0, 0)),
            [
                (4, halves(F16_HALF, F16_ONE)),
                (5, halves(F16_NEG_TWO, F16_FOUR)),
            ],
            [F16_HALF, F16_ONE, F16_NEG_TWO, 0],
        ),
        (
            mimg(0x08, 0x5, DIM_2D, 4, 0, 0, 0),
            [(4, one), (5, four)],
            [one, 0, four, 0],
        ),
    ] {
        let run = ImageShaderRun::new(ShaderStage::Compute, &vgprs, &image, &[]);
        let &IrOp::ImageStore { value, .. } = run.image_op() else {
            panic!("expected an image store");
        };
        assert_eq!(run.lanes(value), expected.map(u64::from));
    }
}

#[test]
fn d16_register_effects_cover_every_packed_register() {
    let image = |op, dmask| Gfx10InstKind::Mimg {
        op,
        dmask,
        dim: DIM_2D,
        vdata: 8,
        vaddrs: vec![0],
        srsrc: 0,
        ssamp: 0,
        r128: false,
        unorm: false,
        tfe: false,
        lwe: false,
        glc: false,
        dlc: false,
        a16: false,
        d16: true,
    };
    for (op, dmask, registers, preserves_high_half) in [
        (0x00, 0x1, 1, true),
        (0x00, 0x7, 2, true),
        (0x00, 0xF, 2, false),
        (0x47, 0x1, 2, false),
    ] {
        let load = image(op, dmask);
        assert!(matches!(
            inst_written_vgpr_range(&load),
            VgprWriteRange::Range(8, count) if count == registers
        ));
        assert_eq!(inst_is_partial_vgpr_write(&load), preserves_high_half);
    }
    let store = image(0x08, 0x7);
    assert!(inst_reads_vgpr(&store, 9));
    assert!(!inst_reads_vgpr(&store, 10));
    assert!(!inst_is_partial_vgpr_write(&store));
}
