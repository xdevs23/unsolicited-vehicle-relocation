// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx10_desc::encode_gfx10_sampler_descriptor;
use uvr_shader_core::{
    ImageDim, ImageSampleLod, IrInst, IrModule, IrOp, IrType, SamplerDesc, SamplerFilter,
    ShaderError, ShaderStage, ValueId, verify_module,
};

use crate::opcodes::SOPP_OP_ENDPGM;
use crate::tests_exec_waterfall::{mubuf_store_dword, sopp};
use crate::tests_image_dim::{lift_words, mimg, try_lift_words};
use crate::tests_image_run::{F16_HALF, F16_ONE, halves};
use crate::tests_inline_samplers::{clamp_sampler_desc, push_inline_sampler_movs};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_ir_eval_float::f32_bits_to_u32;
use crate::tests_ir_eval_ops::{EvalValue, as_f32, as_u32, eval_inst, lookup_val};
use crate::tests_mimg_operands::{with_a16, with_d16};

const DIM_2D: u8 = 1;
const DIM_CUBE: u8 = 3;
const DIM_2D_ARRAY: u8 = 5;
const GATHER4: u8 = 0x40;
const GATHER4_L: u8 = 0x44;
const GATHER4_LZ: u8 = 0x47;
const GATHER4_C_L: u8 = 0x4C;
const GATHER4_L_O: u8 = 0x54;
const GATHER4_C_L_O: u8 = 0x5C;
const DATA: u8 = 8;
const CHANNEL_STRIDE: u16 = 4;
const COLUMN_STRIDE: u16 = 64;
const ROW_STRIDE: u16 = 64;
const LAYERS: u16 = 4;

#[derive(Clone, Copy)]
struct MipChain {
    width: u32,
    height: u32,
    levels: u32,
}

const CHAIN: MipChain = MipChain {
    width: 64,
    height: 32,
    levels: 6,
};

type Values = BTreeMap<ValueId, (IrType, EvalValue)>;

fn small_index(value: f32) -> u16 {
    match u16::try_from(f32_bits_to_u32(value.to_bits())) {
        Ok(index) => index,
        Err(err) => panic!("{value} must be a small index: {err}"),
    }
}

fn texel_value(mip: u16, layer: u16, [column, row]: [u16; 2], channel: u16) -> f32 {
    let texel = f32::from(row) * f32::from(COLUMN_STRIDE) + f32::from(column);
    let surface = f32::from(mip) * f32::from(LAYERS) + f32::from(layer);
    (surface * f32::from(ROW_STRIDE) * f32::from(COLUMN_STRIDE) + texel) * f32::from(CHANNEL_STRIDE)
        + f32::from(channel)
}

impl MipChain {
    fn extent(self, mip: u32) -> [u16; 2] {
        [self.width, self.height].map(|side| match u16::try_from((side >> mip).max(1)) {
            Ok(side) => side,
            Err(err) => panic!("mip side must fit in 16 bits: {err}"),
        })
    }

    fn query(self, lod: u32) -> EvalValue {
        assert!(lod < self.levels.max(1), "queried missing mip {lod}");
        let [width, height] = self.extent(lod);
        EvalValue::Vector(vec![
            u64::from(width),
            u64::from(height),
            u64::from(LAYERS),
            u64::from(self.levels),
        ])
    }

    fn sample(self, coords: &[f32], lod: f32) -> EvalValue {
        let mip = small_index(lod);
        assert_eq!(f32::from(mip).to_bits(), lod.to_bits(), "blended mip {lod}");
        assert!(u32::from(mip) < self.levels.max(1), "sampled mip {mip}");
        let extent = self.extent(u32::from(mip));
        let texel = [0, 1].map(|axis: usize| {
            let position = coords[axis] * f32::from(extent[axis]);
            let center_distance = (position - position.floor() - 0.5).abs();
            assert!(center_distance < 1.0 / 512.0, "tap at {position}");
            small_index(position.floor().max(0.0)).min(extent[axis] - 1)
        });
        let layer = coords.get(2).map_or(0, |&layer| small_index(layer));
        EvalValue::Vector(
            [0, 1, 2, 3]
                .map(|channel| u64::from(texel_value(mip, layer, texel, channel).to_bits()))
                .to_vec(),
        )
    }
}

fn floats(values: &Values, id: ValueId) -> Vec<f32> {
    match &lookup_val(values, id).1 {
        EvalValue::Scalar(bits) => vec![as_f32(*bits)],
        EvalValue::Vector(lanes) => lanes.iter().map(|&bits| as_f32(bits)).collect(),
    }
}

fn instructions(module: &IrModule) -> impl Iterator<Item = &IrInst> {
    module.blocks.iter().flat_map(|block| &block.instructions)
}

fn gather_words(vgprs: &[(u8, u32)], image: [u32; 2]) -> Vec<u32> {
    let mut words: Vec<u32> = vgprs
        .iter()
        .flat_map(|&(vgpr, bits)| vop1_mov_lit(vgpr, bits))
        .collect();
    words.extend(image);
    for (offset, vgpr) in (0u16..).step_by(4).zip(DATA..DATA + 4) {
        words.extend(mubuf_store_dword(vgpr, offset));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn eval_gather_module(
    chain: MipChain,
    words: &[u32],
    sampler: Option<SamplerDesc>,
) -> (Vec<u32>, Vec<f32>, Vec<[f32; 2]>) {
    let module = lift_words(ShaderStage::Compute, words);
    assert_eq!(verify_module(&module), Ok(()));
    let (mut values, mut stored, mut lods, mut taps) =
        (Values::new(), Vec::new(), Vec::new(), Vec::new());
    for inst in instructions(&module) {
        let value = match inst.op {
            IrOp::ImageQuerySize { lod, .. } => {
                chain.query(as_u32(lookup_val(&values, lod).1.as_scalar()))
            }
            IrOp::ImageSample {
                coords,
                lod: ImageSampleLod::Explicit(lod),
                ..
            } => {
                let coords = floats(&values, coords);
                let raw_lod = floats(&values, lod)[0];
                lods.push(raw_lod);
                taps.push([coords[0], coords[1]]);
                let vk_lod = sampler.map_or(raw_lod, |d| {
                    (raw_lod + f32::from_bits(d.mip_lod_bias_bits)).clamp(
                        f32::from_bits(d.min_lod_bits),
                        f32::from_bits(d.max_lod_bits),
                    )
                });
                chain.sample(&coords, vk_lod)
            }
            IrOp::BufferStore { value, .. } => {
                stored.push(as_u32(lookup_val(&values, value).1.as_scalar()));
                continue;
            }
            _ if inst.result.is_none() => continue,
            _ => eval_inst(inst, 0, &values),
        };
        if let Some(result) = inst.result {
            values.extend([(result, (inst.result_type, value))]);
        }
    }
    (stored, lods, taps)
}

fn run_gather(chain: MipChain, vgprs: &[(u8, u32)], image: [u32; 2]) -> Vec<u32> {
    eval_gather_module(chain, &gather_words(vgprs, image), None).0
}

fn expected(mip: u16, layer: u16, channel: u16, texels: [[u16; 2]; 4]) -> Vec<u32> {
    texels
        .map(|texel| texel_value(mip, layer, texel, channel).to_bits())
        .to_vec()
}

const fn level_vgprs(coord: [f32; 2], level: f32) -> [(u8, u32); 3] {
    [
        (0, coord[0].to_bits()),
        (1, coord[1].to_bits()),
        (2, level.to_bits()),
    ]
}

#[test]
fn gather_level_returns_the_footprint_of_the_requested_mip_in_gather_order() {
    let image = mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 0, 0);
    for (level, mip, texels) in [
        (0.0, 0, [[31, 16], [32, 16], [32, 15], [31, 15]]),
        (1.0, 1, [[15, 8], [16, 8], [16, 7], [15, 7]]),
        (2.0, 2, [[7, 4], [8, 4], [8, 3], [7, 3]]),
    ] {
        assert_eq!(
            run_gather(CHAIN, &level_vgprs([0.5, 0.5], level), image),
            expected(mip, 0, 0, texels),
            "level {level}"
        );
    }
}

#[test]
fn gather_level_rounds_to_even_and_clamps_to_the_populated_mips() {
    let image = mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 0, 0);
    let corner = |mip| expected(mip, 0, 0, [[0, 0]; 4]);
    for (level, mip) in [
        (0.5, 0),
        (0.75, 1),
        (1.5, 2),
        (2.5, 2),
        (-0.25, 0),
        (-7.0, 0),
        (5.25, 5),
        (6.0, 5),
        (1.0e20, 5),
        (f32::INFINITY, 5),
        (f32::NEG_INFINITY, 0),
        (f32::NAN, 0),
    ] {
        assert_eq!(
            run_gather(CHAIN, &level_vgprs([0.0, 0.0], level), image),
            corner(mip),
            "level {level}"
        );
    }
    for levels in [0, 1] {
        let single = MipChain { levels, ..CHAIN };
        assert_eq!(
            run_gather(single, &level_vgprs([0.0, 0.0], 3.0), image),
            corner(0),
            "{levels} levels"
        );
    }
}

#[test]
fn gather_level_selects_the_first_enabled_component() {
    let texels = [[15, 8], [16, 8], [16, 7], [15, 7]];
    for (dmask, channel) in [(0x0, 0), (0x1, 0), (0x2, 1), (0x4, 2), (0x8, 3), (0xC, 2)] {
        let image = mimg(GATHER4_L, dmask, DIM_2D, DATA, 0, 0, 0);
        assert_eq!(
            run_gather(CHAIN, &level_vgprs([0.5, 0.5], 1.0), image),
            expected(1, 0, channel, texels),
            "dmask {dmask:#x}"
        );
    }
}

#[test]
fn gather_level_offsets_are_texels_of_the_requested_mip() {
    let image = mimg(GATHER4_L_O, 0x1, DIM_2D, DATA, 0, 0, 0);
    for (packed, texels) in [
        (0x0000_3E01, [[16, 6], [17, 6], [17, 5], [16, 5]]),
        (0x0000_0534, [[3, 13], [4, 13], [4, 12], [3, 12]]),
        (0x0000_3820, [[0, 0], [0, 0], [0, 0], [0, 0]]),
    ] {
        let vgprs = [
            (0, packed),
            (1, 0.5f32.to_bits()),
            (2, 0.5f32.to_bits()),
            (3, 1.0f32.to_bits()),
        ];
        assert_eq!(
            run_gather(CHAIN, &vgprs, image),
            expected(1, 0, 0, texels),
            "offset {packed:#x}"
        );
    }
}

#[test]
fn gather_level_keeps_the_footprint_stable_at_texel_centers() {
    let image = mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 0, 0);
    let below_center = 3.499f32 / 32.0;
    let coord = [below_center, 5.5 / 16.0];
    assert_eq!(
        run_gather(CHAIN, &level_vgprs(coord, 1.0), image),
        expected(1, 0, 0, [[3, 6], [4, 6], [4, 5], [3, 5]])
    );
}

#[test]
fn gather_level_reads_the_requested_slice_and_packed_half_operands() {
    let texels = [[15, 8], [16, 8], [16, 7], [15, 7]];
    let half = 0.5f32.to_bits();
    let one = 1.0f32.to_bits();
    let array = mimg(GATHER4_L, 0x2, DIM_2D_ARRAY, DATA, 0, 0, 0);
    let array_vgprs = [(0, half), (1, half), (2, 2.0f32.to_bits()), (3, one)];
    assert_eq!(
        run_gather(CHAIN, &array_vgprs, array),
        expected(1, 2, 1, texels)
    );

    let packed = with_a16(mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 0, 0));
    let packed_vgprs = [(0, halves(F16_HALF, F16_HALF)), (1, F16_ONE)];
    assert_eq!(
        run_gather(CHAIN, &packed_vgprs, packed),
        expected(1, 0, 0, texels)
    );
}

#[test]
fn only_gathers_without_a_level_operand_use_the_gather_operation() {
    for op in [GATHER4, GATHER4_LZ, 0x50, 0x57] {
        let vgprs = [(0, 0), (1, 0), (2, 0)];
        for image in [
            mimg(op, 0x1, DIM_2D, DATA, 0, 0, 0),
            with_d16(mimg(op, 0x1, DIM_2D, DATA, 0, 0, 0)),
        ] {
            let module = lift_words(ShaderStage::Compute, &gather_words(&vgprs, image));
            let count = |wanted: fn(&IrOp) -> bool| {
                instructions(&module)
                    .filter(|inst| wanted(&inst.op))
                    .count()
            };
            assert_eq!(count(|op| matches!(op, IrOp::ImageGather { .. })), 1);
            assert_eq!(count(|op| matches!(op, IrOp::ImageSample { .. })), 0);
            assert_eq!(count(|op| matches!(op, IrOp::ImageQuerySize { .. })), 0);
        }
    }
}

#[test]
fn gathers_with_operands_that_cannot_be_honored_are_rejected() {
    let is_lifted = |op: u8, dim: u8| {
        let words = gather_words(&[(0, 0)], mimg(op, 0x1, dim, DATA, 0, 0, 0));
        match try_lift_words(ShaderStage::Fragment, &words) {
            Ok(_) => true,
            Err(ShaderError::UnsupportedInstruction { opcode, .. }) => {
                assert_eq!(opcode, u32::from(op));
                false
            }
            Err(err) => panic!("gather {op:#x} failed with {err}"),
        }
    };
    for op in 0x40..=0x5F {
        let honored = match op & 0x07 {
            0 | 7 => true,
            4 => !matches!(op, GATHER4_C_L | GATHER4_C_L_O),
            _ => false,
        };
        assert_eq!(is_lifted(op, DIM_2D), honored, "gather {op:#x}");
    }
    for op in [GATHER4_L, GATHER4_L_O] {
        for dim in 0..8 {
            assert_eq!(
                is_lifted(op, dim),
                matches!(dim, DIM_2D | DIM_2D_ARRAY),
                "gather {op:#x} dim {dim}"
            );
        }
    }
    assert!(is_lifted(GATHER4_LZ, DIM_CUBE));
}

#[test]
fn gather_level_taps_share_the_texture_and_sampler_of_the_instruction() {
    let image = mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 8, 4);
    let plain = mimg(GATHER4_LZ, 0x1, DIM_2D, DATA, 0, 8, 4);
    let vgprs = level_vgprs([0.5, 0.5], 1.0);
    let leveled = lift_words(ShaderStage::Compute, &gather_words(&vgprs, image));
    let gathered = lift_words(ShaderStage::Compute, &gather_words(&vgprs, plain));
    assert_eq!(leveled.bindings, gathered.bindings);
    let Some((expected_texture, expected_sampler)) =
        instructions(&gathered).find_map(|inst| match inst.op {
            IrOp::ImageGather {
                texture, sampler, ..
            } => Some((texture, sampler)),
            _ => None,
        })
    else {
        panic!("gather4_lz must emit a gather");
    };
    let mut taps = 0;
    for inst in instructions(&leveled) {
        match inst.op {
            IrOp::ImageSample {
                texture,
                sampler,
                dim,
                ..
            } => {
                assert_eq!((texture, sampler), (expected_texture, expected_sampler));
                assert_eq!(dim, ImageDim::D2);
                taps += 1;
            }
            IrOp::ImageQuerySize { texture, .. } => assert_eq!(texture, expected_texture),
            _ => {}
        }
    }
    assert_eq!(taps, 4);
}

#[test]
fn gathers_with_unorm_tfe_or_lwe_flags_are_rejected() {
    for op in [GATHER4_L, GATHER4] {
        for flag_bit in [12u32, 16, 17] {
            let [w0, w1] = mimg(op, 0x1, DIM_2D, DATA, 0, 0, 0);
            let flagged = [w0 | (1u32 << flag_bit), w1];
            let words = gather_words(&level_vgprs([0.5, 0.5], 1.0), flagged);
            assert!(
                matches!(
                    try_lift_words(ShaderStage::Compute, &words),
                    Err(ShaderError::UnsupportedInstruction { opcode, .. })
                        if opcode == u32::from(op)
                ),
                "op {op:#x} bit {flag_bit} must be rejected"
            );
        }
    }
}

fn eval_inline_gather(
    chain: MipChain,
    desc: SamplerDesc,
    vgprs: &[(u8, u32)],
) -> (Vec<u32>, Vec<f32>, Vec<[f32; 2]>) {
    let mut words = Vec::new();
    push_inline_sampler_movs(&mut words, 12, encode_gfx10_sampler_descriptor(desc));
    words.extend(gather_words(
        vgprs,
        mimg(GATHER4_L, 0x1, DIM_2D, DATA, 0, 0, 12),
    ));
    eval_gather_module(chain, &words, Some(desc))
}

#[test]
fn gather_level_honors_inline_sampler_lod_bounds_and_bias() {
    use SamplerFilter::{Linear, Nearest};
    for (min_lod, max_lod, bias, mipmap_mode, level, mip, expected_lod) in [
        (0.0f32, 0.0f32, 0.0f32, Nearest, 3.0f32, 0u16, 0.0f32),
        (0.0, 1.0, 0.0, Nearest, 4.0, 1, 1.0),
        (2.0, 12.0, 0.0, Nearest, 0.5, 2, 2.0),
        (2.0, 12.0, 0.0, Nearest, f32::NAN, 2, 2.0),
        (0.0, 12.0, -1.0, Nearest, 2.0, 1, 2.0),
        (0.0, 12.0, 0.5, Linear, 1.0, 2, 1.5),
    ] {
        let desc = SamplerDesc {
            min_lod_bits: min_lod.to_bits(),
            max_lod_bits: max_lod.to_bits(),
            mip_lod_bias_bits: bias.to_bits(),
            mipmap_mode,
            ..clamp_sampler_desc()
        };
        let (stored, lods, _) = eval_inline_gather(CHAIN, desc, &level_vgprs([0.0, 0.0], level));
        assert_eq!(stored, expected(mip, 0, 0, [[0, 0]; 4]), "level {level}");
        assert_eq!(lods, vec![expected_lod; 4], "level {level}");
    }
}

#[test]
fn gather_level_applies_subtexel_rounding_only_for_linear_inline_samplers() {
    let linear = clamp_sampler_desc();
    let nearest = SamplerDesc {
        mag_filter: SamplerFilter::Nearest,
        min_filter: SamplerFilter::Nearest,
        ..clamp_sampler_desc()
    };
    let vgprs = level_vgprs([(20.5 - 0.25 / 512.0) / 64.0, 10.5 / 32.0], 0.0);
    assert_eq!(
        eval_inline_gather(CHAIN, linear, &vgprs).0,
        expected(0, 0, 0, [[20, 11], [21, 11], [21, 10], [20, 10]])
    );
    assert_eq!(
        eval_inline_gather(CHAIN, nearest, &vgprs).0,
        expected(0, 0, 0, [[19, 11], [20, 11], [20, 10], [19, 10]])
    );
    let border_1x1 = MipChain {
        width: 1,
        height: 1,
        levels: 1,
    };
    let near_border = level_vgprs([0.4995, 0.4995], 0.0);
    assert_eq!(
        eval_inline_gather(border_1x1, nearest, &near_border).2,
        vec![[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]]
    );
    assert_eq!(
        eval_inline_gather(border_1x1, linear, &near_border).2,
        vec![[0.5, 1.5], [1.5, 1.5], [1.5, 0.5], [0.5, 0.5]]
    );
}
