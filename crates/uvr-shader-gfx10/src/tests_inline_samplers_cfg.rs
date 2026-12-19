// SPDX-License-Identifier: MIT

use uvr_gfx10_desc::encode_gfx10_sampler_descriptor;
use uvr_shader_core::{BindingCount, ResourceBinding, ResourceKind};

use crate::opcodes::{
    SOP2_OP_ADD_U32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, VOP3_ADD_CO_U32,
};
use crate::tests_inline_samplers::{
    clamp_sampler_desc, exp_mrt, lift_fragment, mimg_sample, push_inline_sampler_movs,
    repeat_sampler_desc, smem, sopp,
};

fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    let w0 =
        (0x35u32 << 26) | (u32::from(op) << 16) | (u32::from(sdst & 0x7F) << 8) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF) | (u32::from(src1 & 0x1FF) << 9);
    [w0, w1]
}

fn i16_offset(words: usize) -> i16 {
    let Ok(offset) = i16::try_from(words) else {
        panic!("branch offset {words} must fit in i16");
    };
    offset
}

fn neg_i16_offset(words: usize) -> i16 {
    let Ok(positive) = i16::try_from(words) else {
        panic!("backward branch distance {words} must fit in i16");
    };
    -positive
}

fn assert_no_inline_samplers(words: &[u32]) {
    let module = lift_fragment(words, Vec::new());
    let samplers: Vec<ResourceKind> = module
        .bindings
        .iter()
        .filter(|b| b.kind.is_sampler())
        .map(|b| b.kind)
        .collect();
    assert_eq!(samplers, vec![ResourceKind::Sampler]);
}

#[test]
fn clears_inline_sampler_when_sgpr_is_overwritten_by_sop2_vop3b_or_smem() {
    let clamp_words = encode_gfx10_sampler_descriptor(clamp_sampler_desc());

    let mut sop2_clobber = Vec::new();
    sop2_clobber.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut sop2_clobber, 0, clamp_words);
    sop2_clobber.push(sop2(SOP2_OP_ADD_U32, 1, 1, 0x81));
    sop2_clobber.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    sop2_clobber.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    sop2_clobber.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_no_inline_samplers(&sop2_clobber);

    let mut vop3b_clobber = Vec::new();
    vop3b_clobber.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut vop3b_clobber, 0, clamp_words);
    vop3b_clobber.extend_from_slice(&vop3b(VOP3_ADD_CO_U32, 2, 1, 256, 257));
    vop3b_clobber.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    vop3b_clobber.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    vop3b_clobber.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_no_inline_samplers(&vop3b_clobber);

    let mut smem_clobber = Vec::new();
    smem_clobber.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut smem_clobber, 0, clamp_words);
    smem_clobber.extend_from_slice(&smem(0x00, 2, 8, 0x00));
    smem_clobber.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    smem_clobber.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    smem_clobber.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_no_inline_samplers(&smem_clobber);
}

#[test]
fn handles_divergent_and_matching_converging_cfg_branches() {
    let clamp = clamp_sampler_desc();
    let clamp_words = encode_gfx10_sampler_descriptor(clamp);
    let repeat_words = encode_gfx10_sampler_descriptor(repeat_sampler_desc());

    let mut branch_a = Vec::new();
    push_inline_sampler_movs(&mut branch_a, 0, clamp_words);
    let mut branch_b = Vec::new();
    push_inline_sampler_movs(&mut branch_b, 0, repeat_words);

    let mut divergent = Vec::new();
    divergent.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    divergent.push(sopp(SOPP_OP_CBRANCH_SCC0, i16_offset(branch_a.len() + 1)));
    divergent.extend_from_slice(&branch_a);
    divergent.push(sopp(SOPP_OP_BRANCH, i16_offset(branch_b.len())));
    divergent.extend_from_slice(&branch_b);
    divergent.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    divergent.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    divergent.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_no_inline_samplers(&divergent);

    let mut converging = Vec::new();
    converging.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    converging.push(sopp(SOPP_OP_CBRANCH_SCC0, i16_offset(branch_a.len() + 1)));
    converging.extend_from_slice(&branch_a);
    converging.push(sopp(SOPP_OP_BRANCH, i16_offset(branch_a.len())));
    converging.extend_from_slice(&branch_a);
    converging.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    converging.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    converging.push(sopp(SOPP_OP_ENDPGM, 0));

    let converging_mod = lift_fragment(&converging, Vec::new());
    let inline: Vec<_> = converging_mod
        .bindings
        .iter()
        .filter_map(|b| b.kind.inline_sampler())
        .collect();
    assert_eq!(inline, vec![clamp]);
}

#[test]
fn clears_inline_sampler_when_loop_back_edge_overwrites_sgpr_after_sample() {
    let clamp_words = encode_gfx10_sampler_descriptor(clamp_sampler_desc());
    let mut words = Vec::new();
    words.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut words, 0, clamp_words);

    let loop_start = words.len();
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    words.push(sop2(SOP2_OP_ADD_U32, 1, 1, 0x81));
    let back_delta = words.len() + 1 - loop_start;
    words.push(sopp(SOPP_OP_CBRANCH_SCC0, neg_i16_offset(back_delta)));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    assert_no_inline_samplers(&words);
}

fn vop1_mov_sgpr(vdst: u8, sgpr: u8) -> u32 {
    0x7E00_0200 | (u32::from(vdst) << 17) | u32::from(sgpr)
}

#[test]
fn inline_sampler_avoids_explicit_non_set2_sampler_and_preserves_uniform_buffer() {
    let clamp = clamp_sampler_desc();
    let clamp_words = encode_gfx10_sampler_descriptor(clamp);

    let mut words_set0_sampler = Vec::new();
    words_set0_sampler.extend_from_slice(&smem(0x08, 16, 12, 0x00));
    words_set0_sampler.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut words_set0_sampler, 0, clamp_words);
    words_set0_sampler.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    words_set0_sampler.push(vop1_mov_sgpr(3, 16));
    words_set0_sampler.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words_set0_sampler.push(sopp(SOPP_OP_ENDPGM, 0));

    let explicit_set0_sampler = vec![
        ResourceBinding::new(0, 3, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(1, 1, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
        ResourceBinding::new(0, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
    ];
    let mod_set0 = lift_fragment(&words_set0_sampler, explicit_set0_sampler);
    assert!(mod_set0.bindings.contains(&ResourceBinding::new(
        0,
        3,
        ResourceKind::UniformBuffer,
        BindingCount::Fixed(1),
    )));
    let inline_set0: Vec<(u32, u32)> = mod_set0
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::InlineSampler(clamp))
        .map(|b| (b.set, b.binding))
        .collect();
    assert_eq!(inline_set0.len(), 1);
    assert_eq!(inline_set0[0].0, 2);
    assert!(inline_set0[0].1 >= 1);

    let mut words_ubo0 = Vec::new();
    words_ubo0.extend_from_slice(&smem(0x08, 16, 0, 0x00));
    words_ubo0.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut words_ubo0, 0, clamp_words);
    words_ubo0.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    words_ubo0.push(vop1_mov_sgpr(3, 16));
    words_ubo0.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words_ubo0.push(sopp(SOPP_OP_ENDPGM, 0));

    let explicit_set3_sampler = vec![
        ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(1, 1, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
        ResourceBinding::new(3, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
    ];
    let mod_ubo0 = lift_fragment(&words_ubo0, explicit_set3_sampler);
    assert!(mod_ubo0.bindings.contains(&ResourceBinding::new(
        0,
        0,
        ResourceKind::UniformBuffer,
        BindingCount::Fixed(1),
    )));
    let inline_ubo0: Vec<(u32, u32)> = mod_ubo0
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::InlineSampler(clamp))
        .map(|b| (b.set, b.binding))
        .collect();
    assert_eq!(inline_ubo0.len(), 1);
    assert_eq!(inline_ubo0[0].0, 2);
    assert!(inline_ubo0[0].1 >= 1);
}
