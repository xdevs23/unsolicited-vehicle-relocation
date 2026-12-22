// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx10_desc::{decode_gfx10_inline_sampler_descriptor, encode_gfx10_sampler_descriptor};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, CompareOp, DecodedContainer, ImageDim, ImageSampleLod, IrBlock, IrInst,
    IrModule, IrOp, IrType, IsaLifterSlot, RegisterContract, ResourceBinding, ResourceKind,
    ResourceRef, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, SamplerRef,
    ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::lift_bindings::reconcile_bindings;
use crate::opcodes::{SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPK_OP_MOVK_I32, SOPP_OP_ENDPGM};
use crate::operand::{SMEM_SOFFSET_NULL, SRC_LITERAL};
use crate::register;

pub(crate) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub(crate) fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

pub(crate) fn sop1_lit(op: u8, sdst: u8, literal: u32) -> [u32; 2] {
    let Ok(lit_src) = u8::try_from(SRC_LITERAL) else {
        panic!("SRC_LITERAL must fit in u8");
    };
    [sop1(op, sdst, lit_src), literal]
}

pub(crate) fn sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub(crate) fn smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [
        w0,
        (u32::from(SMEM_SOFFSET_NULL) << 25) | (offset & 0x001F_FFFF),
    ]
}

pub(crate) fn mimg_op(
    op: u8,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub(crate) fn mimg_sample(
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    mimg_op(0x20, dmask, dim, vdata, vaddr, srsrc, ssamp)
}

pub(crate) fn exp_mrt(target: u8, vsrc: [u8; 4], done: bool) -> [u32; 2] {
    let done_bit = if done { 1u32 << 11 } else { 0 };
    [
        (0x3Eu32 << 26) | done_bit | (u32::from(target & 0x3F) << 4) | 0xF,
        u32::from_le_bytes(vsrc),
    ]
}

pub(crate) fn push_inline_sampler_movs(out: &mut Vec<u32>, base_sgpr: u8, words: [u32; 4]) {
    if let Ok(imm) = i16::try_from(i32::from_ne_bytes(words[0].to_ne_bytes())) {
        out.push(sopk(SOPK_OP_MOVK_I32, base_sgpr, imm));
    } else {
        out.extend_from_slice(&sop1_lit(SOP1_OP_MOV_B32, base_sgpr, words[0]));
    }
    for lane in 1u8..4 {
        let word = words[usize::from(lane)];
        let reg = base_sgpr.wrapping_add(lane);
        if word == 0 {
            out.push(sop1(SOP1_OP_MOV_B32, reg, 0x80));
        } else {
            out.extend_from_slice(&sop1_lit(SOP1_OP_MOV_B32, reg, word));
        }
    }
}

pub(crate) fn clamp_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 12.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

pub(crate) fn repeat_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::Repeat,
        address_v: SamplerAddressMode::Repeat,
        address_w: SamplerAddressMode::Repeat,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 8.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

pub(crate) fn lift_fragment(words: &[u32], bindings: Vec<ResourceBinding>) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count: 10,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [21u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

#[test]
fn decodes_inline_static_sampler_and_deduplicates_identical_descriptors() {
    let clamp = clamp_sampler_desc();
    let clamp_words = encode_gfx10_sampler_descriptor(clamp);
    let mut words = Vec::new();
    words.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut words, 0, clamp_words);
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    push_inline_sampler_movs(&mut words, 12, clamp_words);
    words.extend_from_slice(&mimg_sample(0xF, 1, 4, 0, 4, 12));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], false));
    words.extend_from_slice(&exp_mrt(1, [4, 5, 6, 7], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words, Vec::new());
    let sampler_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::ImageSample {
                sampler: SamplerRef::Binding(sampler_binding),
                ..
            } => Some(sampler_binding),
            _ => None,
        })
        .collect();
    assert_eq!(sampler_bindings, vec![0, 0]);
    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding::new(1, 1, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(
                2,
                0,
                ResourceKind::InlineSampler(clamp),
                BindingCount::Fixed(1)
            ),
        ]
    );
}

#[test]
fn separates_inline_samplers_from_dynamic_table_samplers_without_collision() {
    let clamp = clamp_sampler_desc();
    let repeat = repeat_sampler_desc();
    let mut words = Vec::new();
    words.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    words.extend_from_slice(&smem(0x02, 12, 2, 0x00));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 12));
    push_inline_sampler_movs(&mut words, 0, encode_gfx10_sampler_descriptor(clamp));
    words.extend_from_slice(&mimg_sample(0xF, 1, 4, 0, 4, 0));
    push_inline_sampler_movs(&mut words, 16, encode_gfx10_sampler_descriptor(repeat));
    words.extend_from_slice(&mimg_sample(0xF, 1, 8, 0, 4, 16));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], false));
    words.extend_from_slice(&exp_mrt(1, [4, 5, 6, 7], false));
    words.extend_from_slice(&exp_mrt(2, [8, 9, 10, 11], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words, Vec::new());
    let sample_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::ImageSample {
                sampler: SamplerRef::Binding(sampler_binding),
                ..
            } => Some(sampler_binding),
            _ => None,
        })
        .collect();
    assert_eq!(sample_bindings.len(), 3);
    assert_eq!(sample_bindings[0], 0);
    assert_ne!(sample_bindings[1], 0);
    assert_ne!(sample_bindings[2], 0);
    assert_ne!(sample_bindings[1], sample_bindings[2]);

    let samplers: Vec<(u32, Option<SamplerDesc>)> = module
        .bindings
        .iter()
        .filter(|b| b.kind.is_sampler())
        .map(|b| (b.binding, b.kind.inline_sampler()))
        .collect();
    assert_eq!(
        samplers,
        vec![
            (0, None),
            (sample_bindings[1], Some(clamp)),
            (sample_bindings[2], Some(repeat)),
        ]
    );
}

#[test]
fn decodes_s_mov_b64_operands_and_negative_s_movk_i32() {
    let mut words_a = Vec::new();
    words_a.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    words_a.extend_from_slice(&sop1_lit(SOP1_OP_MOV_B64, 0, 0x0000_0092));
    words_a.push(sop1(SOP1_OP_MOV_B64, 2, 0xF2));
    words_a.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    words_a.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words_a.push(sopp(SOPP_OP_ENDPGM, 0));

    let mod_a = lift_fragment(&words_a, Vec::new());
    let expected_a =
        decode_gfx10_inline_sampler_descriptor([0x0000_0092, 0, 0, 0x3FF0_0000], false);
    assert_eq!(
        mod_a
            .bindings
            .iter()
            .filter_map(|b| b.kind.inline_sampler())
            .collect::<Vec<_>>(),
        vec![expected_a]
    );

    let mut words_b = Vec::new();
    words_b.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    words_b.push(sop1(SOP1_OP_MOV_B64, 0, 0xC1));
    words_b.push(sopk(SOPK_OP_MOVK_I32, 0, -14));
    words_b.push(sop1(SOP1_OP_MOV_B64, 2, 0x80));
    words_b.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 4, 0));
    words_b.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words_b.push(sopp(SOPP_OP_ENDPGM, 0));

    let mod_b = lift_fragment(&words_b, Vec::new());
    let expected_b =
        decode_gfx10_inline_sampler_descriptor([0xFFFF_FFF2, 0xFFFF_FFFF, 0, 0], false);
    assert_eq!(expected_b.compare_op, None);
    assert_eq!(
        mod_b
            .bindings
            .iter()
            .filter_map(|b| b.kind.inline_sampler())
            .collect::<Vec<_>>(),
        vec![expected_b]
    );
}

#[test]
fn decodes_inline_compare_non_compare_and_all_zero_hardware_samplers() {
    let hw_zero_cmp = [0x0000_0092, 0x00C0_0000, 0x1450_0000, 0x0000_0000];
    let hw_less_and_bit29 = [0x0000_1092, 0x00C0_0000, 0x1450_0000, 1u32 << 29];
    let hw_all_zero = [0, 0, 0, 0];

    let mut words = Vec::new();
    words.extend_from_slice(&smem(0x03, 4, 8, 0x20));
    push_inline_sampler_movs(&mut words, 0, hw_zero_cmp);
    words.extend_from_slice(&mimg_op(0x28, 0x1, 1, 0, 0, 4, 0));
    push_inline_sampler_movs(&mut words, 12, hw_less_and_bit29);
    words.extend_from_slice(&mimg_op(0x28, 0x1, 1, 1, 0, 4, 12));
    words.extend_from_slice(&mimg_op(0x20, 0xF, 1, 4, 0, 4, 12));
    push_inline_sampler_movs(&mut words, 16, hw_all_zero);
    words.extend_from_slice(&mimg_op(0x20, 0xF, 1, 8, 0, 4, 16));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 4, 8], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words, Vec::new());
    assert!(
        module
            .bindings
            .iter()
            .all(|b| !matches!(b.kind, ResourceKind::Sampler))
    );
    let inline: Vec<(u32, SamplerDesc)> = module
        .bindings
        .iter()
        .filter_map(|b| b.kind.inline_sampler().map(|d| (b.binding, d)))
        .collect();
    assert_eq!(inline.len(), 4);
    assert_eq!(inline[0].1.compare_op, Some(CompareOp::Never));
    assert_eq!(inline[1].1.compare_op, Some(CompareOp::Less));
    assert_eq!(inline[2].1.compare_op, None);
    assert_eq!(inline[3].1.address_u, SamplerAddressMode::Repeat);
    assert_eq!(inline[3].1.address_v, SamplerAddressMode::Repeat);
    assert_eq!(inline[3].1.address_w, SamplerAddressMode::Repeat);
    assert_eq!(inline[3].1.mag_filter, SamplerFilter::Nearest);
    assert_eq!(inline[3].1.min_filter, SamplerFilter::Nearest);
    assert_eq!(inline[3].1.mipmap_mode, SamplerFilter::Nearest);
    assert_eq!(inline[3].1.compare_op, None);
}

#[test]
fn reconcile_bindings_keeps_inline_samplers_on_set2_and_never_attaches_to_other_sets() {
    let clamp = clamp_sampler_desc();
    let blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            IrInst {
                result: Some(ValueId(0)),
                result_type: IrType::Scalar(ScalarType::F32),
                op: IrOp::Const { bits: 0 },
            },
            IrInst {
                result: Some(ValueId(1)),
                result_type: IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::F32,
                },
                op: IrOp::ImageSample {
                    texture: ResourceRef::Binding(0),
                    sampler: SamplerRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(0),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            },
            IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::Return,
            },
        ],
    }];
    let inline = BTreeMap::from([(0u32, clamp)]);

    let explicit_set2 = vec![
        ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
        ResourceBinding::new(2, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
    ];
    assert_eq!(
        reconcile_bindings(&explicit_set2, &blocks, &inline),
        vec![
            ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(
                2,
                0,
                ResourceKind::InlineSampler(clamp),
                BindingCount::Fixed(1)
            ),
        ]
    );

    let explicit_set0_sampler = vec![
        ResourceBinding::new(0, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
        ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
    ];
    let reconciled_non_set2 = reconcile_bindings(&explicit_set0_sampler, &blocks, &inline);
    assert_eq!(
        reconciled_non_set2,
        vec![
            ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(
                2,
                0,
                ResourceKind::InlineSampler(clamp),
                BindingCount::Fixed(1)
            ),
        ]
    );
}
