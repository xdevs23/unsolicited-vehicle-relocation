// SPDX-License-Identifier: MIT

use uvr_gfx_core::ImageComponentType;
use uvr_shader_core::{
    BindingCount, DecodedContainer, EmissionErrorKind, IsaLifterSlot, LoweringFeatureFlags,
    LoweringTarget, OptimizationProfile, RegisterContract, ResourceBinding, ResourceKind,
    ShaderError, ShaderStage, SpirvBinary, SpirvEmitterSlot, UserSgprLayout, WaveSize,
    optimize_module,
};

use crate::tests_spirv_support::{
    SOPP_OP_ENDPGM, default_target, mubuf_store_dword, sopp, target_with_features, validate_spirv,
    vop1_mov_lit, words_to_bytes,
};

const SPIRV_OP_CAPABILITY: u32 = 17;
const SPIRV_OP_TYPE_INT: u32 = 21;
const SPIRV_OP_TYPE_FLOAT: u32 = 22;
const SPIRV_OP_TYPE_IMAGE: u32 = 25;
const SPIRV_OP_F_CONVERT: u32 = 115;
const SPIRV_OP_F_ADD: u32 = 129;
const SPIRV_CAPABILITY_FLOAT64: u32 = 10;

const DS_MIN_I32: u32 = 0x05;
const DS_MIN_U32: u32 = 0x07;
const DS_MAX_U32: u32 = 0x08;
const DS_OR_B32: u32 = 0x0A;
const DS_WRITE_B32: u32 = 0x0D;
const DS_READ_B32: u32 = 0x36;
const MIMG_LOAD: u32 = 0x00;
const MIMG_STORE: u32 = 0x08;
const VOP3_AND_B32: u32 = 0x11B;
const VOP3_LSHRREV_B32: u32 = 0x116;
const VOP3_ASHRREV_I32: u32 = 0x118;
const VOP3_MUL_F32: u32 = 0x108;
const VOP3_ADD_F64: u32 = 0x164;
const VOP1_CVT_F16_F32: u32 = 0x0A;
const VOP1_CVT_F32_F16: u32 = 0x0B;
const VOP3P_DOT2_F32_F16: u32 = 0x13;
const TEXEL: u32 = 256 + 8;

const SAMPLED_SLOT: (u32, u32) = (0, 4);
const STORAGE_SLOT: (u32, u32) = (0, 8);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampledType {
    Unsigned,
    Signed,
    Float,
}

fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    (0x3F << 25) | (vdst << 17) | (op << 9) | (src0 & 0x1FF)
}

fn vop3(op: u32, vdst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [(0x35 << 26) | (op << 16) | vdst, (src1 << 9) | src0]
}

fn vop3p(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        (0x33 << 26) | (op << 16) | vdst,
        ((src[2] & 0x1FF) << 18) | ((src[1] & 0x1FF) << 9) | (src[0] & 0x1FF),
    ]
}

fn mimg_2d(op: u32, dmask: u32, slot: (u32, u32), d16: bool) -> [u32; 2] {
    [
        (0x3C << 26) | (op << 18) | (dmask << 8) | (1 << 3),
        (u32::from(d16) << 31) | (slot.1 << 16) | (8 << 8),
    ]
}

fn ds(op: u32, offset: u32, data: u32, vdst: u32) -> [u32; 2] {
    [
        (0x36 << 26) | (op << 18) | offset,
        (vdst << 24) | (data << 8),
    ]
}

fn emit(body: &[u32], target: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
    let mut words = body.to_vec();
    words.extend(mubuf_store_dword(20, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let binding = |(set, slot), kind| ResourceBinding::new(set, slot, kind, BindingCount::Fixed(1));
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
        bindings: vec![
            binding((0, 0), ResourceKind::StorageBuffer),
            binding(SAMPLED_SLOT, ResourceKind::SampledTexture),
            binding(STORAGE_SLOT, ResourceKind::StorageTexture),
        ],
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 3,
            wave_size: WaveSize::Wave32,
            workgroup_size: [8, 8, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x3C; 32],
    };
    let store = uvr_shader_registry::build_store();
    let (Ok(lifter), Ok(emitter)) = (
        store.one::<IsaLifterSlot>(),
        store.one::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    let module = match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("shader must lift: {err}"),
    };
    let optimized = match optimize_module(&module, OptimizationProfile::Tier2HotThroughput) {
        Ok(module) => module,
        Err(err) => panic!("shader must optimize: {err}"),
    };
    let tier2 = emitter.emit(&optimized, target)?;
    validate_spirv(&tier2.words);
    let tier1 = emitter.emit(&module, target)?;
    validate_spirv(&tier1.words);
    assert_eq!(tier1.image_component_types, tier2.image_component_types);
    Ok(tier1)
}

fn emit_default(body: &[u32]) -> SpirvBinary {
    match emit(body, &default_target()) {
        Ok(artifact) => artifact,
        Err(err) => panic!("shader must emit: {err}"),
    }
}

fn instructions(artifact: &SpirvBinary) -> Vec<(u32, &[u32])> {
    let mut rest = &artifact.words[5..];
    let mut out = Vec::new();
    while let Some(&head) = rest.first() {
        let Ok(len) = usize::try_from(head >> 16) else {
            panic!("instruction length must fit in usize");
        };
        out.push((head & 0xFFFF, &rest[1..len]));
        rest = &rest[len..];
    }
    out
}

fn has_opcode(artifact: &SpirvBinary, wanted: u32) -> bool {
    instructions(artifact)
        .iter()
        .any(|&(opcode, _)| opcode == wanted)
}

fn declares_float64(artifact: &SpirvBinary) -> bool {
    instructions(artifact).contains(&(SPIRV_OP_CAPABILITY, &[SPIRV_CAPABILITY_FLOAT64]))
}

fn image_sampled_types(artifact: &SpirvBinary) -> Vec<SampledType> {
    let all = instructions(artifact);
    all.iter()
        .filter(|&&(opcode, _)| opcode == SPIRV_OP_TYPE_IMAGE)
        .map(|&(_, operands)| {
            let sampled = operands[1];
            let declaration = all.iter().find(|&&(opcode, operands)| {
                matches!(opcode, SPIRV_OP_TYPE_INT | SPIRV_OP_TYPE_FLOAT) && operands[0] == sampled
            });
            match declaration {
                Some(&(SPIRV_OP_TYPE_FLOAT, [_, 32, ..])) => SampledType::Float,
                Some(&(SPIRV_OP_TYPE_INT, [_, 32, 0])) => SampledType::Unsigned,
                Some(&(SPIRV_OP_TYPE_INT, [_, 32, 1])) => SampledType::Signed,
                other => panic!("unexpected sampled type {other:?}"),
            }
        })
        .collect()
}

#[test]
fn texel_loads_declare_the_component_type_of_their_uses() {
    for (use_words, sampled, component) in [
        (
            vop3(VOP3_LSHRREV_B32, 20, 132, TEXEL),
            SampledType::Unsigned,
            ImageComponentType::Uint,
        ),
        (
            vop3(VOP3_ASHRREV_I32, 20, 132, TEXEL),
            SampledType::Signed,
            ImageComponentType::Sint,
        ),
        (
            vop3(VOP3_MUL_F32, 20, 240, TEXEL),
            SampledType::Float,
            ImageComponentType::Float,
        ),
    ] {
        let mut body = mimg_2d(MIMG_LOAD, 0x1, SAMPLED_SLOT, false).to_vec();
        body.extend(use_words);
        let artifact = emit_default(&body);
        assert_eq!(image_sampled_types(&artifact), [sampled]);
        assert_eq!(
            artifact.image_component_types.get(&SAMPLED_SLOT),
            Some(&component)
        );
    }
}

#[test]
fn texel_stores_declare_the_component_type_of_their_producers() {
    for (producer, sampled, component) in [
        (
            vop3(VOP3_LSHRREV_B32, 8, 132, 257),
            SampledType::Unsigned,
            ImageComponentType::Uint,
        ),
        (
            vop3(VOP3_ASHRREV_I32, 8, 132, 257),
            SampledType::Signed,
            ImageComponentType::Sint,
        ),
        (
            vop3(VOP3_MUL_F32, 8, 240, 257),
            SampledType::Float,
            ImageComponentType::Float,
        ),
    ] {
        let mut body = producer.to_vec();
        body.extend(mimg_2d(MIMG_STORE, 0x1, STORAGE_SLOT, false));
        let artifact = emit_default(&body);
        assert_eq!(image_sampled_types(&artifact), [sampled]);
        assert_eq!(
            artifact.image_component_types.get(&STORAGE_SLOT),
            Some(&component)
        );
    }
}

#[test]
fn groupshared_reductions_declare_the_component_type_of_their_atomics() {
    let without_16_bit = target_with_features(
        LoweringFeatureFlags::all() - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
    );
    let float_bits = vop3(VOP3_MUL_F32, 5, 240, 257);
    let index_bits = vop3(VOP3_LSHRREV_B32, 5, 132, 257);
    for (op, operand, sampled, component) in [
        (
            DS_OR_B32,
            index_bits,
            SampledType::Unsigned,
            ImageComponentType::Uint,
        ),
        (
            DS_MAX_U32,
            index_bits,
            SampledType::Unsigned,
            ImageComponentType::Uint,
        ),
        (
            DS_MIN_I32,
            vop3(VOP3_ASHRREV_I32, 5, 132, 257),
            SampledType::Signed,
            ImageComponentType::Sint,
        ),
        (
            DS_MIN_U32,
            float_bits,
            SampledType::Float,
            ImageComponentType::Float,
        ),
    ] {
        let mut body = vop1_mov_lit(4, 0xFFFF).to_vec();
        body.extend(operand);
        body.extend(ds(DS_WRITE_B32, 32, 4, 0));
        body.extend(ds(op, 32, 5, 0));
        body.extend(ds(DS_READ_B32, 32, 0, 8));
        body.extend(mimg_2d(MIMG_STORE, 0x1, STORAGE_SLOT, false));
        for target in [default_target(), without_16_bit] {
            let artifact = match emit(&body, &target) {
                Ok(artifact) => artifact,
                Err(err) => panic!("shader must emit: {err}"),
            };
            assert_eq!(image_sampled_types(&artifact), [sampled]);
            assert_eq!(
                artifact.image_component_types.get(&STORAGE_SLOT),
                Some(&component)
            );
        }
    }
}

#[test]
fn d16_integer_texels_convert_integer_widths_only() {
    let mut body = mimg_2d(MIMG_LOAD, 0x3, SAMPLED_SLOT, true).to_vec();
    body.extend(vop3(VOP3_AND_B32, 20, 135, TEXEL));
    body.extend(vop3(VOP3_LSHRREV_B32, 8, 129, 256 + 20));
    body.extend(mimg_2d(MIMG_STORE, 0x3, STORAGE_SLOT, true));
    let without_16_bit = target_with_features(
        LoweringFeatureFlags::all() - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
    );
    for target in [default_target(), without_16_bit] {
        let artifact = match emit(&body, &target) {
            Ok(artifact) => artifact,
            Err(err) => panic!("shader must emit: {err}"),
        };
        for slot in [SAMPLED_SLOT, STORAGE_SLOT] {
            assert_eq!(
                artifact.image_component_types.get(&slot),
                Some(&ImageComponentType::Uint)
            );
        }
        assert!(!has_opcode(&artifact, SPIRV_OP_F_CONVERT));
    }
}

#[test]
fn float_texel_packed_f16_unpack_and_d16_float_validate_without_16bit_features() {
    let without_16_bit = target_with_features(
        LoweringFeatureFlags::all() - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
    );

    let mut mixed_body = mimg_2d(MIMG_LOAD, 0x1, SAMPLED_SLOT, false).to_vec();
    mixed_body.extend(vop3(VOP3_MUL_F32, 21, 240, TEXEL));
    mixed_body.extend(vop3p(VOP3P_DOT2_F32_F16, 20, [TEXEL, TEXEL, 256 + 21]));
    mixed_body.extend(vop3(VOP3_LSHRREV_B32, 8, 132, 257));
    mixed_body.extend(mimg_2d(MIMG_STORE, 0x1, STORAGE_SLOT, false));
    for target in [default_target(), without_16_bit] {
        let artifact = match emit(&mixed_body, &target) {
            Ok(artifact) => artifact,
            Err(err) => panic!("mixed float/packed shader must emit: {err}"),
        };
        assert_eq!(
            artifact.image_component_types.get(&SAMPLED_SLOT),
            Some(&ImageComponentType::Float)
        );
        assert_eq!(
            artifact.image_component_types.get(&STORAGE_SLOT),
            Some(&ImageComponentType::Uint)
        );
    }

    let mut d16_float_body = mimg_2d(MIMG_LOAD, 0x3, SAMPLED_SLOT, true).to_vec();
    d16_float_body.push(vop1(VOP1_CVT_F32_F16, 20, TEXEL));
    d16_float_body.push(vop1(VOP1_CVT_F16_F32, 8, 256 + 20));
    d16_float_body.extend(mimg_2d(MIMG_STORE, 0x1, STORAGE_SLOT, true));
    for target in [default_target(), without_16_bit] {
        let artifact = match emit(&d16_float_body, &target) {
            Ok(artifact) => artifact,
            Err(err) => panic!("d16 float shader must emit: {err}"),
        };
        for slot in [SAMPLED_SLOT, STORAGE_SLOT] {
            assert_eq!(
                artifact.image_component_types.get(&slot),
                Some(&ImageComponentType::Float)
            );
        }
    }
}

#[test]
fn double_precision_addition_requires_and_declares_float64() {
    let mut body = vop1_mov_lit(8, 0x3FF8_0000).to_vec();
    body.extend(vop3(VOP3_ADD_F64, 20, 257, 240));
    let artifact = emit_default(&body);
    assert!(declares_float64(&artifact));
    assert!(has_opcode(&artifact, SPIRV_OP_F_ADD));

    let single = vop3(VOP3_MUL_F32, 20, 257, 240);
    assert!(!declares_float64(&emit_default(&single)));

    let without_float64 =
        target_with_features(LoweringFeatureFlags::all() - LoweringFeatureFlags::FLOAT64);
    assert!(matches!(
        emit(&body, &without_float64),
        Err(ShaderError::EmissionFailed {
            reason: EmissionErrorKind::UnsupportedPrecision,
            ..
        })
    ));
}
