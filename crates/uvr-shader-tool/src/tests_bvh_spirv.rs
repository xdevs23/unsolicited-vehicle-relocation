// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    DecodedContainer, IsaLifterSlot, LoweringFeatureFlags, RegisterContract, ResourceKind,
    ShaderStage, SpirvEmitterSlot, UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_CBRANCH_VCCZ, SOPP_OP_ENDPGM, VOPC_OP_CMP_EQ_U32, default_target,
    mubuf_store_dword, sop1, sopp, target_with_features, validate_spirv, vop1_mov_lit, vopc,
    words_to_bytes,
};

const MIMG_OP_IMAGE_BVH_INTERSECT_RAY: u8 = 0xE6;
const MIMG_OP_IMAGE_BVH64_INTERSECT_RAY: u8 = 0xE7;
const DESCRIPTOR_SGPR: u8 = 8;
const LITERAL: u8 = 255;

fn inline_bvh_descriptor() -> Vec<u32> {
    [0x1234_5600, 0x8000_0000, u32::MAX, 0x8900_03FF]
        .into_iter()
        .zip(DESCRIPTOR_SGPR..)
        .flat_map(|(word, sgpr)| [sop1(SOP1_OP_MOV_B32, sgpr, LITERAL), word])
        .collect()
}

fn encode_bvh_nsa(
    op: u8,
    dmask: u8,
    vdata: u8,
    srsrc: u8,
    vaddrs: &[u8],
    r128: bool,
    a16: bool,
) -> Vec<u32> {
    let Some((&first_reg, rest)) = vaddrs.split_first() else {
        panic!("vaddrs must be non-empty");
    };
    let mut extra_words = Vec::new();
    for chunk in rest.chunks(4) {
        let mut bytes = [0u8; 4];
        for (slot, &reg) in bytes.iter_mut().zip(chunk) {
            *slot = reg;
        }
        extra_words.push(u32::from_le_bytes(bytes));
    }
    let Ok(nsa_dwords) = u32::try_from(extra_words.len()) else {
        panic!("NSA dword count overflow");
    };
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(r128) << 15)
        | (u32::from(dmask & 0xF) << 8)
        | (nsa_dwords << 1)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from(a16) << 30)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(first_reg);
    let mut words = Vec::with_capacity(2 + extra_words.len());
    words.push(w0);
    words.push(w1);
    words.extend(extra_words);
    words
}

fn lift_and_validate_bvh(
    words: &[u32],
    wave_size: WaveSize,
    features: LoweringFeatureFlags,
    emulate_wave64: bool,
) {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x71u8; 32],
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("BVH compute shader must lift cleanly");
    };
    assert!(module.bindings.iter().all(|b| matches!(
        b.kind,
        ResourceKind::StorageBuffer | ResourceKind::GlobalVaTable
    )));
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::GlobalVaTable)
    );
    let mut target = target_with_features(features);
    if emulate_wave64 {
        target.subgroup_min_size = Some(32);
        target.subgroup_max_size = Some(32);
    }
    let spv = match emitter.emit(&module, &target) {
        Ok(spv) => spv,
        Err(err) => panic!("BVH compute shader must emit SPIR-V cleanly: {err}"),
    };
    validate_spirv(&spv.words);
}

#[test]
fn emits_valid_spirv_for_bvh32_and_bvh64_with_and_without_a16_and_fp16() {
    let vaddrs11 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let vaddrs12 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let cases: &[(u8, bool, &[u8])] = &[
        (MIMG_OP_IMAGE_BVH_INTERSECT_RAY, false, &vaddrs11),
        (MIMG_OP_IMAGE_BVH_INTERSECT_RAY, true, &vaddrs11[..8]),
        (MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, false, &vaddrs12),
        (MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, true, &vaddrs12[..9]),
    ];
    let no_fp16 = LoweringFeatureFlags::all() - LoweringFeatureFlags::FLOAT16;
    let no_16_bit = no_fp16 - LoweringFeatureFlags::INT16;

    for &(op, a16, vaddrs) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0008));
        words.extend(inline_bvh_descriptor());
        words.extend_from_slice(&encode_bvh_nsa(
            op,
            0xF,
            0,
            DESCRIPTOR_SGPR,
            vaddrs,
            true,
            a16,
        ));
        for lane in 0..4u8 {
            words.extend_from_slice(&mubuf_store_dword(lane, u16::from(lane) * 4));
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        for features in [default_target().features, no_fp16, no_16_bit] {
            lift_and_validate_bvh(&words, WaveSize::Wave32, features, false);
            lift_and_validate_bvh(&words, WaveSize::Wave64, features, true);
        }
    }
}

#[test]
fn emits_valid_spirv_for_bvh_inside_loop_header_and_wave64() {
    let vaddrs11 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_000C));
    let loop_start = words.len();
    words.extend(inline_bvh_descriptor());
    words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        0,
        DESCRIPTOR_SGPR,
        &vaddrs11,
        true,
        false,
    ));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, 0xC1, 0));
    let Ok(back_dwords) = i16::try_from(words.len() + 1 - loop_start) else {
        panic!("loop back-edge offset overflow");
    };
    words.push(sopp(SOPP_OP_CBRANCH_VCCZ, -back_dwords));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    lift_and_validate_bvh(&words, WaveSize::Wave32, default_target().features, false);
    lift_and_validate_bvh(&words, WaveSize::Wave64, default_target().features, true);
}

#[test]
fn emits_valid_spirv_for_fetched_bvh64_with_64bit_buffer_offset() {
    let smem_load_x4 = |sdata: u8, sbase: u8, offset: u32| -> [u32; 2] {
        let w0 = (0x3Du32 << 26)
            | (0x02u32 << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from((sbase / 2) & 0x3F);
        let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
        [w0, w1]
    };
    let vaddrs12 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let mut words = Vec::new();
    words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
    words.extend_from_slice(&vop1_mov_lit(0, 0x2468_AF05));
    words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0002));
    words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
        0xF,
        12,
        4,
        &vaddrs12,
        true,
        false,
    ));
    words.extend_from_slice(&mubuf_store_dword(12, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x72u8; 32],
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("fetched bvh64 shader must lift cleanly");
    };
    let target = default_target();
    let spv = match emitter.emit(&module, &target) {
        Ok(spv) => spv,
        Err(err) => panic!("fetched bvh64 shader must emit SPIR-V cleanly: {err}"),
    };
    validate_spirv(&spv.words);
}
