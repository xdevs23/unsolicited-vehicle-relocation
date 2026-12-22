// SPDX-License-Identifier: MIT

use std::ffi::OsString;

use uvr_shader_core::{
    DecodedContainer, EmissionErrorKind, IsaLifterSlot, LoweringTarget, RegisterContract,
    ShaderError, ShaderStage, SpirvEmitterSlot, UserSgprContent, UserSgprLayout, UserSgprSlot,
    WaveSize,
};

use crate::parse_args;
use crate::tests_spirv_support::{
    SMEM_SOFFSET_NULL, SOP1_OP_MOV_B32, SOP2_OP_ADD_I32, SOP2_OP_LSHL_B32, SOP2_OP_OR_B32,
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_VCCZ, SOPP_OP_ENDPGM, VOPC_OP_CMP_EQ_U32,
    count_non_uniform_decorations, default_target, exp_mrt, mimg_sample, smem_soff, sop1, sop2,
    sopp, v_mov_b32_sgpr, v_readfirstlane_b32, validate_spirv, vopc, words_to_bytes,
};

fn sampler_heap_layout() -> (u8, UserSgprLayout) {
    (
        12,
        UserSgprLayout {
            slots: vec![
                UserSgprSlot {
                    first_sgpr: 8,
                    content: UserSgprContent::DescriptorTable {
                        parameter: 0,
                        max_dword_offset: 8,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 9,
                    content: UserSgprContent::RootConstants {
                        parameter: 1,
                        dword_offset: 0,
                        count_dwords: 2,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 11,
                    content: UserSgprContent::SamplerHeapBase,
                },
            ],
            spilled_slots: Vec::new(),
        },
    )
}

fn lift_emit(
    words: &[u32],
    user_sgpr_count: u8,
    user_sgpr_layout: UserSgprLayout,
    target: &LoweringTarget,
) -> Result<Vec<u32>, ShaderError> {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count,
            input_vgpr_count: 2,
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
        user_sgpr_layout,
        content_digest: [0x77; 32],
    };
    let module = lifter.lift(&container, None)?;
    emitter.emit(&module, target).map(|spv| spv.words)
}

#[test]
fn validates_draw_uniform_non_uniform_and_phi_sampler_heap_spirv() {
    let target = default_target();
    let (user_sgprs, layout) = sampler_heap_layout();

    let mut draw_uniform = vec![
        sop1(SOP1_OP_MOV_B32, 2, 9),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 14, 2, 0x84),
    ];
    draw_uniform.extend_from_slice(&smem_soff(0x03, 20, 8, SMEM_SOFFSET_NULL, 0x20));
    draw_uniform.extend_from_slice(&smem_soff(0x02, 0, 16, 14, 0));
    draw_uniform.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    draw_uniform.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    draw_uniform.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(spv_uniform) = lift_emit(&draw_uniform, user_sgprs, layout.clone(), &target) else {
        panic!("draw-uniform sampler heap SPIR-V must emit");
    };
    assert_eq!(count_non_uniform_decorations(&spv_uniform), 0);
    validate_spirv(&spv_uniform);

    let mut non_uniform = vec![
        v_readfirstlane_b32(2, 0),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 14, 2, 0x84),
    ];
    non_uniform.extend_from_slice(&smem_soff(0x03, 20, 8, SMEM_SOFFSET_NULL, 0x20));
    non_uniform.extend_from_slice(&smem_soff(0x02, 0, 16, 14, 0));
    non_uniform.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    non_uniform.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    non_uniform.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(spv_non_uniform) = lift_emit(&non_uniform, user_sgprs, layout.clone(), &target) else {
        panic!("non-uniform sampler heap SPIR-V must emit");
    };
    assert!(count_non_uniform_decorations(&spv_non_uniform) >= 4);
    validate_spirv(&spv_non_uniform);

    let mut phi_heap = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    phi_heap.extend_from_slice(&smem_soff(0x03, 20, 8, SMEM_SOFFSET_NULL, 0x20));
    phi_heap.push(sopp(SOPP_OP_CBRANCH_SCC0, 3));
    phi_heap.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    phi_heap.push(sopp(SOPP_OP_BRANCH, 2));
    phi_heap.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x20));
    phi_heap.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    phi_heap.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    phi_heap.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(spv_phi) = lift_emit(&phi_heap, user_sgprs, layout, &target) else {
        panic!("phi-merged sampler heap SPIR-V must emit");
    };
    assert_eq!(count_non_uniform_decorations(&spv_phi), 0);
    validate_spirv(&spv_phi);
}

#[test]
fn validates_vcc_divergent_phi_non_uniform_and_no_sampler_heap_flag() {
    let target = default_target();
    let (user_sgprs, layout) = sampler_heap_layout();

    let mut vcc_phi_heap = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    vcc_phi_heap.extend_from_slice(&smem_soff(0x03, 20, 8, SMEM_SOFFSET_NULL, 0x20));
    vcc_phi_heap.push(vopc(VOPC_OP_CMP_EQ_U32, 0x80, 0));
    vcc_phi_heap.push(sopp(SOPP_OP_CBRANCH_VCCZ, 3));
    vcc_phi_heap.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x00));
    vcc_phi_heap.push(sopp(SOPP_OP_BRANCH, 2));
    vcc_phi_heap.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    vcc_phi_heap.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    vcc_phi_heap.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    vcc_phi_heap.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(spv_vcc_phi) = lift_emit(&vcc_phi_heap, user_sgprs, layout.clone(), &target) else {
        panic!("vcc-divergent phi sampler heap SPIR-V must emit");
    };
    assert!(count_non_uniform_decorations(&spv_vcc_phi) >= 4);
    validate_spirv(&spv_vcc_phi);

    let mut draw_uniform = vec![
        sop1(SOP1_OP_MOV_B32, 2, 9),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 14, 2, 0x84),
    ];
    draw_uniform.extend_from_slice(&smem_soff(0x03, 20, 8, SMEM_SOFFSET_NULL, 0x20));
    draw_uniform.extend_from_slice(&smem_soff(0x02, 0, 16, 14, 0));
    draw_uniform.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    draw_uniform.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    draw_uniform.push(sopp(SOPP_OP_ENDPGM, 0));

    let args: Vec<OsString> = [
        "shader.dxbc",
        "--emit-spirv",
        "out.spv",
        "--subgroup-size",
        "32",
        "--subgroup-min",
        "32",
        "--subgroup-max",
        "64",
        "--max-shared-bytes",
        "32768",
        "--max-ubo-bytes",
        "65536",
        "--no-sampler-heap",
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    let Ok(opts) = parse_args(args) else {
        panic!("--no-sampler-heap flag must parse");
    };
    let Some(emit) = opts.emit else {
        panic!("emit request must be present");
    };
    assert!(!emit.target.supports_sampler_heap_indexing());
    assert_eq!(
        lift_emit(&draw_uniform, user_sgprs, layout, &emit.target),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedSamplerHeapIndexing,
        })
    );
}

#[test]
fn validates_root_constant_arithmetic_push_constant_spirv() {
    let target = default_target();
    let rc_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 0,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::RootConstants {
                    parameter: 2,
                    dword_offset: 0,
                    count_dwords: 4,
                },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let mut rc_arith = vec![
        sop2(SOP2_OP_ADD_I32, 6, 6, 0x80 + 49),
        sop2(SOP2_OP_LSHL_B32, 4, 6, 0x84),
        sop2(SOP2_OP_OR_B32, 4, 4, 0x88),
    ];
    rc_arith.extend_from_slice(&smem_soff(0x08, 12, 0, 4, 0));
    rc_arith.push(v_mov_b32_sgpr(0, 12));
    rc_arith.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    rc_arith.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(spv_rc) = lift_emit(&rc_arith, 10, rc_layout, &target) else {
        panic!("root constant arithmetic SPIR-V must emit");
    };
    validate_spirv(&spv_rc);
}
