// SPDX-License-Identifier: MIT

use std::ffi::OsString;

use uvr_shader_core::{
    BindingCount, DecodedContainer, EmissionErrorKind, IsaLifterSlot, LoweringFeatureFlags,
    RegisterContract, ResourceBinding, ResourceKind, RootArgumentKind, RootArgumentLayout,
    ShaderError, ShaderStage, SpirvEmitterSlot, UserSgprContent, UserSgprLayout, UserSgprSlot,
    WaveSize,
};

use crate::parse_args;
use crate::tests_spirv_support::{
    SMEM_SOFFSET_NULL, SOP1_OP_MOV_B32, SOP2_OP_ADD_I32, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
    default_target, mubuf_store_dword, smem_soff, sop1, sop2, sopp, target_with_features,
    v_mov_b32_sgpr, validate_spirv, vop1_mov_lit, words_to_bytes,
};

const DST_EXEC_LO: u8 = 126;
const SRC_LITERAL: u8 = 255;

fn global_inst_saddr(
    op: u8,
    vdst: u8,
    addr: u8,
    data: u8,
    saddr: u8,
    offset: i16,
    glc: bool,
) -> [u32; 2] {
    let off_bits = u32::from(u16::from_ne_bytes(offset.to_ne_bytes())) & 0x0FFF;
    let w0 = (0x37u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 16)
        | (2u32 << 14)
        | off_bits;
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(saddr & 0x7F) << 16)
        | (u32::from(data) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn build_global_compute_container(
    words: &[u32],
    wave_size: WaveSize,
    workgroup_size: [u32; 3],
) -> (DecodedContainer, RootArgumentLayout) {
    let root_layout = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 4,
    }]);
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size,
            workgroup_size,
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: vec![UserSgprSlot {
                first_sgpr: 2,
                content: UserSgprContent::RootConstants {
                    parameter: 0,
                    dword_offset: 0,
                    count_dwords: 4,
                },
            }],
            spilled_slots: Vec::new(),
        },
        content_digest: [0xA4; 32],
    };
    (container, root_layout)
}

#[test]
fn validates_global_load_store_atomics_and_smem_64bit_va_spirv() {
    let mut words = Vec::new();
    words.extend_from_slice(&smem_soff(0x01, 8, 2, SMEM_SOFFSET_NULL, 0x10));
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0040));
    words.extend_from_slice(&global_inst_saddr(0x0D, 2, 0, 0, 2, -16, false));
    words.extend_from_slice(&global_inst_saddr(0x1D, 0, 0, 2, 2, 32, false));

    words.extend_from_slice(&vop1_mov_lit(4, 0x0000_2000));
    words.extend_from_slice(&vop1_mov_lit(5, 0x0000_0001));
    words.extend_from_slice(&vop1_mov_lit(6, 0x0000_0005));
    words.extend_from_slice(&vop1_mov_lit(7, 0x0000_0002));
    words.extend_from_slice(&global_inst_saddr(0x32, 8, 4, 6, 0x7D, 0, true));
    words.extend_from_slice(&global_inst_saddr(0x31, 9, 4, 6, 0x7D, 4, true));
    words.extend_from_slice(&global_inst_saddr(0x40, 10, 4, 6, 0x7D, 8, true));

    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, DST_EXEC_LO, SRC_LITERAL), 0x5555_5555]);
    words.extend_from_slice(&global_inst_saddr(0x1C, 0, 4, 8, 0x7D, 12, false));
    words.extend_from_slice(&global_inst_saddr(0x18, 0, 4, 8, 0x7D, 13, false));
    words.extend_from_slice(&global_inst_saddr(0x1A, 0, 4, 8, 0x7D, 14, false));

    words.push(v_mov_b32_sgpr(11, 8));
    words.extend_from_slice(&mubuf_store_dword(9, 0));
    words.extend_from_slice(&mubuf_store_dword(10, 4));
    words.extend_from_slice(&mubuf_store_dword(11, 8));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };

    for (wave_size, workgroup_size, emulate_w64) in [
        (WaveSize::Wave32, [64, 1, 1], false),
        (WaveSize::Wave64, [64, 1, 1], false),
        (WaveSize::Wave64, [64, 1, 1], true),
        (WaveSize::Wave64, [48, 1, 1], true),
    ] {
        let (container, root_layout) =
            build_global_compute_container(&words, wave_size, workgroup_size);
        let Ok(module) = lifter.lift(&container, Some(&root_layout)) else {
            panic!("global VA shader must lift cleanly");
        };
        let mut target = default_target();
        if emulate_w64 {
            target.subgroup_max_size = Some(32);
        }
        let Ok(spv) = emitter.emit(&module, &target) else {
            panic!("global VA shader must emit cleanly");
        };
        validate_spirv(&spv.words);
    }

    let (container, root_layout) =
        build_global_compute_container(&words, WaveSize::Wave32, [64, 1, 1]);
    let Ok(module) = lifter.lift(&container, Some(&root_layout)) else {
        panic!("global VA shader must lift cleanly");
    };
    let mut no_bda = default_target().features;
    no_bda.remove(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS);
    assert_eq!(
        emitter.emit(&module, &target_with_features(no_bda)),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedGlobalMemory,
        })
    );
}

#[test]
fn validates_global_load_inside_loop_header_and_no_bda_flag() {
    let mut words = Vec::new();
    words.push(sop1(SOP1_OP_MOV_B32, 6, 0x80 + 4));
    words.extend_from_slice(&vop1_mov_lit(0, 0));
    words.extend_from_slice(&global_inst_saddr(0x0C, 2, 0, 0, 2, 0, false));
    words.push(sop2(SOP2_OP_ADD_I32, 6, 6, 0xC1));
    words.push(sopp(SOPP_OP_CBRANCH_SCC0, -4));
    words.extend_from_slice(&mubuf_store_dword(2, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let (container, root_layout) =
        build_global_compute_container(&words, WaveSize::Wave32, [64, 1, 1]);
    let Ok(module) = lifter.lift(&container, Some(&root_layout)) else {
        panic!("looping global VA shader must lift cleanly");
    };
    let Ok(spv) = emitter.emit(&module, &default_target()) else {
        panic!("looping global VA shader must emit cleanly");
    };
    validate_spirv(&spv.words);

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
        "--no-bda",
    ]
    .iter()
    .map(OsString::from)
    .collect();
    let Ok(opts) = parse_args(args) else {
        panic!("--no-bda flag must parse cleanly");
    };
    let Some(emit) = opts.emit else {
        panic!("emit options must be present");
    };
    assert!(!emit.target.supports_buffer_device_address());
}

#[test]
fn validates_fragment_sub_dword_global_store_with_helper_invocation_guard() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_1000));
    words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0001));
    words.extend_from_slice(&vop1_mov_lit(2, 0x0000_00CD));
    words.extend_from_slice(&global_inst_saddr(0x18, 0, 0, 2, 0x7D, 1, false));
    words.extend_from_slice(&global_inst_saddr(0x1A, 0, 0, 2, 0x7D, 2, false));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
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
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0xA5; 32],
    };

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("fragment sub-dword global store must lift cleanly");
    };
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, uvr_shader_core::IrOp::IsHelperInvocation))
    }));
    let Ok(spv) = emitter.emit(&module, &default_target()) else {
        panic!("fragment sub-dword global store must emit cleanly");
    };
    validate_spirv(&spv.words);
}
