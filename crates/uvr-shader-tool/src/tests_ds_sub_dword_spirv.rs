// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, DecodedContainer, EmissionErrorKind, IsaLifterSlot, LoweringFeatureFlags,
    RegisterContract, ResourceBinding, ResourceKind, ShaderError, ShaderStage, SpirvEmitterSlot,
    UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, default_target, exp_mrt, mubuf_store_dword, sop1, sopp,
    validate_spirv, vop1_mov_lit, words_to_bytes,
};

const DST_EXEC_LO: u8 = 126;
const DST_EXEC_HI: u8 = 127;
const SRC_LITERAL: u8 = 255;
const DS_WRITE_B8: u8 = 0x1E;
const DS_WRITE_B16: u8 = 0x1F;
const DS_READ_I8: u8 = 0x39;
const DS_READ_U8: u8 = 0x3A;
const DS_READ_I16: u8 = 0x3B;
const DS_READ_U16: u8 = 0x3C;
const DS_WRITE_B8_D16_HI: u8 = 0xA0;
const DS_WRITE_B16_D16_HI: u8 = 0xA1;
const DS_READ_U8_D16: u8 = 0xA2;
const DS_READ_U8_D16_HI: u8 = 0xA3;
const DS_READ_I8_D16: u8 = 0xA4;
const DS_READ_I8_D16_HI: u8 = 0xA5;
const DS_READ_U16_D16: u8 = 0xA6;
const DS_READ_U16_D16_HI: u8 = 0xA7;

fn ds_inst(op: u8, vdst: u8, addr: u8, data0: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | u32::from(offset);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn build_sub_dword_shader(with_divergent_exec: bool, wave_size: WaveSize) -> Vec<u32> {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0010));
    words.extend_from_slice(&vop1_mov_lit(1, 0x1234_5678));
    if with_divergent_exec {
        match wave_size {
            WaveSize::Wave32 => {
                words.extend_from_slice(&[
                    sop1(SOP1_OP_MOV_B32, DST_EXEC_LO, SRC_LITERAL),
                    0x00FF_00FF,
                ]);
            }
            WaveSize::Wave64 => {
                words.extend_from_slice(&[
                    sop1(SOP1_OP_MOV_B32, DST_EXEC_LO, SRC_LITERAL),
                    0x00FF_00FF,
                    sop1(SOP1_OP_MOV_B32, DST_EXEC_HI, SRC_LITERAL),
                    0x0F0F_0F0F,
                ]);
            }
        }
    }
    words.extend_from_slice(&ds_inst(DS_WRITE_B8, 0, 0, 1, 0));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16, 0, 0, 1, 2));
    words.extend_from_slice(&ds_inst(DS_WRITE_B8_D16_HI, 0, 0, 1, 4));
    words.extend_from_slice(&ds_inst(DS_WRITE_B16_D16_HI, 0, 0, 1, 6));

    words.extend_from_slice(&ds_inst(DS_READ_I8, 2, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_U8, 3, 0, 0, 1));
    words.extend_from_slice(&ds_inst(DS_READ_I16, 4, 0, 0, 2));
    words.extend_from_slice(&ds_inst(DS_READ_U16, 5, 0, 0, 6));
    words.extend_from_slice(&ds_inst(DS_READ_U8_D16, 6, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_U8_D16_HI, 6, 0, 0, 4));
    words.extend_from_slice(&ds_inst(DS_READ_I8_D16, 7, 0, 0, 0));
    words.extend_from_slice(&ds_inst(DS_READ_I8_D16_HI, 7, 0, 0, 4));
    words.extend_from_slice(&ds_inst(DS_READ_U16_D16, 8, 0, 0, 2));
    words.extend_from_slice(&ds_inst(DS_READ_U16_D16_HI, 8, 0, 0, 6));

    for (idx, reg) in (2u8..=8).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn validate_compute_sub_dword(
    wave_size: WaveSize,
    workgroup_size: [u32; 3],
    with_divergent_exec: bool,
    emulate_wave64: bool,
) {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let words = build_sub_dword_shader(with_divergent_exec, wave_size);
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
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
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x66; 32],
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("sub-dword DS compute shader must lift");
    };
    let mut target = default_target();
    if emulate_wave64 {
        target.subgroup_max_size = Some(32);
    }
    let Ok(spv) = emitter.emit(&module, &target) else {
        panic!("sub-dword DS compute shader must emit SPIR-V");
    };
    validate_spirv(&spv.words);
}

#[test]
fn validates_all_sub_dword_ds_opcodes_in_wave32_and_wave64_spirv() {
    validate_compute_sub_dword(WaveSize::Wave32, [64, 1, 1], false, false);
    validate_compute_sub_dword(WaveSize::Wave32, [64, 1, 1], true, false);
    validate_compute_sub_dword(WaveSize::Wave64, [64, 1, 1], false, false);
    validate_compute_sub_dword(WaveSize::Wave64, [64, 1, 1], true, true);
    validate_compute_sub_dword(WaveSize::Wave64, [48, 1, 1], true, true);
}

fn mimg_op(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[test]
fn validates_clamped_mimg_samples_end_to_end_with_spirv_val() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x3F00_0000));
    words.extend_from_slice(&vop1_mov_lit(1, 0x3E80_0000));
    words.extend_from_slice(&vop1_mov_lit(2, 0x3E00_0000));
    words.extend_from_slice(&vop1_mov_lit(3, 0x3D80_0000));
    words.extend_from_slice(&vop1_mov_lit(4, 0x3F40_0000));
    words.extend_from_slice(&vop1_mov_lit(5, 0x3F20_0000));
    words.extend_from_slice(&vop1_mov_lit(6, 0x4000_0000));
    words.extend_from_slice(&mimg_op(0x21, 0xF, 1, 8, 4, 0, 0));
    words.extend_from_slice(&mimg_op(0x23, 0xF, 1, 12, 0, 0, 0));
    words.extend_from_slice(&mimg_op(0x26, 0xF, 1, 16, 3, 0, 0));
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_3E01));
    words.extend_from_slice(&mimg_op(0x3B, 0x1, 1, 20, 0, 0, 0));
    words.extend_from_slice(&exp_mrt(0, [8, 12, 16, 20], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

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
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 8,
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
        content_digest: [0x67; 32],
    };
    let Ok(module) = lifter.lift(&container, None) else {
        panic!("clamped MIMG fragment shader must lift");
    };
    let Ok(spv) = emitter.emit(&module, &default_target()) else {
        panic!("clamped MIMG fragment shader must emit SPIR-V");
    };
    validate_spirv(&spv.words);

    let mut no_min_lod = default_target();
    no_min_lod
        .features
        .remove(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD);
    assert!(matches!(
        emitter.emit(&module, &no_min_lod),
        Err(ShaderError::EmissionFailed {
            reason: EmissionErrorKind::UnsupportedMinLod,
            ..
        })
    ));
}
