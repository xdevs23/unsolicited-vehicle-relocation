// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, DecodedContainer, InterpolationMode, IsaLifterSlot, LoweringFeatureFlags,
    RegisterContract, ResourceBinding, ResourceKind, ShaderStage, SpirvEmitterSlot, UserSgprLayout,
    WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, default_target, exp_mrt, mubuf_store_dword, sop1, sopp,
    target_with_features, v_mov_b32_sgpr, validate_spirv, vop1_mov_lit, vopc, words_to_bytes,
};

const VOP3_INTERP_P1LL_F16: u16 = 0x342;
const VOP3_INTERP_P1LV_F16: u16 = 0x343;
const VOP3_INTERP_P2_F16: u16 = 0x35A;
const DST_EXEC_LO: u8 = 126;
const SRC_LITERAL: u8 = 255;

#[derive(Clone, Copy)]
struct VintrpF16Enc {
    op: u16,
    vdst: u8,
    attr: u8,
    chan: u8,
    high: bool,
    clamp: bool,
    vsrc0: u8,
    vsrc2: Option<u8>,
}

fn vintrp_f16(enc: VintrpF16Enc) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(enc.op & 0x3FF) << 16)
        | (u32::from(enc.clamp) << 15)
        | u32::from(enc.vdst);
    let s0 =
        u32::from(enc.attr & 0x3F) | (u32::from(enc.chan & 0x3) << 6) | (u32::from(enc.high) << 8);
    let s1 = 256u32 + u32::from(enc.vsrc0);
    let s2 = enc.vsrc2.map_or(0, |reg| 256u32 + u32::from(reg));
    let w1 = (s2 << 18) | (s1 << 9) | s0;
    [w0, w1]
}

fn vopc_e64(op: u8, sdst: u8, src0: u16, src1: u16, opsel: u8) -> [u32; 2] {
    let w0 =
        (0x35u32 << 26) | (u32::from(op) << 16) | (u32::from(opsel & 0xF) << 11) | u32::from(sdst);
    let w1 = (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn global_inst(op: u8, vdst: u8, addr: u8, data: u8, offset: i16) -> [u32; 2] {
    let off_bits = u32::from(u16::from_ne_bytes(offset.to_ne_bytes())) & 0x0FFF;
    let w0 = (0x37u32 << 26) | (u32::from(op & 0x7F) << 18) | (2u32 << 14) | off_bits;
    let w1 = (u32::from(vdst) << 24) | (0x7Du32 << 16) | (u32::from(data) << 8) | u32::from(addr);
    [w0, w1]
}

fn emit_and_validate(container: &DecodedContainer, features: LoweringFeatureFlags) {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let Ok(module) = lifter.lift(container, None) else {
        panic!("shader must lift cleanly");
    };
    let target = target_with_features(features);
    let Ok(spv) = emitter.emit(&module, &target) else {
        panic!("shader must emit SPIR-V cleanly");
    };
    validate_spirv(&spv.words);
}

#[test]
fn validates_fragment_v_interp_f16_spirv() {
    let mut words = Vec::new();
    let specs = [
        (VOP3_INTERP_P1LL_F16, 10, 0, false, false, 0, None),
        (VOP3_INTERP_P1LV_F16, 11, 0, true, false, 0, Some(10)),
        (VOP3_INTERP_P2_F16, 4, 0, false, false, 1, Some(10)),
        (VOP3_INTERP_P2_F16, 5, 0, true, true, 1, Some(11)),
        (VOP3_INTERP_P2_F16, 6, 1, false, false, 1, Some(10)),
        (VOP3_INTERP_P2_F16, 7, 2, true, false, 1, Some(11)),
    ];
    for (op, vdst, chan, high, clamp, vsrc0, vsrc2) in specs {
        words.extend_from_slice(&vintrp_f16(VintrpF16Enc {
            op,
            vdst,
            attr: 0,
            chan,
            high,
            clamp,
            vsrc0,
            vsrc2,
        }));
    }
    words.extend_from_slice(&exp_mrt(0, [4, 5, 6, 7], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: vec![(2, InterpolationMode::Smooth)],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: vec![2],
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x71; 32],
    };
    emit_and_validate(&container, default_target().features);
    let mut no_fp16 = default_target().features;
    no_fp16.remove(LoweringFeatureFlags::FLOAT16);
    emit_and_validate(&container, no_fp16);
}

#[test]
fn validates_compute_vopc_int16_and_global_sub_dword_spirv() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0010));
    words.extend_from_slice(&vop1_mov_lit(1, 0x002A_FFFF));
    words.extend_from_slice(&global_inst(0x08, 2, 0, 0, 0));
    words.extend_from_slice(&global_inst(0x09, 3, 0, 0, 1));
    words.extend_from_slice(&global_inst(0x0A, 4, 0, 0, 2));
    words.extend_from_slice(&global_inst(0x0B, 5, 0, 0, 4));
    words.extend_from_slice(&global_inst(0x20, 6, 0, 0, 0));
    words.extend_from_slice(&global_inst(0x21, 6, 0, 0, 1));
    words.extend_from_slice(&global_inst(0x24, 7, 0, 0, 2));
    words.extend_from_slice(&global_inst(0x25, 7, 0, 0, 4));
    words.extend_from_slice(&global_inst(0x18, 0, 0, 2, 8));
    words.extend_from_slice(&global_inst(0x1A, 0, 0, 4, 10));

    words.extend_from_slice(&vopc_e64(0xAA, 4, 128 + 42, 257, 0b10));
    words.extend_from_slice(&vopc_e64(0x89, 5, 257, 260, 0b00));
    words.push(vopc(0xAE, 128 + 1, 4));
    words.extend_from_slice(&vopc_e64(0xBA, 0, 257, 260, 0b01));
    words.extend_from_slice(&[sop1(SOP1_OP_MOV_B32, DST_EXEC_LO, SRC_LITERAL), 1]);
    words.push(v_mov_b32_sgpr(8, 4));
    words.push(v_mov_b32_sgpr(9, 5));

    for (idx, reg) in (2u8..=9).enumerate() {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("offset overflow");
        };
        words.extend_from_slice(&mubuf_store_dword(reg, off));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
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
            content_digest: [0x72; 32],
        };
        let mut no_int16 = LoweringFeatureFlags::all();
        no_int16.remove(LoweringFeatureFlags::INT16);
        emit_and_validate(&container, no_int16);
    }
}
