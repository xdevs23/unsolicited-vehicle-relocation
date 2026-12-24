// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, DecodedContainer, IsaLifterSlot, RegisterContract, ResourceBinding, ResourceKind,
    ShaderStage, SpirvEmitterSlot, UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, SPIRV_OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
    SPIRV_OP_GROUP_NON_UNIFORM_QUAD_SWAP, SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE, SPIRV_OP_SELECT,
    count_spirv_opcode, default_target, mubuf_store_dword, sop1, sopp, validate_spirv,
    vop1_mov_lit, words_to_bytes,
};

const DS_SWIZZLE_B32: u32 = 0x35;
const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const LITERAL: u8 = 255;

fn swizzle_shader(offset: u16, wave_size: WaveSize, masks_lanes: bool) -> Vec<u32> {
    let mut words = vop1_mov_lit(1, 0x1234).to_vec();
    if masks_lanes {
        words.extend([sop1(SOP1_OP_MOV_B32, EXEC_LO, LITERAL), 0x00FF_0F0F]);
        if wave_size == WaveSize::Wave64 {
            words.extend([sop1(SOP1_OP_MOV_B32, EXEC_HI, LITERAL), 0xF0F0_FF00]);
        }
    }
    words.extend([
        (0x36 << 26) | (DS_SWIZZLE_B32 << 18) | u32::from(offset),
        2 << 24,
    ]);
    words.extend(mubuf_store_dword(2, 0));
    words.extend(mubuf_store_dword(1, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn expected_opcode(offset: u16) -> Option<u32> {
    match offset {
        0x80E4 => None,
        0x80B1 | 0x804E | 0x801B => Some(SPIRV_OP_GROUP_NON_UNIFORM_QUAD_SWAP),
        0x8055 => Some(SPIRV_OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
        _ => Some(SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE),
    }
}

#[test]
fn every_swizzle_mode_emits_valid_spirv_in_native_and_emulated_waves() {
    let store = uvr_shader_registry::build_store();
    let (Ok(lifter), Ok(emitter)) = (
        store.one::<IsaLifterSlot>(),
        store.one::<SpirvEmitterSlot>(),
    ) else {
        panic!("shader stages must be registered");
    };
    for offset in [
        0x80E4, 0x80B1, 0x804E, 0x801B, 0x8055, 0x80A0, 0x041F, 0x03E0, 0x7C1F, 0xC020, 0xC421,
        0xE010, 0xE01F,
    ] {
        for (wave_size, native_lanes) in [
            (WaveSize::Wave32, 32),
            (WaveSize::Wave64, 64),
            (WaveSize::Wave64, 32),
        ] {
            for masks_lanes in [false, true] {
                let container = DecodedContainer {
                    stage: ShaderStage::Compute,
                    hw_stage: ShaderStage::Compute,
                    bytecode: words_to_bytes(&swizzle_shader(offset, wave_size, masks_lanes)),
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
                    content_digest: [0x35; 32],
                };
                let module = match lifter.lift(&container, None) {
                    Ok(module) => module,
                    Err(err) => panic!("swizzle {offset:#06x} must lift, got {err}"),
                };
                let mut target = default_target();
                target.subgroup_max_size = Some(native_lanes);
                let spv = match emitter.emit(&module, &target) {
                    Ok(spv) => spv,
                    Err(err) => panic!("swizzle {offset:#06x} must emit, got {err}"),
                };
                match expected_opcode(offset) {
                    None => {
                        assert_eq!(
                            count_spirv_opcode(&spv.words, SPIRV_OP_GROUP_NON_UNIFORM_QUAD_SWAP),
                            0
                        );
                        assert_eq!(
                            count_spirv_opcode(
                                &spv.words,
                                SPIRV_OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                            ),
                            0
                        );
                        assert_eq!(
                            count_spirv_opcode(&spv.words, SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE),
                            0
                        );
                    }
                    Some(op) => {
                        assert!(
                            count_spirv_opcode(&spv.words, op) >= 1,
                            "swizzle {offset:#06x} {wave_size:?}/{native_lanes} masks={masks_lanes} must emit opcode {op}"
                        );
                        assert!(
                            count_spirv_opcode(&spv.words, SPIRV_OP_SELECT) >= 1,
                            "swizzle {offset:#06x} {wave_size:?}/{native_lanes} masks={masks_lanes} must guard inactive lanes with OpSelect"
                        );
                    }
                }
                validate_spirv(&spv.words);
            }
        }
    }
}
