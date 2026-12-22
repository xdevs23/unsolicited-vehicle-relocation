// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifterSlot, RegisterContract, ShaderError, ShaderStage, WaveSize,
};

use crate::cfg::build_cfg;
use crate::decoder::decode_program;
use crate::lift::lift_module;
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_ANDN1_WREXEC_B64,
    SOP1_OP_ANDN2_WREXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_AND_B32, SOPP_OP_ENDPGM,
    VOP3_MBCNT_HI_U32_B32, VOP3_MBCNT_LO_U32_B32, VOP3_READLANE_B32, VOP3_WRITELANE_B32,
};
use crate::register;
use crate::tests_exec_waterfall::{sop1, sop2, sopp};
use crate::wave_detect::detect_effective_wave_size;

const SRC_VCC_LO: u8 = 106;
const SRC_VCC_HI: u8 = 107;
const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
const SRC_INLINE_0: u16 = 128;
const SRC_INLINE_NEG1: u16 = 193;
const SRC_LITERAL_9: u16 = 255;
const SRC_VGPR0: u16 = 256;
const SOP2_OP_AND_B64: u8 = SOP2_OP_AND_B32 + 1;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn vop3(op: u16, dst: u8, s0: u16, s1: u16, s2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(dst);
    let w1 = (u32::from(s2 & 0x1FF) << 18) | (u32::from(s1 & 0x1FF) << 9) | u32::from(s0 & 0x1FF);
    [w0, w1]
}

fn make_container(words: &[u32], declared_wave: WaveSize) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size: declared_wave,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x77u8; 32],
    }
}

fn lift_via_registry(words: &[u32], declared_wave: WaveSize) -> Result<IrModule, ShaderError> {
    let container = make_container(words, declared_wave);
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

#[test]
fn detects_wave64_isa_markers_and_preserves_plain_wave32() {
    let cases: [(&str, Vec<u32>, WaveSize); 8] = [
        (
            "s_and_saveexec_b64",
            vec![
                sop1(SOP1_OP_AND_SAVEEXEC_B64, 4, SRC_VCC_LO),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
            WaveSize::Wave64,
        ),
        (
            "s_mov_b64_exec",
            vec![
                sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 0),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
            WaveSize::Wave64,
        ),
        (
            "s_and_b64_exec",
            vec![
                sop2(SOP2_OP_AND_B64, SRC_EXEC_LO, 0, 2),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
            WaveSize::Wave64,
        ),
        (
            "v_mbcnt_hi_u32_b32",
            {
                let [w0, w1] = vop3(VOP3_MBCNT_HI_U32_B32, 1, SRC_INLINE_0, SRC_VGPR0, 0);
                vec![w0, w1, sopp(SOPP_OP_ENDPGM, 0)]
            },
            WaveSize::Wave64,
        ),
        (
            "v_readlane_b32_lane_63",
            {
                let [w0, w1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_INLINE_0 + 63, 0);
                vec![w0, w1, sopp(SOPP_OP_ENDPGM, 0)]
            },
            WaveSize::Wave64,
        ),
        (
            "v_writelane_b32_lane_32",
            {
                let [w0, w1] = vop3(VOP3_WRITELANE_B32, 1, 0, SRC_INLINE_0 + 32, 0);
                vec![w0, w1, sopp(SOPP_OP_ENDPGM, 0)]
            },
            WaveSize::Wave64,
        ),
        (
            "explicit_vcc_hi_read",
            vec![
                sop1(SOP1_OP_MOV_B32, 2, SRC_VCC_HI),
                sopp(SOPP_OP_ENDPGM, 0),
            ],
            WaveSize::Wave64,
        ),
        (
            "plain_wave32",
            {
                let [rl0, rl1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_INLINE_0 + 31, 0);
                let [mb0, mb1] = vop3(VOP3_MBCNT_LO_U32_B32, 1, SRC_INLINE_0, SRC_VGPR0, 0);
                vec![
                    sop1(SOP1_OP_AND_SAVEEXEC_B32, 4, SRC_VCC_LO),
                    rl0,
                    rl1,
                    mb0,
                    mb1,
                    sopp(SOPP_OP_ENDPGM, 0),
                ]
            },
            WaveSize::Wave32,
        ),
    ];

    for (name, words, expected) in cases {
        let bytes = words_to_bytes(&words);
        let prog = match decode_program(&bytes, WaveSize::Wave32) {
            Ok(p) => p,
            Err(err) => panic!("{name}: decode failed: {err}"),
        };
        assert_eq!(
            detect_effective_wave_size(&prog, WaveSize::Wave32),
            expected,
            "detect_effective_wave_size mismatch for {name}"
        );
        let module = match lift_via_registry(&words, WaveSize::Wave32) {
            Ok(m) => m,
            Err(err) => panic!("{name}: lift failed: {err}"),
        };
        assert_eq!(
            module.wave_size, expected,
            "lifted IrModule.wave_size mismatch for {name}"
        );
    }
}

#[test]
fn wrexec_b64_with_plain_sgprs_upgrades_wave32_to_wave64() {
    for op in [SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B64] {
        let words = vec![sop1(op, 4, 6), sopp(SOPP_OP_ENDPGM, 0)];
        let bytes = words_to_bytes(&words);
        let prog = match decode_program(&bytes, WaveSize::Wave32) {
            Ok(p) => p,
            Err(err) => panic!("op {op:#04x}: decode failed: {err}"),
        };
        assert_eq!(
            detect_effective_wave_size(&prog, WaveSize::Wave32),
            WaveSize::Wave64
        );
        let module = match lift_via_registry(&words, WaveSize::Wave32) {
            Ok(m) => m,
            Err(err) => panic!("op {op:#04x}: lift failed: {err}"),
        };
        assert_eq!(module.wave_size, WaveSize::Wave64);
    }
}

#[test]
fn explicit_exec_hi_write_upgrades_wave32_to_wave64() {
    let words = vec![
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_HI, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = match lift_via_registry(&words, WaveSize::Wave32) {
        Ok(m) => m,
        Err(err) => panic!("expected exec_hi write to lift as Wave64, got {err}"),
    };
    assert_eq!(module.wave_size, WaveSize::Wave64);
}

#[test]
fn readlane_rejects_out_of_bounds_const_lane_in_wave32_and_wave64() {
    let [rl32_0, rl32_1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_INLINE_0 + 32, 0);
    let words_32 = vec![rl32_0, rl32_1, sopp(SOPP_OP_ENDPGM, 0)];
    let container_32 = make_container(&words_32, WaveSize::Wave32);
    let prog_32 = match decode_program(&container_32.bytecode, WaveSize::Wave32) {
        Ok(p) => p,
        Err(err) => panic!("decode failed: {err}"),
    };
    let cfg_32 = match build_cfg(&prog_32) {
        Ok(c) => c,
        Err(err) => panic!("cfg failed: {err}"),
    };
    assert_eq!(
        lift_module(&container_32, &prog_32, &cfg_32, None),
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(VOP3_READLANE_B32),
            offset: 0,
        })
    );

    let [rl64_0, rl64_1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_INLINE_0 + 64, 0);
    let words_64_inline = vec![rl64_0, rl64_1, sopp(SOPP_OP_ENDPGM, 0)];
    assert_eq!(
        lift_via_registry(&words_64_inline, WaveSize::Wave64),
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(VOP3_READLANE_B32),
            offset: 0,
        })
    );

    let [rllit_0, rllit_1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_LITERAL_9, 0);
    let words_64_lit = vec![rllit_0, rllit_1, 64, sopp(SOPP_OP_ENDPGM, 0)];
    assert_eq!(
        lift_via_registry(&words_64_lit, WaveSize::Wave64),
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(VOP3_READLANE_B32),
            offset: 0,
        })
    );

    let [rlneg_0, rlneg_1] = vop3(VOP3_READLANE_B32, 2, SRC_VGPR0, SRC_INLINE_NEG1, 0);
    let words_neg = vec![rlneg_0, rlneg_1, sopp(SOPP_OP_ENDPGM, 0)];
    assert_eq!(
        lift_via_registry(&words_neg, WaveSize::Wave32),
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(VOP3_READLANE_B32),
            offset: 0,
        })
    );
    assert_eq!(
        lift_via_registry(&words_neg, WaveSize::Wave64),
        Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(VOP3_READLANE_B32),
            offset: 0,
        })
    );
}
